"""PostgreSQL repository integration tests in a disposable schema."""

from __future__ import annotations

import os
import tempfile
import threading
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from psycopg.types.json import Jsonb

import video_library_postgres as postgres_library
from postgres_test_support import (
    create_test_schema,
    drop_test_schema,
    get_causalguard_disposable_settings,
    settings_with_search_path,
)
from video_library import (
    VideoLibraryError,
    claim_mqtt_delivery,
    delete_video,
    get_alert_reviews,
    get_mqtt_delivery,
    get_video,
    record_analysis,
    record_live_observation,
    record_mqtt_delivery,
    schedule_causal_diagnostic_job,
    get_causal_diagnostic_job,
    record_causal_diagnostic_result,
    get_causal_diagnostic_result,
    list_missing_causal_diagnostic_snapshots,
    get_episode_final_assessment,
    list_episode_final_assessments,
    list_episode_assessment_explorer,
    upsert_episode_final_assessment,
    get_episode_trajectory_snapshot,
    claim_causal_diagnostic_job,
    renew_causal_diagnostic_job_lease,
    recover_expired_causal_diagnostic_jobs,
    record_causal_diagnostic_job_failure,
    complete_causal_diagnostic_job,
    record_counterfactual_scenario_result,
    list_counterfactual_scenario_results,
    save_video,
    set_alert_status,
    videos_directory,
)
from app.interaction_identity import episode_identity
from app.episode_inputs import build_episode_inputs


class PostgreSQLTestCase(unittest.TestCase):
    """Tests require explicit opt-in and never alter application tables."""

    @classmethod
    def setUpClass(cls):
        cls.pg_settings = get_causalguard_disposable_settings()
        cls.test_schema = create_test_schema(cls.pg_settings, "causalguard_test")
        cls.addClassCleanup(drop_test_schema, cls.pg_settings, cls.test_schema)
        cls.settings_patch = patch.object(
            postgres_library,
            "_postgres_settings",
            lambda: settings_with_search_path(cls.pg_settings, cls.test_schema),
        )
        cls.settings_patch.start()
        cls.addClassCleanup(cls.settings_patch.stop)
        postgres_library.initialize_database()

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.environment = patch.dict(
            os.environ,
            {"CAUSALGUARD_DATA_DIR": self.temporary_directory.name},
        )
        self.environment.start()
        self.video = save_video(
            f"test-video-{uuid.uuid4()}".encode(), "integration.mp4"
        )

    def tearDown(self):
        self.environment.stop()
        self.temporary_directory.cleanup()


class DatabaseMigrationTests(PostgreSQLTestCase):
    def test_schema_migrations_are_idempotent_and_create_required_tables(self):
        first = postgres_library.initialize_database()
        second = postgres_library.initialize_database()
        self.assertEqual(first, [])
        self.assertEqual(second, [])
        with postgres_library._connect() as connection:
            tables = {
                row["table_name"]
                for row in connection.execute(
                    """SELECT table_name FROM information_schema.tables
                       WHERE table_schema = current_schema()"""
                ).fetchall()
            }
        self.assertTrue(
            {
                "videos", "analysis_runs", "interaction_events", "tracked_objects",
                "trajectory_data", "live_risk_observations", "safety_alerts",
                "mqtt_delivery_log", "causal_analysis_jobs", "causal_results",
                "counterfactual_results", "device_status", "alert_reviews",
                "interaction_identities", "near_miss_episodes",
                "episode_final_assessments",
                "causal_diagnostic_jobs", "causal_diagnostic_results",
                "counterfactual_scenario_results",
                "app_settings", "schema_migrations",
            }.issubset(tables)
        )

    def test_existing_legacy_alert_and_delivery_rows_survive_schema_reinitialization(self):
        video_id = self.video["video_id"]
        record_mqtt_delivery(video_id, "LEGACY-EVENT", "HIGH", "PUBLISHED")
        with postgres_library._connect() as connection:
            connection.execute(
                """INSERT INTO safety_alerts (
                       video_id, interaction_key, risk_level, risk_score
                   ) VALUES (%s, %s, 'HIGH', 0.8)""",
                (video_id, "legacy-pair-key"),
            )

        self.assertEqual(postgres_library.initialize_database(), [])
        with postgres_library._connect() as connection:
            alert_count = connection.execute(
                "SELECT COUNT(*) AS n FROM safety_alerts WHERE video_id=%s",
                (video_id,),
            ).fetchone()["n"]
            delivery = connection.execute(
                "SELECT delivery_status, broker_acknowledged_at FROM mqtt_delivery_log WHERE video_id=%s AND event_id='LEGACY-EVENT'",
                (video_id,),
            ).fetchone()
        self.assertEqual(alert_count, 1)
        self.assertEqual(delivery["delivery_status"], "PUBLISHED")
        self.assertIsNotNone(delivery["broker_acknowledged_at"])


class VideoLibraryDeletionTests(PostgreSQLTestCase):
    def test_deleting_video_removes_library_record_and_all_video_files(self):
        tracked_path = videos_directory() / f"{self.video['video_id']}_tracked.mp4"
        tracked_path.write_bytes(b"annotated clip bytes")
        record_analysis(
            self.video["video_id"],
            {
                "processed_filename": tracked_path.name,
                "model_name": "test-model",
                "frames_processed": 1,
                "pedestrian_tracks": 1,
                "vehicle_tracks": 1,
                "pedestrian_detections": 1,
                "vehicle_detections": 1,
            },
        )
        delete_video(self.video["video_id"])
        self.assertIsNone(get_video(self.video["video_id"]))
        self.assertFalse((videos_directory() / self.video["stored_filename"]).exists())
        self.assertFalse(tracked_path.exists())

    def test_deleting_unknown_video_reports_a_library_error(self):
        with self.assertRaisesRegex(VideoLibraryError, "no longer in the saved library"):
            delete_video("a" * 64)

    def test_invalid_ids_are_rejected_without_touching_storage(self):
        with self.assertRaisesRegex(VideoLibraryError, "ID is invalid"):
            delete_video("..")

    def test_deleting_video_cascades_alert_review_state(self):
        set_alert_status(self.video["video_id"], "EV-001", "Acknowledged")
        delete_video(self.video["video_id"])
        self.assertNotIn(
            (self.video["video_id"], "EV-001"), get_alert_reviews()
        )

    def test_reanalysis_clears_review_status(self):
        result = {
            "processed_filename": f"{self.video['video_id']}_tracked.mp4",
            "model_name": "test-model",
            "frames_processed": 1,
            "pedestrian_tracks": 1,
            "vehicle_tracks": 1,
            "pedestrian_detections": 1,
            "vehicle_detections": 1,
        }
        record_analysis(self.video["video_id"], result)
        set_alert_status(self.video["video_id"], "EV-001", "Acknowledged")
        record_analysis(self.video["video_id"], result)
        self.assertNotIn(
            (self.video["video_id"], "EV-001"), get_alert_reviews()
        )


class MQTTDeliveryTests(PostgreSQLTestCase):
    def test_record_and_retrieve_published_delivery(self):
        record = record_mqtt_delivery(
            self.video["video_id"], "EV-001", "HIGH", "PUBLISHED"
        )
        self.assertEqual(record["delivery_status"], "PUBLISHED")
        self.assertEqual(record["risk_level"], "HIGH")
        self.assertIsNotNone(record["published_at"])
        self.assertIsNotNone(record["broker_acknowledged_at"])
        self.assertIsNone(record["device_acknowledged_at"])
        self.assertEqual(
            get_mqtt_delivery(self.video["video_id"], "EV-001"), record
        )

    def test_same_event_record_is_updated_not_duplicated(self):
        record_mqtt_delivery(self.video["video_id"], "EV-001", "HIGH", "FAILED")
        updated = record_mqtt_delivery(
            self.video["video_id"], "EV-001", "HIGH", "PUBLISHED"
        )
        self.assertEqual(updated["delivery_status"], "PUBLISHED")

    def test_same_event_id_in_different_videos_is_separate(self):
        first_id = self.video["video_id"]
        second = save_video(b"second-video-for-delivery-test", "second.mp4")
        record_mqtt_delivery(first_id, "EV-001", "HIGH", "PUBLISHED")
        record_mqtt_delivery(second["video_id"], "EV-001", "MEDIUM", "FAILED")
        self.assertEqual(get_mqtt_delivery(first_id, "EV-001")["delivery_status"], "PUBLISHED")
        self.assertEqual(get_mqtt_delivery(second["video_id"], "EV-001")["delivery_status"], "FAILED")

    def test_delivery_foreign_key_rejects_unknown_video(self):
        with self.assertRaisesRegex(VideoLibraryError, "PostgreSQL operation failed"):
            record_mqtt_delivery("missing-video", "EV-001", "HIGH", "PUBLISHED")

    def test_invalid_delivery_status_is_rejected(self):
        with self.assertRaises(VideoLibraryError):
            record_mqtt_delivery(self.video["video_id"], "EV-001", "HIGH", "UNKNOWN")

    def test_unknown_delivery_returns_none(self):
        self.assertIsNone(get_mqtt_delivery(self.video["video_id"], "missing-event"))


class UnifiedInteractionPersistenceTests(PostgreSQLTestCase):
    def test_analysis_persists_batched_trajectory_rows_with_participant_coordinates(self):
        video_id = self.video["video_id"]
        pair_id = f"{video_id}-P1-V2"
        event = {
            "event_id": "EV-TRAJECTORY-001",
            "interaction_id": pair_id,
            "interaction": "P01 - V02",
            "pedestrian_track_id": 1,
            "vehicle_track_id": 2,
            "time": "0.08",
            "time_seconds": 0.08,
            "distance_unit": "px",
            "speed_unit": "px/s",
            "calibrated": False,
            "risk_score": 0.42,
            "risk_level": "MEDIUM",
            "pedestrian_path": [
                [0.0, 10.0, 20.0],
                [0.04, 11.5, 21.0],
                [0.08, 13.0, 22.0],
            ],
            "vehicle_path": [
                [0.0, 100.0, 200.0],
                [0.04, 98.0, 201.0],
            ],
        }

        record_analysis(
            video_id,
            {
                "processed_filename": f"{video_id}_tracked.mp4",
                "model_name": "test-model",
                "frames_processed": 3,
                "pedestrian_tracks": 1,
                "vehicle_tracks": 1,
                "pedestrian_detections": 3,
                "vehicle_detections": 2,
                "events": [event],
            },
        )

        with postgres_library._connect() as connection:
            rows = connection.execute(
                """
                SELECT td.road_user_type, td.point_index,
                       td.timestamp_seconds, td.x_coordinate, td.y_coordinate
                FROM interaction_events AS e
                JOIN trajectory_data AS td USING (interaction_id)
                WHERE e.stable_interaction_id = %s AND e.event_id = %s
                ORDER BY td.road_user_type, td.point_index
                """,
                (pair_id, event["event_id"]),
            ).fetchall()

        self.assertEqual(len(rows), 5)
        expected = {
            "PEDESTRIAN": [
                (0, 0.0, 10.0, 20.0),
                (1, 0.04, 11.5, 21.0),
                (2, 0.08, 13.0, 22.0),
            ],
            "VEHICLE": [
                (0, 0.0, 100.0, 200.0),
                (1, 0.04, 98.0, 201.0),
            ],
        }
        actual = {
            road_user: [
                (
                    row["point_index"],
                    row["timestamp_seconds"],
                    row["x_coordinate"],
                    row["y_coordinate"],
                )
                for row in rows
                if row["road_user_type"] == road_user
            ]
            for road_user in expected
        }
        self.assertEqual(actual, expected)

    def test_live_final_and_mqtt_records_share_identity_without_merging_scores(self):
        video_id = self.video["video_id"]
        stable_id = f"{video_id}-P1-V2"
        episode_id = episode_identity(stable_id, 44)
        live = {
            "interaction_id": stable_id,
            "episode_id": episode_id,
            "episode_start_frame": 44,
            "episode_start_time": 1.76,
            "pedestrian_track_id": 1,
            "vehicle_track_id": 2,
            "frame_number": 44,
            "time_seconds": 1.76,
            "risk_score": 0.67,
            "risk_level": "HIGH",
            "t_cpa": 0.8,
            "d_cpa": 5.0,
        }
        self.assertEqual(
            record_live_observation(video_id, live),
            {"episode_created": True, "observation_created": True, "alert_created": True},
        )
        self.assertEqual(
            record_live_observation(video_id, live),
            {"episode_created": False, "observation_created": False, "alert_created": False},
        )

        result = {
            "processed_filename": f"{video_id}_tracked.mp4",
            "model_name": "test-model",
            "frames_processed": 50,
            "pedestrian_tracks": 1,
            "vehicle_tracks": 1,
            "pedestrian_detections": 1,
            "vehicle_detections": 1,
            "events": [{
                "event_id": "EV-FINAL-001",
                "interaction_id": stable_id,
                "interaction": "P01 - V02",
                "pedestrian_track_id": 1,
                "vehicle_track_id": 2,
                "time": "1.80",
                "time_seconds": 1.8,
                "distance_unit": "px",
                "speed_unit": "px/s",
                "calibrated": False,
                "risk_score": 0.31,
                "risk_level": "MEDIUM",
                "pedestrian_path": [[1.0, 1.0, 2.0]],
                "vehicle_path": [[1.0, 3.0, 4.0]],
            }],
        }
        record_analysis(video_id, result)
        record_mqtt_delivery(
            video_id, episode_id, "HIGH", "PUBLISHED",
            interaction_id=stable_id, episode_id=episode_id,
        )
        with postgres_library._connect() as connection:
            records = connection.execute(
                """
                SELECT i.interaction_id, o.risk_score AS live_score,
                       e.risk_score AS final_score, d.interaction_id AS mqtt_identity,
                       d.episode_id AS mqtt_episode_id, a.episode_id AS alert_episode_id,
                       o.frame_number, o.video_time_seconds
                FROM interaction_identities i
                JOIN live_risk_observations o USING (interaction_id)
                JOIN interaction_events e ON e.stable_interaction_id = i.interaction_id
                JOIN mqtt_delivery_log d ON d.interaction_id = i.interaction_id
                JOIN safety_alerts a ON a.episode_id = d.episode_id
                WHERE i.interaction_id = %s
                """,
                (stable_id,),
            ).fetchall()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["interaction_id"], stable_id)
        self.assertEqual(records[0]["mqtt_identity"], stable_id)
        self.assertEqual(records[0]["mqtt_episode_id"], episode_id)
        self.assertEqual(records[0]["alert_episode_id"], episode_id)
        self.assertAlmostEqual(records[0]["live_score"], 0.67)
        self.assertAlmostEqual(records[0]["final_score"], 0.31)
        self.assertEqual(records[0]["frame_number"], 44)
        self.assertAlmostEqual(records[0]["video_time_seconds"], 1.76)

    def test_separate_episodes_have_separate_alert_and_delivery_rows(self):
        video_id = self.video["video_id"]
        pair_id = f"{video_id}-P7-V9"
        episode_ids = [episode_identity(pair_id, frame) for frame in (10, 80)]
        for start_frame, episode_id in zip((10, 80), episode_ids):
            warning = {
                "interaction_id": pair_id,
                "episode_id": episode_id,
                "episode_start_frame": start_frame,
                "episode_start_time": start_frame / 25,
                "pedestrian_track_id": 7,
                "vehicle_track_id": 9,
                "frame_number": start_frame,
                "time_seconds": start_frame / 25,
                "risk_score": 0.7,
                "risk_level": "HIGH",
            }
            record_live_observation(video_id, warning)
            record_mqtt_delivery(
                video_id, episode_id, "HIGH", "PENDING",
                interaction_id=pair_id, episode_id=episode_id,
            )

        with postgres_library._connect() as connection:
            episodes = connection.execute(
                "SELECT interaction_id, episode_id FROM near_miss_episodes WHERE interaction_id = %s ORDER BY start_frame",
                (pair_id,),
            ).fetchall()
            alerts = connection.execute(
                "SELECT COUNT(*) AS n FROM safety_alerts WHERE interaction_id = %s",
                (pair_id,),
            ).fetchone()["n"]
            deliveries = connection.execute(
                "SELECT COUNT(*) AS n FROM mqtt_delivery_log WHERE interaction_id = %s",
                (pair_id,),
            ).fetchone()["n"]
        self.assertEqual([row["episode_id"] for row in episodes], episode_ids)
        self.assertEqual({row["interaction_id"] for row in episodes}, {pair_id})
        self.assertEqual(alerts, 2)
        self.assertEqual(deliveries, 2)

    def test_mqtt_delivery_link_requires_a_known_interaction(self):
        with self.assertRaisesRegex(VideoLibraryError, "does not belong to this video"):
            record_mqtt_delivery(
                self.video["video_id"], "unlinked", "HIGH", "PUBLISHED",
                interaction_id="unknown-interaction",
            )


class EpisodeInputPersistenceTests(PostgreSQLTestCase):
    def _fixture(self, session_id, start_frame=10):
        video_id = self.video["video_id"]
        pair_id = f"{video_id}-P1-V2"
        episode_id = episode_identity(pair_id, start_frame)
        warning = {
            "interaction_id": pair_id, "episode_id": episode_id,
            "episode_start_frame": start_frame,
            "episode_start_time": start_frame / 25,
            "pedestrian_track_id": 1, "vehicle_track_id": 2,
            "frame_number": start_frame, "time_seconds": start_frame / 25,
            "risk_score": .7, "risk_level": "HIGH",
        }
        record_live_observation(video_id, warning, session_id)
        tracks = {
            1: {"observations": [
                {"frame": f, "time": f / 25, "x": f, "y": 10,
                 "box": [f, 0, f + 5, 20], "class_id": 0, "confidence": .9}
                for f in (0, start_frame, start_frame + 5)
            ]},
            2: {"observations": [
                {"frame": f, "time": f / 25, "x": f + 10, "y": 10,
                 "box": [f, 0, f + 10, 20], "class_id": 2, "confidence": .9}
                for f in (0, start_frame, start_frame + 5)
            ]},
        }
        episode = {
            "video_id": video_id, "interaction_id": pair_id,
            "episode_id": episode_id, "pedestrian_track_id": 1,
            "vehicle_track_id": 2, "start_frame": start_frame,
            "start_time_seconds": start_frame / 25,
            "end_frame": start_frame + 5,
            "end_time_seconds": (start_frame + 5) / 25,
            "close_reason": "VIDEO_END",
        }
        snapshot = build_episode_inputs(
            [episode], tracks, source_analysis_version=6, source_model="test-model"
        )[0]
        result = {
            "processed_filename": f"{video_id}_tracked.mp4",
            "model_name": "test-model", "analysis_version": 6,
            "frames_processed": start_frame + 6,
            "pedestrian_tracks": 1, "vehicle_tracks": 1,
            "pedestrian_detections": 3, "vehicle_detections": 3,
            "events": [{
                "event_id": "EV-KEEP-001", "interaction_id": pair_id,
                "pedestrian_track_id": 1, "vehicle_track_id": 2,
                "risk_score": .31, "risk_level": "MEDIUM",
                "distance_unit": "px", "speed_unit": "px/s",
                "calibrated": False,
                "pedestrian_path": [[0, 0, 0]], "vehicle_path": [[0, 10, 10]],
            }],
            "analysis_session_id": session_id, "episode_inputs": [snapshot],
        }
        return result, pair_id, episode_id

    def test_completed_snapshot_is_persisted_once_and_event_api_is_unchanged(self):
        video_id = self.video["video_id"]
        first_session = postgres_library.start_video_analysis_session(video_id)
        result, pair_id, episode_id = self._fixture(first_session)
        record_analysis(video_id, result)
        second_session = postgres_library.start_video_analysis_session(video_id)
        second_result, _, _ = self._fixture(second_session)
        record_analysis(video_id, second_result)

        with postgres_library._connect() as connection:
            snapshots = connection.execute(
                "SELECT input_fingerprint, track_data FROM episode_trajectory_snapshots WHERE episode_id = %s",
                (episode_id,),
            ).fetchall()
            event = connection.execute(
                "SELECT event_id, stable_interaction_id, event_data FROM interaction_events WHERE analysis_id = (SELECT analysis_id FROM analysis_runs WHERE video_id = %s)",
                (video_id,),
            ).fetchone()
            analysis_data = connection.execute(
                "SELECT analysis_data FROM analysis_runs WHERE video_id = %s",
                (video_id,),
            ).fetchone()["analysis_data"]
            sessions = connection.execute(
                "SELECT status FROM video_analysis_sessions WHERE video_id = %s ORDER BY started_at",
                (video_id,),
            ).fetchall()
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(event["event_id"], "EV-KEEP-001")
        self.assertEqual(event["stable_interaction_id"], pair_id)
        self.assertNotIn("episode_inputs", analysis_data)
        self.assertEqual([row["status"] for row in sessions], ["COMPLETED", "COMPLETED"])

    def test_assessments_are_idempotent_and_survive_reanalysis_with_path_b_rows(self):
        video_id = self.video["video_id"]
        session_id = postgres_library.start_video_analysis_session(video_id)
        result, pair_id, episode_id = self._fixture(session_id)
        assessment = {
            "interaction_id": pair_id,
            "episode_id": episode_id,
            "assessment_version": "episode-final-v1",
            "policy_version": "tcpa-dcpa-closing-rate-v1",
            "status": "QUALIFIED",
            "start_frame": 10,
            "end_frame": 15,
            "closest_frame": 12,
            "role_evidence": {
                "pedestrian_track": {"role": "pedestrian", "provenance": ["yolo_coco_class_sequence"]},
                "vehicle_track": {"role": "vehicle", "provenance": ["yolo_coco_class_sequence"]},
            },
            "metrics": {"t_cpa": 1.2, "d_cpa": 4.0, "closing_rate": 3.0},
            "reason": "EXISTING_FINAL_THRESHOLDS_MET",
            "qualification_policy": "episode_bounded_existing_tcpa_dcpa_closing_rate_rules",
            "episode_observation_count": 2,
            "pre_episode_context_observations": 1,
        }
        result["episode_assessments"] = [assessment]
        record_analysis(video_id, result)
        with postgres_library._connect() as connection:
            analysis_id = connection.execute(
                "SELECT analysis_id FROM analysis_runs WHERE video_id = %s", (video_id,)
            ).fetchone()["analysis_id"]
            snapshot_id = connection.execute(
                "SELECT snapshot_id FROM episode_trajectory_snapshots WHERE episode_id = %s",
                (episode_id,),
            ).fetchone()["snapshot_id"]
            saved_analysis_data = connection.execute(
                "SELECT analysis_data FROM analysis_runs WHERE analysis_id = %s",
                (analysis_id,),
            ).fetchone()["analysis_data"]
        self.assertNotIn("episode_assessments", saved_analysis_data)

        stored = get_episode_final_assessment(
            episode_id, session_id=session_id, assessment_version="episode-final-v1"
        )
        self.assertEqual(stored["status"], "QUALIFIED")
        self.assertEqual(stored["analysis_id"], analysis_id)
        self.assertEqual(stored["role_provenance"], assessment["role_evidence"])
        self.assertEqual(
            upsert_episode_final_assessment(
                assessment, analysis_id=analysis_id, session_id=session_id
            ),
            stored["assessment_id"],
        )
        changed = {**assessment, "status": "NOT_QUALIFIED", "reason": "TEST_UPDATE"}
        self.assertEqual(
            upsert_episode_final_assessment(
                changed, analysis_id=analysis_id, session_id=session_id
            ),
            stored["assessment_id"],
        )
        self.assertEqual(get_episode_final_assessment(
            episode_id, session_id=session_id
        )["status"], "NOT_QUALIFIED")

        job = schedule_causal_diagnostic_job(snapshot_id, "diagnostic-v1", "model-v1")
        second_session = postgres_library.start_video_analysis_session(video_id)
        second_result, _, _ = self._fixture(second_session)
        second_result["episode_assessments"] = [{**assessment, "status": "QUALIFIED"}]
        record_analysis(video_id, second_result)
        rows = list_episode_final_assessments(episode_id)
        explorer_rows = list_episode_assessment_explorer(video_id)
        with postgres_library._connect() as connection:
            retained_snapshot_count = connection.execute(
                "SELECT COUNT(*) AS n FROM episode_trajectory_snapshots WHERE episode_id = %s",
                (episode_id,),
            ).fetchone()["n"]
            retained_job = connection.execute(
                "SELECT job_id, snapshot_id FROM causal_diagnostic_jobs WHERE job_id = %s",
                (job["job_id"],),
            ).fetchone()
            old_assessment = connection.execute(
                "SELECT analysis_id FROM episode_final_assessments WHERE session_id = %s",
                (session_id,),
            ).fetchone()
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(explorer_rows), 1)
        self.assertEqual(explorer_rows[0]["episode_id"], episode_id)
        self.assertEqual(explorer_rows[0]["assessment_status"], "QUALIFIED")
        self.assertEqual(str(explorer_rows[0]["session_id"]), second_session)
        self.assertEqual(retained_snapshot_count, 1)
        self.assertEqual(retained_job["snapshot_id"], snapshot_id)
        self.assertIsNone(old_assessment["analysis_id"])

    def test_interrupted_session_marks_open_episode_incomplete_without_snapshot(self):
        video_id = self.video["video_id"]
        session_id = postgres_library.start_video_analysis_session(video_id)
        _result, _pair_id, episode_id = self._fixture(session_id)

        self.assertTrue(postgres_library.interrupt_video_analysis_session(
            session_id, "SYNTHETIC_TEST_INTERRUPTION"
        ))

        with postgres_library._connect() as connection:
            session = connection.execute(
                "SELECT status FROM video_analysis_sessions WHERE session_id = %s",
                (session_id,),
            ).fetchone()
            episode = connection.execute(
                "SELECT close_reason, completion_state FROM near_miss_episodes WHERE episode_id = %s",
                (episode_id,),
            ).fetchone()
            count = connection.execute(
                "SELECT COUNT(*) AS n FROM episode_trajectory_snapshots WHERE episode_id = %s",
                (episode_id,),
            ).fetchone()["n"]
        self.assertEqual(session["status"], "INTERRUPTED")
        self.assertEqual(episode["close_reason"], "INTERRUPTED")
        self.assertEqual(episode["completion_state"], "INCOMPLETE")
        self.assertEqual(count, 0)

    def test_incomplete_closed_episode_is_not_persisted_as_snapshot(self):
        video_id = self.video["video_id"]
        session_id = postgres_library.start_video_analysis_session(video_id)
        result, _pair_id, episode_id = self._fixture(session_id)
        result["episode_inputs"][0]["completion_state"] = "INCOMPLETE"
        result["episode_inputs"][0]["incomplete_reason"] = "INSUFFICIENT_SYNCHRONIZED_TRACK_DATA"
        result["episode_inputs"][0]["input_fingerprint"] = None
        record_analysis(video_id, result)
        with postgres_library._connect() as connection:
            row = connection.execute(
                "SELECT completion_state FROM near_miss_episodes WHERE episode_id = %s",
                (episode_id,),
            ).fetchone()
            count = connection.execute(
                "SELECT COUNT(*) AS n FROM episode_trajectory_snapshots WHERE episode_id = %s",
                (episode_id,),
            ).fetchone()["n"]
        self.assertEqual(row["completion_state"], "INCOMPLETE")
        self.assertEqual(count, 0)


class CausalDiagnosticPersistenceTests(PostgreSQLTestCase):
    def _prioritize_job_for_claim(self, job_id):
        with postgres_library._connect() as connection:
            connection.execute(
                """UPDATE causal_diagnostic_jobs SET available_at = now() + interval '1 day'
                   WHERE status = 'QUEUED' AND job_id <> %s""",
                (job_id,),
            )
            connection.execute(
                "UPDATE causal_diagnostic_jobs SET available_at = now() - interval '1 second' WHERE job_id = %s",
                (job_id,),
            )

    def _completed_snapshot(self, start_frame=10):
        video_id = self.video["video_id"]
        pair_id = f"{video_id}-P8-V9"
        episode_id = episode_identity(pair_id, start_frame)
        session_id = uuid.uuid4()
        with postgres_library._connect() as connection:
            postgres_library._ensure_interaction_identity(
                connection, video_id, pair_id, 8, 9
            )
            connection.execute(
                """INSERT INTO near_miss_episodes (
                       episode_id, interaction_id, video_id, start_frame,
                       start_time_seconds, end_frame, end_time_seconds,
                       close_reason, completion_state
                   ) VALUES (%s, %s, %s, %s, %s, %s, %s, 'VIDEO_END', 'COMPLETE')""",
                (episode_id, pair_id, video_id, start_frame, start_frame / 25,
                 start_frame + 10, (start_frame + 10) / 25),
            )
            connection.execute(
                """INSERT INTO video_analysis_sessions (session_id, video_id, status)
                   VALUES (%s, %s, 'COMPLETED')""",
                (session_id, video_id),
            )
            connection.execute(
                """INSERT INTO video_analysis_session_episodes (
                       session_id, episode_id, interaction_id, start_frame,
                       start_time_seconds, end_frame, end_time_seconds,
                       close_reason, completion_state
                   ) VALUES (%s, %s, %s, %s, %s, %s, %s, 'VIDEO_END', 'COMPLETE')""",
                (session_id, episode_id, pair_id, start_frame, start_frame / 25,
                 start_frame + 10, (start_frame + 10) / 25),
            )
            row = connection.execute(
                """INSERT INTO episode_trajectory_snapshots (
                       session_id, episode_id, interaction_id, video_id,
                       input_fingerprint, source_analysis_version, source_model,
                       context_start_frame, context_start_time_seconds,
                       start_frame, start_time_seconds, end_frame, end_time_seconds,
                       close_reason, units, track_data
                   ) VALUES (%s, %s, %s, %s, %s, 6, 'test-model', %s, %s,
                             %s, %s, %s, %s, 'VIDEO_END', %s, %s)
                   RETURNING snapshot_id""",
                (session_id, episode_id, pair_id, video_id, f"{start_frame:064x}",
                 max(0, start_frame - 25), max(0, start_frame - 25) / 25,
                 start_frame, start_frame / 25, start_frame + 10,
                 (start_frame + 10) / 25,
                 Jsonb({"time": "s", "position": "px"}),
                 Jsonb({"pedestrian": {"track_id": 8}, "vehicle": {"track_id": 9}})),
            ).fetchone()
        return row["snapshot_id"], pair_id, episode_id

    def test_job_creation_is_idempotent_and_snapshots_for_pair_episodes_are_distinct(self):
        first_snapshot, pair_id, _ = self._completed_snapshot(10)
        second_snapshot, second_pair_id, _ = self._completed_snapshot(80)
        self.assertEqual(pair_id, second_pair_id)

        first = schedule_causal_diagnostic_job(first_snapshot, "scm-v1", "model-v3")
        repeated = schedule_causal_diagnostic_job(first_snapshot, "scm-v1", "model-v3")
        second = schedule_causal_diagnostic_job(second_snapshot, "scm-v1", "model-v3")
        new_model = schedule_causal_diagnostic_job(first_snapshot, "scm-v1", "model-v4")

        self.assertEqual(first["job_id"], repeated["job_id"])
        self.assertNotEqual(first["job_id"], second["job_id"])
        self.assertNotEqual(first["job_id"], new_model["job_id"])
        self.assertEqual(first["input_fingerprint"], f"{10:064x}")
        self.assertEqual(get_causal_diagnostic_job(first["job_id"])["snapshot_id"], first_snapshot)
        with postgres_library._connect() as connection:
            count = connection.execute(
                "SELECT COUNT(*) AS n FROM causal_diagnostic_jobs WHERE snapshot_id IN (%s, %s)",
                (first_snapshot, second_snapshot),
            ).fetchone()["n"]
        self.assertEqual(count, 3)

    def test_snapshot_discovery_retrieval_and_job_discovery(self):
        snapshot_id, pair_id, episode_id = self._completed_snapshot()
        snapshot = get_episode_trajectory_snapshot(snapshot_id)
        self.assertEqual(snapshot["interaction_id"], pair_id)
        self.assertEqual(snapshot["episode_id"], episode_id)
        self.assertEqual(snapshot["completion_state"], "COMPLETE")
        missing = list_missing_causal_diagnostic_snapshots("scm-v1", "model-v3")
        self.assertIn(snapshot_id, {row["snapshot_id"] for row in missing})
        job = schedule_causal_diagnostic_job(snapshot_id, "scm-v1", "model-v3")
        remaining = list_missing_causal_diagnostic_snapshots("scm-v1", "model-v3")
        self.assertNotIn(snapshot_id, {row["snapshot_id"] for row in remaining})
        self.assertEqual(job["snapshot_id"], snapshot["snapshot_id"])

    def test_job_claim_and_retrieval_filter_versions(self):
        snapshot_id, _, _ = self._completed_snapshot()

        old_job = schedule_causal_diagnostic_job(
            snapshot_id, "filter-test-v1", "model-v1"
        )
        new_job = schedule_causal_diagnostic_job(
            snapshot_id, "filter-test-v2", "model-v2"
        )

        with postgres_library._connect() as connection:
            connection.execute(
                """UPDATE causal_diagnostic_jobs
                   SET available_at = now() + interval '1 day'
                   WHERE status = 'QUEUED' AND job_id NOT IN (%s, %s)""",
                (old_job["job_id"], new_job["job_id"]),
            )
            connection.execute(
                """UPDATE causal_diagnostic_jobs
                   SET available_at = now() - interval '2 seconds'
                   WHERE job_id = %s""",
                (old_job["job_id"],),
            )
            connection.execute(
                """UPDATE causal_diagnostic_jobs
                   SET available_at = now() - interval '1 second'
                   WHERE job_id = %s""",
                (new_job["job_id"],),
            )
            eligible_jobs = connection.execute(
                """SELECT job_id, status, available_at,
                          available_at <= now() AS is_available,
                          attempts < max_attempts AS attempts_remain
                   FROM causal_diagnostic_jobs
                   WHERE job_id IN (%s, %s)""",
                (old_job["job_id"], new_job["job_id"]),
            ).fetchall()
            unrelated_available = connection.execute(
                """SELECT COUNT(*) AS count
                   FROM causal_diagnostic_jobs
                   WHERE status = 'QUEUED' AND job_id NOT IN (%s, %s)
                     AND available_at <= now()""",
                (old_job["job_id"], new_job["job_id"]),
            ).fetchone()["count"]

        eligible_by_id = {job["job_id"]: job for job in eligible_jobs}
        self.assertEqual(eligible_by_id[old_job["job_id"]]["status"], "QUEUED")
        self.assertEqual(eligible_by_id[new_job["job_id"]]["status"], "QUEUED")
        self.assertTrue(eligible_by_id[old_job["job_id"]]["is_available"])
        self.assertTrue(eligible_by_id[new_job["job_id"]]["is_available"])
        self.assertTrue(eligible_by_id[old_job["job_id"]]["attempts_remain"])
        self.assertTrue(eligible_by_id[new_job["job_id"]]["attempts_remain"])
        self.assertLess(
            eligible_by_id[old_job["job_id"]]["available_at"],
            eligible_by_id[new_job["job_id"]]["available_at"],
        )
        self.assertEqual(unrelated_available, 0)

        retrieved = postgres_library.get_causal_diagnostic_job_for_snapshot(
            snapshot_id,
            diagnostic_version="filter-test-v2",
            model_version="model-v2",
        )
        self.assertEqual(retrieved["job_id"], new_job["job_id"])

        missing = postgres_library.get_causal_diagnostic_job_for_snapshot(
            snapshot_id,
            diagnostic_version="filter-test-v2",
            model_version="model-v1",
        )
        self.assertIsNone(missing)

        claimed = claim_causal_diagnostic_job(
            "version-test-worker",
            diagnostic_version="filter-test-v2",
            model_version="model-v2",
        )

        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["job_id"], new_job["job_id"])
        self.assertEqual(
            get_causal_diagnostic_job(old_job["job_id"])["status"],
            "QUEUED",
        )

    def test_concurrent_job_claims_and_fencing_token_lease_recovery(self):
        snapshot_id, _, _ = self._completed_snapshot()
        job = schedule_causal_diagnostic_job(snapshot_id, "scm-v1", "model-v3")
        self._prioritize_job_for_claim(job["job_id"])
        with ThreadPoolExecutor(max_workers=6) as executor:
            claims = list(executor.map(
                lambda index: claim_causal_diagnostic_job(f"worker-{index}", lease_seconds=60),
                range(6),
            ))
        claims = [claim for claim in claims if claim is not None]
        self.assertEqual(len(claims), 1)
        first = claims[0]
        self.assertEqual(first["job_id"], job["job_id"])
        self.assertTrue(renew_causal_diagnostic_job_lease(
            job["job_id"], first["worker_id"], first["fencing_token"], lease_seconds=60
        ))
        with postgres_library._connect() as connection:
            connection.execute(
                "UPDATE causal_diagnostic_jobs SET lease_expires_at = now() - interval '1 second' WHERE job_id = %s",
                (job["job_id"],),
            )
        self.assertFalse(renew_causal_diagnostic_job_lease(
            job["job_id"], first["worker_id"], first["fencing_token"], lease_seconds=60
        ))
        self.assertEqual(recover_expired_causal_diagnostic_jobs(), {"queued": 1, "failed": 0})
        replacement = claim_causal_diagnostic_job("replacement", lease_seconds=60)
        self.assertGreater(replacement["fencing_token"], first["fencing_token"])
        with self.assertRaisesRegex(VideoLibraryError, "fencing token is stale"):
            record_causal_diagnostic_result(
                job["job_id"], {"status": "stale"}, worker_id=first["worker_id"],
                fencing_token=first["fencing_token"],
            )

    def test_retry_then_terminal_failure_after_attempt_limit(self):
        snapshot_id, _, _ = self._completed_snapshot()
        job = schedule_causal_diagnostic_job(snapshot_id, "scm-v1", "model-v3", max_attempts=2)
        self._prioritize_job_for_claim(job["job_id"])
        first = claim_causal_diagnostic_job("worker-1")
        self.assertEqual(record_causal_diagnostic_job_failure(
            job["job_id"], "worker-1", first["fencing_token"], "temporary", retry_delay_seconds=10
        ), "QUEUED")
        queued = get_causal_diagnostic_job(job["job_id"])
        self.assertEqual(queued["status"], "QUEUED")
        self.assertEqual(queued["attempts"], 1)
        with postgres_library._connect() as connection:
            connection.execute(
                "UPDATE causal_diagnostic_jobs SET available_at = now() - interval '1 second' WHERE job_id = %s",
                (job["job_id"],),
            )
        second = claim_causal_diagnostic_job("worker-2")
        self.assertEqual(record_causal_diagnostic_job_failure(
            job["job_id"], "worker-2", second["fencing_token"], "terminal"
        ), "FAILED")
        self.assertEqual(get_causal_diagnostic_job(job["job_id"])["status"], "FAILED")

    def test_result_persistence_is_idempotent_and_completion_requires_all_outputs(self):
        snapshot_id, _, _ = self._completed_snapshot()
        job = schedule_causal_diagnostic_job(snapshot_id, "scm-v1", "model-v3")
        self._prioritize_job_for_claim(job["job_id"])
        claim = claim_causal_diagnostic_job("worker-results")
        causal_id = record_causal_diagnostic_result(
            job["job_id"], {"status": "complete"},
            worker_id="worker-results", fencing_token=claim["fencing_token"],
            causal_graph={"nodes": []}, input_variables={"speed": "measured"},
            causal_effects={"risk_delta": 0.1},
        )
        repeated_causal_id = record_causal_diagnostic_result(
            job["job_id"], {"status": "complete"},
            worker_id="worker-results", fencing_token=claim["fencing_token"],
        )
        self.assertEqual(get_causal_diagnostic_result(job["job_id"])["causal_result_id"], causal_id)
        self.assertEqual(repeated_causal_id, causal_id)

        scenario_id = record_counterfactual_scenario_result(
            job["job_id"], "lower-speed", "v1", {"speed_delta": -1}, {"risk": .2},
            worker_id="worker-results", fencing_token=claim["fencing_token"],
        )
        self.assertEqual(len(list_counterfactual_scenario_results(job["job_id"])), 1)
        self.assertGreater(scenario_id, 0)
        repeated_scenario_id = record_counterfactual_scenario_result(
            job["job_id"], "lower-speed", "v1", {"speed_delta": -1}, {"risk": .2},
            worker_id="worker-results", fencing_token=claim["fencing_token"],
        )
        self.assertEqual(repeated_scenario_id, scenario_id)
        record_counterfactual_scenario_result(
            job["job_id"], "lower-speed", "v2", {"speed_delta": -2}, {"risk": .1},
            worker_id="worker-results", fencing_token=claim["fencing_token"],
        )
        self.assertEqual(len(list_counterfactual_scenario_results(job["job_id"])), 2)
        with self.assertRaisesRegex(VideoLibraryError, "Required counterfactual scenario result"):
            complete_causal_diagnostic_job(
                job["job_id"], "worker-results", claim["fencing_token"],
                [("lower-speed", "v1"), ("earlier-braking", "v1")],
            )
        complete_causal_diagnostic_job(
            job["job_id"], "worker-results", claim["fencing_token"],
            [("lower-speed", "v1"), ("lower-speed", "v2")],
        )
        self.assertEqual(get_causal_diagnostic_job(job["job_id"])["status"], "COMPLETE")

    def test_v2_completion_requires_three_distinct_scenarios(self):
        snapshot_id, _, _ = self._completed_snapshot()

        job = schedule_causal_diagnostic_job(
            snapshot_id,
            "episode-diagnostics-v2",
            "deterministic-image-plane-kinematic-scm-v2",
        )

        worker_id = "v2-completion-worker"

        claim = claim_causal_diagnostic_job(
            worker_id,
            diagnostic_version="episode-diagnostics-v2",
            model_version="deterministic-image-plane-kinematic-scm-v2",
        )

        self.assertEqual(claim["job_id"], job["job_id"])
        token = claim["fencing_token"]

        record_causal_diagnostic_result(
            job["job_id"],
            {"calculation_status": "COMPLETE"},
            worker_id=worker_id,
            fencing_token=token,
        )

        required = [
            ("reduced_vehicle_speed", "episode-counterfactual-v2"),
            ("earlier_braking", "episode-counterfactual-v2"),
            ("alternative_pedestrian_crossing_time", "episode-counterfactual-v2"),
        ]

        with self.assertRaisesRegex(VideoLibraryError, "v2 contract"):
            complete_causal_diagnostic_job(
                job["job_id"], worker_id, token, []
            )

        with self.assertRaisesRegex(VideoLibraryError, "v2 contract"):
            complete_causal_diagnostic_job(
                job["job_id"], worker_id, token, required
            )

        for name, version in required:
            record_counterfactual_scenario_result(
                job["job_id"],
                name,
                version,
                {},
                {"status": "NOT_EVALUATED"},
                worker_id=worker_id,
                fencing_token=token,
            )

        with self.assertRaisesRegex(VideoLibraryError, "v2 contract"):
            complete_causal_diagnostic_job(
                job["job_id"], worker_id, token,
                [required[0], required[0], required[2]],
            )

        self.assertEqual(
            get_causal_diagnostic_job(job["job_id"])["status"],
            "RUNNING",
        )

        complete_causal_diagnostic_job(
            job["job_id"], worker_id, token, required
        )

        self.assertEqual(
            get_causal_diagnostic_job(job["job_id"])["status"],
            "COMPLETE",
        )

    def test_v2_insufficient_data_completes_without_scenarios(self):
        snapshot_id, _, _ = self._completed_snapshot()

        job = schedule_causal_diagnostic_job(
            snapshot_id,
            "episode-diagnostics-v2",
            "deterministic-image-plane-kinematic-scm-v2",
        )

        worker_id = "v2-insufficient-worker"

        claim = claim_causal_diagnostic_job(
            worker_id,
            diagnostic_version="episode-diagnostics-v2",
            model_version="deterministic-image-plane-kinematic-scm-v2",
        )

        self.assertEqual(claim["job_id"], job["job_id"])
        token = claim["fencing_token"]

        record_causal_diagnostic_result(
            job["job_id"],
            {"calculation_status": "INSUFFICIENT_DATA"},
            worker_id=worker_id,
            fencing_token=token,
        )

        complete_causal_diagnostic_job(
            job["job_id"], worker_id, token, []
        )

        self.assertEqual(
            get_causal_diagnostic_job(job["job_id"])["status"],
            "COMPLETE",
        )

        self.assertEqual(
            list_counterfactual_scenario_results(job["job_id"]),
            [],
        )

    def test_concurrent_scheduling_returns_one_job(self):
        snapshot_id, _, _ = self._completed_snapshot()
        with ThreadPoolExecutor(max_workers=6) as executor:
            jobs = list(executor.map(
                lambda _index: schedule_causal_diagnostic_job(
                    snapshot_id, "scm-v1", "model-v3"
                ),
                range(6),
            ))
        self.assertEqual(len({job["job_id"] for job in jobs}), 1)

    def test_nonexistent_snapshot_and_job_references_are_rejected(self):
        with self.assertRaisesRegex(VideoLibraryError, "completed episode trajectory snapshot"):
            schedule_causal_diagnostic_job(987654321, "scm-v1", "model-v3")
        with self.assertRaisesRegex(VideoLibraryError, "job does not exist"):
            record_causal_diagnostic_result(
                987654321, {"status": "complete"}, worker_id="missing-worker",
                fencing_token=1,
            )
        with self.assertRaisesRegex(VideoLibraryError, "job does not exist"):
            record_counterfactual_scenario_result(
                987654321, "scenario", "v1", {}, {},
                worker_id="missing-worker", fencing_token=1,
            )

class MQTTDeliveryClaimTests(PostgreSQLTestCase):
    def test_first_claim_succeeds(self):
        self.assertTrue(claim_mqtt_delivery(self.video["video_id"], "EV-001", "HIGH"))

    def test_second_claim_for_pending_event_is_rejected(self):
        claim_mqtt_delivery(self.video["video_id"], "EV-001", "HIGH")
        self.assertFalse(claim_mqtt_delivery(self.video["video_id"], "EV-001", "HIGH"))

    def test_published_event_cannot_be_claimed_again(self):
        record_mqtt_delivery(self.video["video_id"], "EV-001", "HIGH", "PUBLISHED")
        self.assertFalse(claim_mqtt_delivery(self.video["video_id"], "EV-001", "HIGH"))

    def test_failed_event_can_be_claimed_again(self):
        record_mqtt_delivery(self.video["video_id"], "EV-001", "HIGH", "FAILED")
        self.assertTrue(claim_mqtt_delivery(self.video["video_id"], "EV-001", "HIGH"))

    def test_only_one_simultaneous_claim_succeeds(self):
        def attempt_claim():
            return claim_mqtt_delivery(self.video["video_id"], "EV-001", "HIGH")

        with ThreadPoolExecutor(max_workers=5) as executor:
            results = list(executor.map(lambda _: attempt_claim(), range(5)))
        self.assertEqual(results.count(True), 1)
        self.assertEqual(results.count(False), 4)

    def test_failed_episode_delivery_retries_the_same_row(self):
        video_id = self.video["video_id"]
        pair_id = f"{video_id}-P4-V6"
        episode_id = episode_identity(pair_id, 12)
        record_live_observation(video_id, {
            "interaction_id": pair_id,
            "episode_id": episode_id,
            "episode_start_frame": 12,
            "episode_start_time": 0.48,
            "pedestrian_track_id": 4,
            "vehicle_track_id": 6,
            "frame_number": 13,
            "time_seconds": 0.52,
            "risk_score": 0.72,
            "risk_level": "HIGH",
        })
        record_mqtt_delivery(
            video_id, episode_id, "HIGH", "FAILED",
            interaction_id=pair_id, episode_id=episode_id,
            last_error="temporary test failure",
        )
        self.assertTrue(claim_mqtt_delivery(
            video_id, episode_id, "HIGH", interaction_id=pair_id,
            episode_id=episode_id,
        ))
        with postgres_library._connect() as connection:
            rows = connection.execute(
                "SELECT COUNT(*) AS n, MIN(delivery_status) AS status FROM mqtt_delivery_log WHERE video_id=%s AND episode_id=%s",
                (video_id, episode_id),
            ).fetchone()
        self.assertEqual(rows["n"], 1)
        self.assertEqual(rows["status"], "PENDING")

    def test_concurrent_episode_claims_publish_once(self):
        video_id = self.video["video_id"]
        pair_id = f"{video_id}-P3-V8"
        episode_id = episode_identity(pair_id, 25)
        record_live_observation(video_id, {
            "interaction_id": pair_id,
            "episode_id": episode_id,
            "episode_start_frame": 25,
            "episode_start_time": 1.0,
            "pedestrian_track_id": 3,
            "vehicle_track_id": 8,
            "frame_number": 26,
            "time_seconds": 1.04,
            "risk_score": 0.65,
            "risk_level": "HIGH",
        })

        published = []
        publish_lock = threading.Lock()

        def claim_and_publish():
            claimed = claim_mqtt_delivery(
                video_id, episode_id, "HIGH", interaction_id=pair_id,
                episode_id=episode_id,
            )
            if claimed:
                with publish_lock:
                    published.append(episode_id)
            return claimed

        with ThreadPoolExecutor(max_workers=5) as executor:
            results = list(executor.map(lambda _: claim_and_publish(), range(5)))
        self.assertEqual(results.count(True), 1)
        self.assertEqual(results.count(False), 4)
        self.assertEqual(published, [episode_id])
