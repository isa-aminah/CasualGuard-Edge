import json
import sqlite3
import tempfile
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from psycopg.types.json import Jsonb

from migrate_sqlite_to_postgres import inventory_sqlite
import video_library_postgres as postgres_library
from video_library_postgres import VideoLibraryError, initialize_database
from postgres_test_support import (
    create_test_schema,
    drop_test_schema,
    get_causalguard_disposable_settings,
    settings_with_search_path,
)


class V007MigrationFileSafetyTests(unittest.TestCase):
    def test_v007_is_additive_and_has_episode_analysis_idempotency_key(self):
        migration = (
            Path(__file__).resolve().parents[1]
            / "migrations"
            / "V007__episode_final_assessments.sql"
        ).read_text(encoding="utf-8")
        normalized = migration.upper()
        self.assertIn("CREATE TABLE EPISODE_FINAL_ASSESSMENTS", normalized)
        self.assertIn("UNIQUE (EPISODE_ID, SESSION_ID, ASSESSMENT_VERSION)", normalized)
        self.assertIn("ON EPISODE_FINAL_ASSESSMENTS(EPISODE_ID, ANALYSIS_ID, ASSESSMENT_VERSION)", normalized)
        self.assertIn("ON DELETE SET NULL", normalized)
        self.assertNotIn("DROP TABLE", normalized)
        self.assertNotIn("DROP COLUMN", normalized)
        self.assertNotIn("UPDATE ", normalized)


class LegacySQLiteInventoryTests(unittest.TestCase):
    def test_inventory_counts_legacy_rows_without_modifying_source(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "legacy.sqlite3"
            connection = sqlite3.connect(database)
            connection.execute(
                "CREATE TABLE videos (video_id TEXT, uploaded_at TEXT, analysis_json TEXT)"
            )
            analysis = {
                "events": [
                    {
                        "pedestrian_path": [[0, 1, 2], [1, 2, 3]],
                        "vehicle_path": [[0, 5, 6]],
                    }
                ]
            }
            connection.execute(
                "INSERT INTO videos VALUES (?, ?, ?)",
                ("video-1", "2026-01-01", json.dumps(analysis)),
            )
            connection.commit()
            connection.close()
            before = database.stat().st_size

            result = inventory_sqlite(database)

            self.assertEqual(result, {"videos": 1, "events": 1, "trajectory_points": 3})
            self.assertEqual(database.stat().st_size, before)
            check = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
            try:
                self.assertEqual(check.execute("SELECT COUNT(*) FROM videos").fetchone()[0], 1)
                self.assertEqual(check.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                check.close()

    def test_missing_legacy_database_fails_without_creating_it(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.sqlite3"
            with self.assertRaises(FileNotFoundError):
                inventory_sqlite(missing)
            self.assertFalse(missing.exists())


class PostgreSQLStartupTests(unittest.TestCase):
    def test_unavailable_postgresql_fails_clearly_without_fallback(self):
        settings = {
            "host": "127.0.0.1",
            "port": 1,
            "dbname": "unavailable_test",
            "user": "test",
            "password": "not-logged",
            "connect_timeout": 1,
        }
        with patch("video_library_postgres._postgres_settings", return_value=settings):
            with self.assertRaisesRegex(VideoLibraryError, "does not use a local database fallback"):
                initialize_database()


class V004V005V006V007UpgradePreservationTests(unittest.TestCase):
    """Upgrade seeded legacy and Stage B data through V007 in a disposable schema."""

    @classmethod
    def setUpClass(cls):
        cls.pg_settings = get_causalguard_disposable_settings()
        cls.test_schema = create_test_schema(cls.pg_settings, "causalguard_v007")
        cls.addClassCleanup(drop_test_schema, cls.pg_settings, cls.test_schema)
        cls.settings_patch = patch.object(
            postgres_library,
            "_postgres_settings",
            lambda: settings_with_search_path(cls.pg_settings, cls.test_schema),
        )
        cls.settings_patch.start()
        cls.addClassCleanup(cls.settings_patch.stop)
        cls.migration_directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.migration_directory.cleanup)
        cls.v003_directory = Path(cls.migration_directory.name)
        cls.original_migrations_directory = postgres_library.MIGRATIONS_DIRECTORY
        for name in (
            "V001__core_application_schema.sql",
            "V002__link_causal_results_to_jobs.sql",
            "V003__unified_interaction_identity.sql",
        ):
            source = postgres_library.MIGRATIONS_DIRECTORY / name
            (cls.v003_directory / name).write_bytes(source.read_bytes())
        cls.migration_patch = patch.object(
            postgres_library, "MIGRATIONS_DIRECTORY", cls.v003_directory
        )
        cls.migration_patch.start()
        cls.addClassCleanup(cls.migration_patch.stop)
        postgres_library.initialize_database()

        now = datetime.now(timezone.utc)
        cls.video_id = "f" * 64
        with postgres_library._connect() as connection:
            connection.execute(
                """INSERT INTO videos (
                    video_id, original_name, stored_filename, size_bytes, uploaded_at
                ) VALUES (%s, 'legacy.mp4', 'legacy.mp4', 1, %s)""",
                (cls.video_id, now),
            )
            analysis_id = connection.execute(
                """INSERT INTO analysis_runs (
                    video_id, model_name, processed_filename, analysis_data
                ) VALUES (%s, 'legacy-model', %s, %s) RETURNING analysis_id""",
                (cls.video_id, f"{cls.video_id}_tracked.mp4", Jsonb({"events": []})),
            ).fetchone()["analysis_id"]
            with connection.cursor() as cursor:
                cursor.executemany(
                    """INSERT INTO interaction_events (
                        analysis_id, event_id, pedestrian_track_id, vehicle_track_id,
                        risk_score, risk_level
                    ) VALUES (%s, %s, 1, 2, 0.42, 'MEDIUM')""",
                    [(analysis_id, f"LEGACY-INTERACTION-{index:03d}") for index in range(578)],
                )
            legacy_event_id = connection.execute(
                "SELECT interaction_id FROM interaction_events ORDER BY event_id LIMIT 1"
            ).fetchone()["interaction_id"]
            legacy_job_id = connection.execute(
                """INSERT INTO causal_analysis_jobs (interaction_id, status)
                   VALUES (%s, 'COMPLETE') RETURNING job_id""",
                (legacy_event_id,),
            ).fetchone()["job_id"]
            legacy_result_id = connection.execute(
                """INSERT INTO causal_results (
                       interaction_id, job_id, model_version, result_data,
                       processing_status
                   ) VALUES (%s, %s, 'legacy-model', %s, 'COMPLETE')
                   RETURNING causal_result_id""",
                (legacy_event_id, legacy_job_id, Jsonb({"legacy": True})),
            ).fetchone()["causal_result_id"]
            connection.execute(
                """INSERT INTO counterfactual_results (
                       interaction_id, causal_result_id, scenario_name,
                       intervention, result_data, processing_status
                   ) VALUES (%s, %s, 'legacy-scenario', %s, %s, 'COMPLETE')""",
                (legacy_event_id, legacy_result_id, Jsonb({"legacy": True}),
                 Jsonb({"legacy": True})),
            )
            connection.execute(
                """INSERT INTO safety_alerts (
                    video_id, interaction_key, risk_level, risk_score
                ) VALUES (%s, 'LEGACY-PAIR', 'HIGH', 0.8)""",
                (cls.video_id,),
            )
            connection.execute(
                """INSERT INTO mqtt_delivery_log (
                    video_id, event_id, risk_level, delivery_status, published_at
                ) VALUES (%s, 'LEGACY-DELIVERY', 'HIGH', 'PUBLISHED', %s)""",
                (cls.video_id, now),
            )

    def test_v004_v005_v006_v007_preserve_existing_rows_and_create_additive_schema(self):
        before = self._legacy_rows()
        self.migration_patch.stop()
        v006_directory = Path(self.migration_directory.name) / "v006"
        v006_directory.mkdir()
        for name in (
            "V001__core_application_schema.sql", "V002__link_causal_results_to_jobs.sql",
            "V003__unified_interaction_identity.sql", "V004__near_miss_episodes_and_async_mqtt.sql",
            "V005__episode_inputs_and_sessions.sql", "V006__episode_diagnostic_persistence.sql",
        ):
            (v006_directory / name).write_bytes(
                (self.original_migrations_directory / name).read_bytes()
            )
        self.migration_patch = patch.object(
            postgres_library, "MIGRATIONS_DIRECTORY", v006_directory
        )
        self.migration_patch.start()
        try:
            self.assertEqual(postgres_library.initialize_database(), ["V004", "V005", "V006"])
        finally:
            self.migration_patch.stop()

        with postgres_library._connect() as connection:
            self.assertEqual(connection.execute(
                "SELECT COUNT(*) AS n FROM near_miss_episodes"
            ).fetchone()["n"], 0)
        snapshot_id = self._seed_v006_diagnostic_records()
        diagnostic_before = self._stage_b_rows(snapshot_id)
        self.migration_patch = patch.object(
            postgres_library, "MIGRATIONS_DIRECTORY", self.original_migrations_directory
        )
        self.migration_patch.start()
        try:
            self.assertEqual(postgres_library.initialize_database(), ["V007"])
        finally:
            self.migration_patch.stop()
            self.migration_patch = patch.object(
                postgres_library, "MIGRATIONS_DIRECTORY", self.v003_directory
            )
            self.migration_patch.start()
            self.addCleanup(self.migration_patch.stop)
        after = self._legacy_rows()
        self.assertEqual(after, before)
        self.assertEqual(self._stage_b_rows(snapshot_id), diagnostic_before)
        with postgres_library._connect() as connection:
            self.assertIsNone(connection.execute(
                "SELECT stable_interaction_id FROM interaction_events"
            ).fetchone()["stable_interaction_id"])
            self.assertIsNone(connection.execute(
                "SELECT episode_id FROM safety_alerts"
            ).fetchone()["episode_id"])
            delivery = connection.execute(
                "SELECT episode_id, interaction_id, attempt_count FROM mqtt_delivery_log"
            ).fetchone()
        self.assertIsNone(delivery["episode_id"])
        self.assertIsNone(delivery["interaction_id"])
        self.assertEqual(delivery["attempt_count"], 0)
        with postgres_library._connect() as connection:
            legacy_events = connection.execute(
                "SELECT event_id, risk_score, stable_interaction_id FROM interaction_events"
            ).fetchall()
            tables = {
                row["table_name"] for row in connection.execute(
                    """SELECT table_name FROM information_schema.tables
                       WHERE table_schema = current_schema()"""
                ).fetchall()
            }
        self.assertEqual(len(legacy_events), 578)
        self.assertTrue(all(row["stable_interaction_id"] is None for row in legacy_events))
        self.assertTrue({
            "video_analysis_sessions", "video_analysis_session_episodes",
            "episode_trajectory_snapshots",
        }.issubset(tables))
        self.assertTrue({
            "causal_diagnostic_jobs", "causal_diagnostic_results",
            "counterfactual_scenario_results",
        }.issubset(tables))
        self.assertIn("episode_final_assessments", tables)
        with postgres_library._connect() as connection:
            versions = {
                row["version"] for row in connection.execute(
                    "SELECT version FROM schema_migrations"
                ).fetchall()
            }
        self.assertTrue({"V001", "V002", "V003", "V004", "V005", "V006", "V007"}.issubset(versions))

    def _seed_v006_diagnostic_records(self):
        now = datetime.now(timezone.utc)
        pair_id = f"{self.video_id}-P7-V9"
        episode_id = f"{pair_id}-E00000010"
        session_id = uuid.uuid4()
        fingerprint = "a" * 64
        with postgres_library._connect() as connection:
            connection.execute(
                """INSERT INTO interaction_identities (
                       interaction_id, video_id, pedestrian_track_id, vehicle_track_id
                   ) VALUES (%s, %s, 7, 9)""",
                (pair_id, self.video_id),
            )
            connection.execute(
                """INSERT INTO near_miss_episodes (
                       episode_id, interaction_id, video_id, start_frame,
                       start_time_seconds, end_frame, end_time_seconds,
                       close_reason, completion_state
                   ) VALUES (%s, %s, %s, 10, .4, 20, .8, 'SEPARATION', 'COMPLETE')""",
                (episode_id, pair_id, self.video_id),
            )
            connection.execute(
                """INSERT INTO video_analysis_sessions (
                       session_id, video_id, status, finished_at
                   ) VALUES (%s, %s, 'COMPLETED', %s)""",
                (session_id, self.video_id, now),
            )
            connection.execute(
                """INSERT INTO video_analysis_session_episodes (
                       session_id, episode_id, interaction_id, start_frame,
                       start_time_seconds, end_frame, end_time_seconds,
                       close_reason, completion_state
                   ) VALUES (%s, %s, %s, 10, .4, 20, .8, 'SEPARATION', 'COMPLETE')""",
                (session_id, episode_id, pair_id),
            )
            snapshot_id = connection.execute(
                """INSERT INTO episode_trajectory_snapshots (
                       session_id, episode_id, interaction_id, video_id,
                       input_fingerprint, source_analysis_version, source_model,
                       context_start_frame, context_start_time_seconds,
                       start_frame, start_time_seconds, end_frame, end_time_seconds,
                       close_reason, units, track_data
                   ) VALUES (%s, %s, %s, %s, %s, 6, 'test-model', 0, 0, 10, .4, 20, .8,
                             'SEPARATION', %s, %s) RETURNING snapshot_id""",
                (session_id, episode_id, pair_id, self.video_id, fingerprint,
                 Jsonb({"time": "s"}), Jsonb({"tracks": []})),
            ).fetchone()["snapshot_id"]
            job_id = connection.execute(
                """INSERT INTO causal_diagnostic_jobs (
                       snapshot_id, input_fingerprint, diagnostic_version, model_version
                   ) VALUES (%s, %s, 'diag-v1', 'model-v1') RETURNING job_id""",
                (snapshot_id, fingerprint),
            ).fetchone()["job_id"]
            connection.execute(
                """INSERT INTO causal_diagnostic_results (
                       job_id, input_fingerprint, diagnostic_version, model_version, result_data
                   ) VALUES (%s, %s, 'diag-v1', 'model-v1', %s)""",
                (job_id, fingerprint, Jsonb({"preserve": True})),
            )
            connection.execute(
                """INSERT INTO counterfactual_scenario_results (
                       job_id, input_fingerprint, scenario_name, scenario_version,
                       diagnostic_version, model_version, scenario_data, result_data
                   ) VALUES (%s, %s, 'baseline', '1', 'diag-v1', 'model-v1', %s, %s)""",
                (job_id, fingerprint, Jsonb({"scenario": "baseline"}), Jsonb({"preserve": True})),
            )
        return snapshot_id

    def _stage_b_rows(self, snapshot_id):
        with postgres_library._connect() as connection:
            return {
                "snapshots": [dict(row) for row in connection.execute(
                    "SELECT snapshot_id, episode_id, input_fingerprint, track_data FROM episode_trajectory_snapshots WHERE snapshot_id=%s",
                    (snapshot_id,),
                ).fetchall()],
                "jobs": [dict(row) for row in connection.execute(
                    "SELECT job_id, snapshot_id, status, input_fingerprint FROM causal_diagnostic_jobs WHERE snapshot_id=%s",
                    (snapshot_id,),
                ).fetchall()],
                "results": [dict(row) for row in connection.execute(
                    "SELECT causal_result_id, job_id, result_data FROM causal_diagnostic_results WHERE job_id IN (SELECT job_id FROM causal_diagnostic_jobs WHERE snapshot_id=%s)",
                    (snapshot_id,),
                ).fetchall()],
                "scenarios": [dict(row) for row in connection.execute(
                    "SELECT scenario_result_id, job_id, scenario_name, result_data FROM counterfactual_scenario_results WHERE job_id IN (SELECT job_id FROM causal_diagnostic_jobs WHERE snapshot_id=%s)",
                    (snapshot_id,),
                ).fetchall()],
            }

    def _legacy_rows(self):
        with postgres_library._connect() as connection:
            return {
                "events": [dict(row) for row in connection.execute(
                    "SELECT event_id, stable_interaction_id, risk_score FROM interaction_events ORDER BY event_id"
                ).fetchall()],
                "alerts": [dict(row) for row in connection.execute(
                    "SELECT interaction_key, risk_score FROM safety_alerts"
                ).fetchall()],
                "deliveries": [dict(row) for row in connection.execute(
                    "SELECT event_id, delivery_status, published_at FROM mqtt_delivery_log"
                ).fetchall()],
                "legacy_jobs": [dict(row) for row in connection.execute(
                    "SELECT job_id, interaction_id, status, attempts FROM causal_analysis_jobs"
                ).fetchall()],
                "legacy_causal_results": [dict(row) for row in connection.execute(
                    "SELECT causal_result_id, interaction_id, job_id, model_version, result_data FROM causal_results"
                ).fetchall()],
                "legacy_counterfactual_results": [dict(row) for row in connection.execute(
                    "SELECT counterfactual_id, interaction_id, causal_result_id, scenario_name, intervention, result_data FROM counterfactual_results"
                ).fetchall()],
            }


if __name__ == "__main__":
    unittest.main()
