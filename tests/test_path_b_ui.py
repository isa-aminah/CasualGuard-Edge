"""Mock-backed Streamlit checks for persisted Path B website integration."""

from __future__ import annotations

import ast
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

import video_library
import video_library_postgres
from app.video_processing import ANALYSIS_VERSION, MODEL_WEIGHTS
from active_video import get_active_episode, set_active_episode
import active_video
from app.path_b_presentation import (
    UNKNOWN_JOB_ERROR,
    SAFE_JOB_ERRORS,
    safe_job_error,
    validated_counterfactual_recommendations,
)


ROOT = Path(__file__).resolve().parents[1]
VIDEO_ID = "b" * 64
PAIR_ID = f"{VIDEO_ID}-P1-V2"
EPISODE_ID = f"{PAIR_ID}-E00000010"


def _event(event_id="EVENT-1", pair_id=PAIR_ID):
    return {
        "event_id": event_id,
        "interaction_id": pair_id,
        "interaction": "P01 - V02",
        "pedestrian_track_id": 1,
        "vehicle_track_id": 2,
        "time": "1.00",
        "time_seconds": 1.0,
        "distance": 4.0,
        "distance_unit": "px",
        "speed_unit": "px/s",
        "relative_motion": "Closing",
        "t_cpa": 0.5,
        "d_cpa": 4.0,
        "ttc": 0.6,
        "closing_rate": 4.0,
        "pet": None,
        "risk_score": 0.8,
        "risk_level": "High",
        "location": "Uncalibrated image coordinates",
        "risk_time_component": 0.7,
        "risk_distance_component": 0.9,
        "pedestrian_speed": 1.5,
        "vehicle_speed": 5.0,
        "calibrated": False,
        "pedestrian_path": [[0.0, 0.0, 0.0], [0.1, 0.1, 0.0], [0.2, 0.2, 0.0]],
        "vehicle_path": [[0.0, 2.0, 0.0], [0.1, 1.5, 0.0], [0.2, 1.0, 0.0]],
    }


def _video(events=None):
    return {
        "video_id": VIDEO_ID,
        "original_name": "path-b-ui-fixture.mp4",
        "stored_filename": "fixture.mp4",
        "processed_filename": "fixture_tracked.mp4",
        "processed_at": "2026-01-01T00:00:00+00:00",
        "uploaded_at": "2026-01-01T00:00:00+00:00",
        "size_bytes": 100,
        "frames_processed": 100,
        "pedestrian_tracks": 1,
        "vehicle_tracks": 1,
        "pedestrian_detections": 10,
        "vehicle_detections": 20,
        "model_name": MODEL_WEIGHTS,
        "analysis": {
            "analysis_version": ANALYSIS_VERSION,
            "model_name": MODEL_WEIGHTS,
            "events": events if events is not None else [_event()],
            "frames_processed": 100,
            "pedestrian_tracks": 1,
            "vehicle_tracks": 1,
            "pedestrian_detections": 10,
            "vehicle_detections": 20,
        },
    }


def _episode_assessment(status="QUALIFIED"):
    return {
        **_episode(),
        "assessment_id": 17,
        "assessment_version": "episode-final-v1",
        "policy_version": "tcpa-dcpa-closing-rate-v1",
        "assessment_status": status,
        "role_provenance": {
            "pedestrian_track": {
                "role": "pedestrian", "detector_role": "pedestrian",
                "classifier_role": "pedestrian", "provenance": ["yolo_coco_class_sequence", "xgboost_validation"],
                "conflict_reasons": [],
            },
            "vehicle_track": {
                "role": "vehicle", "detector_role": "vehicle",
                "classifier_role": "vehicle", "provenance": ["yolo_coco_class_sequence", "xgboost_validation"],
                "conflict_reasons": [],
            },
        },
        "metrics": {"t_cpa": 0.5, "ttc": 0.6, "d_cpa": 4.0, "closing_rate": 4.0, "risk_score": 0.8},
        "explanation": {
            "reason": "EXISTING_FINAL_THRESHOLDS_MET",
            "qualification_policy": "episode_bounded_existing_tcpa_dcpa_closing_rate_rules",
            "episode_observation_count": 4,
        },
        "closest_frame": 20,
    }


def _episode(episode_id=EPISODE_ID, *, state="COMPLETE", snapshot_id=41, start_frame=10):
    return {
        "episode_id": episode_id,
        "interaction_id": PAIR_ID,
        "video_id": VIDEO_ID,
        "pedestrian_track_id": 1,
        "vehicle_track_id": 2,
        "start_frame": start_frame,
        "start_time_seconds": 1.0,
        "end_frame": start_frame + 20,
        "end_time_seconds": 1.8,
        "close_reason": "SEPARATION",
        "completion_state": state,
        "snapshot_id": snapshot_id,
        "input_fingerprint": "a" * 64 if snapshot_id else None,
        "source_analysis_version": 6,
        "source_model": "fixture-model",
    }


def _job(status="QUEUED"):
    return {
        "job_id": 99,
        "snapshot_id": 41,
        "status": status,
        "attempts": 1,
        "max_attempts": 3,
        "error_message": "Traceback (internal detail)\nprivate path",
    }


def _result():
    return {
        "model_version": "fixture-model-v1",
        "analysis_summary": "The recorded paths projected a close approach in image-plane coordinates.",
        "measured_factors": {"pedestrian": {"track_id": 1}, "vehicle": {"track_id": 2}},
        "derived_factors": {
            "baseline_metrics": {
                "risk_score": 0.73,
                "risk_level": "High",
                "ttc_seconds": 0.6,
                "t_cpa_seconds": 0.5,
                "d_cpa_px": 4.0,
                "pet_seconds": None,
            },
            "closing_rate_px_per_second": 4.0,
        },
        "assumed_factors": [{"name": "constant_velocity", "description": "Projection holds local velocity constant."}],
        "unavailable_factors": [{"name": "visibility", "reason": "No annotation was present."}],
        "causal_relationships": [{"from": ["relative_motion"], "to": "t_cpa", "interpretation": "Kinematic projection."}],
        "contributing_factors": [{"explanation": "The measured paths showed positive relative closing motion."}],
        "limitations": ["Image-plane rule output is not a collision probability."],
        "recommendations": [
            {"category": "counterfactual_suggestion", "scenario": "reduced_vehicle_speed",
             "evidence": "The saved rule-based score decreased in this scenario.",
             "recommendation": "Evaluate a lower approach speed.",
             "qualification": "Simulated only; no guarantee."},
            {"category": "general_preventive_guidance", "recommendation": "This generic recommendation must be filtered."},
        ],
    }


def _scenario():
    return {
        "scenario_result_id": 12,
        "job_id": 99,
        "scenario_name": "reduced_vehicle_speed",
        "scenario_version": "episode-counterfactual-v1",
        "model_version": "fixture-model-v1",
        "scenario_data": {
            "intervention_parameters": {"vehicle_displacement_reduction_percent": 20},
            "assumptions": ["Scale observed vehicle movement by 20 percent."],
        },
        "result_data": {
            "status": "AVAILABLE",
            "baseline_measurements": {"ttc_seconds": 0.6, "t_cpa_seconds": 0.5, "d_cpa_px": 4.0, "pet_seconds": None, "risk_score": 0.73},
            "counterfactual_measurements": {"ttc_seconds": 0.8, "t_cpa_seconds": 0.7, "d_cpa_px": 7.0, "pet_seconds": None, "risk_score": 0.42},
            "metric_differences": {"ttc_seconds": 0.2, "t_cpa_seconds": 0.2, "d_cpa_px": 3.0, "pet_seconds": None, "risk_score": -0.31},
            "risk_score_difference": -0.31,
            "explanation": "The saved rule-based score decreased in this scenario.",
            "limitations": ["Assumed image-plane intervention."],
        },
    }


class PathBPageTests(unittest.TestCase):
    def _run_page(self, page, *, episode_rows=None, job=None, result=None, scenarios=None, events=None):
        video = _video(events)
        patches = (
            patch.object(video_library, "get_video", return_value=video),
            patch.object(video_library, "analysis_is_current", return_value=True),
            patch.object(video_library, "list_episodes_for_interaction", return_value=episode_rows or []),
            patch.object(video_library, "get_causal_diagnostic_job_for_snapshot", return_value=job),
            patch.object(video_library, "get_causal_diagnostic_result", return_value=result),
            patch.object(video_library, "list_counterfactual_scenario_results", return_value=scenarios or []),
            patch("app.video_views.render_video_pair", return_value=None),
        )
        for item in patches:
            item.start()
        try:
            app = AppTest.from_file(str(ROOT / page), default_timeout=15)
            app.session_state["active_video_id"] = VIDEO_ID
            app.session_state["active_event_id"] = None
            app.run()
            return app
        finally:
            for item in reversed(patches):
                item.stop()

    @staticmethod
    def _text(app):
        return "\n".join(str(item.value) for item in app.markdown) + "\n" + "\n".join(
            str(item.value) for item in app.info
        ) + "\n" + "\n".join(str(item.value) for item in app.warning) + "\n" + "\n".join(
            str(item.value) for item in app.caption
        )

    def test_causal_page_renders_without_an_episode_and_legacy_pair_event(self):
        legacy = _event(pair_id=None)
        legacy.pop("interaction_id")
        app = self._run_page("app/pages/3_Causal_Analysis.py", episode_rows=[], events=[legacy])
        self.assertEqual(len(app.exception), 0)
        self.assertIn("No persisted episode is associated", self._text(app))
        self.assertIn("Proposed causal structure", self._text(app))

    @contextmanager
    def _run_video_analysis_page(self, *, episodes, events=None, selected_episode=None):
        video = _video(events)
        patches = (
            patch.object(video_library, "get_video", return_value=video),
            patch.object(video_library, "list_videos", return_value=[]),
            patch.object(video_library, "analysis_is_current", return_value=True),
            patch.object(video_library, "list_episode_assessment_explorer", return_value=episodes),
            patch("app.video_views.render_video_pair", return_value=None),
        )
        for item in patches:
            item.start()
        try:
            app = AppTest.from_file(str(ROOT / "app/pages/2_Video_Analysis.py"), default_timeout=15)
            app.session_state["active_video_id"] = VIDEO_ID
            first_event_id = video["analysis"]["events"][0]["event_id"]
            app.session_state["active_event_id"] = first_event_id
            app.session_state["active_episode_id"] = selected_episode
            app.run()
            yield app
        finally:
            for item in reversed(patches):
                item.stop()

    def test_event_explorer_renders_final_episode_assessment_separately(self):
        with self._run_video_analysis_page(
            episodes=[_episode_assessment()], selected_episode=EPISODE_ID
        ) as app:
            self.assertEqual(len(app.exception), 0)
            text = self._text(app)
            self.assertIn("Interaction Event Explorer", text)
            self.assertIn("Episode Final Assessments", text)
            self.assertIn("Live Path A warnings are provisional", text)
            self.assertIn("final assessments persisted after trajectory analysis", text)
            self.assertIn("Final episode assessment · QUALIFIED", text)
            self.assertIn(PAIR_ID, text)
            self.assertIn(EPISODE_ID, text)
            self.assertEqual(app.session_state["active_event_id"], "EVENT-1")
            self.assertEqual(app.session_state["active_episode_id"], EPISODE_ID)

    def test_all_episode_assessment_statuses_are_rendered(self):
        for status in (
            "QUALIFIED", "NOT_QUALIFIED", "ROLE_CONFLICT",
            "INSUFFICIENT_DATA", "OUTSIDE_EPISODE_BOUNDS",
        ):
            with self.subTest(status=status):
                with self._run_video_analysis_page(
                    episodes=[_episode_assessment(status)], selected_episode=EPISODE_ID
                ) as app:
                    self.assertIn(f"Final episode assessment · {status}", self._text(app))

    def test_legacy_pair_event_remains_available_without_episode_assessments(self):
        with self._run_video_analysis_page(episodes=[]) as app:
            self.assertEqual(len(app.exception), 0)
            text = self._text(app)
            self.assertIn("EVENT-1", text)
            self.assertIn("Pair-level events remain available", text)
            self.assertIn("Episode Final Assessments", text)

    def test_changing_pair_event_clears_stale_episode_selection(self):
        events = [_event("EVENT-1"), _event("EVENT-2")]
        with self._run_video_analysis_page(
            episodes=[_episode_assessment()], events=events, selected_episode=EPISODE_ID
        ) as app:
            event_widget = next(widget for widget in app.selectbox if widget.label == "Select Event")
            event_widget.set_value(event_widget.options[1])
            app.run()
            self.assertEqual(app.session_state["active_event_id"], "EVENT-2")
            self.assertIsNone(app.session_state["active_episode_id"])

    def test_queued_running_and_failed_job_states_render_safely(self):
        for status in ("QUEUED", "RUNNING", "FAILED"):
            with self.subTest(status=status):
                app = self._run_page(
                    "app/pages/3_Causal_Analysis.py",
                    episode_rows=[_episode()], job=_job(status),
                )
                self.assertEqual(len(app.exception), 0)
                text = self._text(app)
                self.assertIn(f"Job status:** {status}", text)
                self.assertIn("Attempts: 1 / 3", text)
                if status == "FAILED":
                    self.assertIn("The diagnostic job failed.", text)
                    self.assertNotIn("private path", text)

    def test_failed_job_error_display_only_uses_safe_allowlisted_codes(self):
        unsafe_values = (
            "Traceback (most recent call last): C:\\private\\worker.py",
            "File \"/srv/app/worker.py\", line 20",
            "could not connect to postgresql://user:password@host/db",
            "password=secret token=abc123",
            "SELECT * FROM private.customer_records",
            "internal implementation failure at C:\\private\\module.py",
        )
        for value in unsafe_values:
            with self.subTest(value=value[:24]):
                self.assertEqual(safe_job_error(value), UNKNOWN_JOB_ERROR)
                self.assertNotIn(value, safe_job_error(value))
        for code, message in SAFE_JOB_ERRORS.items():
            with self.subTest(code=code):
                self.assertEqual(safe_job_error(code), message)
        self.assertEqual(safe_job_error(None), UNKNOWN_JOB_ERROR)

    def test_persisted_recommendations_require_matching_successful_improvement(self):
        recommendation = _result()["recommendations"][0]
        valid_scenario = _scenario()
        self.assertEqual(
            validated_counterfactual_recommendations([recommendation], [valid_scenario]),
            [recommendation],
        )

        missing_scenario = []
        failed_scenario = _scenario()
        failed_scenario["result_data"]["status"] = "FAILED"
        not_evaluated_scenario = _scenario()
        not_evaluated_scenario["result_data"]["status"] = "NOT_EVALUATED"
        missing_metrics_scenario = _scenario()
        del missing_metrics_scenario["result_data"]["counterfactual_measurements"]["risk_score"]
        no_improvement_scenario = _scenario()
        no_improvement_scenario["result_data"]["counterfactual_measurements"]["risk_score"] = 0.73
        no_improvement_scenario["result_data"]["metric_differences"]["risk_score"] = 0.0
        no_improvement_scenario["result_data"]["risk_score_difference"] = 0.0
        evidence_mismatch_scenario = _scenario()
        evidence_mismatch_scenario["result_data"]["explanation"] = "A different persisted statement."

        for scenario_rows in (
            missing_scenario,
            [failed_scenario],
            [not_evaluated_scenario],
            [missing_metrics_scenario],
            [no_improvement_scenario],
            [evidence_mismatch_scenario],
        ):
            with self.subTest(rows=scenario_rows):
                self.assertEqual(
                    validated_counterfactual_recommendations([recommendation], scenario_rows),
                    [],
                )

    def test_causal_page_suppresses_recommendation_without_valid_persisted_scenario(self):
        scenario = _scenario()
        scenario["result_data"]["status"] = "FAILED"
        app = self._run_page(
            "app/pages/3_Causal_Analysis.py",
            episode_rows=[_episode()], job=_job("COMPLETE"),
            result={"result_data": _result()}, scenarios=[scenario],
        )
        self.assertEqual(len(app.exception), 0)
        text = self._text(app)
        self.assertNotIn("Evidence-based recommendations", text)
        self.assertNotIn("Evaluate a lower approach speed", text)

    def test_complete_job_renders_persisted_evidence_and_supported_recommendation(self):
        app = self._run_page(
            "app/pages/3_Causal_Analysis.py",
            episode_rows=[_episode()], job=_job("COMPLETE"),
            result={"result_data": _result()}, scenarios=[_scenario()],
        )
        self.assertEqual(len(app.exception), 0)
        text = self._text(app)
        self.assertIn("What happened?", text)
        self.assertIn("Unavailable context", text)
        self.assertIn("Evidence-based recommendations", text)
        self.assertIn("Evaluate a lower approach speed.", text)
        self.assertNotIn("This generic recommendation must be filtered", text)

    def test_incomplete_or_missing_snapshot_is_never_looked_up_for_a_job(self):
        for episode in (_episode(state="INCOMPLETE", snapshot_id=None), _episode(snapshot_id=None)):
            with self.subTest(state=episode["completion_state"]):
                with patch.object(video_library, "get_causal_diagnostic_job_for_snapshot") as get_job:
                    app = self._run_page("app/pages/3_Causal_Analysis.py", episode_rows=[episode])
                    get_job.assert_not_called()
                self.assertEqual(len(app.exception), 0)
                self.assertIn("No immutable diagnostic snapshot", self._text(app))

    def test_counterfactual_page_shows_persisted_scenarios_and_keeps_interactive_ui(self):
        app = self._run_page(
            "app/pages/4_Counterfactual_Analysis.py",
            episode_rows=[_episode()], job=_job("COMPLETE"),
            result={"result_data": _result()}, scenarios=[_scenario()],
        )
        self.assertEqual(len(app.exception), 0)
        text = self._text(app)
        self.assertIn("Persisted episode counterfactuals", text)
        self.assertIn("reduced_vehicle_speed", text)
        self.assertIn("Select intervention scenario", [item.label for item in app.radio])

    def test_shared_episode_id_persists_between_causal_and_counterfactual_pages(self):
        with patch.object(active_video.st, "session_state", {"active_episode_id": None}):
            set_active_episode(EPISODE_ID)
            self.assertEqual(get_active_episode(), EPISODE_ID)

        causal = self._run_page("app/pages/3_Causal_Analysis.py", episode_rows=[_episode()])
        self.assertEqual(len(causal.exception), 0)
        self.assertEqual(causal.session_state["active_episode_id"], EPISODE_ID)

        counterfactual = self._run_page(
            "app/pages/4_Counterfactual_Analysis.py", episode_rows=[_episode()]
        )
        self.assertEqual(len(counterfactual.exception), 0)
        self.assertEqual(counterfactual.session_state["active_episode_id"], EPISODE_ID)

    def test_dashboard_reads_one_compact_path_b_summary(self):
        video = _video()
        with (
            patch.object(video_library, "list_videos", return_value=[video]),
            patch.object(video_library, "get_video", return_value=video),
            patch.object(video_library, "analysis_is_current", return_value=True),
            patch.object(video_library, "get_causal_diagnostic_queue_summary", return_value={"awaiting": 2, "running": 1, "complete": 4, "failed": 0}) as summary,
            patch("app.video_views.render_video_pair", return_value=None),
        ):
            app = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=15).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(summary.call_count, 1)
        self.assertIn("Asynchronous diagnostics", self._text(app))

    def test_dashboard_repository_summary_is_one_aggregate_without_json_payloads(self):
        fake_connection = MagicMock()
        fake_connection.__enter__.return_value = fake_connection
        fake_connection.execute.return_value.fetchone.return_value = {
            "awaiting": 2, "running": 1, "complete": 4, "failed": 0,
        }
        with patch.object(video_library_postgres, "_connect", return_value=fake_connection):
            counts = video_library_postgres.get_causal_diagnostic_queue_summary()
        self.assertEqual(counts, {"awaiting": 2, "running": 1, "complete": 4, "failed": 0})
        self.assertEqual(fake_connection.execute.call_count, 1)
        query = fake_connection.execute.call_args.args[0].lower()
        self.assertIn("count(*) filter", query)
        self.assertNotIn("track_data", query)
        self.assertNotIn("result_data", query)

    def test_streamlit_files_do_not_import_or_start_the_worker(self):
        paths = (
            ROOT / "app.py",
            ROOT / "app" / "dashboard.py",
            ROOT / "app" / "pages" / "2_Video_Analysis.py",
            ROOT / "app" / "pages" / "3_Causal_Analysis.py",
            ROOT / "app" / "pages" / "4_Counterfactual_Analysis.py",
        )
        for path in paths:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            imports = []
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    imports.append(node.module or "")
                elif isinstance(node, ast.Import):
                    imports.extend(alias.name for alias in node.names)
            self.assertFalse(any("causal_worker" in name for name in imports), path.name)
            self.assertNotIn("calculate_episode_diagnostics", path.read_text(encoding="utf-8"))


class _OfflineMQTTManager:
    def start(self):
        return True

    @staticmethod
    def get_device_status():
        return {
            "broker_connected": False,
            "device_online": False,
            "device_status": "unknown",
            "last_seen": None,
            "device_info": None,
            "error": None,
        }


if __name__ == "__main__":
    unittest.main()
