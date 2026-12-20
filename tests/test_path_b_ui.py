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
from app.counterfactual_engine import _simulate
from app.dashboard import _analytics_charts
from app.path_b_presentation import (
    UNKNOWN_JOB_ERROR,
    SAFE_JOB_ERRORS,
    interactive_counterfactual_statement,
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
        "closest_frame": 20,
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


def _episode(
    episode_id=EPISODE_ID, *, state="COMPLETE", snapshot_id=41, start_frame=10,
):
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
        "source_analysis_version": 7,
        "source_model": "fixture-model",
    }


def _job(status="QUEUED", *, snapshot_id=41, job_id=99):
    return {
        "job_id": job_id,
        "snapshot_id": snapshot_id,
        "status": status,
        "attempts": 1,
        "max_attempts": 3,
        "error_message": "Traceback (internal detail)\nprivate path",
    }


def _result():
    return {
        "model_version": "deterministic-image-plane-kinematic-scm-v2",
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
        "scenario_version": "episode-counterfactual-v2",
        "model_version": "deterministic-image-plane-kinematic-scm-v2",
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


def _interactive_result(
    *,
    baseline_risk=0.72,
    scenario_risk=0.41,
    baseline_distance=4.0,
    scenario_distance=7.0,
    baseline_ttc=None,
    scenario_ttc=None,
    baseline_tcpa=None,
    scenario_tcpa=None,
    baseline_pet=None,
    scenario_pet=None,
    simulation_horizon=None,
):
    result = {
        "baseline": {
            "cpa": {
                "risk_score": baseline_risk,
                "d_cpa": baseline_distance,
                "ttc": baseline_ttc,
                "t_cpa": baseline_tcpa,
            },
            "pet": baseline_pet,
        },
        "scenario": {
            "cpa": {
                "risk_score": scenario_risk,
                "d_cpa": scenario_distance,
                "ttc": scenario_ttc,
                "t_cpa": scenario_tcpa,
            },
            "pet": scenario_pet,
        },
    }
    if simulation_horizon is not None:
        result["simulation_horizon"] = simulation_horizon
    return result


class PathBPageTests(unittest.TestCase):
    def test_dashboard_risk_charts_name_tcpa_and_place_threshold_annotations(self):
        events = [_event()]
        with (
            patch("app.dashboard.st.markdown"),
            patch("app.dashboard.st.caption"),
            patch("app.dashboard.st.info"),
            patch("app.dashboard.st.columns", return_value=(MagicMock(), MagicMock())),
            patch("app.dashboard.st.plotly_chart") as plotly_chart,
        ):
            _analytics_charts(events)

        figures = [call.args[0] for call in plotly_chart.call_args_list]
        self.assertEqual(figures[-1].data[0].name, "tCPA risk component")
        threshold_labels = {
            annotation.text
            for annotation in figures[1].layout.annotations
        }
        self.assertIn("tCPA threshold · 3 s", threshold_labels)
        self.assertIn("dCPA event limit · 80 px", threshold_labels)
        self.assertEqual(figures[1].layout.xaxis.title.font.color, "#e2e8f0")
        self.assertEqual(figures[1].layout.yaxis.title.font.color, "#e2e8f0")

    def test_alert_status_copy_does_not_claim_mqtt_or_hardware_activation(self):
        app = self._run_page("app/pages/6_Alert_Settings.py")
        self.assertEqual(len(app.exception), 0)
        text = self._text(app)
        self.assertIn("calculated rule-based risk threshold is met", text)
        self.assertIn("does not confirm MQTT delivery", text)
        self.assertIn("physical ESP32 activation", text)

    def test_changing_active_video_clears_incompatible_event_and_episode(self):
        state = {
            "active_video_id": "video-one",
            "active_event_id": "event-one",
            "active_interaction_id": "pair-one",
            "active_episode_id": "episode-one",
        }
        with patch.object(active_video.st, "session_state", state):
            active_video.set_active_video("video-two")
        self.assertIsNone(state["active_event_id"])
        self.assertIsNone(state["active_interaction_id"])
        self.assertIsNone(state["active_episode_id"])

    def _run_page(
        self, page, *, episode_rows=None, job=None, result=None, scenarios=None,
        events=None, selected_episode=None, click_refresh=False,
        open_expanders=(), selected_event_id=None, event_widget_value=None,
    ):
        video = _video(events)
        def diagnostic_bundle(*args, **kwargs):
            job_value = job
            if callable(job):
                job_value = job(
                    args[0],
                    diagnostic_version=kwargs["diagnostic_version"],
                    model_version=kwargs["model_version"],
                )
            result_value = result
            if callable(result):
                result_value = result(job_value["job_id"])
            return {
                "job": job_value,
                "result": result_value,
                "scenarios": scenarios or [],
            }

        bundle_mock = MagicMock(side_effect=diagnostic_bundle)
        video_pair_mock = MagicMock(return_value=None)
        patches = (
            patch.object(video_library, "get_video", return_value=video),
            patch.object(video_library, "analysis_is_current", return_value=True),
            patch.object(video_library, "list_episodes_for_interaction", return_value=episode_rows or []),
            patch.object(video_library, "get_episode_diagnostic_bundle", bundle_mock),
            patch("app.video_views.render_video_pair", video_pair_mock),
        )
        for item in patches:
            item.start()
        try:
            app = AppTest.from_file(str(ROOT / page), default_timeout=15)
            expander_keys = {
                "View original and tracked video": "causal_video_expander",
                "View detailed technical evidence": "causal_technical_expander",
                "Saved episode scenarios": "counterfactual_saved_scenarios_expander",
                "Original and tracked video": "counterfactual_video_expander",
            }
            for label in open_expanders:
                app.session_state[expander_keys[label]] = True
            app.session_state["active_video_id"] = VIDEO_ID
            app.session_state["active_event_id"] = selected_event_id or (
                video["analysis"]["events"][0]["event_id"]
                if video["analysis"]["events"] else None
            )
            page_id = {
                "app/pages/2_Video_Analysis.py": "video_analysis",
                "app/pages/3_Causal_Analysis.py": "causal_analysis",
                "app/pages/4_Counterfactual_Analysis.py": "counterfactual_analysis",
            }.get(page, "shared")
            if event_widget_value is not None:
                app.session_state[
                    f"selected_event_{page_id}_{VIDEO_ID}"
                ] = event_widget_value
            app.session_state["active_episode_id"] = selected_episode
            app.run()
            if click_refresh:
                next(button for button in app.button if button.label == "Refresh diagnostic status").click()
                app.run()
            self._last_diagnostic_bundle = bundle_mock
            self._last_video_pair = video_pair_mock
            return app
        finally:
            for item in reversed(patches):
                item.stop()

    def _keep_counterfactual_page_patches(self, events):
        video = _video(events)
        patches = (
            patch.object(video_library, "get_video", return_value=video),
            patch.object(video_library, "analysis_is_current", return_value=True),
            patch.object(video_library, "list_episodes_for_interaction", return_value=[]),
            patch.object(
                video_library,
                "get_episode_diagnostic_bundle",
                return_value={"job": None, "result": None, "scenarios": []},
            ),
            patch("app.video_views.render_video_pair", return_value=None),
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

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
        self.assertIn("Causal Reasoning", self._text(app))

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

    def test_event_explorer_paginates_ten_events_and_resets_after_filter_change(self):
        events = [_event(f"EVENT-{index:02d}") for index in range(1, 12)]
        with self._run_video_analysis_page(episodes=[], events=events) as app:
            self.assertEqual(len(app.exception), 0)
            self.assertIn("Page 1 of 2", self._text(app))
            self.assertIn("11 matching events", self._text(app))
            inspect_keys = {
                button.key for button in app.button
                if button.label == "Inspect event"
            }
            self.assertEqual(len(inspect_keys), 10)
            self.assertNotIn(f"inspect_{VIDEO_ID}_EVENT-11", inspect_keys)

            page_widget = next(
                widget for widget in app.selectbox
                if widget.label == "Event page"
            )
            page_widget.set_value(2)
            app.run()
            self.assertIn("Page 2 of 2", self._text(app))
            inspect_keys = {
                button.key for button in app.button
                if button.label == "Inspect event"
            }
            self.assertEqual(inspect_keys, {f"inspect_{VIDEO_ID}_EVENT-11"})
            next(button for button in app.button if button.key == f"inspect_{VIDEO_ID}_EVENT-11").click()
            app.run()
            self.assertEqual(app.session_state["active_event_id"], "EVENT-11")
            self.assertIn("Event Details · EVENT-11", self._text(app))

            other_video_id = "c" * 64
            app.session_state["active_video_id"] = other_video_id
            app.run()
            self.assertIn("Page 1 of 2", self._text(app))
            inspect_keys = {
                button.key for button in app.button
                if button.label == "Inspect event"
            }
            self.assertEqual(len(inspect_keys), 10)
            self.assertTrue(all(other_video_id in key for key in inspect_keys))

            next(
                widget for widget in app.selectbox
                if widget.label == "Event page"
            ).set_value(2)
            app.run()
            search_widget = next(
                widget for widget in app.text_input
                if widget.label == "Search event or track ID"
            )
            search_widget.set_value("EVENT-01")
            app.run()
            self.assertIn("Page 1 of 1", self._text(app))
            self.assertIn("1 matching events", self._text(app))
            inspect_keys = {
                button.key for button in app.button
                if button.label == "Inspect event"
            }
            self.assertEqual(
                inspect_keys, {f"inspect_{other_video_id}_EVENT-01"}
            )

            search_widget = next(
                widget for widget in app.text_input
                if widget.label == "Search event or track ID"
            )
            search_widget.set_value("NO-MATCH")
            app.run()
            self.assertIn("Page 1 of 1", self._text(app))
            self.assertIn("0 matching events", self._text(app))
            self.assertIn("No events match the selected filters.", self._text(app))
            self.assertFalse(any(
                button.label == "Inspect event" for button in app.button
            ))

    def test_inspect_event_selects_each_exact_event_and_updates_visible_details(self):
        events = []
        for event_id, pedestrian_id, vehicle_id, risk in (
            ("536C92-038", 402, 211, 0.898),
            ("536C92-030", 250, 69, 0.721),
            ("536C92-015", 105, 69, 0.562),
        ):
            event = _event(event_id)
            event.update({
                "interaction_id": f"{VIDEO_ID}-P{pedestrian_id}-V{vehicle_id}",
                "interaction": f"P{pedestrian_id} - V{vehicle_id}",
                "pedestrian_track_id": pedestrian_id,
                "vehicle_track_id": vehicle_id,
                "risk_score": risk,
                "closest_frame": len(events) * 20 + 20,
            })
            events.append(event)

        with self._run_video_analysis_page(episodes=[], events=events) as app:
            for event in events:
                button = next(
                    item for item in app.button
                    if item.key == f"inspect_{VIDEO_ID}_{event['event_id']}"
                )
                button.click()
                app.run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(app.session_state["active_event_id"], event["event_id"])
                self.assertEqual(
                    app.session_state["active_interaction_id"],
                    event["interaction_id"],
                )
                self.assertIn(f"Event Details · {event['event_id']}", self._text(app))
                self.assertIn("SELECTED EVENT", self._text(app))

    def test_explicit_active_event_overrides_stale_event_widget_value(self):
        events = [_event("EVENT-1"), _event("EVENT-2")]
        with self._run_video_analysis_page(episodes=[], events=events) as app:
            app.session_state["active_event_id"] = "EVENT-2"
            app.session_state[
                f"selected_event_video_analysis_{VIDEO_ID}"
            ] = "EVENT-1"
            app.run()
            self.assertEqual(app.session_state["active_event_id"], "EVENT-2")
            self.assertEqual(
                app.session_state[f"selected_event_video_analysis_{VIDEO_ID}"],
                "EVENT-2",
            )
            self.assertIn("Event Details · EVENT-2", self._text(app))

    def test_selected_event_without_matching_episode_never_loads_another_episode(self):
        episode = _episode()
        event = {**_event(), "closest_frame": 100}
        app = self._run_page(
            "app/pages/3_Causal_Analysis.py",
            episode_rows=[episode],
            events=[event],
            job=_job("COMPLETE"),
            result={"result_data": _result()},
        )
        self.assertEqual(len(app.exception), 0)
        self.assertIn(
            "No persisted episode covers this event's closest-approach frame",
            self._text(app),
        )
        self.assertIsNone(app.session_state["active_episode_id"])
        self.assertEqual(self._last_diagnostic_bundle.call_count, 0)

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
                self.assertIn("Causal Reasoning", text)
                self.assertIn("Diagnostic status: Pending" if status == "QUEUED" else (
                    "Diagnostic status: Running" if status == "RUNNING" else "Diagnostic status: Failed"
                ), text)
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

    def test_complete_job_renders_dynamic_reason_and_collapsed_technical_sections(self):
        app = self._run_page(
            "app/pages/3_Causal_Analysis.py",
            episode_rows=[_episode()], job=_job("COMPLETE"),
            result={"result_data": _result()}, scenarios=[_scenario()],
        )
        self.assertEqual(len(app.exception), 0)
        text = self._text(app)
        self.assertIn("Causal Reasoning", text)
        self.assertIn("were getting closer", text)
        self.assertIn("Diagnostic status: Complete", text)
        self.assertNotIn("Analysis limitations", text)
        expander_labels = [item.label for item in app.expander]
        self.assertIn("View original and tracked video", expander_labels)
        self.assertIn("View detailed technical evidence", expander_labels)
        self.assertNotIn("View model assumptions and unavailable factors", expander_labels)
        self.assertEqual(len(expander_labels), 2)
        self.assertTrue(all(not item.proto.expanded for item in app.expander))
        self.assertEqual(len(app.json), 0)
        self.assertNotIn("Raw event evidence and coordinates", text)
        self.assertNotIn("Persisted measured factors and derived kinematics", text)
        self.assertNotIn("View episode and diagnostic metadata", expander_labels)
        self.assertNotIn("Projection holds local velocity constant.", text)
        self.assertNotIn("No annotation was present.", text)
        self.assertNotIn("Kinematic projection.", text)
        self.assertIn("Refresh diagnostic status", [item.label for item in app.button])
        self.assertNotIn("Why this risk level?", text)
        self.assertNotIn("Unavailable context", text)
        self.assertNotIn("Evidence-based recommendations", text)
        self.assertNotIn("This generic recommendation must be filtered", text)

        reasoning_card = next(
            item.value for item in app.markdown
            if "CAUSAL EXPLANATION" in item.value
        )
        self.assertIn("were getting closer", reasoning_card)
        self.assertNotIn("image-plane", reasoning_card)
        self.assertNotIn("collision probability", reasoning_card)
        self.assertIn(
            "Image-plane estimates; risk score is not a collision probability.",
            [item.value for item in app.caption],
        )
        metric_labels = [item.label for item in app.metric]
        self.assertIn("Estimated time to collision (TTC)", metric_labels)
        self.assertIn("Estimated time to closest approach (tCPA)", metric_labels)
        self.assertIn("Projected closest separation (dCPA)", metric_labels)
        self.assertIn("Relative closing rate", metric_labels)

    def test_closed_video_and_technical_expanders_defer_their_content(self):
        closed = self._run_page(
            "app/pages/3_Causal_Analysis.py",
            episode_rows=[_episode()],
        )
        self.assertEqual(len(closed.exception), 0)
        self.assertEqual(self._last_video_pair.call_count, 0)
        self.assertEqual(len(closed.get("plotly_chart")), 1)

        opened = self._run_page(
            "app/pages/3_Causal_Analysis.py",
            episode_rows=[_episode()],
            open_expanders=(
                "View original and tracked video",
                "View detailed technical evidence",
            ),
        )
        self.assertEqual(len(opened.exception), 0)
        self.assertEqual(self._last_video_pair.call_count, 1)
        self.assertEqual(len(opened.get("plotly_chart")), 2)

    def test_saved_scenario_retrieval_waits_for_expander_without_hiding_interactive_result(self):
        closed = self._run_page(
            "app/pages/4_Counterfactual_Analysis.py",
            episode_rows=[_episode()],
            job=_job("COMPLETE"),
            result={"result_data": _result()},
            scenarios=[_scenario()],
        )
        self.assertEqual(len(closed.exception), 0)
        self.assertEqual(self._last_diagnostic_bundle.call_count, 0)
        self.assertIn("Interactive alternative scenario", self._text(closed))

        opened = self._run_page(
            "app/pages/4_Counterfactual_Analysis.py",
            episode_rows=[_episode()],
            job=_job("COMPLETE"),
            result={"result_data": _result()},
            scenarios=[_scenario()],
            open_expanders=("Saved episode scenarios",),
        )
        self.assertEqual(len(opened.exception), 0)
        self.assertEqual(self._last_diagnostic_bundle.call_count, 1)
        self.assertIn("Saved episode scenario summaries", self._text(opened))

    def test_reasoning_and_episode_score_follow_selected_episode_result(self):
        first_episode = _episode(snapshot_id=41, start_frame=10)
        second_episode = _episode(
            episode_id=f"{PAIR_ID}-E00000030", snapshot_id=42, start_frame=30,
        )
        first_result = _result()
        second_result = _result()
        second_result["derived_factors"]["baseline_metrics"].update({
            "risk_score": 0.292,
            "risk_level": "Low",
            "closing_rate_px_per_second": -2.0,
        })

        def job_for_snapshot(
            snapshot_id, *, diagnostic_version, model_version
        ):
            from app.versions import (
                DEFAULT_DIAGNOSTIC_VERSION,
                MODEL_VERSION,
            )
            self.assertEqual(
                diagnostic_version, DEFAULT_DIAGNOSTIC_VERSION
            )
            self.assertEqual(model_version, MODEL_VERSION)
            return _job("COMPLETE", snapshot_id=snapshot_id, job_id=snapshot_id + 100)

        result_by_job = {
            141: {"result_data": first_result},
            142: {"result_data": second_result},
        }
        app = self._run_page(
            "app/pages/3_Causal_Analysis.py",
            episode_rows=[first_episode, second_episode],
            job=job_for_snapshot,
            result=lambda job_id: result_by_job[job_id],
            selected_episode=second_episode["episode_id"],
            events=[{**_event(), "closest_frame": 40}],
        )
        self.assertEqual(len(app.exception), 0)
        text = self._text(app)
        self.assertIn("distance between the vehicle and pedestrian was increasing", text)
        self.assertIn("Episode diagnostic classification: Low", text)
        self.assertEqual(app.metric[0].value, "0.292")
        self.assertEqual(app.session_state["active_episode_id"], second_episode["episode_id"])
        episode_select = next(widget for widget in app.selectbox if widget.label == "Select episode")
        self.assertIn("Episode 2 · Frames 30–50 · Complete", episode_select.options)
        self.assertNotIn("Episode 1 · Frames 10–30 · Complete", episode_select.options)

    def test_event_frame_reconciles_stale_episode_selection(self):
        first_episode = _episode(snapshot_id=41, start_frame=10)
        second_episode = _episode(
            episode_id=f"{PAIR_ID}-E00000030", snapshot_id=42, start_frame=30,
        )
        app = self._run_page(
            "app/pages/3_Causal_Analysis.py",
            episode_rows=[first_episode, second_episode],
            selected_episode=second_episode["episode_id"],
            events=[{**_event(), "closest_frame": 20}],
        )
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["active_episode_id"], first_episode["episode_id"])
        episode_select = next(
            widget for widget in app.selectbox
            if widget.label == "Select episode"
        )
        self.assertEqual(len(episode_select.options), 1)
        self.assertIn("Episode 1 · Frames 10–30 · Complete", episode_select.options)

    def test_both_pages_follow_shared_active_episode(self):
        first = _episode(snapshot_id=41, start_frame=10)
        second = _episode(
            episode_id=f"{PAIR_ID}-E00000030",
            snapshot_id=42,
            start_frame=30,
        )

        for page in (
            "app/pages/3_Causal_Analysis.py",
            "app/pages/4_Counterfactual_Analysis.py",
        ):
            for selected in (first, second):
                with self.subTest(page=page, selected=selected["episode_id"]):
                    selected_event = {
                        **_event(),
                        "closest_frame": selected["start_frame"] + 10,
                    }
                    app = self._run_page(
                        page,
                        episode_rows=[first, second],
                        selected_episode=selected["episode_id"],
                        events=[selected_event],
                    )
                    self.assertEqual(len(app.exception), 0)

                    widget = next(
                        item for item in app.selectbox
                        if item.label == "Select episode"
                    )
                    self.assertEqual(
                        widget.value,
                        (
                            "Episode 1 · Frames 10–30 · Complete"
                            if selected is first
                            else "Episode 2 · Frames 30–50 · Complete"
                        ),
                    )
                    self.assertEqual(
                        app.session_state["active_episode_id"],
                        selected["episode_id"],
                    )

    def test_invalid_active_episode_falls_back_to_available_episode(self):
        episode = _episode()

        for page in (
            "app/pages/3_Causal_Analysis.py",
            "app/pages/4_Counterfactual_Analysis.py",
        ):
            with self.subTest(page=page):
                app = self._run_page(
                    page,
                    episode_rows=[episode],
                    selected_episode="obsolete-episode-id",
                )
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(
                    app.session_state["active_episode_id"],
                    episode["episode_id"],
                )

    def test_event_and_episode_scores_keep_their_own_classifications(self):
        result = _result()
        result["derived_factors"]["baseline_metrics"].update({
            "risk_score": 0.292,
            "risk_level": "Low",
        })
        app = self._run_page(
            "app/pages/3_Causal_Analysis.py",
            episode_rows=[_episode()], job=_job("COMPLETE"),
            result={"result_data": result},
        )
        self.assertEqual(len(app.exception), 0)
        text = self._text(app)
        self.assertIn("Event-level classification: High", text)
        self.assertIn("Episode diagnostic classification: Low", text)
        risk_metric_values = {metric.label: metric.value for metric in app.metric[:2]}
        self.assertEqual(risk_metric_values["Event-level risk score"], "0.800")
        self.assertEqual(risk_metric_values["Episode diagnostic risk score"], "0.292")

    def test_missing_and_non_finite_diagnostic_metrics_show_unavailable(self):
        result = _result()
        baseline = result["derived_factors"]["baseline_metrics"]
        baseline.update({
            "ttc_seconds": None,
            "t_cpa_seconds": float("nan"),
            "d_cpa_px": float("inf"),
        })
        result["derived_factors"]["closing_rate_px_per_second"] = float("-inf")
        app = self._run_page(
            "app/pages/3_Causal_Analysis.py",
            episode_rows=[_episode()], job=_job("COMPLETE"),
            result={"result_data": result},
        )
        self.assertEqual(len(app.exception), 0)
        metric_values = [metric.value for metric in app.metric]
        self.assertEqual(metric_values.count("Unavailable"), 4)

    def test_incompatible_source_version_is_rejected(self):
        episode = _episode()
        episode["source_analysis_version"] = 6

        def unexpected_lookup(*args, **kwargs):
            self.fail("Historical source must not trigger diagnostic retrieval")

        for page in (
            "app/pages/3_Causal_Analysis.py",
            "app/pages/4_Counterfactual_Analysis.py",
        ):
            with self.subTest(page=page):
                app = self._run_page(
                    page,
                    episode_rows=[episode],
                    job=unexpected_lookup,
                )
                self.assertEqual(len(app.exception), 0)
                self.assertIn(
                    "older or incompatible analysis version",
                    self._text(app),
                )

    def test_incompatible_diagnostic_model_is_rejected(self):
        result = _result()
        result["model_version"] = "fixture-model-v1"

        app = self._run_page(
            "app/pages/3_Causal_Analysis.py",
            episode_rows=[_episode()],
            job=_job("COMPLETE"),
            result={"result_data": result},
        )
        self.assertEqual(len(app.exception), 0)
        self.assertIn(
            "The saved diagnostic model version is incompatible.",
            self._text(app),
        )

    def test_historical_saved_scenario_is_rejected(self):
        for field, version in (
            ("scenario_version", "episode-counterfactual-v1"),
            ("model_version", "fixture-model-v1"),
        ):
            with self.subTest(field=field):
                scenario = _scenario()
                scenario[field] = version
                scenario["result_data"]["explanation"] = (
                    "HISTORICAL_SCENARIO_MUST_NOT_APPEAR"
                )

                app = self._run_page(
                    "app/pages/4_Counterfactual_Analysis.py",
                    episode_rows=[_episode()],
                    job=_job("COMPLETE"),
                    result={"result_data": _result()},
                    scenarios=[scenario],
                    open_expanders=("Saved episode scenarios",),
                )
                self.assertEqual(len(app.exception), 0)
                self.assertNotIn(
                    "HISTORICAL_SCENARIO_MUST_NOT_APPEAR",
                    self._text(app),
                )

    def test_counterfactual_requests_current_diagnostic_versions(self):
        from app.versions import (
            DEFAULT_DIAGNOSTIC_VERSION,
            MODEL_VERSION,
        )

        calls = []

        def job_for_snapshot(
            snapshot_id, *, diagnostic_version, model_version
        ):
            calls.append(snapshot_id)
            self.assertEqual(snapshot_id, 41)
            self.assertEqual(
                diagnostic_version, DEFAULT_DIAGNOSTIC_VERSION
            )
            self.assertEqual(model_version, MODEL_VERSION)
            return _job("COMPLETE")

        app = self._run_page(
            "app/pages/4_Counterfactual_Analysis.py",
            episode_rows=[_episode()],
            job=job_for_snapshot,
            result={"result_data": _result()},
            scenarios=[_scenario()],
            open_expanders=("Saved episode scenarios",),
        )
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(calls)

    def test_counterfactual_baseline_controls_follow_the_selected_event_trajectory(self):
        first_event = _event("EVENT-1")
        second_event = _event("EVENT-2")
        second_event.update({
            "time": "5.10",
            "time_seconds": 5.1,
            "pedestrian_path": [
                [5.0, 0.0, 0.0], [5.1, 0.1, 0.0], [5.2, 0.2, 0.0],
            ],
            "vehicle_path": [
                [5.0, 2.0, 0.0], [5.1, 1.5, 0.0], [5.2, 1.0, 0.0],
            ],
        })
        app = self._run_page(
            "app/pages/4_Counterfactual_Analysis.py",
            episode_rows=[_episode()],
            events=[first_event, second_event],
            selected_event_id="EVENT-2",
            event_widget_value="EVENT-1",
        )
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["active_event_id"], "EVENT-2")
        self.assertIn(
            "Select baseline observation time",
            [widget.label for widget in app.selectbox],
            self._text(app),
        )
        baseline_widget = next(
            widget for widget in app.selectbox
            if widget.label == "Select baseline observation time"
        )
        self.assertEqual(baseline_widget.options, ["5.000 s", "5.100 s"])
        self.assertEqual(baseline_widget.value, 5.1)

    def test_interactive_ranges_clamp_stale_values_when_reference_time_changes(self):
        event = _event()
        event.update({"time": "1.00", "time_seconds": 1.0})
        event["pedestrian_path"] = [
            [-0.5, -0.5, 0.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.0],
            [1.0, 1.0, 0.0], [1.5, 1.5, 0.0], [2.0, 2.0, 0.0],
            [2.5, 2.5, 0.0], [3.0, 3.0, 0.0],
        ]
        event["vehicle_path"] = [
            [0.0, 2.0, 0.0], [0.5, 1.5, 0.0], [1.0, 1.0, 0.0],
            [1.5, 0.5, 0.0], [2.0, 0.0, 0.0],
        ]
        self._keep_counterfactual_page_patches([event])
        app = self._run_page(
            "app/pages/4_Counterfactual_Analysis.py", events=[event]
        )
        self.assertEqual(len(app.exception), 0)

        app.radio[0].set_value("Earlier braking")
        app.run()
        delay = next(item for item in app.slider if "Braking delay" in item.label)
        self.assertEqual(delay.max, 0.9)
        delay.set_value(0.8)
        app.run()
        self.assertEqual(len(app.exception), 0)

        next(
            item for item in app.selectbox
            if item.label == "Select baseline observation time"
        ).set_value(1.5)
        app.run()
        self.assertEqual(len(app.exception), 0)
        delay = next(item for item in app.slider if "Braking delay" in item.label)
        self.assertEqual(delay.max, 0.4)
        self.assertEqual(delay.value, 0.4)

        app.radio[0].set_value("Alternative pedestrian timing")
        app.run()
        shift = next(
            item for item in app.slider
            if "Pedestrian crossing-time shift" in item.label
        )
        self.assertEqual((shift.min, shift.max), (-1.0, 2.0))
        shift.set_value(1.5)
        app.run()
        self.assertEqual(len(app.exception), 0)

        next(
            item for item in app.selectbox
            if item.label == "Select baseline observation time"
        ).set_value(0.0)
        app.run()
        self.assertEqual(len(app.exception), 0)
        shift = next(
            item for item in app.slider
            if "Pedestrian crossing-time shift" in item.label
        )
        self.assertEqual((shift.min, shift.max), (-1.0, 0.5))
        self.assertEqual(shift.value, 0.5)

    def test_interactive_widget_values_are_scoped_to_selected_event(self):
        first = _event("EVENT-1")
        first.update({"time": "1.00", "time_seconds": 1.0})
        first["pedestrian_path"] = [
            [0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 2.0, 0.0],
            [3.0, 3.0, 0.0], [4.0, 4.0, 0.0],
        ]
        first["vehicle_path"] = [
            [0.0, 4.0, 0.0], [1.0, 3.0, 0.0], [2.0, 2.0, 0.0],
            [3.0, 1.0, 0.0], [4.0, 0.0, 0.0],
        ]
        second = _event("EVENT-2")
        second.update({"time": "5.00", "time_seconds": 5.0})
        second["pedestrian_path"] = [
            [5.0, 0.0, 0.0], [5.5, 0.5, 0.0], [6.0, 1.0, 0.0],
        ]
        second["vehicle_path"] = [
            [5.0, 2.0, 0.0], [5.5, 1.5, 0.0], [6.0, 1.0, 0.0],
        ]
        self._keep_counterfactual_page_patches([first, second])
        app = self._run_page(
            "app/pages/4_Counterfactual_Analysis.py",
            events=[first, second],
            selected_event_id="EVENT-1",
        )
        self.assertEqual(len(app.exception), 0)
        app.radio[0].set_value("Earlier braking")
        app.run()
        delay = next(item for item in app.slider if "Braking delay" in item.label)
        self.assertEqual(delay.max, 2.0)
        delay.set_value(1.5)
        app.run()
        self.assertEqual(len(app.exception), 0)

        next(item for item in app.selectbox if item.label == "Select Event").set_value(
            "EVENT-2"
        )
        app.run()
        self.assertEqual(len(app.exception), 0)
        app.radio[0].set_value("Earlier braking")
        app.run()
        self.assertEqual(len(app.exception), 0)
        delay = next(item for item in app.slider if "Braking delay" in item.label)
        self.assertEqual(delay.max, 0.9)
        self.assertEqual(delay.value, 0.0)

    def test_interactive_controls_handle_zero_width_and_insufficient_windows(self):
        zero_width = _event()
        zero_width["pedestrian_path"] = [
            [0.0, 0.0, 0.0], [0.1, 0.1, 0.0],
        ]
        zero_width["vehicle_path"] = [
            [0.0, 2.0, 0.0], [0.1, 1.0, 0.0],
        ]
        self._keep_counterfactual_page_patches([zero_width])
        app = self._run_page(
            "app/pages/4_Counterfactual_Analysis.py", events=[zero_width]
        )
        self.assertEqual(len(app.exception), 0)
        app.radio[0].set_value("Earlier braking")
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertFalse(any("Braking delay" in item.label for item in app.slider))
        self.assertIn("No positive braking delay fits", self._text(app))

        app.radio[0].set_value("Alternative pedestrian timing")
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertFalse(
            any("Pedestrian crossing-time shift" in item.label for item in app.slider)
        )
        self.assertIn("only the unchanged baseline timing", self._text(app))

        insufficient = _event("EVENT-INSUFFICIENT")
        insufficient["pedestrian_path"] = [[0.0, 0.0, 0.0]]
        insufficient["vehicle_path"] = [[0.0, 1.0, 0.0]]
        self._keep_counterfactual_page_patches([insufficient])
        app = self._run_page(
            "app/pages/4_Counterfactual_Analysis.py", events=[insufficient]
        )
        self.assertEqual(len(app.exception), 0)
        self.assertIn("fewer than two synchronized track observations", self._text(app))
        self.assertEqual(len(app.slider), 0)

    def test_interactive_controls_do_not_offer_braking_without_motion_evidence(self):
        event = _event()
        event["pedestrian_path"] = [
            [0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [1.0, 1.0, 0.0],
        ]
        event["vehicle_path"] = [
            [0.0, 2.0, 0.0], [0.5, 2.0, 0.0], [1.0, 2.0, 0.0],
        ]
        self._keep_counterfactual_page_patches([event])
        app = self._run_page(
            "app/pages/4_Counterfactual_Analysis.py", events=[event]
        )
        self.assertEqual(len(app.exception), 0)
        app.radio[0].set_value("Earlier braking")
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertFalse(any("Braking delay" in item.label for item in app.slider))
        self.assertFalse(
            any("Assumed deceleration" in item.label for item in app.slider)
        )
        self.assertIn("do not establish positive vehicle motion", self._text(app))

    def test_completed_job_without_result_shows_unavailable_status(self):
        app = self._run_page(
            "app/pages/3_Causal_Analysis.py",
            episode_rows=[_episode()], job=_job("COMPLETE"), result=None,
        )
        self.assertEqual(len(app.exception), 0)
        self.assertIn(
            "The job is marked complete, but no persisted diagnostic result was found.",
            self._text(app),
        )

    def test_refresh_diagnostic_status_remains_available_and_works(self):
        app = self._run_page(
            "app/pages/3_Causal_Analysis.py",
            episode_rows=[_episode()], job=_job("RUNNING"), click_refresh=True,
        )
        self.assertEqual(len(app.exception), 0)
        self.assertIn("Diagnostic status: Running", self._text(app))

    def test_incomplete_or_missing_snapshot_is_never_looked_up_for_a_job(self):
        for episode in (_episode(state="INCOMPLETE", snapshot_id=None), _episode(snapshot_id=None)):
            with self.subTest(state=episode["completion_state"]):
                app = self._run_page("app/pages/3_Causal_Analysis.py", episode_rows=[episode])
                self.assertEqual(self._last_diagnostic_bundle.call_count, 0)
                self.assertEqual(len(app.exception), 0)
                self.assertIn("No diagnostic snapshot is available", self._text(app))

    def test_counterfactual_page_shows_persisted_scenarios_and_keeps_interactive_ui(self):
        app = self._run_page(
            "app/pages/4_Counterfactual_Analysis.py",
            episode_rows=[_episode()], job=_job("COMPLETE"),
            result={"result_data": _result()}, scenarios=[_scenario()],
            open_expanders=("Saved episode scenarios",),
        )
        self.assertEqual(len(app.exception), 0)
        text = self._text(app)
        self.assertIn("Saved episode scenario summaries", text)
        self.assertIn("Reduced vehicle speed", text)
        self.assertIn("Earlier braking", text)
        self.assertIn("Alternative pedestrian crossing time", text)
        self.assertNotIn("reduced_vehicle_speed", text)
        self.assertNotIn(EPISODE_ID, text)
        self.assertNotIn("episode-counterfactual-v1", text)
        self.assertNotIn("fixture-model-v1", text)
        self.assertEqual(
            [item.label for item in app.expander],
            [
                "Simulation assumptions and limitations",
                "Saved episode scenarios",
                "Original and tracked video",
            ],
        )
        self.assertTrue(next(
            item for item in app.expander
            if item.label == "Saved episode scenarios"
        ).proto.expanded)
        self.assertTrue(all(
            not item.proto.expanded
            for item in app.expander
            if item.label != "Saved episode scenarios"
        ))
        self.assertIn("Select intervention scenario", [item.label for item in app.radio])
        self.assertIn(
            "Alternative pedestrian crossing time",
            app.radio[0].options if app.radio else [],
        )
        self.assertIn("Select baseline observation time", [item.label for item in app.selectbox])
        self.assertIn(
            "Original and tracked video",
            [item.label for item in app.expander],
        )
        self.assertEqual(
            [item.value for item in app.caption].count(
                "Image-plane estimates; risk score is not a collision probability."
            ),
            1,
        )
        self.assertNotIn("Trajectory comparison", text)
        self.assertEqual(len(app.get("plotly_chart")), 0)

    def test_interactive_reasoning_uses_each_scenario_and_selected_parameters(self):
        result = _interactive_result()
        speed_20 = interactive_counterfactual_statement(result, "Reduce vehicle speed", 20)
        speed_40 = interactive_counterfactual_statement(result, "Reduce vehicle speed", 40)
        self.assertIn("20% reduction in vehicle movement", speed_20)
        self.assertIn("40% reduction in vehicle movement", speed_40)
        self.assertNotEqual(speed_20, speed_40)

        braking_1 = interactive_counterfactual_statement(result, "Earlier braking", (0.2, 1.0))
        braking_2 = interactive_counterfactual_statement(result, "Earlier braking", (0.5, 2.0))
        self.assertIn("0.2 s delay", braking_1)
        self.assertIn("1.0 px/s²", braking_1)
        self.assertIn("0.5 s delay", braking_2)
        self.assertIn("2.0 px/s²", braking_2)
        self.assertNotEqual(braking_1, braking_2)
        self.assertNotIn("driver originally braked late", braking_1.lower())

        later = interactive_counterfactual_statement(
            result, "Alternative pedestrian timing", 0.5,
        )
        earlier = interactive_counterfactual_statement(
            result, "Alternative pedestrian timing", -0.5,
        )
        self.assertIn("0.5 s later", later)
        self.assertIn("0.5 s earlier", earlier)
        self.assertNotEqual(later, earlier)

    def test_interactive_reasoning_tracks_directional_and_conflicting_outcomes(self):
        decrease = interactive_counterfactual_statement(_interactive_result(), "Reduce vehicle speed", 20)
        self.assertIn("projected separation widened", decrease)
        self.assertIn("estimated risk decreased", decrease)

        increase = interactive_counterfactual_statement(
            _interactive_result(
                baseline_risk=0.3, scenario_risk=0.7,
                baseline_distance=7.0, scenario_distance=4.0,
            ),
            "Reduce vehicle speed",
            20,
        )
        self.assertIn("increased estimated risk", increase)
        self.assertIn("narrowed projected separation", increase)

        unchanged = interactive_counterfactual_statement(
            _interactive_result(
                baseline_risk=0.5, scenario_risk=0.5,
                baseline_distance=4.0, scenario_distance=4.0,
            ),
            "Reduce vehicle speed",
            20,
        )
        self.assertIn("left estimated risk unchanged", unchanged)
        self.assertIn("projected separation was unchanged", unchanged)

        within_tolerance = interactive_counterfactual_statement(
            _interactive_result(
                baseline_risk=0.5, scenario_risk=0.5 + 5e-10,
                baseline_distance=4.0, scenario_distance=4.0,
            ),
            "Reduce vehicle speed",
            20,
        )
        self.assertIn("left estimated risk unchanged", within_tolerance)

        conflicting = interactive_counterfactual_statement(
            _interactive_result(
                baseline_risk=0.7, scenario_risk=0.4,
                baseline_distance=7.0, scenario_distance=3.0,
            ),
            "Reduce vehicle speed",
            20,
        )
        self.assertIn("lowered the estimated risk", conflicting)
        self.assertIn("pass closer together", conflicting)
        self.assertNotIn("different directions", conflicting)
        self.assertNotEqual(decrease, conflicting)

    def test_interactive_reasoning_covers_all_nine_risk_separation_combinations(self):
        cases = (
            (0.8, 0.4, 4.0, 8.0, "projected separation widened and estimated risk decreased"),
            (0.8, 0.4, 8.0, 4.0, "lowered the estimated risk"),
            (0.8, 0.4, 4.0, 4.0, "decreased estimated risk while projected separation was unchanged"),
            (0.3, 0.7, 4.0, 8.0, "widened projected separation, yet estimated risk increased"),
            (0.3, 0.7, 8.0, 4.0, "narrowed projected separation and increased estimated risk"),
            (0.3, 0.7, 4.0, 4.0, "increased estimated risk while projected separation was unchanged"),
            (0.5, 0.5, 4.0, 8.0, "left estimated risk unchanged even as projected separation widened"),
            (0.5, 0.5, 8.0, 4.0, "left estimated risk unchanged even as projected separation narrowed"),
            (0.5, 0.5, 4.0, 4.0, "left estimated risk unchanged while projected separation was unchanged"),
        )
        for before_risk, after_risk, before_distance, after_distance, outcome in cases:
            with self.subTest(outcome=outcome):
                statement = interactive_counterfactual_statement(
                    _interactive_result(
                        baseline_risk=before_risk,
                        scenario_risk=after_risk,
                        baseline_distance=before_distance,
                        scenario_distance=after_distance,
                    ),
                    "Reduce vehicle speed",
                    20,
                )
                self.assertIn(outcome, statement)

    def test_same_speed_reduction_uses_different_encounter_simulation_results(self):
        event = {
            "time_seconds": 0.0,
            "distance_unit": "px",
            "pedestrian_path": [
                [0.0, 5.0, 0.0], [1.0, 5.0, 0.0],
                [2.0, 5.0, 0.0], [3.0, 5.0, 0.0],
            ],
            "vehicle_path": [
                [0.0, 0.0, 0.0], [1.0, 2.0, 0.0],
                [2.0, 4.0, 0.0], [3.0, 6.0, 0.0],
            ],
        }
        same_reduction = 20
        first_result = _simulate(event, "Reduce vehicle speed", same_reduction, 0.0)
        first = interactive_counterfactual_statement(
            first_result, "Reduce vehicle speed", same_reduction
        )
        different_encounter = _interactive_result(
            baseline_risk=0.8,
            scenario_risk=0.4,
            baseline_distance=8.0,
            scenario_distance=4.0,
        )
        second = interactive_counterfactual_statement(
            different_encounter, "Reduce vehicle speed", same_reduction
        )
        self.assertIn("decreased estimated risk while projected separation was unchanged", first)
        self.assertIn("pass closer together", second)
        self.assertNotEqual(first, second)

    def test_different_speed_values_follow_their_current_simulation_results(self):
        event = {
            "time_seconds": 0.0,
            "distance_unit": "px",
            "pedestrian_path": [
                [0.0, 5.0, 0.0], [1.0, 5.0, 0.0],
                [2.0, 5.0, 0.0], [3.0, 5.0, 0.0],
            ],
            "vehicle_path": [
                [0.0, 0.0, 0.0], [1.0, 2.0, 0.0],
                [2.0, 4.0, 0.0], [3.0, 6.0, 0.0],
            ],
        }
        baseline = _simulate(event, "Reduce vehicle speed", 0, 0.0)
        reduced = _simulate(event, "Reduce vehicle speed", 20, 0.0)
        unchanged = interactive_counterfactual_statement(
            baseline, "Reduce vehicle speed", 0
        )
        changed = interactive_counterfactual_statement(
            reduced, "Reduce vehicle speed", 20
        )
        self.assertIn("No speed reduction was applied", unchanged)
        self.assertIn("decreased estimated risk", changed)
        self.assertNotEqual(unchanged, changed)

    def test_interactive_reasoning_handles_scenario_specific_effects(self):
        baseline = _interactive_result(
            baseline_risk=0.7,
            scenario_risk=0.4,
            baseline_distance=7.0,
            scenario_distance=3.0,
        )
        braking = interactive_counterfactual_statement(
            baseline, "Earlier braking", (0.4, 3.5)
        )
        self.assertIn("0.4 s delay", braking)
        self.assertIn("3.5 px/s²", braking)
        self.assertIn("lowered estimated risk", braking)
        self.assertIn("pass closer together", braking)

        unchanged_braking = interactive_counterfactual_statement(
            _interactive_result(
                baseline_risk=0.5,
                scenario_risk=0.5,
                baseline_distance=4.0,
                scenario_distance=4.0,
            ),
            "Earlier braking",
            (0.2, 2.0),
        )
        self.assertIn("left estimated risk unchanged", unchanged_braking)
        self.assertIn("separation was unchanged", unchanged_braking)

        unchanged_vehicle_path = _interactive_result(
            baseline_risk=0.5,
            scenario_risk=0.5,
            baseline_distance=4.0,
            scenario_distance=4.0,
        )
        unchanged_vehicle_path.update({
            "vehicle": [[0.0, 1.0, 0.0], [1.0, 2.0, 0.0]],
            "scenario_vehicle": [[0.0, 1.0, 0.0], [1.0, 2.0, 0.0]],
        })
        no_braking_effect = interactive_counterfactual_statement(
            unchanged_vehicle_path, "Earlier braking", (0.2, 1.0)
        )
        self.assertIn("simulated vehicle path was unchanged", no_braking_effect)

        later = interactive_counterfactual_statement(
            _interactive_result(
                baseline_risk=0.5,
                scenario_risk=0.7,
                baseline_distance=4.0,
                scenario_distance=6.0,
            ),
            "Alternative pedestrian timing",
            0.6,
        )
        self.assertIn("crossing was shifted 0.6 s later", later)
        self.assertIn("estimated risk increased", later)
        self.assertIn("projected separation widened", later)

        earlier = interactive_counterfactual_statement(
            _interactive_result(
                baseline_risk=0.5,
                scenario_risk=0.5,
                baseline_distance=4.0,
                scenario_distance=3.0,
            ),
            "Alternative pedestrian timing",
            -0.4,
        )
        self.assertIn("crossing was shifted 0.4 s earlier", earlier)
        self.assertIn("estimated risk was unchanged", earlier)
        self.assertIn("projected separation narrowed", earlier)

    def test_simulation_failures_preserve_valid_baseline(self):
        from app.counterfactual_engine import _simulate

        event = _event()
        event.update({"time": "0.00", "time_seconds": 0.0})
        event["pedestrian_path"] = [
            [0.0, 5.0, 0.0], [1.0, 5.0, 0.0],
            [2.0, 5.0, 0.0], [3.0, 5.0, 0.0],
        ]
        event["vehicle_path"] = [
            [0.0, 0.0, 0.0], [1.0, 2.0, 0.0],
            [2.0, 4.0, 0.0], [3.0, 6.0, 0.0],
        ]

        for error, expected_message in (
            (
                ValueError("Private invalid input details"),
                "Invalid simulation input or trajectory data.",
            ),
            (
                RuntimeError("Private internal failure details"),
                "The simulation could not be calculated because of an internal error.",
            ),
        ):
            with self.subTest(error=type(error).__name__):
                calls = []

                def simulate(event, scenario, value, selected_time=None):
                    calls.append(scenario)
                    if len(calls) == 1:
                        raise error
                    return _simulate(
                        event, scenario, value, selected_time
                    )

                with patch(
                    "app.counterfactual_engine._simulate",
                    side_effect=simulate,
                ):
                    app = self._run_page(
                        "app/pages/4_Counterfactual_Analysis.py",
                        events=[event],
                    )

                self.assertEqual(len(app.exception), 0)
                self.assertGreaterEqual(len(calls), 2)

                text = "\n".join([
                    self._text(app),
                    *[item.value for item in app.error],
                    *[item.value for item in app.warning],
                ])
                self.assertIn(expected_message, text)
                self.assertIn(
                    "No counterfactual conclusion can be drawn",
                    text,
                )
                self.assertNotIn(str(error), text)

                metrics = {
                    item.label: item.value for item in app.metric
                }
                self.assertNotEqual(
                    metrics["Interactive baseline risk"],
                    "Unavailable",
                )
                self.assertEqual(
                    metrics["Interactive simulated risk"],
                    "Unavailable",
                )
                self.assertEqual(
                    metrics["Risk score change"],
                    "Unavailable",
                )

    def test_failed_baseline_recovery_does_not_invent_risk(self):
        with patch(
            "app.counterfactual_engine._simulate",
            side_effect=RuntimeError("Private calculation failure"),
        ) as simulate:
            app = self._run_page(
                "app/pages/4_Counterfactual_Analysis.py",
            )

        self.assertEqual(len(app.exception), 0)
        self.assertGreaterEqual(simulate.call_count, 2)

        metrics = {
            item.label: item.value for item in app.metric
        }

        for label in (
            "Interactive baseline risk",
            "Interactive simulated risk",
            "Risk score change",
        ):
            self.assertEqual(metrics[label], "Unavailable")

        self.assertNotIn(
            "Private calculation failure", self._text(app)
        )

    def test_unavailable_pedestrian_shift_keeps_current_baseline_only(self):
        from app.counterfactual_engine import SimulationUnavailableError

        event = _event()
        event.update({"time": "0.00", "time_seconds": 0.0})
        event["pedestrian_path"] = [
            [-2.0, 3.0, 0.0], [-1.0, 4.0, 0.0], [0.0, 5.0, 0.0],
            [1.0, 5.0, 0.0], [2.0, 5.0, 0.0], [3.0, 5.0, 0.0],
            [4.0, 5.0, 0.0], [5.0, 5.0, 0.0],
        ]
        event["vehicle_path"] = [
            [0.0, 0.0, 0.0], [1.0, 2.0, 0.0],
            [2.0, 4.0, 0.0], [3.0, 6.0, 0.0],
        ]
        original_simulate = _simulate

        def simulate(event, scenario, value, selected_time=None):
            if scenario == "Alternative pedestrian timing" and value == 0.5:
                raise SimulationUnavailableError(
                    "The scenario cannot produce a valid comparison."
                )
            return original_simulate(event, scenario, value, selected_time)

        video = _video([event])
        patches = (
            patch.object(video_library, "get_video", return_value=video),
            patch.object(video_library, "analysis_is_current", return_value=True),
            patch.object(video_library, "list_episodes_for_interaction", return_value=[]),
            patch("app.video_views.render_video_pair", return_value=None),
            patch("app.counterfactual_engine._simulate", side_effect=simulate),
        )
        for item in patches:
            item.start()
        try:
            app = AppTest.from_file(
                str(ROOT / "app" / "pages" / "4_Counterfactual_Analysis.py"),
                default_timeout=15,
            )
            app.session_state["active_video_id"] = VIDEO_ID
            app.session_state["active_event_id"] = event["event_id"]
            app.run()
            self.assertEqual(len(app.exception), 0)
            app.radio[0].set_value("Alternative pedestrian crossing time")
            app.run()
            self.assertEqual(len(app.exception), 0)
            next(
                slider for slider in app.slider
                if "Pedestrian crossing-time shift" in slider.label
            ).set_value(0.5)
            app.run()
            self.assertEqual(len(app.exception), 0)

            reasoning = next(
                item.value for item in app.markdown
                if "WHAT COULD HAVE HAPPENED?" in item.value
            )
            self.assertIn(
                "could not be evaluated",
                reasoning,
            )
            self.assertEqual(len(app.get("plotly_chart")), 0)
            metrics = {item.label: item.value for item in app.metric}
            self.assertNotEqual(metrics["Interactive baseline risk"], "Unavailable")
            self.assertEqual(metrics["Interactive simulated risk"], "Unavailable")
            self.assertIn("Unavailable", self._text(app))
        finally:
            for item in reversed(patches):
                item.stop()

    def test_interactive_reasoning_handles_timing_pet_and_braking_window(self):
        timed = _interactive_result(
            baseline_ttc=1.2,
            scenario_ttc=0.9,
            baseline_tcpa=0.5,
            scenario_tcpa=0.8,
            baseline_pet=0.2,
            scenario_pet=0.5,
        )
        statement = interactive_counterfactual_statement(
            timed, "Reduce vehicle speed", 25
        )
        self.assertIn("Estimated TTC shortened by 0.30 s", statement)
        self.assertIn("time to closest approach shifted later by 0.30 s", statement)
        self.assertIn("PET increased by 0.30 s", statement)

        outside_window = interactive_counterfactual_statement(
            _interactive_result(simulation_horizon=0.3),
            "Earlier braking",
            (0.5, 2.0),
        )
        self.assertIn("0.5 s delay", outside_window)
        self.assertIn("2.0 px/s²", outside_window)
        self.assertIn("beyond the 0.3 s available simulation window", outside_window)
        self.assertNotIn("355.945", outside_window)

        rounded_parameter = interactive_counterfactual_statement(
            _interactive_result(),
            "Earlier braking",
            (0.2, 355.945154355),
        )
        self.assertIn("355.9 px/s²", rounded_parameter)
        self.assertNotIn("355.945154355", rounded_parameter)

    def test_interactive_reasoning_handles_zero_unavailable_and_invalid_measurements(self):
        unchanged_result = _interactive_result(
            baseline_risk=0.5, scenario_risk=0.5,
            baseline_distance=4.0, scenario_distance=4.0,
        )
        for scenario, value, required_value in (
            ("Reduce vehicle speed", 0, "0%"),
            ("Earlier braking", (0.3, 0), "0.3 s delay"),
            ("Alternative pedestrian timing", 0, "0.0 s"),
        ):
            with self.subTest(scenario=scenario):
                statement = interactive_counterfactual_statement(
                    unchanged_result, scenario, value,
                )
                self.assertIn(required_value, statement)
                self.assertIn(
                    "No 0% reduction in vehicle movement was applied" if scenario == "Reduce vehicle speed"
                    else "did not alter the modeled vehicle path" if scenario == "Earlier braking"
                    else "no change to pedestrian crossing time",
                    statement,
                )

        unavailable = interactive_counterfactual_statement(
            None, "Alternative pedestrian timing", -0.5,
        )
        self.assertIn("0.5 s earlier", unavailable)
        self.assertIn("simulation for", unavailable)
        self.assertIn(
            "scenario is unavailable",
            interactive_counterfactual_statement({}, "Unknown scenario", 1),
        )
        unavailable_shift = interactive_counterfactual_statement(
            {"baseline": {}, "scenario": {}, "simulation_available": False},
            "Alternative pedestrian timing",
            0.5,
            "The chosen pedestrian time shift cannot be evaluated over the complete baseline observation window.",
        )
        self.assertIn("available movement data does not cover", unavailable_shift)
        unrelated_failure = interactive_counterfactual_statement(
            None,
            "Alternative pedestrian timing",
            0.5,
            "This event does not contain enough trajectory points to simulate.",
        )
        self.assertNotIn("does not cover that crossing time", unrelated_failure)

        missing_cpa = interactive_counterfactual_statement(
            {"baseline": {"cpa": None}, "scenario": {"cpa": None}},
            "Reduce vehicle speed",
            20,
        )
        self.assertIn("valid risk and projected separation measurements were unavailable", missing_cpa)
        invalid_risk = interactive_counterfactual_statement(
            _interactive_result(baseline_risk=float("nan")),
            "Reduce vehicle speed",
            20,
        )
        self.assertIn("estimated risk could not be compared", invalid_risk)
        missing_distance = interactive_counterfactual_statement(
            _interactive_result(baseline_distance=None, scenario_distance=None),
            "Reduce vehicle speed",
            20,
        )
        self.assertIn("decreased estimated risk", missing_distance)
        self.assertIn("projected separation could not be compared", missing_distance)
        invalid_distance = interactive_counterfactual_statement(
            _interactive_result(baseline_distance=-1.0, scenario_distance=4.0),
            "Reduce vehicle speed",
            20,
        )
        self.assertIn("projected separation could not be compared", invalid_distance)

    def test_interactive_page_refreshes_speed_reason_and_separates_saved_baseline(self):
        event = _event()
        event.update({"time": "0.00", "time_seconds": 0.0})
        event["pedestrian_path"] = [
            [-2.0, -2.0, 0.0], [-1.0, -1.0, 0.0], [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0], [1.0, 1.0, 0.0], [1.5, 1.5, 0.0],
            [2.0, 2.0, 0.0], [3.0, 3.0, 0.0], [4.0, 4.0, 0.0],
        ]
        event["vehicle_path"] = [
            [0.0, 2.0, 0.0], [0.5, -0.5, 0.0], [1.0, -3.0, 0.0],
            [1.5, -5.5, 0.0], [2.0, -8.0, 0.0],
        ]
        video = _video([event])
        patches = (
            patch.object(video_library, "get_video", return_value=video),
            patch.object(video_library, "analysis_is_current", return_value=True),
            patch.object(video_library, "list_episodes_for_interaction", return_value=[_episode()]),
            patch.object(
                video_library,
                "get_episode_diagnostic_bundle",
                return_value={
                    "job": _job("COMPLETE"),
                    "result": {"result_data": _result()},
                    "scenarios": [_scenario()],
                },
            ),
            patch("app.video_views.render_video_pair", return_value=None),
        )
        for item in patches:
            item.start()
        try:
            app = AppTest.from_file(
                str(ROOT / "app" / "pages" / "4_Counterfactual_Analysis.py"),
                default_timeout=15,
            )
            app.session_state["active_video_id"] = VIDEO_ID
            app.session_state["active_event_id"] = event["event_id"]
            app.session_state["active_episode_id"] = EPISODE_ID
            app.run()
            self.assertEqual(len(app.exception), 0)

            next(
                slider for slider in app.slider
                if "Vehicle movement reduction" in slider.label
            ).set_value(20)
            app.run()
            self.assertEqual(len(app.exception), 0)
            expected_first = _simulate(
                event, "Reduce vehicle speed", 20, 0.0
            )
            first_reason = next(
                item.value for item in app.markdown
                if "WHAT COULD HAVE HAPPENED?" in item.value
            )
            self.assertIn("20% reduction in vehicle movement", first_reason)
            expected_first_reason = interactive_counterfactual_statement(
                expected_first, "Reduce vehicle speed", 20
            )
            self.assertIn(expected_first_reason, first_reason)
            first_metrics = {item.label: item.value for item in app.metric}
            self.assertEqual(
                first_metrics["Interactive baseline risk"],
                f'{expected_first["baseline"]["cpa"]["risk_score"]:.3f}',
            )
            self.assertEqual(
                first_metrics["Interactive simulated risk"],
                f'{expected_first["scenario"]["cpa"]["risk_score"]:.3f}',
            )
            first_delta = (
                expected_first["scenario"]["cpa"]["risk_score"]
                - expected_first["baseline"]["cpa"]["risk_score"]
            )
            self.assertEqual(
                first_metrics["Risk score change"],
                f"{first_delta:+.3f}",
            )
            first_page_markup = "\n".join(str(item.value) for item in app.markdown)
            self.assertIn("Measurement comparison", first_page_markup)
            self.assertIn(
                f'{expected_first["scenario"]["cpa"]["d_cpa"]:.1f} px',
                first_page_markup,
            )
            self.assertIn(
                f'{expected_first["scenario"]["cpa"]["ttc"]:.2f} s',
                first_page_markup,
            )

            next(
                slider for slider in app.slider
                if "Vehicle movement reduction" in slider.label
            ).set_value(40)
            app.run()
            self.assertEqual(len(app.exception), 0)
            expected_second = _simulate(
                event, "Reduce vehicle speed", 40, 0.0
            )
            second_reason = next(
                item.value for item in app.markdown
                if "WHAT COULD HAVE HAPPENED?" in item.value
            )
            self.assertIn("40% reduction in vehicle movement", second_reason)
            expected_second_reason = interactive_counterfactual_statement(
                expected_second, "Reduce vehicle speed", 40
            )
            self.assertIn(expected_second_reason, second_reason)
            second_metrics = {item.label: item.value for item in app.metric}
            self.assertEqual(
                second_metrics["Interactive baseline risk"],
                f'{expected_second["baseline"]["cpa"]["risk_score"]:.3f}',
            )
            self.assertEqual(
                second_metrics["Interactive simulated risk"],
                f'{expected_second["scenario"]["cpa"]["risk_score"]:.3f}',
            )
            second_delta = (
                expected_second["scenario"]["cpa"]["risk_score"]
                - expected_second["baseline"]["cpa"]["risk_score"]
            )
            self.assertEqual(
                second_metrics["Risk score change"],
                f"{second_delta:+.3f}",
            )
            self.assertNotEqual(first_reason, second_reason)

            metric_values = {item.label: item.value for item in app.metric}
            self.assertIn("Interactive baseline risk", metric_values)
            self.assertNotIn("Saved baseline risk", metric_values)

            next(button for button in app.button if button.label == "Reset intervention to baseline").click()
            app.run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(
                next(slider for slider in app.slider if "Vehicle movement reduction" in slider.label).value,
                0,
            )
            self.assertEqual(app.radio[0].value, "Reduce vehicle speed")

            app.radio[0].set_value("Earlier braking")
            app.run()
            self.assertEqual(len(app.exception), 0)
            self.assertFalse(any("Vehicle movement reduction" in item.label for item in app.slider))
            self.assertTrue(any("Braking delay" in item.label for item in app.slider))
            self.assertTrue(any("Assumed deceleration" in item.label for item in app.slider))
            next(slider for slider in app.slider if "Braking delay" in slider.label).set_value(0.5)
            next(slider for slider in app.slider if "Assumed deceleration" in slider.label).set_value(2.0)
            app.run()
            self.assertEqual(len(app.exception), 0)
            braking_reason = next(
                item.value for item in app.markdown
                if "WHAT COULD HAVE HAPPENED?" in item.value
            )
            self.assertIn("0.5 s delay", braking_reason)
            self.assertIn("2.0 px/s²", braking_reason)

            app.radio[0].set_value("Alternative pedestrian crossing time")
            app.run()
            self.assertEqual(len(app.exception), 0)
            self.assertFalse(any("Braking delay" in item.label for item in app.slider))
            shift_slider = next(
                slider for slider in app.slider
                if "Pedestrian crossing-time shift" in slider.label
            )
            self.assertEqual(shift_slider.min, -2.0)
            self.assertEqual(shift_slider.max, 2.0)
            next(
                item for item in app.selectbox
                if item.label == "Select baseline observation time"
            ).set_value(0.5)
            shift_slider.set_value(-0.5)
            app.run()
            self.assertEqual(len(app.exception), 0)
            earlier_reason = next(
                item.value for item in app.markdown
                if "WHAT COULD HAVE HAPPENED?" in item.value
            )
            self.assertIn("0.5 s earlier", earlier_reason)

            next(
                slider for slider in app.slider
                if "Pedestrian crossing-time shift" in slider.label
            ).set_value(0.5)
            app.run()
            self.assertEqual(len(app.exception), 0)
            later_reason = next(
                item.value for item in app.markdown
                if "WHAT COULD HAVE HAPPENED?" in item.value
            )
            self.assertIn("0.5 s later", later_reason)
        finally:
            for item in reversed(patches):
                item.stop()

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
