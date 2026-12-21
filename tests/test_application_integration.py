"""Read-only Streamlit page rendering and synthetic video/MQTT integration tests."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

import video_library
import video_library_postgres
from app import database_lifecycle
from app.interaction_identity import episode_identity, interaction_id
from app.live_alerts import IncrementalRiskEvaluator
from app.mqtt_manager import MQTTAlertWorker
from app.video_processing import ANALYSIS_VERSION, MODEL_WEIGHTS, analyze_video


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAGE_PATHS = (
    PROJECT_ROOT / "app" / "dashboard.py",
    PROJECT_ROOT / "app" / "pages" / "2_Video_Analysis.py",
    PROJECT_ROOT / "app" / "pages" / "3_Causal_Analysis.py",
    PROJECT_ROOT / "app" / "pages" / "4_Counterfactual_Analysis.py",
    PROJECT_ROOT / "app" / "pages" / "6_Alert_Settings.py",
)


def _event() -> dict:
    return {
        "event_id": "SYNTH-E001",
        "interaction": "P01 - V02",
        "pedestrian_track_id": 1,
        "vehicle_track_id": 2,
        "time": "0.08",
        "time_seconds": 0.08,
        "location": "Synthetic test scene",
        "distance": 5.0,
        "distance_unit": "px",
        "relative_motion": "Closing",
        "t_cpa": 0.5,
        "d_cpa": 4.0,
        "ttc": 0.6,
        "closing_rate": 4.0,
        "pet": None,
        "risk_score": 0.8,
        "risk_level": "High",
        "risk_time_component": 0.7,
        "risk_distance_component": 0.9,
        "pedestrian_speed": 1.5,
        "vehicle_speed": 5.0,
        "speed_unit": "px/s",
        "calibrated": False,
        "pedestrian_path": [
            [0.0, 0.0, 0.0], [0.1, 0.1, 0.0], [0.2, 0.2, 0.0],
        ],
        "vehicle_path": [
            [0.0, 2.0, 0.0], [0.1, 1.5, 0.0], [0.2, 1.0, 0.0],
        ],
        "snapshot_filename": "synthetic-event.png",
    }


def _video(snapshot_dir: Path) -> dict:
    return {
        "video_id": "a" * 64,
        "original_name": "synthetic-fixture.mp4",
        "stored_filename": "synthetic-fixture.mp4",
        "uploaded_at": "2026-12-06T00:00:00+00:00",
        "processed_at": "2026-12-06T00:00:01+00:00",
        "size_bytes": 128,
        "processed_filename": "synthetic-fixture-tracked.mp4",
        "model_name": MODEL_WEIGHTS,
        "frames_processed": 3,
        "pedestrian_tracks": 1,
        "vehicle_tracks": 1,
        "pedestrian_detections": 3,
        "vehicle_detections": 3,
        "analysis": {
            "analysis_version": ANALYSIS_VERSION,
            "model_name": MODEL_WEIGHTS,
            "events": [_event()],
            "pedestrian_tracks": 1,
            "vehicle_tracks": 1,
            "pedestrian_detections": 3,
            "vehicle_detections": 3,
            "frames_processed": 3,
        },
    }


class StreamlitPageRenderTests(unittest.TestCase):
    def test_all_five_pages_render_without_database_writes(self):
        # Empty repository results ensure rendering does not depend on or write
        # to the user's PostgreSQL records.
        with (
            patch.object(
                database_lifecycle,
                "database_configuration_fingerprint",
                return_value="mocked-test-configuration",
            ),
            patch.object(database_lifecycle, "initialize_database", return_value=[]),
            patch.object(video_library, "list_videos", return_value=[]),
            patch.object(video_library, "get_video", return_value=None),
            patch.object(video_library, "analysis_is_current", return_value=False),
            patch.object(video_library, "get_causal_diagnostic_queue_summary", return_value={
                "awaiting": 0, "running": 0, "complete": 0, "failed": 0,
            }),
            patch.object(video_library, "list_episodes_for_interaction", return_value=[]),
            patch.object(video_library, "list_episode_assessment_explorer", return_value=[]),
            patch.object(
                video_library_postgres,
                "_connect",
                side_effect=AssertionError("unexpected database access in UI test"),
            ),
            patch("app.mqtt_manager.MQTTManager", return_value=_OfflineMQTTManager()),
        ):
            app = AppTest.from_file(
                str(PROJECT_ROOT / "app.py"), default_timeout=15
            ).run()
            self.assertEqual(len(app.exception), 0)
            for page in PAGE_PATHS:
                with self.subTest(page=page.name):
                    app.switch_page(page.relative_to(PROJECT_ROOT).as_posix()).run()
                    self.assertEqual(
                        len(app.exception), 0,
                        "Page raised during rendering: " + "; ".join(
                            str(exception.value) for exception in app.exception
                        ),
                    )

    def test_selected_event_and_snapshot_views_render_from_synthetic_data(self):
        with tempfile.TemporaryDirectory(prefix="causalguard-ui-fixture-") as directory:
            snapshot_dir = Path(directory)
            # A valid 1x1 PNG fixture, scoped to a temporary directory.
            import base64

            (snapshot_dir / "synthetic-event.png").write_bytes(base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/"
                "l5kAAAAASUVORK5CYII="
            ))
            fixture_video = _video(snapshot_dir)
            patches = (
                patch.object(
                    database_lifecycle,
                    "database_configuration_fingerprint",
                    return_value="mocked-test-configuration",
                ),
                patch.object(database_lifecycle, "initialize_database", return_value=[]),
                patch.object(video_library, "list_videos", return_value=[fixture_video]),
                patch.object(video_library, "get_video", return_value=fixture_video),
                patch.object(video_library, "analysis_is_current", return_value=True),
                patch.object(video_library, "list_episodes_for_interaction", return_value=[]),
                patch.object(video_library, "list_episode_assessment_explorer", return_value=[]),
                patch.object(video_library, "get_episode_diagnostic_bundle", return_value={
                    "job": None, "result": None, "scenarios": [],
                }),
                patch.object(video_library, "get_causal_diagnostic_queue_summary", return_value={
                    "awaiting": 0, "running": 0, "complete": 0, "failed": 0,
                }),
                patch.object(video_library, "videos_directory", return_value=snapshot_dir),
                patch.object(
                    video_library_postgres,
                    "_connect",
                    side_effect=AssertionError("unexpected database access in UI test"),
                ),
                patch("app.video_views.render_video_pair", return_value=None),
                patch("app.mqtt_manager.MQTTManager", return_value=_OfflineMQTTManager()),
            )
            for replacement in patches:
                replacement.start()
            try:
                app = AppTest.from_file(
                    str(PROJECT_ROOT / "app.py"), default_timeout=15
                )
                app.session_state["active_video_id"] = fixture_video["video_id"]
                app.session_state["active_event_id"] = None
                app.run()
                for page in PAGE_PATHS:
                    with self.subTest(page=page.name):
                        app.switch_page(page.relative_to(PROJECT_ROOT).as_posix()).run()
                        self.assertEqual(
                            len(app.exception), 0,
                            "Selected-event page raised: " + "; ".join(
                                str(exception.value) for exception in app.exception
                            ),
                        )
                        if page.name in {"2_Video_Analysis.py", "3_Causal_Analysis.py", "4_Counterfactual_Analysis.py"}:
                            self.assertEqual(
                                app.session_state["active_event_id"], "SYNTH-E001"
                            )
                        if page.name == "2_Video_Analysis.py":
                            page_text = " ".join(item.value for item in app.markdown)
                            self.assertIn("Interaction Event Explorer", page_text)
            finally:
                for replacement in reversed(patches):
                    replacement.stop()

    def test_inspected_event_and_matching_episode_persist_across_app_pages(self):
        with tempfile.TemporaryDirectory(prefix="causalguard-selection-fixture-") as directory:
            snapshot_dir = Path(directory)
            fixture_video = _video(snapshot_dir)
            video_id = fixture_video["video_id"]
            events = []
            episodes_by_pair = {}
            for event_id, pedestrian_id, vehicle_id, frame, time_value, risk in (
                ("EVENT-HIGH", 1, 2, 20, 0.1, 0.898),
                ("EVENT-SELECTED", 3, 4, 40, 5.1, 0.562),
            ):
                pair_id = interaction_id(video_id, pedestrian_id, vehicle_id)
                event = {
                    **_event(),
                    "event_id": event_id,
                    "interaction_id": pair_id,
                    "interaction": f"P{pedestrian_id:02d} - V{vehicle_id:02d}",
                    "pedestrian_track_id": pedestrian_id,
                    "vehicle_track_id": vehicle_id,
                    "closest_frame": frame,
                    "time": f"{time_value:.2f}",
                    "time_seconds": time_value,
                    "risk_score": risk,
                    "pedestrian_path": [
                        [time_value - 0.1, 0.0, 0.0],
                        [time_value, 0.1, 0.0],
                        [time_value + 0.1, 0.2, 0.0],
                    ],
                    "vehicle_path": [
                        [time_value - 0.1, 2.0, 0.0],
                        [time_value, 1.5, 0.0],
                        [time_value + 0.1, 1.0, 0.0],
                    ],
                }
                events.append(event)
                episode_start = frame - 10
                episodes_by_pair[pair_id] = [{
                    "episode_id": episode_identity(pair_id, episode_start),
                    "interaction_id": pair_id,
                    "video_id": video_id,
                    "pedestrian_track_id": pedestrian_id,
                    "vehicle_track_id": vehicle_id,
                    "start_frame": episode_start,
                    "end_frame": frame + 10,
                    "start_time_seconds": time_value - 1.0,
                    "end_time_seconds": time_value + 1.0,
                    "completion_state": "COMPLETE",
                    "snapshot_id": None,
                    "input_fingerprint": None,
                    "source_analysis_version": 7,
                    "source_model": MODEL_WEIGHTS,
                }]
            fixture_video["analysis"]["events"] = events

            patches = (
                patch.object(
                    database_lifecycle,
                    "database_configuration_fingerprint",
                    return_value="mocked-selection-test-configuration",
                ),
                patch.object(database_lifecycle, "initialize_database", return_value=[]),
                patch.object(video_library, "list_videos", return_value=[fixture_video]),
                patch.object(video_library, "get_video", return_value=fixture_video),
                patch.object(video_library, "analysis_is_current", return_value=True),
                patch.object(
                    video_library,
                    "list_episodes_for_interaction",
                    side_effect=lambda _video_id, pair_id: episodes_by_pair.get(pair_id, []),
                ),
                patch.object(video_library, "list_episode_assessment_explorer", return_value=[]),
                patch.object(video_library, "get_episode_diagnostic_bundle", return_value={
                    "job": None, "result": None, "scenarios": [],
                }),
                patch.object(video_library, "get_causal_diagnostic_queue_summary", return_value={
                    "awaiting": 0, "running": 0, "complete": 0, "failed": 0,
                }),
                patch.object(video_library, "videos_directory", return_value=snapshot_dir),
                patch.object(
                    video_library_postgres,
                    "_connect",
                    side_effect=AssertionError("unexpected database access in UI test"),
                ),
                patch("app.video_views.render_video_pair", return_value=None),
                patch("app.mqtt_manager.MQTTManager", return_value=_OfflineMQTTManager()),
            )
            for replacement in patches:
                replacement.start()
            try:
                app = AppTest.from_file(
                    str(PROJECT_ROOT / "app.py"), default_timeout=15
                )
                app.session_state["active_video_id"] = video_id
                app.session_state["active_event_id"] = None
                app.run()
                self.assertEqual(len(app.exception), 0)
                app.switch_page("app/pages/2_Video_Analysis.py").run()
                inspect = next(
                    button for button in app.button
                    if button.key == f"inspect_{video_id}_EVENT-SELECTED"
                )
                inspect.click()
                app.run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(
                    app.session_state[f"selected_event_video_analysis_{video_id}"],
                    "EVENT-SELECTED",
                )
                self.assertEqual(
                    app.session_state["active_event_id"],
                    "EVENT-SELECTED",
                    f"event widget value: {next(widget for widget in app.selectbox if widget.label == 'Select Event').value}; active video: {app.session_state.get('active_video_id')}",
                )
                self.assertEqual(
                    app.session_state["active_interaction_id"],
                    events[1]["interaction_id"],
                )

                app.switch_page("app/pages/3_Causal_Analysis.py").run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(
                    app.session_state["active_event_id"],
                    "EVENT-SELECTED",
                    f"event widget value: {next(widget for widget in app.selectbox if widget.label == 'Select Event').value}; active video: {app.session_state.get('active_video_id')}",
                )
                self.assertEqual(
                    app.session_state["active_episode_id"],
                    episodes_by_pair[events[1]["interaction_id"]][0]["episode_id"],
                )

                app.switch_page("app/pages/4_Counterfactual_Analysis.py").run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(app.session_state["active_event_id"], "EVENT-SELECTED")
                self.assertEqual(
                    app.session_state["active_episode_id"],
                    episodes_by_pair[events[1]["interaction_id"]][0]["episode_id"],
                )
                baseline = next(
                    widget for widget in app.selectbox
                    if widget.label == "Select baseline observation time"
                )
                self.assertEqual(baseline.options, ["5.000 s", "5.100 s"])
                self.assertEqual(baseline.value, 5.1)
            finally:
                for replacement in reversed(patches):
                    replacement.stop()


class _OfflineMQTTManager:
    """No-network manager used by the Streamlit application test harness."""

    def start(self):
        return True

    @staticmethod
    def get_device_status():
        return {
            "broker_connected": False,
            "device_online": False,
            "device_status": "unknown",
            "last_seen": None,
            "device_info": {},
            "error": None,
        }


class SyntheticVideoMQTTIntegrationTests(unittest.TestCase):
    def test_frame_loop_continues_while_mqtt_publish_is_delayed(self):
        publish_entered = threading.Event()
        release_publish = threading.Event()
        delivery_states = []

        def delayed_publish(_alert, _timeout):
            publish_entered.set()
            release_publish.wait(3.0)
            return True

        worker = MQTTAlertWorker(
            delayed_publish,
            record_attempt=lambda _alert: delivery_states.append("PENDING"),
            record_result=lambda _alert, status, _error: delivery_states.append(status),
            queue_size=4,
            max_attempts=1,
            acknowledgement_timeout=0.2,
        )
        worker.start()

        class FakeCapture:
            def isOpened(self):
                return True

            def get(self, prop):
                import cv2

                return 5 if prop == cv2.CAP_PROP_FRAME_COUNT else 25

            def release(self):
                pass

        class FakeWriter:
            def __init__(self, path, *_args):
                self.output = open(path, "wb")

            def isOpened(self):
                return True

            def write(self, _frame):
                self.output.write(b"synthetic-frame")

            def release(self):
                if not self.output.closed:
                    self.output.close()

        class FakeResult:
            boxes = None

            @staticmethod
            def plot():
                return np.zeros((8, 8, 3), dtype=np.uint8)

        video_id = "b" * 64
        alert = {
            "video_id": video_id,
            "interaction_id": f"{video_id}-P1-V2",
            "episode_id": f"{video_id}-P1-V2-E00000001",
            "risk_level": "HIGH",
            "risk_score": 0.8,
            "source": "synthetic-test-video",
        }

        with tempfile.TemporaryDirectory(prefix="causalguard-video-fixture-") as directory:
            root = Path(directory)
            source = root / "synthetic.mp4"
            source.write_bytes(b"synthetic test source")
            output_dir = root / "output"
            output_dir.mkdir()
            frames = [FakeResult() for _ in range(5)]
            warnings = iter(([], [alert], [], [], []))

            def track_video(*_args, **_kwargs):
                yield from frames

            def encode(_raw, destination, **_kwargs):
                Path(destination).write_bytes(b"synthetic h264 output")

            try:
                with (
                    patch("cv2.VideoCapture", side_effect=lambda *_args: FakeCapture()),
                    patch("cv2.VideoWriter", side_effect=lambda *args: FakeWriter(*args)),
                    patch("app.video_processing._load_model", return_value=object()),
                    patch("app.video_processing._track_video", side_effect=track_video),
                    patch("app.video_processing._encode_browser_mp4", side_effect=encode),
                    patch("app.video_processing._attach_event_snapshots"),
                    patch("app.video_processing.videos_directory", return_value=output_dir),
                    patch.object(
                        IncrementalRiskEvaluator,
                        "update_frame",
                        side_effect=lambda *_args, **_kwargs: next(warnings),
                    ),
                ):
                    result = analyze_video(
                        source,
                        video_id,
                        alert_callback=lambda warning: worker.submit(warning),
                    )

                self.assertTrue(publish_entered.wait(1.0))
                self.assertEqual(result["frames_processed"], 5)
                self.assertEqual(len(frames), 5)
                self.assertEqual(delivery_states, ["PENDING"])
            finally:
                release_publish.set()
                self.assertTrue(worker.stop(timeout=3.0))

        self.assertEqual(delivery_states, ["PENDING", "PUBLISHED"])

    def test_broker_unavailable_then_recovery_has_retryable_status(self):
        attempts = []
        states = ["PENDING"]
        completed = threading.Event()

        def publish(alert, _timeout):
            attempts.append(alert["episode_id"])
            if len(attempts) == 1:
                alert["last_error"] = "software broker unavailable"
                return False
            return True

        worker = MQTTAlertWorker(
            publish,
            record_attempt=lambda _alert: None,
            record_result=lambda _alert, status, _error: (states.append(status), completed.set()),
            max_attempts=3,
            retry_delays=(0,),
        )
        worker.start()
        task = {
            "video_id": "c" * 64,
            "interaction_id": f"{'c' * 64}-P1-V2",
            "episode_id": f"{'c' * 64}-P1-V2-E00000001",
            "risk_level": "HIGH",
            "risk_score": 0.8,
            "source": "synthetic-test-video",
        }
        try:
            self.assertTrue(worker.submit(task))
            self.assertTrue(completed.wait(2.0))
        finally:
            self.assertTrue(worker.stop())

        self.assertEqual(attempts, [task["episode_id"], task["episode_id"]])
        self.assertEqual(states, ["PENDING", "PUBLISHED"])


if __name__ == "__main__":
    unittest.main()
