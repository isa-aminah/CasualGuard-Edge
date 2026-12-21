from __future__ import annotations

from contextlib import contextmanager
import os
import unittest
from unittest.mock import patch

from app import database_lifecycle, performance
from app.request_cache import (
    begin_application_request,
    begin_page_request,
    get_video_for_request,
    list_videos_for_request,
    request_cached,
)
import video_library
import video_library_postgres


class PerformanceOptimizationTests(unittest.TestCase):
    def tearDown(self):
        database_lifecycle._process_initialization_state.clear()

    def test_database_initialization_is_cached_per_configuration(self):
        with (
            patch.object(
                database_lifecycle,
                "database_configuration_fingerprint",
                side_effect=["config-a", "config-a", "config-b", "config-a"],
            ),
            patch.object(
                database_lifecycle,
                "initialize_database",
                return_value=["migration"],
            ) as initialize,
        ):
            self.assertEqual(
                database_lifecycle.initialize_database_once_per_configuration(),
                ["migration"],
            )
            database_lifecycle.initialize_database_once_per_configuration()
            database_lifecycle.initialize_database_once_per_configuration()
            database_lifecycle.initialize_database_once_per_configuration()

        self.assertEqual(initialize.call_count, 3)

    def test_failed_database_initialization_is_not_cached(self):
        with (
            patch.object(
                database_lifecycle,
                "database_configuration_fingerprint",
                return_value="config-failure",
            ),
            patch.object(
                database_lifecycle,
                "initialize_database",
                side_effect=[RuntimeError("temporary failure"), ["migration"]],
            ) as initialize,
        ):
            with self.assertRaisesRegex(RuntimeError, "temporary failure"):
                database_lifecycle.initialize_database_once_per_configuration()
            self.assertEqual(
                database_lifecycle.initialize_database_once_per_configuration(),
                ["migration"],
            )

        self.assertEqual(initialize.call_count, 2)

    def test_request_data_is_shared_within_run_and_refetched_after_reset(self):
        state = {"active_video_id": "video-a"}
        videos = [{"video_id": "video-a"}]
        video = {"video_id": "video-a", "analysis": {"events": []}}
        begin_application_request(state)
        with (
            patch.object(video_library, "list_videos", return_value=videos) as list_videos,
            patch.object(video_library, "get_video", return_value=video) as get_video,
        ):
            self.assertIs(list_videos_for_request(state), videos)
            begin_page_request(state)
            self.assertIs(list_videos_for_request(state), videos)
            self.assertIs(get_video_for_request("video-a", state), video)
            self.assertIs(get_video_for_request("video-a", state), video)
            self.assertEqual(list_videos.call_count, 1)
            self.assertEqual(get_video.call_count, 1)

            begin_page_request(state)
            get_video_for_request("video-a", state)
            self.assertEqual(get_video.call_count, 2)

        self.assertEqual(state["active_video_id"], "video-a")

    def test_failed_request_loader_is_not_cached(self):
        state = {}
        attempts = 0

        def loader():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("load failed")
            return "loaded"

        with self.assertRaisesRegex(RuntimeError, "load failed"):
            request_cached("key", loader, state)
        self.assertEqual(request_cached("key", loader, state), "loaded")
        self.assertEqual(attempts, 2)

    def test_configuration_fingerprint_does_not_expose_database_settings(self):
        with patch.object(
            video_library_postgres,
            "_postgres_settings",
            return_value={
                "conninfo": "postgresql://private-user:private-password@private-host/db",
            },
        ):
            fingerprint = video_library_postgres.database_configuration_fingerprint()

        self.assertNotIn("private-password", fingerprint)
        self.assertNotIn("private-host", fingerprint)

    def test_diagnostic_bundle_uses_one_connection_and_exact_versions(self):
        job = {
            "job_id": 41,
            "snapshot_id": 7,
            "diagnostic_version": "diagnostic-v2",
            "model_version": "model-v3",
            "status": "COMPLETE",
            "error_message": None,
        }
        result = {
            "model_version": "model-v3",
            "result_data": {"model_version": "model-v3"},
        }
        scenario = {
            "scenario_name": "reduced_vehicle_speed",
            "scenario_version": "scenario-v1",
            "diagnostic_version": "diagnostic-v2",
            "model_version": "model-v3",
            "scenario_data": {},
            "result_data": {"status": "AVAILABLE"},
        }

        class FakeCursor:
            def __init__(self, row=None, rows=None):
                self.row = row
                self.rows = rows or []

            def fetchone(self):
                return self.row

            def fetchall(self):
                return self.rows

        class FakeConnection:
            def __init__(self):
                self.calls = []
                self.responses = [
                    FakeCursor(row=job),
                    FakeCursor(row=result),
                    FakeCursor(rows=[scenario]),
                ]

            def execute(self, query, params):
                self.calls.append((query, params))
                return self.responses.pop(0)

        connection = FakeConnection()
        connection_opens = []

        @contextmanager
        def connect():
            connection_opens.append(True)
            yield connection

        with patch.object(video_library_postgres, "_connect", connect):
            bundle = video_library_postgres.get_episode_diagnostic_bundle(
                7,
                diagnostic_version="diagnostic-v2",
                model_version="model-v3",
                scenario_version="scenario-v1",
                scenario_names=("reduced_vehicle_speed",),
            )

        self.assertEqual(len(connection_opens), 1)
        self.assertEqual(bundle["job"], job)
        self.assertEqual(bundle["result"], result)
        self.assertEqual(bundle["scenarios"], [scenario])
        self.assertEqual(len(connection.calls), 3)
        self.assertEqual(connection.calls[0][1], (7, "diagnostic-v2", "model-v3"))
        self.assertEqual(connection.calls[1][1], (41, "diagnostic-v2", "model-v3"))
        self.assertEqual(
            connection.calls[2][1],
            (41, "scenario-v1", "diagnostic-v2", "model-v3", ["reduced_vehicle_speed"]),
        )
        self.assertTrue(all("SELECT *" not in query for query, _ in connection.calls))

    def test_optional_performance_logging_omits_payload_content(self):
        with (
            patch.dict(os.environ, {"CAUSALGUARD_PERFORMANCE": "1"}),
            self.assertLogs("causalguard.performance", level="INFO") as captured,
        ):
            performance.measure_call(
                "db.video_analysis",
                lambda: "private-payload",
                payload_size_bytes=128,
            )

        log_line = "\n".join(captured.output)
        self.assertIn("operation=db.video_analysis", log_line)
        self.assertIn("payload_size_bytes=128", log_line)
        self.assertNotIn("private-payload", log_line)
