"""Isolated worker orchestration tests; database behavior lives in PG tests."""

from __future__ import annotations

import ast
import threading
import unittest
from unittest.mock import patch
import psycopg

from app.causal_worker import CausalDiagnosticWorker, WorkerConfig
from app.episode_inputs import _canonical_fingerprint
from app.interaction_identity import episode_identity, interaction_id
from app import causal_diagnostics


def _snapshot():
    video_id = "worker-test-video"
    pair_id = interaction_id(video_id, 8, 9)
    episode_id = episode_identity(pair_id, 10)
    payload = {
        "video_id": video_id,
        "interaction_id": pair_id,
        "episode_id": episode_id,
        "source_analysis_version": 7,
        "source_model": "test-model",
        "context_start_frame": 0,
        "context_start_time_seconds": 0.0,
        "start_frame": 10,
        "start_time_seconds": 0.4,
        "end_frame": 20,
        "end_time_seconds": 0.8,
        "close_reason": "VIDEO_END",
        "units": {"time": "s", "position": "px", "speed": "px/s", "box": "px"},
        "track_data": {
            "pedestrian": {"track_id": 8, "observations": []},
            "vehicle": {"track_id": 9, "observations": []},
        },
    }
    return {
        **payload,
        "input_fingerprint": _canonical_fingerprint(payload),
        "completion_state": "COMPLETE",
        "snapshot_id": 77,
        "pedestrian_track_id": 8,
        "vehicle_track_id": 9,
    }


class FakeRepository:
    def __init__(self):
        self.snapshot = _snapshot()
        self.causal = None
        self.scenarios = {}
        self.fail_first_scenario = True
        self.completed = False
        self.failures = []
        self.claim_calls = 0

    def recover_expired_causal_diagnostic_jobs(self):
        return {"queued": 0, "failed": 0}

    def list_missing_causal_diagnostic_snapshots(self, *_args, **_kwargs):
        return []

    def schedule_causal_diagnostic_job(self, *_args, **_kwargs):
        raise AssertionError("No snapshot should need scheduling in this fixture")

    def get_episode_trajectory_snapshot(self, snapshot_id):
        return self.snapshot if snapshot_id == self.snapshot["snapshot_id"] else None

    def record_causal_diagnostic_result(self, job_id, result_data, **kwargs):
        self.causal = self.causal or {"job_id": job_id, "result_data": result_data}
        return 1

    def record_counterfactual_scenario_result(
        self, job_id, scenario_name, scenario_version, scenario_data, result_data, **kwargs
    ):
        if self.fail_first_scenario:
            self.fail_first_scenario = False
            raise RuntimeError("simulated process interruption after causal persistence")
        key = (job_id, scenario_name, scenario_version)
        self.scenarios.setdefault(key, (scenario_data, result_data))
        return len(self.scenarios)

    def complete_causal_diagnostic_job(self, job_id, worker_id, token, required_scenarios):
        if self.causal is None:
            raise AssertionError("causal result not persisted")
        if not all((job_id, name, version) in self.scenarios for name, version in required_scenarios):
            raise AssertionError("scenario results incomplete")
        self.completed = True

    def record_causal_diagnostic_job_failure(self, job_id, worker_id, token, message, **kwargs):
        self.failures.append(message)
        return "QUEUED"

    def claim_causal_diagnostic_job(self, *_args, **_kwargs):
        self.claim_calls += 1
        self.claim_kwargs = _kwargs
        return None


def _diagnostic(_snapshot):
    return {
        "model_version": causal_diagnostics.MODEL_VERSION,
        "scenario_version": causal_diagnostics.SCENARIO_VERSION,
        "measured_factors": {"sample": "measured"},
        "causal_relationships": [],
        "causal_effects": {},
        "derived_factors": {},
        "contributing_factors": [],
        "calculation_status": "COMPLETE",
        "counterfactual_scenarios": [
            {
                "scenario_name": name,
                "scenario_version": causal_diagnostics.SCENARIO_VERSION,
                "scenario_data": {"assumption": "test"},
                "result_data": {"risk_score_difference": 0.0},
            }
            for name in (
                "reduced_vehicle_speed",
                "earlier_braking",
                "alternative_pedestrian_crossing_time",
            )
        ],
    }


class CausalWorkerTests(unittest.TestCase):
    def setUp(self):
        self.repo = FakeRepository()
        self.config = WorkerConfig(
            worker_id="worker-test", lease_seconds=3, heartbeat_seconds=1,
            poll_seconds=0.01, retry_backoff_seconds=0,
        )
        self.worker = CausalDiagnosticWorker(
            self.config, repository_module=self.repo, diagnostic_function=_diagnostic
        )
        self.job = {
            "job_id": 5,
            "snapshot_id": 77,
            "input_fingerprint": self.repo.snapshot["input_fingerprint"],
            "diagnostic_version": self.config.diagnostic_version,
            "model_version": self.config.model_version,
            "worker_id": self.config.worker_id,
            "fencing_token": 1,
            "attempts": 1,
        }

    def test_partial_persistence_retry_is_idempotent_and_completes(self):
        self.assertFalse(self.worker.process_job(self.job))
        self.assertIsNotNone(self.repo.causal)
        self.assertEqual(len(self.repo.scenarios), 0)
        retry = {**self.job, "fencing_token": 2, "attempts": 2}
        self.assertTrue(self.worker.process_job(retry))
        self.assertEqual(len(self.repo.scenarios), 3)
        self.assertTrue(self.repo.completed)
        self.assertEqual(len(self.repo.failures), 1)

    def test_graceful_stop_prevents_a_new_claim(self):
        stop = threading.Event()
        stop.set()
        worker = CausalDiagnosticWorker(
            self.config, repository_module=self.repo, diagnostic_function=_diagnostic,
            stop_event=stop,
        )
        self.assertFalse(worker.run_once())
        self.assertEqual(self.repo.claim_calls, 0)

    def test_worker_has_no_streamlit_path_a_or_mqtt_imports(self):
        with open("app/causal_worker.py", encoding="utf-8") as source_file:
            tree = ast.parse(source_file.read())
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
        self.assertFalse(any(name.startswith("streamlit") for name in imports))
        self.assertFalse(any("mqtt" in name.lower() or "live_alerts" in name for name in imports))
    def test_worker_claim_uses_configured_versions(self):
        self.assertFalse(self.worker.run_once())
        self.assertEqual(self.repo.claim_calls, 1)
        self.assertEqual(
            self.repo.claim_kwargs["diagnostic_version"],
            self.config.diagnostic_version,
        )
        self.assertEqual(
            self.repo.claim_kwargs["model_version"],
            self.config.model_version,
        )
    def test_invalid_scenario_outputs_are_rejected(self):
        for case in ("missing", "duplicate", "wrong_version"):
            with self.subTest(case=case):
                diagnostic = _diagnostic(self.repo.snapshot)
                scenarios = diagnostic["counterfactual_scenarios"]

                if case == "missing":
                    scenarios.pop()
                elif case == "duplicate":
                    scenarios[2] = dict(scenarios[0])
                elif case == "wrong_version":
                    scenarios[0]["scenario_version"] = "invalid-version"

                repo = FakeRepository()
                worker = CausalDiagnosticWorker(
                    self.config,
                    repository_module=repo,
                    diagnostic_function=lambda _: diagnostic,
                )

                self.assertFalse(worker.process_job(self.job))
                self.assertIsNone(repo.causal)
                self.assertEqual(len(repo.scenarios), 0)
                self.assertFalse(repo.completed)
                self.assertEqual(len(repo.failures), 1)


    def test_worker_recovers_from_database_failure(self):
        error = psycopg.OperationalError("Connection unavailable")

        def recovered():
            self.worker.stop_event.set()
            return False

        with patch.object(
            self.worker,
            "run_once",
            side_effect=[error, False],
        ) as run_once:

            def wait(_seconds):
                if run_once.call_count >= 2:
                    recovered()
                return False

            with patch.object(
                self.worker.stop_event,
                "wait",
                side_effect=wait,
            ):
                self.worker.run_forever()

        self.assertEqual(run_once.call_count, 2)

    def test_worker_recovers_from_wrapped_database_failure(self):
        from video_library import VideoLibraryError

        error = VideoLibraryError("Database unavailable")
        error.__cause__ = psycopg.OperationalError(
            "Connection unavailable"
        )

        with patch.object(
            self.worker,
            "run_once",
            side_effect=[error, False],
        ) as run_once:

            def wait(_seconds):
                if run_once.call_count >= 2:
                    self.worker.stop_event.set()
                return False

            with patch.object(
                self.worker.stop_event,
                "wait",
                side_effect=wait,
            ):
                self.worker.run_forever()

        self.assertEqual(run_once.call_count, 2)

    def test_unexpected_polling_error_is_not_hidden(self):
        with patch.object(
            self.worker,
            "run_once",
            side_effect=RuntimeError("Unexpected error"),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "Unexpected error"
            ):
                self.worker.run_forever()

    def test_incompatible_job_version_is_rejected(self):
        for field in ("diagnostic_version", "model_version"):
            with self.subTest(field=field):
                job = {**self.job, field: "incompatible"}
                self.assertFalse(self.worker.process_job(job))
                self.assertIsNone(self.repo.causal)
                self.assertFalse(self.repo.completed)

    def test_incompatible_source_version_is_rejected(self):
        self.repo.snapshot["source_analysis_version"] = 6

        self.assertFalse(self.worker.process_job(self.job))
        self.assertIsNone(self.repo.causal)
        self.assertIn(
            "source analysis version",
            self.repo.failures[-1],
        )

    def test_nonfinite_retry_delays_are_rejected(self):
        for delay in (float("nan"), float("inf"), -1.0):
            with self.subTest(delay=delay):
                with self.assertRaises(ValueError):
                    WorkerConfig(
                        worker_id="test",
                        retry_backoff_seconds=delay,
                    )

    def test_worker_claim_filters_source_version(self):
        self.assertFalse(self.worker.run_once())
        self.assertEqual(
            self.repo.claim_kwargs["source_analysis_version"],
            7,
        )

    def test_worker_discovery_filters_source_version(self):
        with patch.object(
            self.repo,
            "list_missing_causal_diagnostic_snapshots",
            return_value=[],
        ) as discover:
            self.worker.discover_and_schedule()

        self.assertEqual(
            discover.call_args.kwargs["source_analysis_version"],
            7,
        )

    def test_shutdown_prevents_database_recovery(self):
        self.worker.stop_event.set()

        with patch.object(
            self.repo,
            "recover_expired_causal_diagnostic_jobs",
        ) as recover:
            self.assertFalse(self.worker.run_once())
            recover.assert_not_called()

    def test_insufficient_data_completes_without_scenarios(self):
        diagnostic = _diagnostic(self.repo.snapshot)
        diagnostic["calculation_status"] = "INSUFFICIENT_DATA"
        diagnostic["counterfactual_scenarios"] = []

        worker = CausalDiagnosticWorker(
            self.config,
            repository_module=self.repo,
            diagnostic_function=lambda _: diagnostic,
        )

        self.assertTrue(worker.process_job(self.job))
        self.assertIsNotNone(self.repo.causal)
        self.assertEqual(len(self.repo.scenarios), 0)
        self.assertTrue(self.repo.completed)

if __name__ == "__main__":
    unittest.main()
