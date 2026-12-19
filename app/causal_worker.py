"""Independent PostgreSQL-backed worker for episode causal diagnostics.

Run with ``python -m app.causal_worker``. This process does not depend on
Streamlit session state and has no Path A or MQTT imports.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import signal
import threading
import time
import uuid
import psycopg
from dataclasses import dataclass
from typing import Callable

from app import causal_diagnostics
from app.versions import (
    DEFAULT_DIAGNOSTIC_VERSION,
    SUPPORTED_SOURCE_ANALYSIS_VERSION,
)
from app.episode_inputs import verify_episode_input_fingerprint
from app.interaction_identity import episode_identity, interaction_id
import video_library as repository


LOGGER = logging.getLogger("causalguard.causal_worker")
_FINGERPRINT_FIELDS = (
    "video_id", "interaction_id", "episode_id", "source_analysis_version",
    "source_model", "context_start_frame", "context_start_time_seconds",
    "start_frame", "start_time_seconds", "end_frame", "end_time_seconds",
    "close_reason", "units", "track_data",
)


@dataclass(frozen=True)
class WorkerConfig:
    worker_id: str
    diagnostic_version: str = DEFAULT_DIAGNOSTIC_VERSION
    model_version: str = causal_diagnostics.MODEL_VERSION
    lease_seconds: float = 90.0
    heartbeat_seconds: float = 20.0
    poll_seconds: float = 2.0
    max_attempts: int = 3
    retry_backoff_seconds: float = 5.0
    discovery_batch_size: int = 100

    def __post_init__(self) -> None:
        if not self.worker_id.strip():
            raise ValueError("worker_id must not be empty")
        if not self.diagnostic_version.strip() or not self.model_version.strip():
            raise ValueError("diagnostic and model versions must not be empty")
        for name in ("lease_seconds", "heartbeat_seconds", "poll_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.diagnostic_version != DEFAULT_DIAGNOSTIC_VERSION:
            raise ValueError("This worker build supports only the configured diagnostic version")
        if self.model_version != causal_diagnostics.MODEL_VERSION:
            raise ValueError("This worker build supports only its compiled causal model version")
        if self.heartbeat_seconds >= self.lease_seconds:
            raise ValueError("heartbeat_seconds must be shorter than lease_seconds")
        if self.max_attempts < 1 or self.discovery_batch_size < 1:
            raise ValueError("attempt and discovery limits must be positive")
        if (
            not math.isfinite(self.retry_backoff_seconds)
            or self.retry_backoff_seconds < 0
        ):
            raise ValueError(
                "retry_backoff_seconds must be finite and non-negative"
            )


class CausalDiagnosticWorker:
    """Poll, claim, calculate, and persist diagnostic jobs independently."""

    def __init__(
        self,
        config: WorkerConfig,
        *,
        repository_module=repository,
        diagnostic_function: Callable = causal_diagnostics.calculate_episode_diagnostics,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.config = config
        self.repository = repository_module
        self.diagnostic_function = diagnostic_function
        self.stop_event = stop_event or threading.Event()

    def discover_and_schedule(self) -> int:
        snapshots = self.repository.list_missing_causal_diagnostic_snapshots(
            self.config.diagnostic_version,
            self.config.model_version,
            limit=self.config.discovery_batch_size,
            source_analysis_version=SUPPORTED_SOURCE_ANALYSIS_VERSION,
        )
        scheduled = 0
        for snapshot in snapshots:
            if self.stop_event.is_set():
                break
            self.repository.schedule_causal_diagnostic_job(
                snapshot["snapshot_id"],
                self.config.diagnostic_version,
                self.config.model_version,
                max_attempts=self.config.max_attempts,
            )
            scheduled += 1
        return scheduled

    def _heartbeat_loop(self, job: dict, lease_lost: threading.Event, done: threading.Event) -> None:
        interval = min(
            self.config.heartbeat_seconds,
            self.config.lease_seconds / 3.0,
        )
        while not done.wait(interval):
            try:
                renewed = self.repository.renew_causal_diagnostic_job_lease(
                    job["job_id"], self.config.worker_id, job["fencing_token"],
                    lease_seconds=self.config.lease_seconds,
                )
            except Exception:
                LOGGER.exception("Lease heartbeat failed for job %s", job["job_id"])
                renewed = False
            if not renewed:
                lease_lost.set()
                return

    def process_job(self, job: dict) -> bool:
        """Process one already-claimed job; return True only on completion."""
        job_id = int(job["job_id"])
        token = int(job["fencing_token"])
        done = threading.Event()
        lease_lost = threading.Event()
        heartbeat = threading.Thread(
            target=self._heartbeat_loop,
            args=(job, lease_lost, done),
            name=f"causal-heartbeat-{job_id}",
            daemon=True,
        )
        heartbeat.start()
        try:
            if (
                job.get("diagnostic_version") != self.config.diagnostic_version
                or job.get("model_version") != self.config.model_version
            ):
                raise ValueError("Claimed job version is incompatible.")

            snapshot = self.repository.get_episode_trajectory_snapshot(job["snapshot_id"])

            if snapshot is None:
                raise ValueError(
                    "The job's complete immutable episode snapshot is unavailable."
                )
            if (
                snapshot.get("source_analysis_version")
                != SUPPORTED_SOURCE_ANALYSIS_VERSION
            ):
                raise ValueError(
                    "Snapshot source analysis version is incompatible."
                )
            fingerprint_payload = {
                **{key: snapshot[key] for key in _FINGERPRINT_FIELDS},
                "input_fingerprint": snapshot["input_fingerprint"],
            }
            if (
                snapshot.get("input_fingerprint") != job.get("input_fingerprint")
                or snapshot.get("completion_state") != "COMPLETE"
                or not verify_episode_input_fingerprint(fingerprint_payload)
            ):
                raise ValueError("Snapshot fingerprint or completion state failed worker validation.")
            pedestrian_id = int(snapshot["track_data"]["pedestrian"]["track_id"])
            vehicle_id = int(snapshot["track_data"]["vehicle"]["track_id"])
            if snapshot["interaction_id"] != interaction_id(
                snapshot["video_id"], pedestrian_id, vehicle_id
            ) or snapshot["episode_id"] != episode_identity(
                snapshot["interaction_id"], int(snapshot["start_frame"])
            ):
                raise ValueError("Snapshot pair or episode identity failed worker validation.")

            diagnostic = self.diagnostic_function(snapshot)
            if diagnostic.get("model_version") != job["model_version"]:
                raise ValueError("Diagnostic output model version does not match the claimed job.")
            if lease_lost.is_set():
                raise RuntimeError("Worker lease was lost during diagnostic calculation.")
            scenarios = diagnostic.get("counterfactual_scenarios")
            if not isinstance(scenarios, list):
                raise ValueError("Diagnostic output has no counterfactual scenario list.")
            expected_names = {
                "reduced_vehicle_speed",
                "earlier_braking",
                "alternative_pedestrian_crossing_time",
            }

            calculation_status = diagnostic.get("calculation_status")

            if calculation_status == "INSUFFICIENT_DATA":
                if scenarios:
                    raise ValueError(
                        "Insufficient-data diagnostics must not contain scenario results."
                    )
            elif calculation_status in {"COMPLETE", "CPA_UNAVAILABLE"}:
                if len(scenarios) != len(expected_names):
                    raise ValueError(
                        "Diagnostic output must contain exactly three scenarios."
                    )

                seen_names = set()

                for scenario in scenarios:
                    if not isinstance(scenario, dict):
                        raise ValueError("Malformed scenario record.")

                    name = scenario.get("scenario_name")

                    if not isinstance(name, str) or name not in expected_names or name in seen_names:
                        raise ValueError(
                            "Unexpected or duplicate counterfactual scenario."
                        )

                    if scenario.get("scenario_version") != causal_diagnostics.SCENARIO_VERSION:
                        raise ValueError(
                            "Counterfactual scenario version mismatch."
                        )

                    seen_names.add(name)
            else:
                raise ValueError("Unsupported diagnostic calculation status.")

            causal_fields = {
                "causal_graph": {"relationships": diagnostic.get("causal_relationships", [])},
                "input_variables": diagnostic.get("measured_factors", {}),
                "causal_effects": {
                    "contributing_factors": diagnostic.get("contributing_factors", []),
                    "derived_factors": diagnostic.get("derived_factors", {}),
                    "calculation_status": diagnostic.get("calculation_status"),
                },
            }
            self.repository.record_causal_diagnostic_result(
                job_id,
                diagnostic,
                worker_id=self.config.worker_id,
                fencing_token=token,
                **causal_fields,
            )
            required_scenarios: list[tuple[str, str]] = []
            for scenario in scenarios:
                if not isinstance(scenario, dict) or not scenario.get("scenario_name"):
                    raise ValueError("Diagnostic output contains a malformed scenario record.")
                name = str(scenario["scenario_name"])
                scenario_version = str(
                    scenario.get("scenario_version") or causal_diagnostics.SCENARIO_VERSION
                )
                self.repository.record_counterfactual_scenario_result(
                    job_id,
                    name,
                    scenario_version,
                    scenario.get("scenario_data", scenario),
                    scenario.get("result_data", scenario),
                    worker_id=self.config.worker_id,
                    fencing_token=token,
                )
                required_scenarios.append((name, scenario_version))
            if lease_lost.is_set():
                raise RuntimeError("Worker lease was lost before completion.")
            self.repository.complete_causal_diagnostic_job(
                job_id, self.config.worker_id, token, required_scenarios
            )
            LOGGER.info("Completed causal diagnostic job %s", job_id)
            return True
            if (
                job.get("diagnostic_version") != self.config.diagnostic_version
                or job.get("model_version") != self.config.model_version
            ):
                raise ValueError("Claimed job version is incompatible.")
        except Exception as exc:
            LOGGER.exception("Causal diagnostic job %s failed", job_id)
            if not lease_lost.is_set():
                try:
                    delay = self.config.retry_backoff_seconds * max(1, int(job.get("attempts", 1)))
                    status = self.repository.record_causal_diagnostic_job_failure(
                        job_id, self.config.worker_id, token, str(exc),
                        retry_delay_seconds=delay,
                    )
                    LOGGER.warning("Job %s entered %s after failure", job_id, status)
                except Exception:
                    LOGGER.exception("Could not record failure for job %s", job_id)
            return False
        finally:
            done.set()
            heartbeat.join(timeout=max(1.0, self.config.heartbeat_seconds))

    def run_once(self) -> bool:
        """Schedule pending snapshots and process at most one claim."""
        if self.stop_event.is_set():
            return False
        self.repository.recover_expired_causal_diagnostic_jobs()
        self.discover_and_schedule()
        if self.stop_event.is_set():
            return False
        job = self.repository.claim_causal_diagnostic_job(
            self.config.worker_id,
            lease_seconds=self.config.lease_seconds,
            diagnostic_version=self.config.diagnostic_version,
            model_version=self.config.model_version,
            source_analysis_version=SUPPORTED_SOURCE_ANALYSIS_VERSION,
        )
        if job is None:
            return False
        self.process_job(job)
        return True

    def run_forever(self) -> None:
        """Continue polling until shutdown."""
        retryable_errors = (
            psycopg.OperationalError,
            psycopg.errors.SerializationFailure,
            psycopg.errors.DeadlockDetected,
        )

        while not self.stop_event.is_set():
            try:
                did_work = self.run_once()
            except (repository.VideoLibraryError, psycopg.Error) as exc:
                cause = (
                    exc.__cause__
                    if isinstance(exc, repository.VideoLibraryError)
                    else exc
                )

                if not isinstance(cause, retryable_errors):
                    raise

                LOGGER.warning(
                    "Database operation failed; worker will retry."
                )
                did_work = False

            if not did_work:
                self.stop_event.wait(self.config.poll_seconds)



def _config_from_environment() -> WorkerConfig:
    return WorkerConfig(
        worker_id=os.environ.get("CAUSALGUARD_WORKER_ID", f"causal-worker-{uuid.uuid4().hex[:12]}"),
        diagnostic_version=DEFAULT_DIAGNOSTIC_VERSION,
        model_version=causal_diagnostics.MODEL_VERSION,
        lease_seconds=float(os.environ.get("CAUSALGUARD_WORKER_LEASE_SECONDS", "90")),
        heartbeat_seconds=float(os.environ.get("CAUSALGUARD_WORKER_HEARTBEAT_SECONDS", "20")),
        poll_seconds=float(os.environ.get("CAUSALGUARD_WORKER_POLL_SECONDS", "2")),
        max_attempts=int(os.environ.get("CAUSALGUARD_WORKER_MAX_ATTEMPTS", "3")),
        retry_backoff_seconds=float(os.environ.get("CAUSALGUARD_WORKER_RETRY_BACKOFF_SECONDS", "5")),
        discovery_batch_size=int(os.environ.get("CAUSALGUARD_WORKER_DISCOVERY_BATCH_SIZE", "100")),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="poll and process at most one job")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=os.environ.get("CAUSALGUARD_WORKER_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    worker = CausalDiagnosticWorker(_config_from_environment())

    def request_stop(_signum, _frame):
        LOGGER.info("Shutdown requested; stopping new job claims")
        worker.stop_event.set()

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, request_stop)
    try:
        if args.once:
            worker.run_once()
        else:
            worker.run_forever()
    except Exception:
        LOGGER.exception("Causal diagnostic worker stopped after an unrecoverable error")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
