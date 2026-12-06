"""Publish local HIGH and MEDIUM alerts through the CAUSALGUARD MQTT path.

Run from the project root after setting CAUSALGUARD_MQTT_HOST and
CAUSALGUARD_MQTT_PORT. This standalone runner does not use PostgreSQL,
Streamlit, the causal worker, or physical hardware.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path


EXPECTED_HOST = "127.0.0.1"
EXPECTED_PORT = 1884
CONNECT_TIMEOUT_SECONDS = 10.0
PUBLISH_TIMEOUT_SECONDS = 5.0


def _emit(record: dict) -> None:
    print(json.dumps(record, sort_keys=True), flush=True)


def main() -> int:
    host = os.environ.get("CAUSALGUARD_MQTT_HOST", "").strip()
    port_text = os.environ.get("CAUSALGUARD_MQTT_PORT", "").strip()
    if host != EXPECTED_HOST or port_text != str(EXPECTED_PORT):
        _emit({
            "type": "configuration",
            "status": "FAILED",
            "message": (
                "Set CAUSALGUARD_MQTT_HOST=127.0.0.1 and "
                "CAUSALGUARD_MQTT_PORT=1884 for this test."
            ),
        })
        return 2

    try:
        port = int(port_text)
    except ValueError:
        _emit({"type": "configuration", "status": "FAILED", "message": "Invalid MQTT port."})
        return 2

    # Running a script by path puts tools/ first on sys.path. Add the project
    # root so imports resolve exactly as they do for the application.
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))

    # Import only after validating the test endpoint: mqtt_manager reads these
    # environment variables when its module is imported.
    from app.mqtt_manager import MQTTAlertWorker, MQTTManager

    manager = MQTTManager()
    worker = None
    worker_results: dict[str, dict] = {}
    result_events: dict[str, threading.Event] = {}
    result_lock = threading.Lock()
    overall_ok = False

    try:
        started = manager.start()
        connected_deadline = time.monotonic() + CONNECT_TIMEOUT_SECONDS
        while started and not manager.is_broker_connected() and time.monotonic() < connected_deadline:
            time.sleep(0.05)

        connected = bool(started and manager.is_broker_connected())
        _emit({
            "type": "connection",
            "status": "CONNECTED" if connected else "FAILED",
            "host": host,
            "port": port,
            "manager_started": bool(started),
            "error": None if connected else manager.last_error,
        })
        if not connected:
            return 1

        video_id = hashlib.sha256(b"CAUSALGUARD local MQTT test").hexdigest()
        alerts = [
            {
                "video_id": video_id,
                "interaction_id": f"{video_id}-P101-V202",
                "episode_id": f"{video_id}-P101-V202-E00001000",
                "risk_level": "HIGH",
                "risk_score": 0.91,
                "source": "local-mqtt-test",
                "t_cpa": 0.8,
                "d_cpa": 12.0,
            },
            {
                "video_id": video_id,
                "interaction_id": f"{video_id}-P101-V202",
                "episode_id": f"{video_id}-P101-V202-E00002000",
                "risk_level": "MEDIUM",
                "risk_score": 0.58,
                "source": "local-mqtt-test",
                "t_cpa": 1.8,
                "d_cpa": 34.0,
            },
        ]

        # Use the existing asynchronous queue implementation with local status
        # callbacks. MQTTManager.enqueue_alert's production callbacks persist
        # delivery rows, so they are intentionally not invoked by this runner.
        for alert in alerts:
            result_events[alert["episode_id"]] = threading.Event()

        def publish(alert: dict, timeout: float) -> bool:
            return manager.publish_alert(
                event_id=alert["episode_id"],
                interaction_id=alert["interaction_id"],
                episode_id=alert["episode_id"],
                risk_level=alert["risk_level"],
                risk_score=alert["risk_score"],
                source=alert["source"],
                t_cpa=alert.get("t_cpa"),
                d_cpa=alert.get("d_cpa"),
                timeout=timeout,
            )

        def record_result(alert: dict, status: str, error: str | None) -> None:
            with result_lock:
                worker_results[alert["episode_id"]] = {
                    "status": status,
                    "broker_qos1_acknowledged": status == "PUBLISHED",
                    "error": error,
                }
                result_events[alert["episode_id"]].set()

        worker = MQTTAlertWorker(
            publish=publish,
            record_attempt=lambda _alert: None,
            record_result=record_result,
            queue_size=2,
            max_attempts=1,
            acknowledgement_timeout=PUBLISH_TIMEOUT_SECONDS,
        )
        worker.start()

        queue_timings_ms = []
        submitted = []
        for alert in alerts:
            started_at = time.perf_counter()
            accepted = worker.submit(alert)
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            queue_timings_ms.append(elapsed_ms)
            submitted.append(accepted)
            _emit({
                "type": "queue_submission",
                "episode_id": alert["episode_id"],
                "accepted": accepted,
                "caller_wait_ms": round(elapsed_ms, 3),
            })

        results_ready = all(
            event.wait(PUBLISH_TIMEOUT_SECONDS + 2.0)
            for event in result_events.values()
        )
        all_acknowledged = results_ready and all(
            worker_results.get(alert["episode_id"], {}).get("broker_qos1_acknowledged", False)
            for alert in alerts
        )

        for alert in alerts:
            result = worker_results.get(alert["episode_id"], {})
            _emit({
                "type": "publication",
                "risk_level": alert["risk_level"],
                "interaction_id": alert["interaction_id"],
                "episode_id": alert["episode_id"],
                "publish_status": result.get("status", "NO_RESULT"),
                "broker_qos1_acknowledgement": (
                    "ACKNOWLEDGED" if result.get("broker_qos1_acknowledged")
                    else "NOT_CONFIRMED"
                ),
                "physical_device_acknowledgement": "NOT_OBSERVED",
                "error": result.get("error"),
            })

        queue_nonblocking = all(submitted) and all(elapsed < 100.0 for elapsed in queue_timings_ms)
        _emit({
            "type": "queue_summary",
            "status": "NON_BLOCKING" if queue_nonblocking else "FAILED",
            "maximum_submission_ms": round(max(queue_timings_ms, default=0.0), 3),
            "ordering": "HIGH submitted before MEDIUM; queue is FIFO",
        })
        overall_ok = all_acknowledged and queue_nonblocking
        return 0 if overall_ok else 1
    finally:
        if worker is not None:
            worker.stop(timeout=CONNECT_TIMEOUT_SECONDS)
        stopped = manager.stop()
        _emit({
            "type": "disconnect",
            "status": "DISCONNECTED" if stopped else "SHUTDOWN_INCOMPLETE",
            "broker_receipt_or_device_execution_implied": False,
        })


if __name__ == "__main__":
    raise SystemExit(main())
