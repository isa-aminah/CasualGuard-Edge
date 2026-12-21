
"""CAUSALGUARD-EDGE MQTT communication manager."""

import json
import os
import atexit
import queue
import threading
import time
from datetime import datetime, timezone

import paho.mqtt.client as mqtt
import streamlit as st


def get_mqtt_settings():
    try:
        config = st.secrets.get("mqtt", {})
    except Exception:
        config = {}

    host = config.get("host") or os.getenv(
        "CAUSALGUARD_MQTT_HOST", "127.0.0.1"
    )
    port = int(config.get("port") or os.getenv(
        "CAUSALGUARD_MQTT_PORT", "1883"
    ))
    username = config.get("username") or os.getenv(
        "CAUSALGUARD_MQTT_USERNAME"
    )
    password = config.get("password") or os.getenv(
        "CAUSALGUARD_MQTT_PASSWORD"
    )

    return host, port, username, password


MQTT_HOST, MQTT_PORT, MQTT_USERNAME, MQTT_PASSWORD = get_mqtt_settings()

ALERT_TOPIC = "causalguard/alerts"
STATUS_TOPIC = "causalguard/device/status"
CONTROL_TOPIC = "causalguard/device/control"

HEARTBEAT_TIMEOUT = 15

RISK_LEVELS = {"SAFE", "LOW", "MEDIUM", "HIGH"}


class MQTTAlertWorker:
    """Bounded single-consumer queue that publishes alerts off the UI thread."""

    def __init__(
        self,
        publish,
        record_attempt,
        record_result,
        queue_size=64,
        max_attempts=3,
        acknowledgement_timeout=2.0,
        retry_delays=(0.1, 0.3),
    ):
        if queue_size < 1 or max_attempts < 1 or acknowledgement_timeout <= 0:
            raise ValueError("MQTT worker limits must be positive.")
        self._queue = queue.Queue(maxsize=queue_size)
        self._publish = publish
        self._record_attempt = record_attempt
        self._record_result = record_result
        self.max_attempts = max_attempts
        self.acknowledgement_timeout = acknowledgement_timeout
        self.retry_delays = tuple(retry_delays)
        self._lock = threading.Lock()
        self._thread = None
        self._accepting = False
        self._stopping = threading.Event()

    def start(self):
        """Start once; repeated Streamlit reruns reuse the live worker."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self._accepting
            self._stopping.clear()
            self._accepting = True
            self._thread = threading.Thread(
                target=self._run,
                name="causalguard-mqtt-alert-worker",
                daemon=True,
            )
            self._thread.start()
            return True

    def submit(self, alert):
        """Enqueue without waiting for broker activity or acknowledgements."""
        with self._lock:
            if not self._accepting:
                return False
            try:
                self._queue.put_nowait(dict(alert))
            except queue.Full:
                return False
            return True

    def stop(self, timeout=5.0):
        """Stop accepting, drain queued work within a bound, and join once."""
        with self._lock:
            thread = self._thread
            if thread is None or not thread.is_alive():
                self._accepting = False
                return True
            self._accepting = False
            self._stopping.set()
        thread.join(timeout=max(0.0, timeout))
        return not thread.is_alive()

    def _run(self):
        while True:
            try:
                alert = self._queue.get(timeout=0.2)
            except queue.Empty:
                if self._stopping.is_set():
                    return
                continue
            try:
                self._process(alert)
            finally:
                self._queue.task_done()

    def _process(self, alert):
        last_error = "MQTT publish failed without a diagnostic."
        for attempt in range(self.max_attempts):
            if self._stopping.is_set():
                last_error = "MQTT worker stopped before delivery completed."
                break
            try:
                self._record_attempt(alert)
            except Exception as exc:
                last_error = str(exc)
                break

            try:
                acknowledged = self._publish(alert, self.acknowledgement_timeout)
            except Exception as exc:
                acknowledged = False
                last_error = str(exc)
            else:
                last_error = alert.get("last_error") or "MQTT broker did not acknowledge publication."

            if acknowledged:
                # Do not immediately republish if persisting the broker ACK fails.
                try:
                    self._record_result(alert, "PUBLISHED", None)
                except Exception:
                    pass
                return

            if attempt + 1 < self.max_attempts and not self._stopping.is_set():
                delay = self.retry_delays[min(attempt, len(self.retry_delays) - 1)] if self.retry_delays else 0
                self._stopping.wait(max(0.0, delay))
                if self._stopping.is_set():
                    break

        try:
            self._record_result(alert, "FAILED", last_error)
        except Exception:
            # The database's stale PENDING lease remains retryable after restart.
            pass


class MQTTManager:
    """Thread-safe MQTT manager for the CAUSALGUARD dashboard."""

    def __init__(self):
        self.client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id="causalguard_dashboard",
        )
        if MQTT_USERNAME and MQTT_PASSWORD:
            self.client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD)

        if MQTT_PORT == 8883:
            self.client.tls_set()

        self.lock = threading.RLock()
        self.connected = False
        self.device_status = "unknown"
        self.device_last_seen = None
        self.device_info = {}
        self.last_error = None
        self._start_lock = threading.Lock()
        self._started = False
        self._shutdown_registered = False
        self.alert_worker = MQTTAlertWorker(
            publish=self._publish_queued_alert,
            record_attempt=self._record_queued_attempt,
            record_result=self._record_queued_result,
        )

        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    def start(self):
        """Start MQTT transport and alert worker once across app reruns."""
        with self._start_lock:
            if self._started:
                return True
            try:
                self.client.connect_async(MQTT_HOST, MQTT_PORT, 60)
                self.client.loop_start()
                self.alert_worker.start()
                self._started = True
                if not self._shutdown_registered:
                    atexit.register(self.stop)
                    self._shutdown_registered = True
                return True
            except Exception as exc:
                self.last_error = str(exc)
                return False

    def stop(self):
        """Drain queued alerts and stop the client safely at process shutdown."""
        if not self.alert_worker.stop(timeout=5.0):
            self.last_error = "MQTT alert worker did not stop within the shutdown timeout."
            return False
        try:
            self.client.loop_stop()
            self.client.disconnect()
        finally:
            with self._start_lock:
                self._started = False
        return True

    def enqueue_alert(self, alert):
        """Submit an alert using the delivery ID created by the caller."""
        alert = dict(alert)

        required_fields = {
            "event_id",
            "video_id",
            "interaction_id",
            "episode_id",
            "risk_level",
            "risk_score",
            "source",
        }

        if not required_fields.issubset(alert):
            raise ValueError("MQTT alert is missing required fields.")

        alert["event_id"] = str(alert["event_id"])

        return self.alert_worker.submit(alert)

    def _publish_queued_alert(self, alert, timeout):
        sent = self.publish_alert(
            event_id=alert["event_id"],
            interaction_id=alert["interaction_id"],
            episode_id=alert["episode_id"],
            risk_level=alert["risk_level"],
            risk_score=alert["risk_score"],
            source=alert["source"],
            t_cpa=alert.get("t_cpa"),
            d_cpa=alert.get("d_cpa"),
            timeout=timeout,
        )

        alert["last_error"] = self.last_error
        return sent

    @staticmethod
    def _record_queued_attempt(alert):
        from video_library import record_mqtt_delivery_attempt

        record_mqtt_delivery_attempt(
            alert["video_id"],
            alert["event_id"],
        )

    @staticmethod
    def _record_queued_result(alert, status, error):
        from video_library import record_mqtt_delivery

        record_mqtt_delivery(
            alert["video_id"],
            alert["event_id"],
            alert["risk_level"],
            status,
            interaction_id=alert["interaction_id"],
            episode_id=alert["episode_id"],
            last_error=error,
        )

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            self.connected = False
            self.last_error = str(reason_code)
            return

        self.connected = True
        self.last_error = None
        client.subscribe(STATUS_TOPIC, qos=1)

    def _on_disconnect(
        self, client, userdata, disconnect_flags, reason_code, properties
    ):
        self.connected = False

    def _on_message(self, client, userdata, message):
        if message.topic != STATUS_TOPIC:
            return

        try:
            payload = json.loads(message.payload.decode("utf-8"))

            with self.lock:
                self.device_info = payload
                self.device_last_seen = time.time()
                self.device_status = payload.get("status", "unknown").lower()

        except (ValueError, UnicodeDecodeError):
            self.last_error = "Invalid device status message"

    def is_broker_connected(self):
        return self.connected

    def is_device_online(self):
        """Require a recent heartbeat/status message."""
        with self.lock:
            if self.device_status != "online":
                return False

            if self.device_last_seen is None:
                return False

            return (time.time() - self.device_last_seen) <= HEARTBEAT_TIMEOUT

    def get_device_status(self):
        with self.lock:
            return {
                "broker_connected": self.connected,
                "device_online": self.is_device_online(),
                "device_status": self.device_status,
                "last_seen": self.device_last_seen,
                "device_info": dict(self.device_info),
                "error": self.last_error,
            }


    def publish_alert(
        self,
        event_id,
        risk_level,
        risk_score,
        source,
        t_cpa=None,
        d_cpa=None,
        timeout=5.0,
        interaction_id=None,
        episode_id=None,
    ):
        """Publish and await only broker QoS 1 acknowledgement, never device receipt."""

        level = str(risk_level).upper()

        if level not in {"SAFE", "LOW", "MEDIUM", "HIGH"}:
            raise ValueError(f"Unsupported hardware alert level: {level}")

        payload = {
            "event_id": str(event_id),
            "interaction_id": str(interaction_id or event_id),
            "episode_id": str(episode_id or event_id),
            "delivery_acknowledgement": "BROKER_QOS1_ONLY",
            "risk_level": level,
            "risk_score": float(risk_score),
            "source": str(source),
            "t_cpa": t_cpa,
            "d_cpa": d_cpa,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        if not self.connected:
            self.last_error = "MQTT broker is disconnected"
            return False

        try:
            result = self.client.publish(
                ALERT_TOPIC,
                json.dumps(payload),
                qos=1,
                retain=False,
            )

            if result.rc != mqtt.MQTT_ERR_SUCCESS:
                self.last_error = f"MQTT publish failed: {result.rc}"
                return False

            result.wait_for_publish(timeout=timeout)

            if not result.is_published():
                self.last_error = "MQTT broker acknowledgement timed out"
                return False

            self.last_error = None
            return True

        except (ValueError, RuntimeError, OSError) as exc:
            self.last_error = str(exc)
            return False

    def publish_control(self, command):
        """Send a control command to the ESP32."""
        if not self.connected:
            return False

        result = self.client.publish(
            CONTROL_TOPIC,
            json.dumps({"command": str(command)}),
            qos=1,
        )

        return result.rc == mqtt.MQTT_ERR_SUCCESS
