
"""CAUSALGUARD-EDGE MQTT communication manager."""

import json
import os
import threading
import time
from datetime import datetime, timezone

import paho.mqtt.client as mqtt


MQTT_HOST = os.getenv("CAUSALGUARD_MQTT_HOST", "127.0.0.1")
MQTT_PORT = int(os.getenv("CAUSALGUARD_MQTT_PORT", "1883"))

ALERT_TOPIC = "causalguard/alerts"
STATUS_TOPIC = "causalguard/device/status"
CONTROL_TOPIC = "causalguard/device/control"

HEARTBEAT_TIMEOUT = 15

RISK_LEVELS = {"SAFE", "MEDIUM", "HIGH"}


class MQTTManager:
    """Thread-safe MQTT manager for the CAUSALGUARD dashboard."""

    def __init__(self):
        self.client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id="causalguard_dashboard",
        )

        self.lock = threading.RLock()
        self.connected = False
        self.device_status = "unknown"
        self.device_last_seen = None
        self.device_info = {}
        self.last_error = None

        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    def start(self):
        """Start the MQTT connection in the background."""
        try:
            self.client.connect_async(MQTT_HOST, MQTT_PORT, 60)
            self.client.loop_start()
            return True
        except Exception as exc:
            self.last_error = str(exc)
            return False

    def stop(self):
        """Stop the MQTT client."""
        self.client.loop_stop()
        self.client.disconnect()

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
    ):
        """Publish an alert and wait for MQTT QoS 1 broker acknowledgement."""

        level = str(risk_level).upper()

        if level not in {"MEDIUM", "HIGH"}:
            raise ValueError(f"Unsupported hardware alert level: {level}")

        payload = {
            "event_id": str(event_id),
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
