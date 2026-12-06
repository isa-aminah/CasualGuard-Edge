"""Software-only MQTT subscriber for exercising CausalGuard alert delivery.

This program acts as an MQTT subscriber, not as a physical ESP32. It reports
that an alert reached this software process. It does not send or imply a
physical-device acknowledgement.

Run with::

    python tools/esp32_simulator.py --host 127.0.0.1 --port 1883
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Callable

import paho.mqtt.client as mqtt


DEFAULT_ALERT_TOPIC = "causalguard/alerts"


class ESP32SoftwareSimulator:
    """Observe published alerts and report software receipt only."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 1883,
        topic: str = DEFAULT_ALERT_TOPIC,
        *,
        client=None,
        output: Callable[[str], None] = print,
    ) -> None:
        if not host or not 1 <= int(port) <= 65535:
            raise ValueError("A broker host and valid TCP port are required.")
        self.host = host
        self.port = int(port)
        self.topic = topic
        self.output = output
        self.client = client or mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id="causalguard_software_simulator",
        )
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    def start(self) -> None:
        """Connect to the configured software broker and subscribe to alerts."""
        self.client.connect(self.host, self.port, keepalive=60)
        self.client.loop_start()

    def stop(self) -> None:
        """Stop the MQTT loop and close the broker connection."""
        try:
            self.client.loop_stop()
        finally:
            self.client.disconnect()

    def _on_connect(self, client, _userdata, _flags, reason_code, _properties):
        if reason_code.is_failure:
            self.output(json.dumps({
                "type": "simulator_connection",
                "status": "FAILED",
                "error": str(reason_code),
            }, sort_keys=True))
            return
        client.subscribe(self.topic, qos=1)
        self.output(json.dumps({
            "type": "simulator_connection",
            "status": "CONNECTED",
            "topic": self.topic,
        }, sort_keys=True))

    def _on_disconnect(self, _client, _userdata, _flags, reason_code, _properties):
        if getattr(reason_code, "is_failure", False):
            self.output(json.dumps({
                "type": "simulator_connection",
                "status": "DISCONNECTED",
                "error": str(reason_code),
            }, sort_keys=True))

    def _on_message(self, _client, _userdata, message) -> None:
        if message.topic != self.topic:
            return
        try:
            payload = json.loads(message.payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self.output(json.dumps({
                "type": "simulator_alert",
                "status": "INVALID_PAYLOAD",
                "error": str(exc),
                "physical_device_acknowledged": False,
            }, sort_keys=True))
            return

        self.output(json.dumps({
            "type": "simulator_alert",
            "software_receipt": "RECEIVED_BY_SIMULATOR",
            "interaction_id": payload.get("interaction_id"),
            "episode_id": payload.get("episode_id"),
            "payload_acknowledgement_scope": payload.get("delivery_acknowledgement"),
            "actual_broker_acknowledgement_observed": False,
            "physical_device_acknowledgement_observed": False,
        }, sort_keys=True))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="software MQTT broker host")
    parser.add_argument("--port", type=int, default=1883, help="software MQTT broker port")
    parser.add_argument("--topic", default=DEFAULT_ALERT_TOPIC, help="alert topic to subscribe to")
    args = parser.parse_args(argv)
    simulator = ESP32SoftwareSimulator(args.host, args.port, args.topic)
    try:
        simulator.start()
        print(
            f"Software simulator listening on {args.host}:{args.port} "
            f"for {args.topic}; physical device acknowledgement is not simulated.",
            file=sys.stderr,
        )
        while True:
            # The Paho network loop runs in its own thread.
            import threading

            threading.Event().wait(1.0)
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        print(f"Could not connect to the software MQTT broker: {exc}", file=sys.stderr)
        return 2
    finally:
        try:
            simulator.stop()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
