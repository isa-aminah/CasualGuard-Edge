import json
import threading
import time
import unittest

from app.mqtt_manager import MQTTAlertWorker, MQTTManager
from tools.esp32_simulator import ESP32SoftwareSimulator


def alert():
    return {
        "video_id": "a" * 64,
        "interaction_id": f"{'a' * 64}-P1-V2",
        "episode_id": f"{'a' * 64}-P1-V2-E00000010",
        "risk_level": "HIGH",
        "risk_score": 0.8,
        "source": "video:test",
        "t_cpa": 0.5,
        "d_cpa": 4.0,
    }


class MQTTAlertWorkerTests(unittest.TestCase):
    def test_queue_submission_returns_while_broker_publish_is_blocked(self):
        publish_entered = threading.Event()
        release_publish = threading.Event()
        completed = threading.Event()
        results = []

        def publish(_alert, _timeout):
            publish_entered.set()
            release_publish.wait(2.0)
            return True

        def record_result(_alert, status, _error):
            results.append(status)
            if len(results) == 2:
                completed.set()

        worker = MQTTAlertWorker(
            publish=publish,
            record_attempt=lambda _alert: None,
            record_result=record_result,
            queue_size=2,
            max_attempts=1,
        )
        worker.start()
        self.assertTrue(worker.submit(alert()))
        self.assertTrue(publish_entered.wait(1.0))

        started = time.perf_counter()
        self.assertTrue(worker.submit(alert()))
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 0.1)
        self.assertFalse(completed.is_set())

        release_publish.set()
        self.assertTrue(completed.wait(2.0))
        self.assertTrue(worker.stop())

    def test_failed_publish_is_retried_and_updates_one_final_result(self):
        attempts = []
        results = []
        completed = threading.Event()

        def publish(task, _timeout):
            attempts.append(task["episode_id"])
            if len(attempts) == 1:
                task["last_error"] = "temporary broker outage"
                return False
            return True

        def record_result(_task, status, error):
            results.append((status, error))
            completed.set()

        worker = MQTTAlertWorker(
            publish,
            record_attempt=lambda _task: None,
            record_result=record_result,
            max_attempts=3,
            retry_delays=(0,),
        )
        worker.start()
        self.assertTrue(worker.submit(alert()))
        self.assertTrue(completed.wait(2.0))
        self.assertEqual(len(attempts), 2)
        self.assertEqual(results, [("PUBLISHED", None)])
        self.assertTrue(worker.stop())

    def test_failed_after_retry_limit_is_recorded(self):
        attempts = []
        results = []
        completed = threading.Event()

        def publish(task, _timeout):
            attempts.append(task["episode_id"])
            task["last_error"] = "broker unavailable"
            return False

        worker = MQTTAlertWorker(
            publish,
            record_attempt=lambda _task: None,
            record_result=lambda _task, status, error: (
                results.append((status, error)), completed.set()
            ),
            max_attempts=3,
            retry_delays=(0, 0),
        )
        worker.start()
        worker.submit(alert())
        self.assertTrue(completed.wait(2.0))
        self.assertEqual(len(attempts), 3)
        self.assertEqual(results, [("FAILED", "broker unavailable")])
        self.assertTrue(worker.stop())

    def test_failed_delivery_can_be_retried_after_broker_recovery_once(self):
        broker = {"available": False}
        attempts = []
        delivery_by_episode = {}
        finished = threading.Event()

        def publish(task, _timeout):
            attempts.append(task["episode_id"])
            if not broker["available"]:
                task["last_error"] = "software broker unavailable"
                return False
            return True

        def record_result(task, status, _error):
            # Mirrors the database uniqueness key (video_id, episode_id).
            delivery_by_episode[task["episode_id"]] = status
            finished.set()

        worker = MQTTAlertWorker(
            publish,
            record_attempt=lambda _task: None,
            record_result=record_result,
            max_attempts=2,
            retry_delays=(0,),
        )
        task = alert()
        worker.start()
        try:
            delivery_by_episode[task["episode_id"]] = "PENDING"
            self.assertTrue(worker.submit(task))
            self.assertTrue(finished.wait(2.0))
            self.assertEqual(delivery_by_episode[task["episode_id"]], "FAILED")

            broker["available"] = True
            finished.clear()
            delivery_by_episode[task["episode_id"]] = "PENDING"
            self.assertTrue(worker.submit(task))
            self.assertTrue(finished.wait(2.0))
            self.assertEqual(delivery_by_episode[task["episode_id"]], "PUBLISHED")
        finally:
            self.assertTrue(worker.stop())

        self.assertEqual(attempts, [task["episode_id"]] * 3)
        self.assertEqual(len(delivery_by_episode), 1)

    def test_start_is_idempotent_and_stop_can_be_repeated(self):
        worker = MQTTAlertWorker(
            lambda _task, _timeout: True,
            lambda _task: None,
            lambda *_args: None,
        )
        self.assertTrue(worker.start())
        first_thread = worker._thread
        self.assertTrue(worker.start())
        self.assertIs(worker._thread, first_thread)
        self.assertTrue(worker.stop())
        self.assertTrue(worker.stop())
        self.assertTrue(worker.start())
        self.assertIsNot(worker._thread, first_thread)
        self.assertTrue(worker.stop())

    def test_payload_distinguishes_pair_episode_and_broker_ack(self):
        class PublishInfo:
            rc = 0

            @staticmethod
            def wait_for_publish(timeout):
                return None

            @staticmethod
            def is_published():
                return True

        class FakeClient:
            payload = None

            def publish(self, _topic, payload, qos, retain):
                self.payload = json.loads(payload)
                return PublishInfo()

        manager = MQTTManager()
        manager.connected = True
        manager.client = FakeClient()
        task = alert()
        self.assertTrue(manager.publish_alert(
            event_id=task["episode_id"],
            interaction_id=task["interaction_id"],
            episode_id=task["episode_id"],
            risk_level=task["risk_level"],
            risk_score=task["risk_score"],
            source=task["source"],
        ))
        self.assertEqual(manager.client.payload["interaction_id"], task["interaction_id"])
        self.assertEqual(manager.client.payload["episode_id"], task["episode_id"])
        self.assertEqual(manager.client.payload["delivery_acknowledgement"], "BROKER_QOS1_ONLY")

    def test_software_simulator_reports_receipt_without_device_ack(self):
        class FakeClient:
            def __init__(self):
                self.subscriptions = []
                self.on_connect = None
                self.on_disconnect = None
                self.on_message = None

            def subscribe(self, topic, qos):
                self.subscriptions.append((topic, qos))

        output = []
        client = FakeClient()
        simulator = ESP32SoftwareSimulator(client=client, output=output.append)
        class Success:
            is_failure = False

        simulator._on_connect(client, None, None, Success(), None)
        simulator._on_message(
            client,
            None,
            type("Message", (), {
                "topic": "causalguard/alerts",
                "payload": json.dumps({
                    "interaction_id": alert()["interaction_id"],
                    "episode_id": alert()["episode_id"],
                    "delivery_acknowledgement": "BROKER_QOS1_ONLY",
                }).encode("utf-8"),
            })(),
        )

        self.assertEqual(client.subscriptions, [("causalguard/alerts", 1)])
        receipt = json.loads(output[-1])
        self.assertEqual(receipt["software_receipt"], "RECEIVED_BY_SIMULATOR")
        self.assertEqual(receipt["interaction_id"], alert()["interaction_id"])
        self.assertEqual(receipt["episode_id"], alert()["episode_id"])
        self.assertEqual(
            receipt["payload_acknowledgement_scope"], "BROKER_QOS1_ONLY"
        )
        self.assertFalse(receipt["actual_broker_acknowledgement_observed"])
        self.assertFalse(receipt["physical_device_acknowledgement_observed"])


if __name__ == "__main__":
    unittest.main()
