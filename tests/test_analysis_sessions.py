import threading
import time
import unittest

from app.analysis_sessions import AnalysisSessionHeartbeat


class AnalysisSessionHeartbeatTests(unittest.TestCase):
    def test_submit_returns_while_database_writer_is_blocked(self):
        entered = threading.Event()
        release = threading.Event()

        def blocked_writer(*_args):
            entered.set()
            release.wait(2)

        heartbeat = AnalysisSessionHeartbeat(
            "session", write_progress=blocked_writer, interval_seconds=.01
        )
        try:
            heartbeat.submit(1, .04)
            self.assertTrue(entered.wait(1))
            started = time.perf_counter()
            heartbeat.submit(2, .08)
            elapsed = time.perf_counter() - started
            self.assertLess(elapsed, .05)
        finally:
            release.set()
            self.assertTrue(heartbeat.stop())

    def test_stop_flushes_latest_progress(self):
        writes = []
        heartbeat = AnalysisSessionHeartbeat(
            "session", write_progress=lambda *args: writes.append(args),
            interval_seconds=10,
        )
        heartbeat.submit(4, .16)
        self.assertTrue(heartbeat.stop())
        self.assertIn(("session", 4, .16), writes)


if __name__ == "__main__":
    unittest.main()
