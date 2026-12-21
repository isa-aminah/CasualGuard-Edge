from __future__ import annotations

from contextlib import contextmanager
import os
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import psycopg
from psycopg_pool import PoolClosed, PoolTimeout

import video_library_postgres as repository


class FakeConnection:
    def __init__(self):
        self.closed = False
        self.commits = 0
        self.rollbacks = 0

    def __enter__(self):
        return self

    def __exit__(self, exception_type, _exception, _traceback):
        if self.closed:
            return False
        if exception_type is None:
            self.commits += 1
        else:
            self.rollbacks += 1
        return False


class FakePool:
    def __init__(
        self,
        *,
        min_size=1,
        max_size=4,
        fail_open=False,
        **options,
    ):
        self.options = options
        self.min_size = min_size
        self.max_size = max_size
        self.fail_open = fail_open
        self.opened = False
        self.closed = False
        self.close_calls = 0
        self._condition = threading.Condition()
        self._connections = []
        self._available = []
        self._checked_out = set()
        self.max_checked_out = 0

    def open(self, *, wait, timeout):
        if self.fail_open:
            raise PoolTimeout("simulated pool startup timeout")
        self.opened = True
        with self._condition:
            while len(self._connections) < self.min_size:
                self._available.append(self._new_connection())
            self._condition.notify_all()

    def getconn(self, *, timeout):
        deadline = time.monotonic() + timeout
        with self._condition:
            while True:
                if self.closed:
                    raise PoolClosed("simulated pool is closed")
                if self._available:
                    connection = self._available.pop()
                elif len(self._connections) < self.max_size:
                    connection = self._new_connection()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise PoolTimeout("simulated pool acquisition timeout")
                    self._condition.wait(remaining)
                    continue
                self._checked_out.add(id(connection))
                self.max_checked_out = max(
                    self.max_checked_out,
                    len(self._checked_out),
                )
                return connection

    def putconn(self, connection):
        with self._condition:
            if id(connection) not in self._checked_out:
                raise AssertionError("connection was returned more than once")
            self._checked_out.remove(id(connection))
            if self.closed or connection.closed:
                connection.closed = True
                self._connections.remove(connection)
            else:
                self._available.append(connection)
            self._condition.notify_all()

    def close(self, *, timeout):
        self.close_calls += 1
        self.closed = True
        with self._condition:
            for connection in self._available:
                connection.closed = True
                self._connections.remove(connection)
            self._available.clear()
            self._condition.notify_all()

    def _new_connection(self):
        connection = FakeConnection()
        self._connections.append(connection)
        return connection


class PostgreSQLPoolTests(unittest.TestCase):
    def setUp(self):
        repository.close_database_pool()
        self.pools = []
        self.fail_next_open = False

        def pool_factory(**options):
            pool = FakePool(fail_open=self.fail_next_open, **options)
            self.fail_next_open = False
            self.pools.append(pool)
            return pool

        self.pool_factory_patch = patch.object(
            repository,
            "ConnectionPool",
            side_effect=pool_factory,
        )
        self.pool_factory_patch.start()

    def tearDown(self):
        repository.close_database_pool()
        self.pool_factory_patch.stop()

    @staticmethod
    def _settings(schema="public"):
        return {
            "conninfo": (
                "host=mock.invalid dbname=causalguard user=test "
                f"password=not-a-secret options='-c search_path={schema}'"
            ),
            "connect_timeout": 5,
        }

    @contextmanager
    def _configured(self, settings):
        with patch.object(
            repository,
            "_postgres_settings",
            return_value=settings,
        ):
            yield

    def test_connections_are_reused_with_bounded_pool_settings(self):
        with self._configured(self._settings()):
            for _ in range(2):
                with repository._connect():
                    pass

        self.assertEqual(len(self.pools), 1)
        pool = self.pools[0]
        self.assertIn("host=mock.invalid", pool.options["conninfo"])
        self.assertEqual(pool.min_size, 1)
        self.assertEqual(pool.max_size, 4)
        self.assertEqual(pool.options["timeout"], 5.0)
        self.assertEqual(pool.options["max_waiting"], 8)
        self.assertEqual(pool.options["kwargs"]["connect_timeout"], 5)
        self.assertIs(pool.options["kwargs"]["row_factory"], repository.dict_row)
        self.assertIs(pool.options["kwargs"]["cursor_factory"], repository._TimedCursor)
        self.assertIsNone(pool.options["kwargs"]["prepare_threshold"])
        self.assertEqual(pool._connections[0].commits, 2)

    def test_repository_transaction_commits_and_rolls_back(self):
        with self._configured(self._settings()):
            with repository._connect():
                pass

            with self.assertRaises(repository.VideoLibraryError):
                with repository._connect():
                    raise psycopg.OperationalError("simulated query error")

        connection = self.pools[0]._connections[0]
        self.assertEqual(connection.commits, 1)
        self.assertEqual(connection.rollbacks, 1)

    def test_configuration_changes_isolate_pools_and_close_idle_pool(self):
        settings_a = self._settings("test_schema_a")
        settings_b = self._settings("test_schema_b")
        settings_c = {
            **settings_b,
            "conninfo": settings_b["conninfo"].replace(
                "password=not-a-secret",
                "password=another-test-password",
            ),
        }
        with self._configured(settings_a):
            with repository._connect():
                pass
        with self._configured(settings_b):
            with repository._connect():
                pass
        with self._configured(settings_c):
            with repository._connect():
                pass

        self.assertEqual(len(self.pools), 3)
        self.assertTrue(self.pools[0].closed)
        self.assertTrue(self.pools[1].closed)
        self.assertFalse(self.pools[2].closed)
        self.assertNotEqual(
            self.pools[0].options["conninfo"],
            self.pools[1].options["conninfo"],
        )
        self.assertNotEqual(
            self.pools[1].options["conninfo"],
            self.pools[2].options["conninfo"],
        )

    def test_pool_manager_is_replaced_in_a_different_process(self):
        process_manager = repository._pool_manager()
        with patch.object(
            repository.os,
            "getpid",
            return_value=process_manager.process_id + 1,
        ):
            child_manager = repository._pool_manager()

        self.assertIsNot(child_manager, process_manager)
        self.assertNotEqual(child_manager.process_id, process_manager.process_id)
        repository._POOL_MANAGER = process_manager

    def test_configuration_change_defers_pool_close_until_active_lease_returns(self):
        settings_a = self._settings("test_schema_a")
        settings_b = self._settings("test_schema_b")
        with self._configured(settings_a):
            with repository._connect():
                entry = repository._pool_manager()._entries[
                    repository._configuration_fingerprint(settings_a)
                ]
                with self._configured(settings_b):
                    replacement = repository._pool_manager().acquire(
                        repository._configuration_fingerprint(settings_b),
                        settings_b,
                    )
                    self.assertFalse(self.pools[0].closed)
                    repository._pool_manager().release(replacement)

        self.assertTrue(self.pools[0].closed)
        self.assertEqual(entry.leases, 0)

    def test_failed_pool_startup_is_not_cached_and_recovers(self):
        self.fail_next_open = True
        settings = self._settings()
        with self._configured(settings):
            with self.assertRaises(repository.VideoLibraryError):
                with repository._connect():
                    pass
            with repository._connect():
                pass

        self.assertEqual(len(self.pools), 2)
        self.assertTrue(self.pools[0].closed)
        self.assertEqual(self.pools[1]._connections[0].commits, 1)

    def test_broken_connection_is_discarded_and_replaced(self):
        settings = self._settings()
        with self._configured(settings):
            with repository._connect() as connection:
                connection.closed = True
            with repository._connect() as replacement:
                self.assertIsNot(replacement, connection)

        self.assertEqual(len(self.pools), 1)
        self.assertEqual(len(self.pools[0]._connections), 1)
        self.assertFalse(self.pools[0]._connections[0].closed)

    def test_pool_lifecycle_closes_connections_on_shutdown(self):
        with self._configured(self._settings()):
            with repository._connect():
                pass

        repository.close_database_pool()

        self.assertTrue(self.pools[0].closed)
        self.assertEqual(self.pools[0].close_calls, 1)

    def test_concurrent_checkouts_never_share_a_live_connection(self):
        settings = self._settings()

        def work():
            with repository._connect():
                time.sleep(0.01)

        with self._configured(settings):
            with ThreadPoolExecutor(max_workers=12) as executor:
                list(executor.map(lambda _: work(), range(24)))

        pool = self.pools[0]
        self.assertEqual(len(self.pools), 1)
        self.assertLessEqual(pool.max_checked_out, 4)
        self.assertEqual(sum(conn.commits for conn in pool._connections), 24)
        self.assertEqual(pool._checked_out, set())

    def test_instrumentation_separates_pool_acquisition_physical_connect_and_queries(self):
        settings = self._settings()
        with (
            patch.dict(os.environ, {"CAUSALGUARD_PERFORMANCE": "1"}),
            self.assertLogs("causalguard.performance", level="INFO") as captured,
            self._configured(settings),
        ):
            with repository._connect():
                pass
            with patch.object(
                psycopg.Connection,
                "connect",
                return_value=FakeConnection(),
            ):
                repository._TimedConnection.connect("host=unused")
            self.assertEqual(
                repository._measure_query_call(
                    "db.query",
                    "SELECT sensitive_parameter",
                    lambda: "ok",
                ),
                "ok",
            )

        output = "\n".join(captured.output)
        self.assertIn("operation=db.pool.acquire", output)
        self.assertIn("operation=db.pool.open", output)
        self.assertIn("operation=db.physical_connect", output)
        self.assertIn("operation=db.query.select", output)
        self.assertNotIn("operation=db.connect", output)
        self.assertNotIn("sensitive_parameter", output)


if __name__ == "__main__":
    unittest.main()
