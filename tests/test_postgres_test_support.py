"""Non-database tests for test-only PostgreSQL configuration safety."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import video_library_postgres
import postgres_test_support as support
from test_video_library import PostgreSQLTestCase


class PostgreSQLTestConfigurationSafetyTests(unittest.TestCase):
    def test_missing_test_configuration_skips_before_any_connection(self):
        env = {
            "CAUSALGUARD_DATABASE_URL": "postgresql://application.invalid/production",
            "CAUSALGUARD_PGHOST": "application.invalid",
            "CAUSALGUARD_PGDATABASE": "production",
            "CAUSALGUARD_PGUSER": "application-user",
            "CAUSALGUARD_PGPASSWORD": "not-a-real-secret",
        }
        with patch.object(video_library_postgres, "_postgres_settings", side_effect=AssertionError), \
             patch.object(support.psycopg, "connect") as connect:
            with self.assertRaisesRegex(unittest.SkipTest, "CAUSALGUARD_TEST_PG=1"):
                support.get_test_pg_settings(env)
            connect.assert_not_called()

    def test_fixture_requires_flag_and_dedicated_settings_before_connecting(self):
        with patch.dict("os.environ", {"CAUSALGUARD_TEST_PG": "1"}, clear=True), \
             patch.object(video_library_postgres, "_postgres_settings", side_effect=AssertionError), \
             patch.object(support.psycopg, "connect") as connect:
            with self.assertRaisesRegex(unittest.SkipTest, "CAUSALGUARD_TEST_DATABASE_URL"):
                PostgreSQLTestCase.setUpClass()
            connect.assert_not_called()

    def test_complete_dedicated_settings_without_flag_still_skip(self):
        env = {
            "CAUSALGUARD_TEST_PGHOST": "test-db.invalid",
            "CAUSALGUARD_TEST_PGPORT": "55432",
            "CAUSALGUARD_TEST_PGDATABASE": "causalguard_disposable_test",
            "CAUSALGUARD_TEST_PGUSER": "test-user",
            "CAUSALGUARD_TEST_PGPASSWORD": "test-only-value",
        }
        with self.assertRaisesRegex(unittest.SkipTest, "CAUSALGUARD_TEST_PG=1"):
            support.get_test_pg_settings(env)

    def test_application_environment_and_streamlit_secrets_are_not_consulted(self):
        env = {
            "CAUSALGUARD_TEST_PG": "1",
            "CAUSALGUARD_TEST_PGHOST": "test-db.invalid",
            "CAUSALGUARD_TEST_PGPORT": "55432",
            "CAUSALGUARD_TEST_PGDATABASE": "causalguard_disposable_test",
            "CAUSALGUARD_TEST_PGUSER": "test-user",
            "CAUSALGUARD_TEST_PGPASSWORD": "test-only-value",
            "CAUSALGUARD_DATABASE_URL": "postgresql://application.invalid/production",
            "CAUSALGUARD_PGHOST": "application.invalid",
            "CAUSALGUARD_PGDATABASE": "production",
            "CAUSALGUARD_PGUSER": "application-user",
            "CAUSALGUARD_PGPASSWORD": "application-only-value",
        }
        fake_streamlit = MagicMock()
        fake_streamlit.secrets = {"postgres": {"dbname": "production"}}
        with patch.dict("sys.modules", {"streamlit": fake_streamlit}), \
             patch.object(video_library_postgres, "_postgres_settings", side_effect=AssertionError):
            settings = support.get_test_pg_settings(env)
        self.assertEqual(settings["host"], "test-db.invalid")
        self.assertEqual(settings["dbname"], "causalguard_disposable_test")
        self.assertEqual(settings["user"], "test-user")
        self.assertEqual(settings["password"], "test-only-value")
        self.assertNotIn("conninfo", settings)
        fake_streamlit.assert_not_called()

    def test_test_flag_without_a_disposable_database_name_skips(self):
        env = {
            "CAUSALGUARD_TEST_PG": "1",
            "CAUSALGUARD_TEST_DATABASE_URL": "postgresql://test-user@localhost/causalguard",
        }
        with self.assertRaisesRegex(unittest.SkipTest, "database name must include"):
            support.get_test_pg_settings(env)

    def test_valid_test_url_is_used_verbatim_without_application_settings(self):
        url = "postgresql://test-user:test-password@localhost/causalguard_test_db"
        env = {"CAUSALGUARD_TEST_PG": "1", "CAUSALGUARD_TEST_DATABASE_URL": url}
        with patch.object(video_library_postgres, "_postgres_settings", side_effect=AssertionError):
            settings = support.get_test_pg_settings(env)
        self.assertEqual(settings, {"conninfo": url, "connect_timeout": 5})

    def test_causalguard_integration_settings_require_the_approved_database_name(self):
        env = {
            "CAUSALGUARD_TEST_PG": "1",
            "CAUSALGUARD_TEST_PGHOST": "localhost",
            "CAUSALGUARD_TEST_PGPORT": "5432",
            "CAUSALGUARD_TEST_PGDATABASE": "causalguard_test_disposable",
            "CAUSALGUARD_TEST_PGUSER": "postgres",
            "CAUSALGUARD_TEST_PGPASSWORD": "test-only-value",
        }
        settings = support.get_causalguard_disposable_settings(env)
        self.assertEqual(settings["dbname"], "causalguard_test_disposable")
        with self.assertRaisesRegex(unittest.SkipTest, "require the dedicated database"):
            support.get_causalguard_disposable_settings({
                **env, "CAUSALGUARD_TEST_PGDATABASE": "causalguard_other_test"
            })

    def test_schema_cleanup_rejects_names_outside_the_test_namespace(self):
        settings = {"conninfo": "postgresql://localhost/causalguard_test_db"}
        with patch.object(support.psycopg, "connect") as connect:
            with self.assertRaisesRegex(ValueError, "outside the disposable test namespace"):
                support.drop_test_schema(settings, "public")
            connect.assert_not_called()

    def test_schema_cleanup_targets_only_the_generated_schema_identifier(self):
        schema_name = "causalguard_test_" + "a" * 32
        test_conninfo = "postgresql://localhost/causalguard_test_db"
        fake_connection = MagicMock()
        fake_context = MagicMock()
        fake_context.__enter__.return_value = fake_connection
        with patch.object(support.psycopg, "connect", return_value=fake_context) as connect:
            support.drop_test_schema({"conninfo": test_conninfo}, schema_name)
        connect.assert_called_once_with(conninfo=test_conninfo)
        statement = fake_connection.execute.call_args.args[0]
        self.assertEqual(statement._obj[0]._obj, "DROP SCHEMA ")
        self.assertEqual(statement._obj[1]._obj, (schema_name,))
        self.assertEqual(statement._obj[2]._obj, " CASCADE")


if __name__ == "__main__":
    unittest.main()
