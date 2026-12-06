"""Safe, explicit connection and disposable-schema helpers for PG tests.

These helpers intentionally know nothing about application database settings
or Streamlit secrets. Test database names must contain a clear disposable
marker (``test``, ``testing``, ``disposable``, or ``sandbox``).
"""

from __future__ import annotations

import os
import re
import unittest
import uuid
from typing import Mapping

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict


_SAFE_SCHEMA_PATTERN = re.compile(r"^causalguard_(?:test|v006|v007)_[0-9a-f]{32}$")
_DISPOSABLE_DATABASE_PATTERN = re.compile(
    r"(?:^|[_-])(?:test|testing|disposable|sandbox)(?:[_-]|$)", re.IGNORECASE
)


def get_test_pg_settings(environ: Mapping[str, str] | None = None) -> dict:
    """Return explicit test-only connection settings, or skip safely.

    Never calls the application's ``_postgres_settings`` and never reads
    Streamlit secrets. The database name must itself identify a disposable
    target to guard against accidentally supplying a production URL.
    """
    env = os.environ if environ is None else environ
    if env.get("CAUSALGUARD_TEST_PG") != "1":
        raise unittest.SkipTest(
            "PostgreSQL integration tests require CAUSALGUARD_TEST_PG=1."
        )

    url = env.get("CAUSALGUARD_TEST_DATABASE_URL")
    if url:
        try:
            parsed = conninfo_to_dict(url)
        except Exception:
            raise unittest.SkipTest(
                "CAUSALGUARD_TEST_DATABASE_URL is not a valid PostgreSQL connection string."
            ) from None
        database = parsed.get("dbname", "")
        if not _DISPOSABLE_DATABASE_PATTERN.search(database):
            raise unittest.SkipTest(
                "The configured test database name must include test, testing, disposable, or sandbox."
            )
        return {"conninfo": url, "connect_timeout": 5}

    field_names = {
        "host": "CAUSALGUARD_TEST_PGHOST",
        "port": "CAUSALGUARD_TEST_PGPORT",
        "dbname": "CAUSALGUARD_TEST_PGDATABASE",
        "user": "CAUSALGUARD_TEST_PGUSER",
        "password": "CAUSALGUARD_TEST_PGPASSWORD",
    }
    missing = [name for name in field_names.values() if not env.get(name)]
    if missing:
        raise unittest.SkipTest(
            "PostgreSQL integration tests need CAUSALGUARD_TEST_DATABASE_URL or all "
            "CAUSALGUARD_TEST_PGHOST/PGPORT/PGDATABASE/PGUSER/PGPASSWORD settings."
        )
    database = env[field_names["dbname"]]
    if not _DISPOSABLE_DATABASE_PATTERN.search(database):
        raise unittest.SkipTest(
            "CAUSALGUARD_TEST_PGDATABASE must identify a disposable test database."
        )
    try:
        port = int(env[field_names["port"]])
    except (TypeError, ValueError):
        raise unittest.SkipTest(
            "CAUSALGUARD_TEST_PGPORT must be an integer."
        ) from None
    if not 1 <= port <= 65535:
        raise unittest.SkipTest(
            "CAUSALGUARD_TEST_PGPORT must be between 1 and 65535."
        )
    settings = {key: env[name] for key, name in field_names.items()}
    settings["port"] = port
    settings["connect_timeout"] = 5
    return settings


def get_causalguard_disposable_settings(environ: Mapping[str, str] | None = None) -> dict:
    """Require the specifically approved database for CausalGuard PG integration tests."""
    settings = get_test_pg_settings(environ)
    if "conninfo" in settings:
        try:
            database = conninfo_to_dict(settings["conninfo"]).get("dbname", "")
        except Exception:
            raise unittest.SkipTest("The dedicated CausalGuard test database could not be verified.") from None
    else:
        database = str(settings.get("dbname", ""))
    if database != "causalguard_test_disposable":
        raise unittest.SkipTest(
            "CausalGuard PostgreSQL integration tests require the dedicated database "
            "causalguard_test_disposable."
        )
    return settings


def create_test_schema(settings: dict, prefix: str = "causalguard_test") -> str:
    """Create one uniquely named schema in the explicitly configured test DB."""
    _assert_disposable_settings(settings)
    if prefix not in {"causalguard_test", "causalguard_v006", "causalguard_v007"}:
        raise ValueError("Unsupported disposable test schema prefix.")
    name = f"{prefix}_{uuid.uuid4().hex}"
    with psycopg.connect(**settings) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(name)))
    return name


def drop_test_schema(settings: dict, schema_name: str) -> None:
    """Drop only a schema created by this helper; reject all other identifiers."""
    _assert_disposable_settings(settings)
    if not _SAFE_SCHEMA_PATTERN.fullmatch(str(schema_name)):
        raise ValueError("Refusing to drop a schema outside the disposable test namespace.")
    with psycopg.connect(**settings) as connection:
        connection.execute(
            sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema_name))
        )


def settings_with_search_path(settings: dict, schema_name: str) -> dict:
    """Return the explicit test connection with its isolated schema selected."""
    if not _SAFE_SCHEMA_PATTERN.fullmatch(str(schema_name)):
        raise ValueError("Refusing a search path outside the disposable test namespace.")
    _assert_disposable_settings(settings)
    return {**settings, "options": f"-c search_path={schema_name}"}


def _assert_disposable_settings(settings: dict) -> None:
    """Reject connection dictionaries that are not explicitly test-targeted."""
    if "conninfo" in settings:
        try:
            database = conninfo_to_dict(settings["conninfo"]).get("dbname", "")
        except Exception:
            raise ValueError("Invalid disposable PostgreSQL test connection settings.") from None
    else:
        database = str(settings.get("dbname", ""))
    if not _DISPOSABLE_DATABASE_PATTERN.search(database):
        raise ValueError("PostgreSQL schema helpers accept only disposable test databases.")
