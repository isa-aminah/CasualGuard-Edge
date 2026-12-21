"""PostgreSQL-only persistence implementation for the CausalGuard app."""

from __future__ import annotations

import atexit
import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import RLock
from typing import BinaryIO, Iterator

import psycopg
from psycopg import sql
from psycopg_pool import (
    ConnectionPool,
    PoolClosed,
    PoolTimeout,
    TooManyRequests,
)
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from app.performance import enabled as performance_enabled
from app.performance import record_measurement, record_payload_size
from app.interaction_identity import (
    episode_identity as make_episode_identity,
    interaction_id as make_interaction_id,
)

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_VIDEO_BYTES = 500 * 1024 * 1024
DEFAULT_DATA_DIRECTORY = Path(__file__).resolve().parent / "data"
DEFAULT_ALERT_SETTINGS = {
    "medium_threshold": 0.30,
    "high_threshold": 0.60,
    "min_consecutive_observations": 1,
    "duplicate_suppression": True,
    "duplicate_window_seconds": 5.0,
    "sound_notifications": False,
    "show_low": False,
    "show_medium": True,
    "show_high": True,
}
ALERT_STATUSES = {"New", "Acknowledged", "Resolved"}
MIGRATIONS_DIRECTORY = Path(__file__).resolve().parent / "migrations"
_CONFIGURATION_FINGERPRINT_KEY = secrets.token_bytes(32)
_POOL_MIN_SIZE = 1
_POOL_MAX_SIZE = 4
_POOL_ACQUIRE_TIMEOUT_SECONDS = 5.0
_POOL_CONNECT_TIMEOUT_SECONDS = 5
_POOL_CLOSE_TIMEOUT_SECONDS = 5.0
_POOL_MAX_WAITING = 8
_LOGGER = logging.getLogger(__name__)


class VideoLibraryError(ValueError):
    """An upload or library operation failed with a user-correctable problem."""


def storage_directory() -> Path:
    configured = os.environ.get("CAUSALGUARD_DATA_DIR")
    return Path(configured).expanduser().resolve() if configured else DEFAULT_DATA_DIRECTORY


def videos_directory() -> Path:
    return storage_directory() / "videos"


def database_path() -> Path:
    """Return the legacy SQLite path for compatibility and migration tooling."""
    return storage_directory() / "causalguard.sqlite3"


def _postgres_settings() -> dict:
    """Read PostgreSQL connection settings without logging credentials."""
    database_url = os.environ.get("CAUSALGUARD_DATABASE_URL")
    if database_url:
        return {"conninfo": database_url, "connect_timeout": 5}

    env_map = {
        "host": "CAUSALGUARD_PGHOST",
        "port": "CAUSALGUARD_PGPORT",
        "dbname": "CAUSALGUARD_PGDATABASE",
        "user": "CAUSALGUARD_PGUSER",
        "password": "CAUSALGUARD_PGPASSWORD",
    }
    settings = {key: os.environ[value] for key, value in env_map.items() if os.environ.get(value)}

    if len(settings) < 5:
        # Streamlit Cloud / local Streamlit secrets, if available.
        try:
            import streamlit as st

            section = st.secrets.get("postgres", {})
            for key in env_map:
                if key not in settings and section.get(key) is not None:
                    settings[key] = section[key]
        except Exception:
            pass

    if len(settings) < 5:
        # Local development fallback. Never print or log the password.
        try:
            import tomllib

            secrets_path = Path(__file__).resolve().parent / ".streamlit" / "secrets.toml"
            if secrets_path.is_file():
                local = tomllib.loads(secrets_path.read_text(encoding="utf-8-sig"))
                section = local.get("postgres", {})
                for key in env_map:
                    if key not in settings and section.get(key) is not None:
                        settings[key] = section[key]
        except (OSError, ValueError):
            pass

    required = {"host", "port", "dbname", "user", "password"}
    missing = sorted(required - settings.keys())
    if missing:
        raise VideoLibraryError(
            "PostgreSQL connection settings are missing: "
            + ", ".join(missing)
            + ". Configure [postgres] in .streamlit/secrets.toml or the CAUSALGUARD_PG* environment variables."
        )

    try:
        settings["port"] = int(settings["port"])
    except (TypeError, ValueError) as exc:
        raise VideoLibraryError("PostgreSQL port must be a valid integer.") from exc
    settings["connect_timeout"] = 5
    return settings


def database_configuration_fingerprint() -> str:
    """Return an opaque process-local key for the effective database settings."""
    return _configuration_fingerprint(_postgres_settings())


def _configuration_fingerprint(settings: dict) -> str:
    canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"), default=str)
    return hmac.new(
        _CONFIGURATION_FINGERPRINT_KEY,
        canonical.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _query_kind(query: object) -> str:
    if not isinstance(query, str):
        return "COMPOSED"
    match = re.match(r"\s*([A-Za-z]+)", query)
    return match.group(1).upper() if match else "UNKNOWN"


def _measure_query_call(name: str, query: object, call):
    if not performance_enabled():
        return call()
    started = time.perf_counter()
    try:
        return call()
    finally:
        record_measurement(
            f"{name}.{_query_kind(query).lower()}",
            (time.perf_counter() - started) * 1000,
        )


class _TimedCursor(psycopg.Cursor):
    def execute(self, query, params=None, *, prepare=None, binary=False):
        return _measure_query_call(
            "db.query",
            query,
            lambda: super(_TimedCursor, self).execute(
                query,
                params,
                prepare=prepare,
                binary=binary,
            ),
        )

    def executemany(self, query, params_seq, *, returning=False):
        return _measure_query_call(
            "db.batch",
            query,
            lambda: super(_TimedCursor, self).executemany(
                query,
                params_seq,
                returning=returning,
            ),
        )


class _TimedConnection(psycopg.Connection):
    @classmethod
    def connect(
        cls,
        conninfo: str = "",
        *,
        autocommit: bool = False,
        prepare_threshold: int | None = None,
        context=None,
        row_factory=None,
        cursor_factory=None,
        **kwargs,
    ):
        started = time.perf_counter() if performance_enabled() else None
        try:
            return super().connect(
                conninfo,
                autocommit=autocommit,
                prepare_threshold=prepare_threshold,
                context=context,
                row_factory=row_factory,
                cursor_factory=cursor_factory,
                **kwargs,
            )
        finally:
            if started is not None:
                record_measurement(
                    "db.physical_connect",
                    (time.perf_counter() - started) * 1000,
                )


@dataclass
class _PoolEntry:
    fingerprint: str
    pool: ConnectionPool
    leases: int = 0
    retired: bool = False


class _PoolManager:
    def __init__(self, process_id: int):
        self.process_id = process_id
        self._lock = RLock()
        self._entries: dict[str, _PoolEntry] = {}

    def acquire(self, fingerprint: str, settings: dict) -> _PoolEntry:
        with self._lock:
            entry = self._entries.get(fingerprint)
            if entry is None:
                entry = _PoolEntry(fingerprint, self._create_pool(settings))
                self._entries[fingerprint] = entry

            entry.retired = False
            entry.leases += 1
            for other_fingerprint, other in tuple(self._entries.items()):
                if other_fingerprint == fingerprint:
                    continue
                other.retired = True
                if other.leases == 0:
                    self._retire(other_fingerprint, other)
            return entry

    def release(self, entry: _PoolEntry) -> None:
        with self._lock:
            entry.leases -= 1
            if entry.leases < 0:
                raise RuntimeError("PostgreSQL pool lease count became negative.")
            if entry.retired and entry.leases == 0:
                self._retire(entry.fingerprint, entry)

    def close_all(self) -> None:
        with self._lock:
            entries = tuple(self._entries.items())
            self._entries.clear()
            for _, entry in entries:
                entry.retired = True
                self._close_pool(entry.pool)

    @staticmethod
    def _create_pool(settings: dict) -> ConnectionPool:
        conninfo = settings.get("conninfo", "")
        connection_kwargs = {
            key: value for key, value in settings.items() if key != "conninfo"
        }
        connection_kwargs.update(
            {
                "connect_timeout": _POOL_CONNECT_TIMEOUT_SECONDS,
                "prepare_threshold": None,
                "row_factory": dict_row,
                "cursor_factory": _TimedCursor,
            }
        )
        pool = ConnectionPool(
            conninfo=conninfo,
            kwargs=connection_kwargs,
            connection_class=_TimedConnection,
            min_size=_POOL_MIN_SIZE,
            max_size=_POOL_MAX_SIZE,
            timeout=_POOL_ACQUIRE_TIMEOUT_SECONDS,
            max_waiting=_POOL_MAX_WAITING,
            reconnect_timeout=_POOL_CONNECT_TIMEOUT_SECONDS,
            name="causalguard-postgres",
            open=False,
        )
        started = time.perf_counter() if performance_enabled() else None
        try:
            pool.open(wait=True, timeout=_POOL_CONNECT_TIMEOUT_SECONDS)
        except Exception:
            _PoolManager._close_pool(pool)
            raise
        finally:
            if started is not None:
                record_measurement(
                    "db.pool.open",
                    (time.perf_counter() - started) * 1000,
                )
        return pool

    def _retire(self, fingerprint: str, entry: _PoolEntry) -> None:
        self._entries.pop(fingerprint, None)
        self._close_pool(entry.pool)

    @staticmethod
    def _close_pool(pool: ConnectionPool) -> None:
        try:
            pool.close(timeout=_POOL_CLOSE_TIMEOUT_SECONDS)
        except PoolTimeout:
            _LOGGER.warning(
                "PostgreSQL connection pool shutdown exceeded its timeout."
            )


_POOL_MANAGER = _PoolManager(os.getpid())


def _reset_pool_manager_after_fork() -> None:
    global _POOL_MANAGER
    _POOL_MANAGER = _PoolManager(os.getpid())


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_pool_manager_after_fork)


def _pool_manager() -> _PoolManager:
    global _POOL_MANAGER
    process_id = os.getpid()
    if _POOL_MANAGER.process_id != process_id:
        _POOL_MANAGER = _PoolManager(process_id)
    return _POOL_MANAGER


def close_database_pool() -> None:
    """Close process-local pools during orderly application shutdown."""
    _pool_manager().close_all()


atexit.register(close_database_pool)


@contextmanager
def _connect() -> Iterator[psycopg.Connection]:
    """Borrow one pooled connection and commit/rollback one unit of work."""
    settings = _postgres_settings()
    fingerprint = _configuration_fingerprint(settings)
    manager = _pool_manager()
    try:
        entry = manager.acquire(fingerprint, settings)
    except (PoolTimeout, psycopg.Error) as exc:
        raise VideoLibraryError(
            "Could not connect to PostgreSQL. Check the configured PostgreSQL "
            "service, database name, host, port, and credentials. The application "
            "does not use a local database fallback."
        ) from exc

    connection = None
    acquire_started = time.perf_counter() if performance_enabled() else None
    lease_started = None
    try:
        try:
            connection = entry.pool.getconn(timeout=_POOL_ACQUIRE_TIMEOUT_SECONDS)
        except (PoolTimeout, TooManyRequests) as exc:
            raise VideoLibraryError(
                "Timed out acquiring a PostgreSQL connection from the pool."
            ) from exc
        except PoolClosed as exc:
            raise VideoLibraryError(
                "The PostgreSQL connection pool is unavailable."
            ) from exc
        except psycopg.Error as exc:
            raise VideoLibraryError(
                "Could not connect to PostgreSQL. Check the configured PostgreSQL "
                "service, database name, host, port, and credentials. The application "
                "does not use a local database fallback."
            ) from exc
        finally:
            if acquire_started is not None:
                record_measurement(
                    "db.pool.acquire",
                    (time.perf_counter() - acquire_started) * 1000,
                )

        lease_started = time.perf_counter() if performance_enabled() else None
        try:
            with connection:
                try:
                    yield connection
                except psycopg.Error as exc:
                    print(
                        f"[POSTGRES DEBUG] SQLSTATE={exc.sqlstate}",
                        flush=True,
                    )
                    print(
                        f"[POSTGRES DEBUG] ERROR={exc}",
                        flush=True,
                    )
                    raise VideoLibraryError(
                        f"PostgreSQL operation failed: {exc}"
                    ) from exc
        except psycopg.Error as exc:
            print(
                f"[POSTGRES DEBUG] SQLSTATE={exc.sqlstate}",
                flush=True,
            )
            print(
                f"[POSTGRES DEBUG] ERROR={exc}",
                flush=True,
            )
            raise VideoLibraryError(
                f"PostgreSQL operation failed: {exc}"
            ) from exc
    finally:
        try:
            if connection is not None:
                entry.pool.putconn(connection)
        finally:
            if lease_started is not None:
                record_measurement(
                    "db.pool.connection_lifetime",
                    (time.perf_counter() - lease_started) * 1000,
                )
            manager.release(entry)


def _ensure_interaction_identity(
    connection: psycopg.Connection,
    video_id: str,
    stable_interaction_id: str,
    pedestrian_track_id: int,
    vehicle_track_id: int,
) -> None:
    """Create the shared identity row once for all live and final records."""
    connection.execute(
        """
        INSERT INTO interaction_identities (
            interaction_id, video_id, pedestrian_track_id, vehicle_track_id
        ) VALUES (%s, %s, %s, %s)
        ON CONFLICT (interaction_id) DO NOTHING
        """,
        (stable_interaction_id, video_id, int(pedestrian_track_id), int(vehicle_track_id)),
    )


ANALYSIS_SESSION_STALE_SECONDS = 60


def _mark_session_episodes_interrupted(
    connection: psycopg.Connection,
    session: dict,
    failure_code: str,
) -> None:
    """Close open per-run episode lifecycles as incomplete after interruption."""
    now = datetime.now(timezone.utc)
    connection.execute(
        """
        UPDATE video_analysis_session_episodes
        SET end_frame = GREATEST(start_frame, COALESCE(end_frame, %s)),
            end_time_seconds = GREATEST(start_time_seconds, COALESCE(end_time_seconds, %s)),
            close_reason = 'INTERRUPTED',
            completion_state = 'INCOMPLETE',
            incomplete_reason = %s,
            updated_at = %s
        WHERE session_id = %s AND completion_state = 'OPEN'
        """,
        (
            session.get("last_frame") if session.get("last_frame") is not None else 0,
            session.get("last_time_seconds")
            if session.get("last_time_seconds") is not None else 0.0,
            failure_code[:120], now, session["session_id"],
        ),
    )
    connection.execute(
        """
        UPDATE near_miss_episodes AS episode
        SET end_frame = run_episode.end_frame,
            end_time_seconds = run_episode.end_time_seconds,
            close_reason = run_episode.close_reason,
            completion_state = run_episode.completion_state
        FROM video_analysis_session_episodes AS run_episode
        WHERE run_episode.session_id = %s
          AND run_episode.completion_state = 'INCOMPLETE'
          AND episode.episode_id = run_episode.episode_id
          AND episode.interaction_id = run_episode.interaction_id
          AND (episode.completion_state IS NULL OR episode.completion_state = 'OPEN')
        """,
        (session["session_id"],),
    )


def _recover_stale_analysis_sessions(connection: psycopg.Connection) -> int:
    stale = connection.execute(
        """
        SELECT session_id, last_frame, last_time_seconds
        FROM video_analysis_sessions
        WHERE status = 'RUNNING'
          AND last_heartbeat_at < now() - (%s * INTERVAL '1 second')
        FOR UPDATE SKIP LOCKED
        """,
        (ANALYSIS_SESSION_STALE_SECONDS,),
    ).fetchall()
    for session in stale:
        connection.execute(
            """
            UPDATE video_analysis_sessions
            SET status = 'INTERRUPTED', finished_at = now(),
                failure_code = 'STALE_HEARTBEAT'
            WHERE session_id = %s AND status = 'RUNNING'
            """,
            (session["session_id"],),
        )
        _mark_session_episodes_interrupted(connection, session, "STALE_HEARTBEAT")
    return len(stale)


def start_video_analysis_session(video_id: str) -> str:
    """Create a new analysis attempt and recover stale attempts in this database."""
    session_id = uuid.uuid4()
    with _connect() as connection:
        _recover_stale_analysis_sessions(connection)
        exists = connection.execute(
            "SELECT 1 FROM videos WHERE video_id = %s", (video_id,)
        ).fetchone()
        if exists is None:
            raise VideoLibraryError("This video is no longer in the saved library.")
        connection.execute(
            """
            INSERT INTO video_analysis_sessions (session_id, video_id, status)
            VALUES (%s, %s, 'RUNNING')
            """,
            (session_id, video_id),
        )
    return str(session_id)


def record_video_analysis_progress(
    session_id: str,
    frame_number: int,
    time_seconds: float,
) -> None:
    """Persist one coalesced heartbeat; called only by the heartbeat thread."""
    if int(frame_number) < 0 or not math.isfinite(float(time_seconds)) or float(time_seconds) < 0:
        raise VideoLibraryError("Analysis session progress is invalid.")
    with _connect() as connection:
        connection.execute(
            """
            UPDATE video_analysis_sessions
            SET last_frame = GREATEST(COALESCE(last_frame, 0), %s),
                last_time_seconds = GREATEST(COALESCE(last_time_seconds, 0), %s),
                last_heartbeat_at = now()
            WHERE session_id = %s AND status = 'RUNNING'
            """,
            (int(frame_number), float(time_seconds), session_id),
        )


def interrupt_video_analysis_session(session_id: str, failure_code: str) -> bool:
    """Mark a failed attempt and every still-open episode as incomplete."""
    with _connect() as connection:
        session = connection.execute(
            """
            SELECT session_id, last_frame, last_time_seconds
            FROM video_analysis_sessions
            WHERE session_id = %s AND status = 'RUNNING'
            FOR UPDATE
            """,
            (session_id,),
        ).fetchone()
        if session is None:
            return False
        code = str(failure_code or "ANALYSIS_INTERRUPTED")[:120]
        connection.execute(
            """
            UPDATE video_analysis_sessions
            SET status = 'INTERRUPTED', finished_at = now(), failure_code = %s
            WHERE session_id = %s AND status = 'RUNNING'
            """,
            (code, session_id),
        )
        _mark_session_episodes_interrupted(connection, session, code)
    return True


def record_live_observation(
    video_id: str,
    observation: dict,
    analysis_session_id: str | None = None,
) -> dict:
    """Idempotently persist one provisional episode observation and alert."""
    stable_id = observation.get("interaction_id")
    episode_id = observation.get("episode_id")
    pedestrian_id = observation.get("pedestrian_track_id")
    vehicle_id = observation.get("vehicle_track_id")
    frame_number = observation.get("frame_number")
    time_seconds = observation.get("time_seconds")
    score = observation.get("risk_score")
    level = str(observation.get("risk_level", "")).upper()
    start_frame = observation.get("episode_start_frame")
    start_time = observation.get("episode_start_time")
    if not all((video_id, stable_id, episode_id)) or pedestrian_id is None or vehicle_id is None:
        raise VideoLibraryError("Video, pair identity, and episode identity are required for a live observation.")
    if stable_id != make_interaction_id(video_id, pedestrian_id, vehicle_id):
        raise VideoLibraryError("Live interaction ID does not match its video and track pair.")
    if start_frame is None or start_time is None:
        raise VideoLibraryError("Live episodes must preserve their start frame and timestamp.")
    if episode_id != make_episode_identity(stable_id, start_frame):
        raise VideoLibraryError("Episode ID does not match its interaction and start frame.")
    if frame_number is None or time_seconds is None:
        raise VideoLibraryError("Live observations must preserve their frame and timestamp.")
    if level not in {"LOW", "MEDIUM", "HIGH"} or score is None or not 0 <= float(score) <= 1:
        raise VideoLibraryError("Live observation risk level or score is invalid.")

    now = datetime.now(timezone.utc)
    with _connect() as connection:
        _ensure_interaction_identity(
            connection, video_id, stable_id, pedestrian_id, vehicle_id
        )
        episode = connection.execute(
            """
            INSERT INTO near_miss_episodes (
                episode_id, interaction_id, video_id, start_frame,
                start_time_seconds, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (episode_id) DO NOTHING
            RETURNING episode_id
            """,
            (episode_id, stable_id, video_id, int(start_frame), float(start_time), now),
        ).fetchone()
        session_episode = None
        if analysis_session_id is not None:
            session_episode = connection.execute(
                """
                INSERT INTO video_analysis_session_episodes (
                    session_id, episode_id, interaction_id, start_frame,
                    start_time_seconds, completion_state
                )
                SELECT %s, %s, %s, %s, %s, 'OPEN'
                WHERE EXISTS (
                    SELECT 1 FROM video_analysis_sessions
                    WHERE session_id = %s AND video_id = %s AND status = 'RUNNING'
                )
                ON CONFLICT (session_id, episode_id) DO NOTHING
                RETURNING episode_id
                """,
                (
                    analysis_session_id, episode_id, stable_id, int(start_frame),
                    float(start_time), analysis_session_id, video_id,
                ),
            ).fetchone()
            active_session = connection.execute(
                """
                SELECT 1 FROM video_analysis_sessions
                WHERE session_id = %s AND video_id = %s AND status = 'RUNNING'
                """,
                (analysis_session_id, video_id),
            ).fetchone()
            if active_session is None:
                raise VideoLibraryError("The video analysis session is not active.")
        inserted = connection.execute(
            """
            INSERT INTO live_risk_observations (
                video_id, interaction_key, interaction_id, frame_number,
                snapshot_filename, observed_at, video_time_seconds,
                risk_score, risk_level, metrics
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT DO NOTHING
            RETURNING observation_id
            """,
            (
                video_id, stable_id, stable_id, int(frame_number),
                observation.get("snapshot_filename"), now, float(time_seconds),
                float(score), level, Jsonb(dict(observation)),
            ),
        ).fetchone()
        alert = connection.execute(
            """
            INSERT INTO safety_alerts (
                video_id, interaction_key, interaction_id, episode_id, risk_level, risk_score,
                alert_status, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, 'NEW', %s)
            ON CONFLICT (video_id, episode_id) WHERE episode_id IS NOT NULL DO NOTHING
            RETURNING alert_id
            """,
            (video_id, stable_id, stable_id, episode_id, level, float(score), now),
        ).fetchone()
    result = {
        "episode_created": episode is not None,
        "observation_created": inserted is not None,
        "alert_created": alert is not None,
    }
    return result


def initialize_database() -> list[str]:
    """Apply pending PostgreSQL schema migrations in order.

    This initializes or upgrades the schema only. It never imports or moves
    application data from SQLite.
    """
    applied: list[str] = []
    try:
        with _connect() as connection:
            connection.execute("SELECT pg_advisory_xact_lock(%s)", (731940221,))
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            completed = {
                row["version"]
                for row in connection.execute(
                    "SELECT version FROM schema_migrations"
                ).fetchall()
            }
            for migration_path in sorted(MIGRATIONS_DIRECTORY.glob("V*__*.sql")):
                version = migration_path.name.split("__", 1)[0]
                if version in completed:
                    continue
                statements = [
                    statement.strip()
                    for statement in migration_path.read_text(encoding="utf-8").split(";")
                    if statement.strip() and statement.strip() != "--"
                ]
                for statement in statements:
                    connection.execute(statement)
                connection.execute(
                    "INSERT INTO schema_migrations (version) VALUES (%s)",
                    (version,),
                )
                applied.append(version)
    except (OSError, psycopg.Error, VideoLibraryError) as exc:
        if isinstance(exc, VideoLibraryError):
            raise
        raise VideoLibraryError(
            "PostgreSQL schema initialization failed. Check database permissions "
            "and migration files; no SQLite fallback was attempted."
        ) from exc
    return applied


def _display_name(original_name: str) -> str:
    name = Path(original_name.replace("\\", "/")).name
    if not name or name in {".", ".."}:
        raise VideoLibraryError("Choose a video file with a valid filename.")
    return name


def _as_iso(value):
    return value.isoformat(timespec="seconds") if isinstance(value, datetime) else value


def _analysis_version(result: dict) -> int:
    if result.get("analysis_version") is not None:
        return int(result["analysis_version"])
    try:
        from app.video_processing import ANALYSIS_VERSION
        return int(ANALYSIS_VERSION)
    except (ImportError, AttributeError):
        return 1


def save_video(data: bytes | BinaryIO, original_name: str) -> dict:
    """Persist an upload atomically and return its durable library record."""
    name = _display_name(original_name)
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED_VIDEO_EXTENSIONS:
        raise VideoLibraryError("Supported formats: MP4, MOV, AVI, MKV, and WEBM.")

    contents = data if isinstance(data, bytes) else data.read()
    if not contents:
        raise VideoLibraryError("The uploaded video is empty.")
    if len(contents) > MAX_VIDEO_BYTES:
        raise VideoLibraryError("The video exceeds the 500 MB upload limit.")

    video_id = hashlib.sha256(contents).hexdigest()
    directory = videos_directory()
    directory.mkdir(parents=True, exist_ok=True)
    stored_filename = f"{video_id}{extension}"
    destination = directory / stored_filename
    temporary_name = None

    with _connect() as connection:
        existing = connection.execute(
            "SELECT * FROM videos WHERE video_id = %s", (video_id,)
        ).fetchone()
        if existing:
            return {**existing, "uploaded_at": _as_iso(existing["uploaded_at"]),
                    "created_at": _as_iso(existing["created_at"])}

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=directory, prefix=".upload-", suffix=extension, delete=False
            ) as temporary_file:
                temporary_name = temporary_file.name
                temporary_file.write(contents)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_name, destination)
            temporary_name = None

            uploaded_at = datetime.now(timezone.utc)
            connection.execute(
                """
                INSERT INTO videos (
                    video_id, original_name, stored_filename, size_bytes, uploaded_at
                ) VALUES (%s, %s, %s, %s, %s)
                """,
                (video_id, name, stored_filename, len(contents), uploaded_at),
            )
        except Exception:
            if destination.exists():
                # Only remove the file created by this invocation.
                try:
                    destination.unlink()
                except OSError:
                    pass
            raise
        finally:
            if temporary_name and os.path.exists(temporary_name):
                os.unlink(temporary_name)

        row = connection.execute(
            "SELECT * FROM videos WHERE video_id = %s", (video_id,)
        ).fetchone()
        return {**row, "uploaded_at": _as_iso(row["uploaded_at"]),
                "created_at": _as_iso(row["created_at"])}


def list_videos() -> list[dict]:
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT v.video_id, v.original_name, v.stored_filename, v.size_bytes,
                   v.uploaded_at, ar.processed_filename, ar.created_at AS processed_at,
                   ar.model_name, ar.frames_processed, ar.pedestrian_tracks,
                   ar.vehicle_tracks, ar.pedestrian_detections, ar.vehicle_detections
            FROM videos v
            LEFT JOIN LATERAL (
                SELECT *
                FROM analysis_runs
                WHERE video_id = v.video_id
                ORDER BY created_at DESC, analysis_id DESC
                LIMIT 1
            ) ar ON TRUE
            ORDER BY v.uploaded_at DESC, lower(v.original_name)
            """
        ).fetchall()

    result = []
    for row in rows:
        item = dict(row)
        item["uploaded_at"] = _as_iso(item.get("uploaded_at"))
        item["processed_at"] = _as_iso(item.get("processed_at"))
        result.append(item)
    return result


def get_video(video_id: str) -> dict | None:
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT v.*,
                   ar.analysis_id,
                   ar.analysis_version,
                   ar.model_name AS analysis_model_name,
                   ar.video_codec,
                   ar.processed_filename,
                   ar.frames_processed,
                   ar.pedestrian_tracks,
                   ar.vehicle_tracks,
                   ar.pedestrian_detections,
                   ar.vehicle_detections,
                   ar.video_width,
                   ar.video_height,
                   ar.analysis_data,
                   ar.created_at AS processed_at
            FROM videos v
            LEFT JOIN LATERAL (
                SELECT *
                FROM analysis_runs
                WHERE video_id = v.video_id
                ORDER BY created_at DESC, analysis_id DESC
                LIMIT 1
            ) ar ON TRUE
            WHERE v.video_id = %s
            """,
            (video_id,),
        ).fetchone()

    if row is None:
        return None

    video = dict(row)
    analysis_data = video.pop("analysis_data", None)
    if analysis_data is not None and performance_enabled():
        payload_size = len(
            json.dumps(
                analysis_data,
                separators=(",", ":"),
                ensure_ascii=False,
                default=str,
            ).encode("utf-8")
        )
        record_payload_size("db.video_analysis", payload_size)
    analysis_id = video.pop("analysis_id", None)
    analysis_version = video.pop("analysis_version", None)
    analysis_model_name = video.pop("analysis_model_name", None)
    video["model_name"] = analysis_model_name
    video["uploaded_at"] = _as_iso(video.get("uploaded_at"))
    video["created_at"] = _as_iso(video.get("created_at"))
    video["processed_at"] = _as_iso(video.get("processed_at"))

    # The old SQLite API exposed the full result under "analysis".
    video["analysis"] = analysis_data if analysis_id is not None else None
    if video["analysis"] is not None:
        video["analysis"].setdefault("analysis_version", analysis_version)
        video["analysis"].setdefault("model_name", analysis_model_name)
        video["analysis"].setdefault("video_codec", video.get("video_codec"))
        for key in (
            "processed_filename", "frames_processed", "pedestrian_tracks",
            "vehicle_tracks", "pedestrian_detections", "vehicle_detections",
            "video_width", "video_height",
        ):
            if video["analysis"].get(key) is None and video.get(key) is not None:
                video["analysis"][key] = video[key]
    return video


def get_analysis(video_id: str) -> dict | None:
    video = get_video(video_id)
    return video.get("analysis") if video else None


def delete_video(video_id: str) -> None:
    """Remove one saved video, its analysis, and its generated tracked clip."""
    if not re.fullmatch(r"[0-9a-f]{64}", video_id):
        raise VideoLibraryError("The saved video ID is invalid.")

    directory = videos_directory()
    staged_files: list[tuple[Path, Path]] = []
    try:
        with _connect() as connection:
            row = connection.execute(
                "SELECT stored_filename FROM videos WHERE video_id = %s",
                (video_id,),
            ).fetchone()
            if row is None:
                raise VideoLibraryError("This video is no longer in the saved library.")

            stored_filename = row["stored_filename"]
            if not re.fullmatch(
                rf"{re.escape(video_id)}\.(?:mp4|mov|avi|mkv|webm)", stored_filename
            ):
                raise VideoLibraryError(
                    "The saved video filename is invalid; no files were deleted."
                )

            filenames = [stored_filename]
            analysis_row = connection.execute(
                """
                SELECT processed_filename
                FROM analysis_runs
                WHERE video_id = %s
                ORDER BY created_at DESC, analysis_id DESC
                LIMIT 1
                """,
                (video_id,),
            ).fetchone()
            processed_filename = analysis_row["processed_filename"] if analysis_row else None
            if processed_filename:
                if processed_filename != f"{video_id}_tracked.mp4":
                    raise VideoLibraryError(
                        "The tracked video filename is invalid; no files were deleted."
                    )
                filenames.append(processed_filename)

            for filename in filenames:
                original_path = directory / filename
                if original_path.is_file():
                    staged_path = directory / f".delete-{uuid.uuid4().hex}-{filename}"
                    os.replace(original_path, staged_path)
                    staged_files.append((original_path, staged_path))

            cursor = connection.execute(
                "DELETE FROM videos WHERE video_id = %s", (video_id,)
            )
            if cursor.rowcount != 1:
                raise VideoLibraryError("This video is no longer in the saved library.")
    except Exception as exc:
        restore_errors = []
        for original_path, staged_path in reversed(staged_files):
            try:
                os.replace(staged_path, original_path)
            except OSError as restore_error:
                restore_errors.append(str(restore_error))
        if restore_errors:
            raise VideoLibraryError(
                "Video deletion failed and one or more files could not be restored: "
                + "; ".join(restore_errors)
            ) from exc
        raise

    cleanup_errors = []
    for _, staged_path in staged_files:
        try:
            staged_path.unlink()
        except OSError as exc:
            cleanup_errors.append(str(exc))
    if cleanup_errors:
        raise VideoLibraryError(
            "The video was removed from the library, but stored file cleanup was incomplete: "
            + "; ".join(cleanup_errors)
        )


def analysis_is_current(video: dict, model_name: str) -> bool:
    """Return whether this saved analysis matches the active model and playable output."""
    analysis = video.get("analysis") or {}
    from app.video_processing import ANALYSIS_VERSION

    output = processed_path(video)
    return bool(
        analysis
        and analysis.get("model_name") == model_name
        and analysis.get("analysis_version") == ANALYSIS_VERSION
        and analysis.get("video_codec") in {None, "h264"}
        and output
        and output.is_file()
        and output.stat().st_size > 0
    )


def source_path(video: dict) -> Path:
    return videos_directory() / video["stored_filename"]


def processed_path(video: dict) -> Path | None:
    filename = video.get("processed_filename")
    return videos_directory() / filename if filename else None


def _analysis_payload_for_storage(result: dict) -> dict:
    """Exclude transient episode inputs and assessments from saved pair summaries."""
    return {
        key: value for key, value in result.items()
        if key not in {"episode_inputs", "episode_assessments", "analysis_session_id"}
    }


def record_analysis(video_id: str, result: dict) -> None:
    """Persist a complete analysis run plus normalized event and trajectory rows."""
    processed_filename = Path(result["processed_filename"]).name
    if processed_filename != f"{video_id}_tracked.mp4" or not re.fullmatch(
        r"[0-9a-f]{64}_tracked\.mp4", processed_filename
    ):
        raise VideoLibraryError("The generated analysis video filename is invalid.")

    now = datetime.now(timezone.utc)
    events = result.get("events") or []
    episode_inputs = result.get("episode_inputs") or []
    episode_assessments = result.get("episode_assessments") or []
    analysis_session_id = result.get("analysis_session_id")
    if (episode_inputs or episode_assessments) and not analysis_session_id:
        raise VideoLibraryError("Episode inputs and assessments require their video analysis session.")
    with _connect() as connection:
        video_exists = connection.execute(
            "SELECT 1 FROM videos WHERE video_id = %s", (video_id,)
        ).fetchone()
        if video_exists is None:
            raise VideoLibraryError("This video is no longer in the saved library.")

        if analysis_session_id is not None:
            session = connection.execute(
                """SELECT session_id FROM video_analysis_sessions
                   WHERE session_id = %s AND video_id = %s AND status = 'RUNNING'
                   FOR UPDATE""",
                (analysis_session_id, video_id),
            ).fetchone()
            if session is None:
                raise VideoLibraryError("The video analysis session is not active.")

        # Reanalysis replaces pair-level normalized rows. Episode snapshots and
        # Path B jobs are keyed through session/episode/snapshot; V007 uses
        # ON DELETE SET NULL for this optional analysis_run reference.
        connection.execute("DELETE FROM analysis_runs WHERE video_id = %s", (video_id,))

        analysis_data = _analysis_payload_for_storage(result)
        analysis_data.setdefault("analysis_version", _analysis_version(result))
        analysis_id = connection.execute(
            """
            INSERT INTO analysis_runs (
                video_id, analysis_version, model_name, video_codec,
                processed_filename, frames_processed, pedestrian_tracks,
                vehicle_tracks, pedestrian_detections, vehicle_detections,
                video_width, video_height, analysis_data, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING analysis_id
            """,
            (
                video_id,
                _analysis_version(result),
                result["model_name"],
                result.get("video_codec"),
                processed_filename,
                result["frames_processed"],
                result["pedestrian_tracks"],
                result["vehicle_tracks"],
                result["pedestrian_detections"],
                result["vehicle_detections"],
                result.get("video_width"),
                result.get("video_height"),
                Jsonb(analysis_data),
                now,
            ),
        ).fetchone()["analysis_id"]

        for event in events:
            conflict_zone = event.get("conflict_zone")
            stable_id = event.get("interaction_id") or make_interaction_id(
                video_id,
                event["pedestrian_track_id"],
                event["vehicle_track_id"],
            )
            if stable_id != make_interaction_id(
                video_id,
                event["pedestrian_track_id"],
                event["vehicle_track_id"],
            ):
                raise VideoLibraryError("Final event interaction ID does not match its video and track pair.")
            _ensure_interaction_identity(
                connection,
                video_id,
                stable_id,
                event["pedestrian_track_id"],
                event["vehicle_track_id"],
            )
            interaction_id = connection.execute(
                """
                INSERT INTO interaction_events (
                    analysis_id, event_id, stable_interaction_id, interaction,
                    pedestrian_track_id, vehicle_track_id, event_time, time_seconds,
                    distance, distance_unit, relative_motion, ttc, t_cpa, d_cpa,
                    closing_rate, pet, conflict_zone, pedestrian_speed, vehicle_speed,
                    speed_unit, relative_speed, risk_time_component,
                    risk_distance_component, risk_score, risk_level, location,
                    calibrated, shared_observation_duration_s,
                    trajectory_coverage_warning, event_data
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                RETURNING interaction_id
                """,
                (
                    analysis_id,
                    event["event_id"],
                    stable_id,
                    event.get("interaction"),
                    event.get("pedestrian_track_id"),
                    event.get("vehicle_track_id"),
                    event.get("time"),
                    event.get("time_seconds"),
                    event.get("distance"),
                    event.get("distance_unit"),
                    event.get("relative_motion"),
                    event.get("ttc"),
                    event.get("t_cpa"),
                    event.get("d_cpa"),
                    event.get("closing_rate"),
                    event.get("pet"),
                    Jsonb(conflict_zone) if conflict_zone is not None else None,
                    event.get("pedestrian_speed"),
                    event.get("vehicle_speed"),
                    event.get("speed_unit"),
                    event.get("relative_speed"),
                    event.get("risk_time_component"),
                    event.get("risk_distance_component"),
                    event.get("risk_score"),
                    event.get("risk_level"),
                    event.get("location"),
                    event.get("calibrated"),
                    event.get("shared_observation_duration_s"),
                    event.get("trajectory_coverage_warning"),
                    Jsonb(event),
                ),
            ).fetchone()["interaction_id"]

            trajectory_rows = []
            for road_user, path_key in (
                ("PEDESTRIAN", "pedestrian_path"),
                ("VEHICLE", "vehicle_path"),
            ):
                path = event.get(path_key) or []
                for point_index, point in enumerate(path):
                    if len(point) != 3:
                        raise VideoLibraryError(
                            f"Invalid {road_user.lower()} trajectory point in event {event.get('event_id')}."
                        )
                    trajectory_rows.append((
                        interaction_id, road_user, point_index,
                        float(point[0]), float(point[1]), float(point[2]),
                    ))

            if trajectory_rows:
                with connection.cursor() as cursor:
                    cursor.executemany(
                        """
                        INSERT INTO trajectory_data (
                            interaction_id, road_user_type, point_index,
                            timestamp_seconds, x_coordinate, y_coordinate
                        ) VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        trajectory_rows,
                    )

        if analysis_session_id is not None:
            from app.episode_inputs import verify_episode_input_fingerprint

            for snapshot in episode_inputs:
                if (
                    snapshot.get("video_id") != video_id
                    or snapshot.get("completion_state") not in {"COMPLETE", "INCOMPLETE"}
                    or snapshot.get("close_reason") not in {
                        "SEPARATION", "PARTICIPANT_MISSING", "VIDEO_END"
                    }
                ):
                    raise VideoLibraryError("Episode input metadata is invalid.")
                episode_id = snapshot.get("episode_id")
                interaction = snapshot.get("interaction_id")
                closed = connection.execute(
                    """UPDATE video_analysis_session_episodes
                       SET end_frame = %s, end_time_seconds = %s,
                           close_reason = %s, completion_state = %s,
                           incomplete_reason = %s, updated_at = %s
                       WHERE session_id = %s AND episode_id = %s
                         AND interaction_id = %s AND completion_state IN ('OPEN', 'INCOMPLETE')
                       RETURNING episode_id""",
                    (
                        snapshot["end_frame"], snapshot["end_time_seconds"],
                        snapshot["close_reason"], snapshot["completion_state"],
                        snapshot.get("incomplete_reason"), now,
                        analysis_session_id, episode_id, interaction,
                    ),
                ).fetchone()
                if closed is None:
                    raise VideoLibraryError("Episode input does not match an open episode in this session.")
                connection.execute(
                    """UPDATE near_miss_episodes
                       SET end_frame = %s, end_time_seconds = %s,
                           close_reason = %s, completion_state = %s
                       WHERE episode_id = %s AND interaction_id = %s AND video_id = %s""",
                    (
                        snapshot["end_frame"], snapshot["end_time_seconds"],
                        snapshot["close_reason"], snapshot["completion_state"],
                        episode_id, interaction, video_id,
                    ),
                )
                if snapshot["completion_state"] == "INCOMPLETE":
                    continue
                if not verify_episode_input_fingerprint(snapshot):
                    raise VideoLibraryError("Episode input fingerprint validation failed.")
                connection.execute(
                    """INSERT INTO episode_trajectory_snapshots (
                           session_id, episode_id, interaction_id, video_id,
                           input_fingerprint, source_analysis_version, source_model,
                           context_start_frame, context_start_time_seconds,
                           start_frame, start_time_seconds, end_frame, end_time_seconds,
                           close_reason, units, track_data
                       ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (episode_id, input_fingerprint) DO NOTHING""",
                    (
                        analysis_session_id, episode_id, interaction, video_id,
                        snapshot["input_fingerprint"], snapshot["source_analysis_version"],
                        snapshot["source_model"], snapshot["context_start_frame"],
                        snapshot["context_start_time_seconds"], snapshot["start_frame"],
                        snapshot["start_time_seconds"], snapshot["end_frame"],
                        snapshot["end_time_seconds"], snapshot["close_reason"],
                        Jsonb(snapshot["units"]), Jsonb(snapshot["track_data"]),
                    ),
                )

            for assessment in episode_assessments:
                _upsert_episode_final_assessment(
                    connection,
                    assessment,
                    analysis_id=analysis_id,
                    session_id=analysis_session_id,
                )

            final_progress = connection.execute(
                """SELECT MAX(end_frame) AS frame, MAX(end_time_seconds) AS time
                   FROM video_analysis_session_episodes WHERE session_id = %s""",
                (analysis_session_id,),
            ).fetchone()
            open_episodes = connection.execute(
                """SELECT COUNT(*) AS n FROM video_analysis_session_episodes
                   WHERE session_id = %s AND completion_state = 'OPEN'""",
                (analysis_session_id,),
            ).fetchone()["n"]
            if open_episodes:
                raise VideoLibraryError(
                    "Analysis cannot complete while an episode lifecycle remains open."
                )
            connection.execute(
                """UPDATE video_analysis_sessions
                   SET status = 'COMPLETED', finished_at = %s,
                       last_heartbeat_at = %s,
                       last_frame = GREATEST(COALESCE(last_frame, 0), COALESCE(%s, 0)),
                       last_time_seconds = GREATEST(COALESCE(last_time_seconds, 0), COALESCE(%s, 0))
                   WHERE session_id = %s AND status = 'RUNNING'""",
                (now, now, final_progress["frame"], final_progress["time"], analysis_session_id),
            )

        connection.execute("DELETE FROM alert_reviews WHERE video_id = %s", (video_id,))


def list_missing_causal_diagnostic_snapshots(
    diagnostic_version: str,
    model_version: str,
    *,
    limit: int = 100,
    source_analysis_version: int | None = None,
) -> list[dict]:
    """List immutable snapshots with no job for the requested versions."""
    diagnostic_version = str(diagnostic_version).strip()
    model_version = str(model_version).strip()
    if not diagnostic_version or not model_version:
        raise VideoLibraryError("Diagnostic and model versions are required.")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise VideoLibraryError("Snapshot discovery limit must be a positive integer.")
    with _connect() as connection:
        rows = connection.execute(
            """SELECT snapshot.*
               FROM episode_trajectory_snapshots AS snapshot
               JOIN near_miss_episodes AS episode
                 ON episode.episode_id = snapshot.episode_id
                AND episode.interaction_id = snapshot.interaction_id
               JOIN video_analysis_sessions AS session
                 ON session.session_id = snapshot.session_id
               WHERE episode.completion_state = 'COMPLETE'
                 AND session.status = 'COMPLETED'
                 AND (
                     %s::integer IS NULL
                     OR snapshot.source_analysis_version = %s
                 )
                 AND NOT EXISTS (
                     SELECT 1 FROM causal_diagnostic_jobs AS job
                     WHERE job.snapshot_id = snapshot.snapshot_id
                       AND job.diagnostic_version = %s
                       AND job.model_version = %s
                 )
               ORDER BY snapshot.created_at, snapshot.snapshot_id
               LIMIT %s""",
            (
                source_analysis_version,
                source_analysis_version,
                diagnostic_version,
                model_version,
                limit,
            ),
        ).fetchall()
    return [dict(row) for row in rows]


def list_episodes_for_interaction(video_id: str, interaction_id: str) -> list[dict]:
    """List episode lifecycles for one selected pair without loading trajectories."""
    if not video_id or not interaction_id:
        return []
    with _connect() as connection:
        rows = connection.execute(
            """SELECT episode.episode_id, episode.interaction_id, episode.video_id,
                      identity.pedestrian_track_id, identity.vehicle_track_id,
                      episode.start_frame, episode.start_time_seconds,
                      episode.end_frame, episode.end_time_seconds,
                      episode.close_reason, episode.completion_state,
                      snapshot.snapshot_id, snapshot.input_fingerprint,
                      snapshot.source_analysis_version, snapshot.source_model
               FROM near_miss_episodes AS episode
               JOIN interaction_identities AS identity
                 ON identity.interaction_id = episode.interaction_id
                AND identity.video_id = episode.video_id
               LEFT JOIN LATERAL (
                   SELECT snapshot_id, input_fingerprint,
                          source_analysis_version, source_model
                   FROM episode_trajectory_snapshots
                   WHERE episode_id = episode.episode_id
                     AND interaction_id = episode.interaction_id
                   ORDER BY created_at DESC, snapshot_id DESC
                   LIMIT 1
               ) AS snapshot ON TRUE
               WHERE episode.video_id = %s AND episode.interaction_id = %s
               ORDER BY episode.start_frame DESC, episode.episode_id""",
            (str(video_id), str(interaction_id)),
        ).fetchall()
    return [dict(row) for row in rows]


def _episode_assessment_values(assessment: dict) -> dict:
    """Validate and normalize one in-memory assessment for JSONB storage."""
    if not isinstance(assessment, dict):
        raise VideoLibraryError("Episode assessment must be an object.")
    required = (
        "interaction_id", "episode_id", "assessment_version", "policy_version",
        "status", "start_frame", "end_frame",
    )
    if any(assessment.get(key) is None for key in required):
        raise VideoLibraryError("Episode assessment identity, version, status, and bounds are required.")
    from app.episode_assessments import ASSESSMENT_STATUSES

    status = str(assessment["status"])
    if status not in ASSESSMENT_STATUSES:
        raise VideoLibraryError("Episode assessment status is invalid.")
    if any(not str(assessment[key]).strip() for key in (
        "interaction_id", "episode_id", "assessment_version", "policy_version"
    )):
        raise VideoLibraryError("Episode assessment identity and versions must be non-empty.")
    roles = assessment.get("role_evidence") or {}
    metrics = assessment.get("metrics") or {}
    explanation = {
        key: assessment.get(key)
        for key in (
            "reason", "reason_code", "qualification_policy",
            "episode_observation_count", "pre_episode_context_observations",
        )
        if assessment.get(key) is not None
    }
    if not all(isinstance(value, dict) for value in (roles, metrics, explanation)):
        raise VideoLibraryError("Episode assessment evidence and metrics must be objects.")
    try:
        for payload in (roles, metrics, explanation):
            json.dumps(payload, sort_keys=True, allow_nan=False)
        start_frame = int(assessment["start_frame"])
        end_frame = int(assessment["end_frame"])
        closest_frame = assessment.get("closest_frame")
        closest_frame = None if closest_frame is None else int(closest_frame)
    except (TypeError, ValueError, OverflowError) as exc:
        raise VideoLibraryError("Episode assessment contains invalid JSON or frame values.") from exc
    if start_frame < 0 or end_frame < start_frame or (closest_frame is not None and closest_frame < 0):
        raise VideoLibraryError("Episode assessment frame bounds are invalid.")
    if closest_frame is not None:
        is_in_bounds = start_frame <= closest_frame <= end_frame
        if status == "OUTSIDE_EPISODE_BOUNDS" and is_in_bounds:
            raise VideoLibraryError("An outside-bounds assessment needs an outside closest frame.")
        if status != "OUTSIDE_EPISODE_BOUNDS" and not is_in_bounds:
            raise VideoLibraryError("Episode assessment closest frame is outside its episode bounds.")
    return {
        "interaction_id": str(assessment["interaction_id"]),
        "episode_id": str(assessment["episode_id"]),
        "assessment_version": str(assessment["assessment_version"]),
        "policy_version": str(assessment["policy_version"]),
        "status": status,
        "role_provenance": roles,
        "metrics": metrics,
        "explanation": explanation,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "closest_frame": closest_frame,
    }


def _upsert_episode_final_assessment(
    connection: psycopg.Connection,
    assessment: dict,
    *,
    analysis_id: int,
    session_id: str,
) -> int:
    values = _episode_assessment_values(assessment)
    session_episode = connection.execute(
        """SELECT completion_state, start_frame, end_frame FROM video_analysis_session_episodes
           WHERE session_id = %s AND episode_id = %s AND interaction_id = %s""",
        (session_id, values["episode_id"], values["interaction_id"]),
    ).fetchone()
    if session_episode is None or session_episode["completion_state"] == "OPEN":
        raise VideoLibraryError("Episode assessment requires a closed episode in the analysis session.")
    if (
        int(session_episode["start_frame"]) != values["start_frame"]
        or int(session_episode["end_frame"]) != values["end_frame"]
    ):
        raise VideoLibraryError("Episode assessment bounds do not match the persisted lifecycle.")
    valid_analysis = connection.execute(
        """SELECT 1 FROM analysis_runs AS run
           JOIN video_analysis_sessions AS session ON session.video_id = run.video_id
           WHERE run.analysis_id = %s AND session.session_id = %s""",
        (int(analysis_id), session_id),
    ).fetchone()
    if valid_analysis is None:
        raise VideoLibraryError("Episode assessment analysis and session do not match.")
    row = connection.execute(
        """INSERT INTO episode_final_assessments (
               interaction_id, episode_id, analysis_id, session_id,
               assessment_version, policy_version, status, role_provenance,
               metrics, explanation, start_frame, end_frame, closest_frame,
               created_at, updated_at
           ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now(), now())
           ON CONFLICT (episode_id, session_id, assessment_version) DO UPDATE SET
               analysis_id = EXCLUDED.analysis_id,
               interaction_id = EXCLUDED.interaction_id,
               policy_version = EXCLUDED.policy_version,
               status = EXCLUDED.status,
               role_provenance = EXCLUDED.role_provenance,
               metrics = EXCLUDED.metrics,
               explanation = EXCLUDED.explanation,
               start_frame = EXCLUDED.start_frame,
               end_frame = EXCLUDED.end_frame,
               closest_frame = EXCLUDED.closest_frame,
               updated_at = now()
           RETURNING assessment_id""",
        (
            values["interaction_id"], values["episode_id"], int(analysis_id), session_id,
            values["assessment_version"], values["policy_version"], values["status"],
            Jsonb(values["role_provenance"]), Jsonb(values["metrics"]),
            Jsonb(values["explanation"]), values["start_frame"], values["end_frame"],
            values["closest_frame"],
        ),
    ).fetchone()
    return int(row["assessment_id"])


def upsert_episode_final_assessment(
    assessment: dict,
    *,
    analysis_id: int,
    session_id: str,
) -> int:
    """Insert or update one versioned episode assessment idempotently."""
    with _connect() as connection:
        return _upsert_episode_final_assessment(
            connection, assessment, analysis_id=analysis_id, session_id=session_id
        )


def list_episode_final_assessments(
    episode_id: str,
    *,
    session_id: str | None = None,
) -> list[dict]:
    """List persisted assessments for an episode, optionally within one run."""
    if session_id is None:
        query = """SELECT * FROM episode_final_assessments WHERE episode_id = %s
                   ORDER BY created_at DESC, assessment_id DESC"""
        params = (str(episode_id),)
    else:
        query = """SELECT * FROM episode_final_assessments
                   WHERE episode_id = %s AND session_id = %s
                   ORDER BY created_at DESC, assessment_id DESC"""
        params = (str(episode_id), str(session_id))
    with _connect() as connection:
        return [dict(row) for row in connection.execute(query, params).fetchall()]


def list_episode_assessment_explorer(video_id: str) -> list[dict]:
    """List each episode for a video with its newest persisted assessment, if any."""
    if not video_id:
        return []
    with _connect() as connection:
        rows = connection.execute(
            """SELECT episode.episode_id, episode.interaction_id,
                      episode.start_frame, episode.end_frame,
                      episode.start_time_seconds, episode.end_time_seconds,
                      episode.close_reason, episode.completion_state,
                      identity.pedestrian_track_id, identity.vehicle_track_id,
                      assessment.assessment_id, assessment.analysis_id,
                      assessment.session_id, assessment.assessment_version,
                      assessment.policy_version,
                      assessment.status AS assessment_status,
                      assessment.role_provenance, assessment.metrics,
                      assessment.explanation, assessment.closest_frame
               FROM near_miss_episodes AS episode
               JOIN interaction_identities AS identity
                 ON identity.interaction_id = episode.interaction_id
                AND identity.video_id = episode.video_id
               LEFT JOIN LATERAL (
                   SELECT assessment_id, analysis_id, session_id,
                          assessment_version, policy_version, status,
                          role_provenance, metrics, explanation, closest_frame
                   FROM episode_final_assessments
                   WHERE episode_id = episode.episode_id
                   ORDER BY created_at DESC, assessment_id DESC
                   LIMIT 1
               ) AS assessment ON TRUE
               WHERE episode.video_id = %s
               ORDER BY episode.start_frame DESC, episode.episode_id""",
            (str(video_id),),
        ).fetchall()
    return [dict(row) for row in rows]


def get_episode_final_assessment(
    episode_id: str,
    *,
    session_id: str,
    assessment_version: str | None = None,
) -> dict | None:
    """Retrieve one versioned assessment from a specific analysis session."""
    if assessment_version is None:
        query = """SELECT * FROM episode_final_assessments
                   WHERE episode_id = %s AND session_id = %s
                   ORDER BY created_at DESC, assessment_id DESC LIMIT 1"""
        params = (str(episode_id), str(session_id))
    else:
        query = """SELECT * FROM episode_final_assessments
                   WHERE episode_id = %s AND session_id = %s AND assessment_version = %s
                   LIMIT 1"""
        params = (str(episode_id), str(session_id), str(assessment_version))
    with _connect() as connection:
        row = connection.execute(query, params).fetchone()
    return dict(row) if row is not None else None


def get_causal_diagnostic_job_for_snapshot(
    snapshot_id: int,
    *,
    diagnostic_version: str | None = None,
    model_version: str | None = None,
) -> dict | None:
    """Return the latest job matching the requested versions."""
    with _connect() as connection:
        row = connection.execute(
            """SELECT * FROM causal_diagnostic_jobs
               WHERE snapshot_id = %s
                 AND (%s::text IS NULL OR diagnostic_version = %s)
                 AND (%s::text IS NULL OR model_version = %s)
               ORDER BY created_at DESC, job_id DESC
               LIMIT 1""",
            (
                int(snapshot_id),
                diagnostic_version,
                diagnostic_version,
                model_version,
                model_version,
            ),
        ).fetchone()
    return dict(row) if row is not None else None


def get_episode_diagnostic_bundle(
    snapshot_id: int,
    *,
    diagnostic_version: str,
    model_version: str,
    scenario_version: str | None = None,
    scenario_names: tuple[str, ...] = (),
) -> dict:
    """Fetch current diagnostic evidence using one connection and exact versions."""
    bundle = {"job": None, "result": None, "scenarios": []}
    with _connect() as connection:
        job_row = connection.execute(
            """SELECT job_id, snapshot_id, diagnostic_version, model_version,
                      status, error_message
               FROM causal_diagnostic_jobs
               WHERE snapshot_id = %s
                 AND diagnostic_version = %s
                 AND model_version = %s
               ORDER BY created_at DESC, job_id DESC
               LIMIT 1""",
            (int(snapshot_id), diagnostic_version, model_version),
        ).fetchone()
        if job_row is None:
            return bundle

        job = dict(job_row)
        bundle["job"] = job
        if job["status"] != "COMPLETE" or job.get("job_id") is None:
            return bundle

        result_row = connection.execute(
            """SELECT model_version, result_data
               FROM causal_diagnostic_results
               WHERE job_id = %s
                 AND diagnostic_version = %s
                 AND model_version = %s""",
            (int(job["job_id"]), diagnostic_version, model_version),
        ).fetchone()
        if result_row is None:
            return bundle

        result = dict(result_row)
        bundle["result"] = result
        if (
            scenario_version is not None
            and result.get("model_version") == model_version
            and scenario_names
        ):
            scenario_rows = connection.execute(
                """SELECT scenario_name, scenario_version, diagnostic_version,
                          model_version, scenario_data, result_data
                   FROM counterfactual_scenario_results
                   WHERE job_id = %s
                     AND scenario_version = %s
                     AND diagnostic_version = %s
                     AND model_version = %s
                     AND scenario_name = ANY(%s)
                   ORDER BY scenario_name""",
                (
                    int(job["job_id"]),
                    scenario_version,
                    diagnostic_version,
                    model_version,
                    list(scenario_names),
                ),
            ).fetchall()
            bundle["scenarios"] = [dict(row) for row in scenario_rows]
    return bundle


def get_causal_diagnostic_queue_summary() -> dict[str, int]:
    """Count pending snapshots and job states with a single aggregate query."""
    with _connect() as connection:
        row = connection.execute(
            """WITH eligible_snapshots AS (
                   SELECT snapshot.snapshot_id, snapshot.episode_id
                   FROM episode_trajectory_snapshots AS snapshot
                   JOIN near_miss_episodes AS episode
                     ON episode.episode_id = snapshot.episode_id
                    AND episode.interaction_id = snapshot.interaction_id
                   JOIN video_analysis_sessions AS session
                     ON session.session_id = snapshot.session_id
                   WHERE episode.completion_state = 'COMPLETE'
                     AND session.status = 'COMPLETED'
               ), job_counts AS (
                   SELECT COUNT(*) FILTER (WHERE status = 'RUNNING') AS running,
                          COUNT(*) FILTER (WHERE status = 'COMPLETE') AS complete,
                          COUNT(*) FILTER (WHERE status = 'FAILED') AS failed
                   FROM causal_diagnostic_jobs
               )
               SELECT (
                   SELECT COUNT(DISTINCT eligible.episode_id)
                   FROM eligible_snapshots AS eligible
                   WHERE NOT EXISTS (
                       SELECT 1 FROM causal_diagnostic_jobs AS job
                       WHERE job.snapshot_id = eligible.snapshot_id
                   )
               ) AS awaiting,
               job_counts.running, job_counts.complete, job_counts.failed
               FROM job_counts"""
        ).fetchone()
    return {key: int(row[key] or 0) for key in ("awaiting", "running", "complete", "failed")}


def get_episode_trajectory_snapshot(snapshot_id: int) -> dict | None:
    """Load a complete immutable snapshot and its pair/episode identities."""
    with _connect() as connection:
        row = connection.execute(
            """SELECT snapshot.*, episode.completion_state,
                      episode.close_reason AS episode_close_reason,
                      identity.pedestrian_track_id, identity.vehicle_track_id
               FROM episode_trajectory_snapshots AS snapshot
               JOIN near_miss_episodes AS episode
                 ON episode.episode_id = snapshot.episode_id
                AND episode.interaction_id = snapshot.interaction_id
               JOIN interaction_identities AS identity
                 ON identity.interaction_id = snapshot.interaction_id
               JOIN video_analysis_sessions AS session
                 ON session.session_id = snapshot.session_id
               WHERE snapshot.snapshot_id = %s
                 AND episode.completion_state = 'COMPLETE'
                 AND session.status = 'COMPLETED'""",
            (int(snapshot_id),),
        ).fetchone()
    return dict(row) if row is not None else None


def _validate_causal_job_lease(
    connection: psycopg.Connection,
    job_id: int,
    worker_id: str,
    fencing_token: int,
    *,
    lock: bool = True,
) -> dict:
    """Return a currently owned job or reject stale/unleased worker writes."""
    if not str(worker_id).strip():
        raise VideoLibraryError("Worker identity is required for this operation.")
    if isinstance(fencing_token, bool) or not isinstance(fencing_token, int) or fencing_token < 1:
        raise VideoLibraryError("A positive fencing token is required for this operation.")
    suffix = " FOR UPDATE" if lock else ""
    row = connection.execute(
        """SELECT * FROM causal_diagnostic_jobs WHERE job_id = %s""" + suffix,
        (int(job_id),),
    ).fetchone()
    if row is None:
        raise VideoLibraryError("The causal diagnostic job does not exist.")
    if (
        row["status"] != "RUNNING"
        or row["worker_id"] != worker_id
        or int(row["fencing_token"]) != int(fencing_token)
        or row["lease_expires_at"] is None
        or row["lease_expires_at"] <= datetime.now(timezone.utc)
    ):
        raise VideoLibraryError("The worker lease is expired or its fencing token is stale.")
    return dict(row)


def recover_expired_causal_diagnostic_jobs() -> dict[str, int]:
    """Return expired RUNNING jobs to QUEUED or mark exhausted jobs FAILED."""
    with _connect() as connection:
        failed = connection.execute(
            """UPDATE causal_diagnostic_jobs
               SET status = 'FAILED', worker_id = NULL, lease_expires_at = NULL,
                   heartbeat_at = now(), error_message = COALESCE(
                       error_message, 'Worker lease expired after maximum attempts.'
                   ), updated_at = now()
               WHERE status = 'RUNNING' AND lease_expires_at <= now()
                 AND attempts >= max_attempts
               RETURNING job_id"""
        ).fetchall()
        queued = connection.execute(
            """UPDATE causal_diagnostic_jobs
               SET status = 'QUEUED', worker_id = NULL, lease_expires_at = NULL,
                   heartbeat_at = now(), available_at = now(),
                   error_message = COALESCE(error_message, 'Worker lease expired; retrying.'),
                   updated_at = now()
               WHERE status = 'RUNNING' AND lease_expires_at <= now()
                 AND attempts < max_attempts
               RETURNING job_id"""
        ).fetchall()
    return {"queued": len(queued), "failed": len(failed)}


def claim_causal_diagnostic_job(
    worker_id: str,
    *,
    lease_seconds: float = 60.0,
    diagnostic_version: str | None = None,
    model_version: str | None = None,
    source_analysis_version: int | None = None,
) -> dict | None:
    """Atomically claim one available job using SKIP LOCKED and a fencing token."""
    worker_id = str(worker_id).strip()
    if not worker_id:
        raise VideoLibraryError("Worker identity is required.")
    if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, (int, float)) or not math.isfinite(lease_seconds) or lease_seconds <= 0:
        raise VideoLibraryError("Lease duration must be a positive finite number.")
    with _connect() as connection:
        connection.execute(
            """UPDATE causal_diagnostic_jobs
               SET status = CASE WHEN attempts >= max_attempts THEN 'FAILED' ELSE 'QUEUED' END,
                   worker_id = NULL, lease_expires_at = NULL, heartbeat_at = now(),
                   available_at = now(),
                   error_message = COALESCE(error_message, 'Worker lease expired; recovered.'),
                   updated_at = now()
               WHERE status = 'RUNNING' AND lease_expires_at <= now()"""
        )
        row = connection.execute(
            """WITH candidate AS (
                   SELECT job_id FROM causal_diagnostic_jobs
                   WHERE status = 'QUEUED' AND available_at <= now()
                     AND attempts < max_attempts
                     AND (%s::text IS NULL OR diagnostic_version = %s)
                     AND (%s::text IS NULL OR model_version = %s)
                     AND (
                         %s::integer IS NULL
                         OR EXISTS (
                             SELECT 1
                             FROM episode_trajectory_snapshots AS snapshot
                             WHERE snapshot.snapshot_id =
                                 causal_diagnostic_jobs.snapshot_id
                               AND snapshot.source_analysis_version = %s
                         )
                     )
                   ORDER BY available_at, created_at, job_id
                   FOR UPDATE SKIP LOCKED LIMIT 1
               )
               UPDATE causal_diagnostic_jobs AS job
               SET status = 'RUNNING', attempts = job.attempts + 1,
                   worker_id = %s,
                   lease_expires_at = now() + (%s * interval '1 second'),
                   heartbeat_at = now(), fencing_token = job.fencing_token + 1,
                   started_at = now(), completed_at = NULL,
                   error_message = NULL, updated_at = now()
               FROM candidate WHERE job.job_id = candidate.job_id
               RETURNING job.*""",
            (
                diagnostic_version,
                diagnostic_version,
                model_version,
                model_version,
                source_analysis_version,
                source_analysis_version,
                worker_id,
                float(lease_seconds),
            ),
        ).fetchone()
    return dict(row) if row is not None else None


def renew_causal_diagnostic_job_lease(
    job_id: int, worker_id: str, fencing_token: int, *, lease_seconds: float = 60.0
) -> bool:
    if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, (int, float)) or not math.isfinite(lease_seconds) or lease_seconds <= 0:
        raise VideoLibraryError("Lease duration must be a positive finite number.")
    with _connect() as connection:
        row = connection.execute(
            """UPDATE causal_diagnostic_jobs
               SET lease_expires_at = now() + (%s * interval '1 second'),
                   heartbeat_at = now(), updated_at = now()
               WHERE job_id = %s AND status = 'RUNNING' AND worker_id = %s
                 AND fencing_token = %s AND lease_expires_at > now()
               RETURNING job_id""",
            (float(lease_seconds), int(job_id), str(worker_id), int(fencing_token)),
        ).fetchone()
    return row is not None


def record_causal_diagnostic_job_failure(
    job_id: int,
    worker_id: str,
    fencing_token: int,
    error_message: str,
    *,
    retry_delay_seconds: float = 0.0,
) -> str:
    if isinstance(retry_delay_seconds, bool) or not isinstance(retry_delay_seconds, (int, float)) or not math.isfinite(retry_delay_seconds) or retry_delay_seconds < 0:
        raise VideoLibraryError("Retry delay must be a finite non-negative number.")
    message = str(error_message)[:4000] or "Unspecified diagnostic worker failure."
    with _connect() as connection:
        job = _validate_causal_job_lease(connection, job_id, worker_id, fencing_token)
        status = "QUEUED" if job["attempts"] < job["max_attempts"] else "FAILED"
        connection.execute(
            """UPDATE causal_diagnostic_jobs
               SET status = %s, worker_id = NULL, lease_expires_at = NULL,
                   available_at = now() + (%s * interval '1 second'),
                   error_message = %s, updated_at = now()
               WHERE job_id = %s""",
            (status, float(retry_delay_seconds), message, int(job_id)),
        )
    return status


def complete_causal_diagnostic_job(
    job_id: int,
    worker_id: str,
    fencing_token: int,
    required_scenarios: list[tuple[str, str]],
) -> None:
    """Complete a job only when its causal and declared scenario outputs exist."""
    with _connect() as connection:
        job = _validate_causal_job_lease(connection, job_id, worker_id, fencing_token)
        causal = connection.execute(
            """SELECT causal_result_id, result_data FROM causal_diagnostic_results
                WHERE job_id = %s AND input_fingerprint = %s
                AND diagnostic_version = %s AND model_version = %s""",
            (int(job_id), job["input_fingerprint"], job["diagnostic_version"], job["model_version"]),
        ).fetchone()
        if causal is None:
            raise VideoLibraryError("A causal diagnostic result must be persisted before completion.")
        if job["diagnostic_version"] == "episode-diagnostics-v2":
            calculation_status = causal["result_data"].get(
                "calculation_status"
            )

            if calculation_status == "INSUFFICIENT_DATA":
                expected_scenarios = set()
            elif calculation_status in {"COMPLETE", "CPA_UNAVAILABLE"}:
                expected_scenarios = {
                    ("reduced_vehicle_speed", "episode-counterfactual-v2"),
                    ("earlier_braking", "episode-counterfactual-v2"),
                    ("alternative_pedestrian_crossing_time", "episode-counterfactual-v2"),
                }
            else:
                raise VideoLibraryError(
                    "Unsupported diagnostic calculation status."
                )

            if (
                len(required_scenarios) != len(expected_scenarios)
                or set(required_scenarios) != expected_scenarios
            ):
                raise VideoLibraryError(
                    "Required counterfactual scenarios do not match the v2 contract."
                )

            persisted_rows = connection.execute(
                """SELECT scenario_name, scenario_version
                   FROM counterfactual_scenario_results
                   WHERE job_id = %s""",
                (int(job_id),),
            ).fetchall()

            persisted_scenarios = {
                (row["scenario_name"], row["scenario_version"])
                for row in persisted_rows
            }

            if persisted_scenarios != expected_scenarios:
                raise VideoLibraryError(
                    "Persisted counterfactual scenarios do not match the v2 contract."
                )

        for scenario_name, scenario_version in required_scenarios:
            scenario = connection.execute(
                """SELECT scenario_result_id FROM counterfactual_scenario_results
                   WHERE job_id = %s AND input_fingerprint = %s
                     AND scenario_name = %s AND scenario_version = %s
                     AND diagnostic_version = %s AND model_version = %s""",
                (int(job_id), job["input_fingerprint"], scenario_name, scenario_version,
                 job["diagnostic_version"], job["model_version"]),
            ).fetchone()
            if scenario is None:
                raise VideoLibraryError(
                    f"Required counterfactual scenario result is missing: {scenario_name}."
                )
        connection.execute(
            """UPDATE causal_diagnostic_jobs
               SET status = 'COMPLETE', worker_id = NULL, lease_expires_at = NULL,
                   completed_at = now(), heartbeat_at = now(), updated_at = now()
               WHERE job_id = %s""",
            (int(job_id),),
        )


def schedule_causal_diagnostic_job(
    snapshot_id: int,
    diagnostic_version: str,
    model_version: str,
    *,
    max_attempts: int = 3,
) -> dict:
    """Create or return the single diagnostic job for a snapshot/version pair."""
    diagnostic_version = str(diagnostic_version).strip()
    model_version = str(model_version).strip()
    if not diagnostic_version or not model_version:
        raise VideoLibraryError("Diagnostic and model versions are required.")
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise VideoLibraryError("Maximum diagnostic attempts must be a positive integer.")

    with _connect() as connection:
        existing = connection.execute(
            """SELECT * FROM causal_diagnostic_jobs
               WHERE snapshot_id = %s AND diagnostic_version = %s AND model_version = %s""",
            (int(snapshot_id), diagnostic_version, model_version),
        ).fetchone()
        if existing is not None:
            return dict(existing)

        snapshot = connection.execute(
            """SELECT snapshot.snapshot_id, snapshot.input_fingerprint
               FROM episode_trajectory_snapshots AS snapshot
               JOIN near_miss_episodes AS episode
                 ON episode.episode_id = snapshot.episode_id
                AND episode.interaction_id = snapshot.interaction_id
               WHERE snapshot.snapshot_id = %s
                 AND episode.completion_state = 'COMPLETE'""",
            (int(snapshot_id),),
        ).fetchone()
        if snapshot is None:
            raise VideoLibraryError(
                "A completed episode trajectory snapshot is required to schedule diagnostics."
            )
        connection.execute(
            """INSERT INTO causal_diagnostic_jobs (
                   snapshot_id, input_fingerprint, diagnostic_version,
                   model_version, max_attempts
               ) VALUES (%s, %s, %s, %s, %s)
               ON CONFLICT (snapshot_id, diagnostic_version, model_version) DO NOTHING""",
            (
                snapshot["snapshot_id"], snapshot["input_fingerprint"],
                diagnostic_version, model_version, max_attempts,
            ),
        )
        row = connection.execute(
            """SELECT * FROM causal_diagnostic_jobs
               WHERE snapshot_id = %s AND diagnostic_version = %s AND model_version = %s""",
            (int(snapshot_id), diagnostic_version, model_version),
        ).fetchone()
        return dict(row)


def get_causal_diagnostic_job(job_id: int) -> dict | None:
    with _connect() as connection:
        row = connection.execute(
            "SELECT * FROM causal_diagnostic_jobs WHERE job_id = %s",
            (int(job_id),),
        ).fetchone()
    return dict(row) if row is not None else None


def record_causal_diagnostic_result(
    job_id: int,
    result_data: dict,
    *,
    worker_id: str,
    fencing_token: int,
    causal_graph: dict | None = None,
    input_variables: dict | None = None,
    causal_effects: dict | None = None,
) -> int:
    """Persist the one causal result for a job without replacing prior output."""
    for label, value in (
        ("result_data", result_data), ("causal_graph", causal_graph),
        ("input_variables", input_variables), ("causal_effects", causal_effects),
    ):
        if value is not None and not isinstance(value, dict):
            raise VideoLibraryError(f"{label} must be a JSON object.")
    if not isinstance(result_data, dict):
        raise VideoLibraryError("result_data must be a JSON object.")

    now = datetime.now(timezone.utc)
    with _connect() as connection:
        job = _validate_causal_job_lease(connection, job_id, worker_id, fencing_token)
        row = connection.execute(
            """INSERT INTO causal_diagnostic_results (
                   job_id, input_fingerprint, diagnostic_version, model_version,
                   causal_graph, input_variables, causal_effects, result_data,
                   created_at, completed_at
               ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (job_id) DO NOTHING
               RETURNING causal_result_id""",
            (
                int(job_id), job["input_fingerprint"], job["diagnostic_version"],
                job["model_version"],
                Jsonb(causal_graph) if causal_graph is not None else None,
                Jsonb(input_variables) if input_variables is not None else None,
                Jsonb(causal_effects) if causal_effects is not None else None,
                Jsonb(result_data), now, now,
            ),
        ).fetchone()
        if row is None:
            row = connection.execute(
                """SELECT causal_result_id, input_fingerprint, diagnostic_version,
                          model_version, causal_graph, input_variables,
                          causal_effects, result_data
                   FROM causal_diagnostic_results WHERE job_id = %s""",
                (int(job_id),),
            ).fetchone()
            if (
                row is None
                or row["input_fingerprint"] != job["input_fingerprint"]
                or row["diagnostic_version"] != job["diagnostic_version"]
                or row["model_version"] != job["model_version"]
            ):
                raise VideoLibraryError("An existing causal result does not match this job input and version.")
            if job["diagnostic_version"] == "episode-diagnostics-v2":
                if (
                    row["causal_graph"] != causal_graph
                    or row["input_variables"] != input_variables
                    or row["causal_effects"] != causal_effects
                    or row["result_data"] != result_data
                ):
                    raise VideoLibraryError(
                        "Existing causal result differs from recalculated output."
                    )
    return int(row["causal_result_id"])


def get_causal_diagnostic_result(job_id: int) -> dict | None:
    with _connect() as connection:
        row = connection.execute(
            "SELECT * FROM causal_diagnostic_results WHERE job_id = %s",
            (int(job_id),),
        ).fetchone()
    return dict(row) if row is not None else None


def record_counterfactual_scenario_result(
    job_id: int,
    scenario_name: str,
    scenario_version: str,
    scenario_data: dict,
    result_data: dict,
    *,
    worker_id: str,
    fencing_token: int,
) -> int:
    """Persist one immutable scenario/version result for a diagnostic job."""
    scenario_name = str(scenario_name).strip()
    scenario_version = str(scenario_version).strip()
    if not scenario_name or not scenario_version:
        raise VideoLibraryError("Scenario name and version are required.")
    if not isinstance(scenario_data, dict) or not isinstance(result_data, dict):
        raise VideoLibraryError("Scenario and result data must be JSON objects.")

    now = datetime.now(timezone.utc)
    with _connect() as connection:
        job = _validate_causal_job_lease(connection, job_id, worker_id, fencing_token)
        row = connection.execute(
            """INSERT INTO counterfactual_scenario_results (
                   job_id, input_fingerprint, scenario_name, scenario_version,
                   diagnostic_version, model_version, scenario_data, result_data,
                   created_at, completed_at
               ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (job_id, scenario_name, scenario_version) DO NOTHING
               RETURNING scenario_result_id""",
            (
                int(job_id), job["input_fingerprint"], scenario_name,
                scenario_version, job["diagnostic_version"], job["model_version"],
                Jsonb(scenario_data), Jsonb(result_data), now, now,
            ),
        ).fetchone()
        if row is None:
            row = connection.execute(
                """SELECT scenario_result_id, input_fingerprint,
                          diagnostic_version, model_version,
                          scenario_data, result_data
                   FROM counterfactual_scenario_results
                   WHERE job_id = %s AND scenario_name = %s AND scenario_version = %s""",
                (int(job_id), scenario_name, scenario_version),
            ).fetchone()
            if (
                row is None
                or row["input_fingerprint"] != job["input_fingerprint"]
                or row["diagnostic_version"] != job["diagnostic_version"]
                or row["model_version"] != job["model_version"]
            ):
                raise VideoLibraryError("An existing scenario result does not match this job input and version.")
            if job["diagnostic_version"] == "episode-diagnostics-v2":
                if (
                    row["scenario_data"] != scenario_data
                    or row["result_data"] != result_data
                ):
                    raise VideoLibraryError(
                        "Existing scenario result differs from recalculated output."
                    )
    return int(row["scenario_result_id"])


def list_counterfactual_scenario_results(job_id: int) -> list[dict]:
    with _connect() as connection:
        rows = connection.execute(
            """SELECT * FROM counterfactual_scenario_results
               WHERE job_id = %s ORDER BY scenario_name, scenario_version""",
            (int(job_id),),
        ).fetchall()
    return [dict(row) for row in rows]


def get_alert_settings() -> dict:
    with _connect() as connection:
        row = connection.execute(
            "SELECT setting_json FROM app_settings WHERE setting_key = 'alert_settings'"
        ).fetchone()
    if row is None:
        return dict(DEFAULT_ALERT_SETTINGS)
    saved = row["setting_json"]
    if not isinstance(saved, dict):
        try:
            saved = json.loads(saved)
        except (TypeError, json.JSONDecodeError) as exc:
            raise VideoLibraryError(
                "Saved alert settings are invalid; review or reset the configuration."
            ) from exc
    return {**DEFAULT_ALERT_SETTINGS, **saved}


def save_alert_settings(settings: dict) -> dict:
    medium_threshold = settings.get("medium_threshold")
    high_threshold = settings.get("high_threshold")
    min_observations = settings.get("min_consecutive_observations")
    duplicate_window = settings.get("duplicate_window_seconds")

    if (
        not isinstance(medium_threshold, (int, float))
        or isinstance(medium_threshold, bool)
        or not math.isfinite(medium_threshold)
        or not isinstance(high_threshold, (int, float))
        or isinstance(high_threshold, bool)
        or not math.isfinite(high_threshold)
        or not 0 <= medium_threshold < high_threshold <= 1
    ):
        raise VideoLibraryError("Risk thresholds must satisfy 0 ≤ medium < high ≤ 1.")
    if (
        not isinstance(min_observations, int)
        or isinstance(min_observations, bool)
        or not 1 <= min_observations <= 100
    ):
        raise VideoLibraryError(
            "Minimum consecutive observations must be an integer from 1 to 100."
        )
    if (
        not isinstance(duplicate_window, (int, float))
        or isinstance(duplicate_window, bool)
        or not math.isfinite(duplicate_window)
        or duplicate_window < 0
        or duplicate_window > 300
    ):
        raise VideoLibraryError(
            "Duplicate suppression window must be between 0 and 300 seconds."
        )
    for key in (
        "duplicate_suppression", "sound_notifications", "show_low",
        "show_medium", "show_high",
    ):
        if not isinstance(settings.get(key), bool):
            raise VideoLibraryError(f"Alert setting '{key}' must be enabled or disabled.")

    normalized = {
        **DEFAULT_ALERT_SETTINGS,
        "medium_threshold": float(medium_threshold),
        "high_threshold": float(high_threshold),
        "min_consecutive_observations": min_observations,
        "duplicate_window_seconds": float(duplicate_window),
        **{
            key: settings[key]
            for key in (
                "duplicate_suppression", "sound_notifications",
                "show_low", "show_medium", "show_high",
            )
        },
    }

    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO app_settings (setting_key, setting_json, updated_at)
            VALUES ('alert_settings', %s, %s)
            ON CONFLICT (setting_key) DO UPDATE SET
                setting_json = EXCLUDED.setting_json,
                updated_at = EXCLUDED.updated_at
            """,
            (Jsonb(normalized), datetime.now(timezone.utc)),
        )
    return normalized


def get_alert_reviews() -> dict[tuple[str, str], str]:
    with _connect() as connection:
        rows = connection.execute(
            "SELECT video_id, event_id, status FROM alert_reviews"
        ).fetchall()
    return {(row["video_id"], row["event_id"]): row["status"] for row in rows}


def set_alert_status(video_id: str, event_id: str, status: str) -> None:
    if status not in ALERT_STATUSES:
        raise VideoLibraryError(
            f"Alert status must be one of: {', '.join(sorted(ALERT_STATUSES))}."
        )
    if not video_id or not event_id:
        raise VideoLibraryError(
            "A saved video ID and event ID are required to update alert status."
        )
    with _connect() as connection:
        exists = connection.execute(
            "SELECT 1 FROM videos WHERE video_id = %s", (video_id,)
        ).fetchone()
        if exists is None:
            raise VideoLibraryError(
                "This alert's source video is no longer in the saved library."
            )
        connection.execute(
            """
            INSERT INTO alert_reviews (video_id, event_id, status, updated_at)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (video_id, event_id) DO UPDATE SET
                status = EXCLUDED.status,
                updated_at = EXCLUDED.updated_at
            """,
            (video_id, event_id, status, datetime.now(timezone.utc)),
        )


def get_mqtt_delivery(video_id: str, event_id: str) -> dict | None:
    """Retrieve the hardware delivery record for one video event."""
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT video_id, event_id, interaction_id, episode_id, risk_level,
                   delivery_status, published_at, broker_acknowledged_at,
                   device_acknowledged_at, attempt_count, last_error, updated_at
            FROM mqtt_delivery_log
            WHERE video_id = %s AND event_id = %s
            """,
            (video_id, event_id),
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["published_at"] = _as_iso(result.get("published_at"))
    result["broker_acknowledged_at"] = _as_iso(result.get("broker_acknowledged_at"))
    result["device_acknowledged_at"] = _as_iso(result.get("device_acknowledged_at"))
    result["updated_at"] = _as_iso(result.get("updated_at"))
    return result


def record_mqtt_delivery(
    video_id: str,
    event_id: str,
    risk_level: str,
    delivery_status: str,
    interaction_id: str | None = None,
    episode_id: str | None = None,
    last_error: str | None = None,
) -> dict:
    """Update a delivery row; PUBLISHED means broker QoS acknowledgement only."""
    if not video_id or not event_id:
        raise VideoLibraryError("Video ID and event ID are required.")
    if risk_level not in {"LOW", "MEDIUM", "HIGH"}:
        raise VideoLibraryError(
            "Hardware risk level must be LOW, MEDIUM, or HIGH."
        )
    if delivery_status not in {"PENDING", "PUBLISHED", "FAILED"}:
        raise VideoLibraryError("Invalid MQTT delivery status.")

    now = datetime.now(timezone.utc)
    published_at = now if delivery_status == "PUBLISHED" else None
    with _connect() as connection:
        if interaction_id and connection.execute(
            "SELECT 1 FROM interaction_identities WHERE interaction_id = %s AND video_id = %s",
            (interaction_id, video_id),
        ).fetchone() is None:
            raise VideoLibraryError("MQTT interaction ID does not belong to this video.")
        if episode_id and connection.execute(
            """SELECT 1 FROM near_miss_episodes
               WHERE episode_id = %s AND interaction_id = %s AND video_id = %s""",
            (episode_id, interaction_id, video_id),
        ).fetchone() is None:
            raise VideoLibraryError("MQTT episode does not belong to this interaction and video.")
        connection.execute(
            """
            INSERT INTO mqtt_delivery_log (
                video_id, event_id, interaction_id, episode_id, risk_level,
                delivery_status, published_at, broker_acknowledged_at,
                device_acknowledged_at, last_error, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NULL, %s, %s)
            ON CONFLICT (video_id, event_id) DO UPDATE SET
                interaction_id = COALESCE(EXCLUDED.interaction_id, mqtt_delivery_log.interaction_id),
                episode_id = COALESCE(EXCLUDED.episode_id, mqtt_delivery_log.episode_id),
                risk_level = EXCLUDED.risk_level,
                delivery_status = EXCLUDED.delivery_status,
                published_at = EXCLUDED.published_at,
                broker_acknowledged_at = EXCLUDED.broker_acknowledged_at,
                last_error = EXCLUDED.last_error,
                updated_at = EXCLUDED.updated_at
            """,
            (
                video_id, event_id, interaction_id, episode_id, risk_level,
                delivery_status, published_at, published_at, last_error, now,
            ),
        )
    return get_mqtt_delivery(video_id, event_id)


def record_mqtt_delivery_attempt(video_id: str, event_id: str) -> None:
    """Increment the attempt count for a delivery already claimed as PENDING."""
    with _connect() as connection:
        connection.execute(
            """UPDATE mqtt_delivery_log
               SET attempt_count = attempt_count + 1, updated_at = %s
               WHERE video_id = %s AND event_id = %s AND delivery_status = 'PENDING'""",
            (datetime.now(timezone.utc), video_id, event_id),
        )


def claim_mqtt_delivery(
    video_id: str,
    event_id: str,
    risk_level: str,
    stale_after_seconds: int = 60,
    interaction_id: str | None = None,
    episode_id: str | None = None,
) -> bool:
    """Atomically claim an event for MQTT publishing.

    PostgreSQL performs the claim in one INSERT/ON CONFLICT statement.
    Only one concurrent caller can receive True. A FAILED or stale PENDING
    claim can be retried; a PUBLISHED claim cannot.
    """
    if not video_id or not event_id:
        raise VideoLibraryError("Video ID and event ID are required.")
    if risk_level not in {"LOW", "MEDIUM", "HIGH"}:
        raise VideoLibraryError(
            "Hardware risk level must be LOW, MEDIUM, or HIGH."
        )
    if not isinstance(stale_after_seconds, int) or stale_after_seconds < 1:
        raise VideoLibraryError("Stale timeout must be at least one second.")


    now = datetime.now(timezone.utc)
    stale_before = now - timedelta(seconds=stale_after_seconds)
    with _connect() as connection:
        if interaction_id and connection.execute(
            "SELECT 1 FROM interaction_identities WHERE interaction_id = %s AND video_id = %s",
            (interaction_id, video_id),
        ).fetchone() is None:
            raise VideoLibraryError("MQTT interaction ID does not belong to this video.")
        if episode_id and connection.execute(
            """SELECT 1 FROM near_miss_episodes
               WHERE episode_id = %s AND interaction_id = %s AND video_id = %s""",
            (episode_id, interaction_id, video_id),
        ).fetchone() is None:
            raise VideoLibraryError("MQTT episode does not belong to this interaction and video.")
        row = connection.execute(
            """
            INSERT INTO mqtt_delivery_log (
                video_id, event_id, interaction_id, episode_id, risk_level,
                delivery_status, published_at, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, 'PENDING', NULL, %s)
            ON CONFLICT (video_id, event_id) DO UPDATE SET
                interaction_id = COALESCE(EXCLUDED.interaction_id, mqtt_delivery_log.interaction_id),
                episode_id = COALESCE(EXCLUDED.episode_id, mqtt_delivery_log.episode_id),
                risk_level = EXCLUDED.risk_level,
                delivery_status = 'PENDING',
                published_at = NULL,
                broker_acknowledged_at = NULL,
                last_error = NULL,
                updated_at = EXCLUDED.updated_at
            WHERE mqtt_delivery_log.delivery_status = 'FAILED'
               OR (
                    mqtt_delivery_log.delivery_status = 'PENDING'
                    AND mqtt_delivery_log.updated_at <= %s
               )
            RETURNING delivery_id
            """,
            (video_id, event_id, interaction_id, episode_id, risk_level, now, stale_before),
        ).fetchone()
    return row is not None
