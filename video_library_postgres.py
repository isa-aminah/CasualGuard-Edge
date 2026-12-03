"""PostgreSQL-backed implementation of the CausalGuard video library.

This module intentionally mirrors the public API in video_library.py.
It is a separate backend: do not replace video_library.py until the
PostgreSQL-specific tests and application checks have passed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import BinaryIO, Iterator

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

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
    """Read connection settings from environment, Streamlit secrets, or local TOML."""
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

    settings["port"] = int(settings["port"])
    return settings


@contextmanager
def _connect() -> Iterator[psycopg.Connection]:
    """Open a PostgreSQL connection and commit/rollback as one unit of work."""
    settings = _postgres_settings()
    connection = psycopg.connect(**settings, row_factory=dict_row)
    try:
        with connection.transaction():
            yield connection
    finally:
        connection.close()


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


def record_analysis(video_id: str, result: dict) -> None:
    """Persist a complete analysis run plus normalized event and trajectory rows."""
    processed_filename = Path(result["processed_filename"]).name
    if processed_filename != f"{video_id}_tracked.mp4" or not re.fullmatch(
        r"[0-9a-f]{64}_tracked\.mp4", processed_filename
    ):
        raise VideoLibraryError("The generated analysis video filename is invalid.")

    now = datetime.now(timezone.utc)
    events = result.get("events") or []
    with _connect() as connection:
        video_exists = connection.execute(
            "SELECT 1 FROM videos WHERE video_id = %s", (video_id,)
        ).fetchone()
        if video_exists is None:
            raise VideoLibraryError("This video is no longer in the saved library.")

        # Reanalysis replaces the previous run; dependent normalized rows cascade.
        connection.execute("DELETE FROM analysis_runs WHERE video_id = %s", (video_id,))

        analysis_data = dict(result)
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
            interaction_id = connection.execute(
                """
                INSERT INTO interaction_events (
                    analysis_id, event_id, interaction,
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
                    %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                RETURNING interaction_id
                """,
                (
                    analysis_id,
                    event["event_id"],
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
                    connection.execute(
                        """
                        INSERT INTO trajectory_data (
                            interaction_id, road_user_type, point_index,
                            timestamp_seconds, x_coordinate, y_coordinate
                        ) VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            interaction_id, road_user, point_index,
                            float(point[0]), float(point[1]), float(point[2]),
                        ),
                    )

        connection.execute("DELETE FROM alert_reviews WHERE video_id = %s", (video_id,))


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
            SELECT video_id, event_id, risk_level, delivery_status,
                   published_at, updated_at
            FROM mqtt_delivery_log
            WHERE video_id = %s AND event_id = %s
            """,
            (video_id, event_id),
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["published_at"] = _as_iso(result.get("published_at"))
    result["updated_at"] = _as_iso(result.get("updated_at"))
    return result


def record_mqtt_delivery(
    video_id: str,
    event_id: str,
    risk_level: str,
    delivery_status: str,
) -> dict:
    """Create or update the hardware delivery status for one event."""
    if not video_id or not event_id:
        raise VideoLibraryError("Video ID and event ID are required.")
    if risk_level not in {"MEDIUM", "HIGH"}:
        raise VideoLibraryError("Hardware risk level must be MEDIUM or HIGH.")
    if delivery_status not in {"PENDING", "PUBLISHED", "FAILED"}:
        raise VideoLibraryError("Invalid MQTT delivery status.")

    now = datetime.now(timezone.utc)
    published_at = now if delivery_status == "PUBLISHED" else None
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO mqtt_delivery_log (
                video_id, event_id, risk_level,
                delivery_status, published_at, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (video_id, event_id) DO UPDATE SET
                risk_level = EXCLUDED.risk_level,
                delivery_status = EXCLUDED.delivery_status,
                published_at = EXCLUDED.published_at,
                updated_at = EXCLUDED.updated_at
            """,
            (video_id, event_id, risk_level, delivery_status, published_at, now),
        )
    return get_mqtt_delivery(video_id, event_id)


def claim_mqtt_delivery(
    video_id: str,
    event_id: str,
    risk_level: str,
    stale_after_seconds: int = 60,
) -> bool:
    """Atomically claim an event for MQTT publishing.

    PostgreSQL performs the claim in one INSERT/ON CONFLICT statement.
    Only one concurrent caller can receive True. A FAILED or stale PENDING
    claim can be retried; a PUBLISHED claim cannot.
    """
    if not video_id or not event_id:
        raise VideoLibraryError("Video ID and event ID are required.")
    if risk_level not in {"MEDIUM", "HIGH"}:
        raise VideoLibraryError("Hardware risk level must be MEDIUM or HIGH.")
    if not isinstance(stale_after_seconds, int) or stale_after_seconds < 1:
        raise VideoLibraryError("Stale timeout must be at least one second.")

    now = datetime.now(timezone.utc)
    stale_before = now - timedelta(seconds=stale_after_seconds)
    with _connect() as connection:
        row = connection.execute(
            """
            INSERT INTO mqtt_delivery_log (
                video_id, event_id, risk_level,
                delivery_status, published_at, updated_at
            )
            VALUES (%s, %s, %s, 'PENDING', NULL, %s)
            ON CONFLICT (video_id, event_id) DO UPDATE SET
                risk_level = EXCLUDED.risk_level,
                delivery_status = 'PENDING',
                published_at = NULL,
                updated_at = EXCLUDED.updated_at
            WHERE mqtt_delivery_log.delivery_status = 'FAILED'
               OR (
                    mqtt_delivery_log.delivery_status = 'PENDING'
                    AND mqtt_delivery_log.updated_at <= %s
               )
            RETURNING delivery_id
            """,
            (video_id, event_id, risk_level, now, stale_before),
        ).fetchone()
    return row is not None
