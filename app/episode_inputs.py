"""Deterministic, episode-scoped trajectory snapshots for future diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from app.interaction_identity import (
    episode_identity as make_episode_identity,
    interaction_id as make_interaction_id,
)


EPISODE_PRE_CONTEXT_SECONDS = 1.0
MIN_SYNCHRONIZED_OBSERVATIONS = 2
EPISODE_CLOSE_REASONS = {
    "SEPARATION",
    "PARTICIPANT_MISSING",
    "VIDEO_END",
}


def _canonical_fingerprint(payload: dict[str, Any]) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _track_snapshot(
    tracked_objects: dict[int, dict],
    track_id: int,
    expected_classes: set[int],
    context_start_time: float,
    end_time: float,
) -> list[dict[str, Any]]:
    track = tracked_objects.get(int(track_id))
    if not isinstance(track, dict):
        return []
    observations = []
    for item in track.get("observations", []):
        try:
            frame = int(item["frame"])
            timestamp = float(item["time"])
            x = float(item["x"])
            y = float(item["y"])
            class_id = int(item["class_id"])
            confidence = float(item.get("confidence", 0.0))
            box = [float(value) for value in item["box"]]
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if frame < 0 or timestamp < 0 or class_id not in expected_classes or not all(
            math.isfinite(value) for value in (timestamp, x, y, confidence, *box)
        ):
            continue
        if timestamp < context_start_time or timestamp > end_time:
            continue
        observations.append({
            "frame": frame,
            "time_seconds": timestamp,
            "x_px": x,
            "y_px": y,
            "box_px": box,
            "confidence": confidence,
            "class_id": class_id,
        })
    return sorted(observations, key=lambda point: (point["frame"], point["time_seconds"]))


def build_episode_inputs(
    episodes: list[dict],
    tracked_objects: dict[int, dict],
    *,
    source_analysis_version: int,
    source_model: str,
    pre_context_seconds: float = EPISODE_PRE_CONTEXT_SECONDS,
) -> list[dict[str, Any]]:
    """Build reproducible episode windows without changing pair-level events.

    A one-second pre-episode interval is included when observations exist. A
    snapshot is complete only when both tracks have at least two synchronized
    observations; otherwise the lifecycle record is marked incomplete and no
    diagnostic input snapshot is eligible for persistence.
    """
    if source_analysis_version < 1:
        raise ValueError("Source analysis version must be positive.")
    if not source_model:
        raise ValueError("Source model is required.")
    if not math.isfinite(pre_context_seconds) or pre_context_seconds < 0:
        raise ValueError("Pre-context duration must be finite and non-negative.")

    results = []
    for episode in episodes:
        try:
            interaction_id = str(episode["interaction_id"])
            episode_id = str(episode["episode_id"])
            pedestrian_id = int(episode["pedestrian_track_id"])
            vehicle_id = int(episode["vehicle_track_id"])
            start_frame = int(episode["start_frame"])
            end_frame = int(episode["end_frame"])
            start_time = float(episode["start_time_seconds"])
            end_time = float(episode["end_time_seconds"])
            close_reason = str(episode["close_reason"])
            video_id = str(episode["video_id"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Episode lifecycle metadata is incomplete.") from exc

        if close_reason not in EPISODE_CLOSE_REASONS:
            raise ValueError("Only normally closed episodes can produce input snapshots.")
        if interaction_id != make_interaction_id(video_id, pedestrian_id, vehicle_id):
            raise ValueError("Episode interaction identity does not match its tracks and video.")
        if episode_id != make_episode_identity(interaction_id, start_frame):
            raise ValueError("Episode identity does not match its pair and start frame.")
        if (
            start_frame < 0
            or end_frame < start_frame
            or not math.isfinite(start_time)
            or not math.isfinite(end_time)
            or start_time < 0
            or end_time < start_time
        ):
            raise ValueError("Episode boundaries are invalid.")

        context_start_time = max(0.0, start_time - pre_context_seconds)
        pedestrian = _track_snapshot(
            tracked_objects, pedestrian_id, {0}, context_start_time, end_time
        )
        vehicle = _track_snapshot(
            tracked_objects, vehicle_id, {2, 3, 5, 7}, context_start_time, end_time
        )
        pedestrian_frames = {point["frame"] for point in pedestrian}
        vehicle_frames = {point["frame"] for point in vehicle}
        synchronized_count = len(pedestrian_frames & vehicle_frames)
        complete = (
            len(pedestrian) >= MIN_SYNCHRONIZED_OBSERVATIONS
            and len(vehicle) >= MIN_SYNCHRONIZED_OBSERVATIONS
            and synchronized_count >= MIN_SYNCHRONIZED_OBSERVATIONS
        )

        context_frames = [
            point["frame"]
            for point in (*pedestrian, *vehicle)
            if point["time_seconds"] < start_time
        ]
        context_start_frame = min(context_frames, default=start_frame)
        track_data = {
            "pedestrian": {"track_id": pedestrian_id, "observations": pedestrian},
            "vehicle": {"track_id": vehicle_id, "observations": vehicle},
        }
        units = {
            "time": "s",
            "position": "px",
            "speed": "px/s",
            "box": "px",
        }
        fingerprint_payload = {
            "video_id": video_id,
            "interaction_id": interaction_id,
            "episode_id": episode_id,
            "source_analysis_version": int(source_analysis_version),
            "source_model": str(source_model),
            "context_start_frame": context_start_frame,
            "context_start_time_seconds": context_start_time,
            "start_frame": start_frame,
            "start_time_seconds": start_time,
            "end_frame": end_frame,
            "end_time_seconds": end_time,
            "close_reason": close_reason,
            "units": units,
            "track_data": track_data,
        }
        results.append({
            **fingerprint_payload,
            "completion_state": "COMPLETE" if complete else "INCOMPLETE",
            "incomplete_reason": None if complete else "INSUFFICIENT_SYNCHRONIZED_TRACK_DATA",
            "input_fingerprint": _canonical_fingerprint(fingerprint_payload) if complete else None,
        })
    return results


def verify_episode_input_fingerprint(snapshot: dict[str, Any]) -> bool:
    """Validate that a supplied fingerprint matches its immutable payload."""
    fingerprint = snapshot.get("input_fingerprint")
    payload = {
        key: value
        for key, value in snapshot.items()
        if key not in {"input_fingerprint", "completion_state", "incomplete_reason"}
    }
    return isinstance(fingerprint, str) and fingerprint == _canonical_fingerprint(payload)
