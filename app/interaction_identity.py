"""Canonical identities shared by live warnings and finalized events."""

from __future__ import annotations

def interaction_id(video_id: str, pedestrian_track_id: int, vehicle_track_id: int) -> str:
    """Return a stable, video-scoped identifier for a tracked road-user pair."""
    if not isinstance(video_id, str) or not video_id.strip():
        raise ValueError("A non-empty video ID is required for interaction identity.")
    pedestrian_id = int(pedestrian_track_id)
    vehicle_id = int(vehicle_track_id)
    if pedestrian_id < 0 or vehicle_id < 0:
        raise ValueError("Track IDs must be non-negative integers.")
    return f"{video_id}-P{pedestrian_id}-V{vehicle_id}"


def episode_identity(interaction_id_value: str, start_frame: int) -> str:
    """Build a repeatable identity for one encounter of an existing pair.

    The pair ID remains stable across episodes. Each episode is keyed by its
    first qualifying frame, which also keeps a repeat analysis of the same clip
    idempotent.
    """
    frame = int(start_frame)
    if frame < 0:
        raise ValueError("Episode start frame must be non-negative.")
    if not interaction_id_value:
        raise ValueError("Pair interaction ID is required for episode identity.")
    return f"{interaction_id_value}-E{frame:08d}"
