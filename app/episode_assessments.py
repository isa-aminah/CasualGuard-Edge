"""In-memory final assessments scoped to completed live episodes.

Pair-level events remain a separate legacy summary. An assessment is computed
from trajectory anchors inside one episode; short pre-episode context is used
only by the local velocity fit at those anchors.
"""

from __future__ import annotations

import math
from typing import Any

from app.interaction_identity import episode_identity, interaction_id
from app.episode_inputs import (
    _role_assignments,
    _track_snapshot,
    MIN_SYNCHRONIZED_OBSERVATIONS,
    EPISODE_PRE_CONTEXT_SECONDS,
)

ASSESSMENT_STATUSES = frozenset({
    "QUALIFIED", "NOT_QUALIFIED", "ROLE_CONFLICT", "INSUFFICIENT_DATA",
    "OUTSIDE_EPISODE_BOUNDS",
})
from app.versions import ASSESSMENT_VERSION
ASSESSMENT_POLICY_VERSION = "tcpa-dcpa-closing-rate-v2"
PRE_EPISODE_CONTEXT_SECONDS = EPISODE_PRE_CONTEXT_SECONDS

def event_frame_in_episode_bounds(event: dict, episode: dict) -> bool:
    """Whether a pair-level event's closest frame lies inside this episode.

    Pair identity alone is intentionally insufficient for episode attachment.
    This helper never mutates either persisted event or episode data.
    """
    if event.get("interaction_id") != episode.get("interaction_id"):
        return False
    try:
        closest_frame = int(event["closest_frame"])
        start_frame = int(episode["start_frame"])
        end_frame = int(episode["end_frame"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return start_frame <= closest_frame <= end_frame


def matching_episodes_for_event(
    event: dict,
    episodes: list[dict],
    *,
    interaction_id: str | None = None,
) -> list[dict]:
    """Return only persisted episodes containing this event's closest frame."""
    if not isinstance(event, dict):
        return []
    event_pair_id = event.get("interaction_id") or interaction_id
    if not event_pair_id:
        return []
    evidence = (
        event
        if event.get("interaction_id") == event_pair_id
        else {**event, "interaction_id": str(event_pair_id)}
    )
    return [
        episode
        for episode in episodes
        if event_frame_in_episode_bounds(evidence, episode)
    ]


def _path_for_episode(
    tracked_objects: dict[int, dict],
    track_id: int,
    expected_classes: set[int],
    start_frame: int,
    end_frame: int,
    start_time: float,
    end_time: float,
) -> tuple[list[list[float]], list[dict]]:
    observations = _track_snapshot(
        tracked_objects,
        track_id,
        expected_classes,
        max(0.0, start_time - PRE_EPISODE_CONTEXT_SECONDS),
        end_time,
        start_frame,
        end_frame,
        start_time,
    )

    path = [
        [
            point["time_seconds"],
            point["x_px"],
            point["y_px"],
        ]
        for point in observations
    ]

    return path, observations


def _base_assessment(episode: dict, roles: dict[int, dict]) -> dict[str, Any]:
    pedestrian_id = int(episode["pedestrian_track_id"])
    vehicle_id = int(episode["vehicle_track_id"])
    return {
        "interaction_id": str(episode["interaction_id"]),
        "episode_id": str(episode["episode_id"]),
        "pedestrian_track_id": pedestrian_id,
        "vehicle_track_id": vehicle_id,
        "start_frame": int(episode["start_frame"]),
        "end_frame": int(episode["end_frame"]),
        "start_time_seconds": float(episode["start_time_seconds"]),
        "end_time_seconds": float(episode["end_time_seconds"]),
        "role_evidence": {
            "pedestrian_track": roles.get(pedestrian_id),
            "vehicle_track": roles.get(vehicle_id),
        },
        "qualification_policy": "episode_bounded_existing_tcpa_dcpa_closing_rate_rules",
        "assessment_version": ASSESSMENT_VERSION,
        "policy_version": ASSESSMENT_POLICY_VERSION,
        "metrics": None,
        "status": "INSUFFICIENT_DATA",
        "reason": "INSUFFICIENT_SYNCHRONIZED_EPISODE_OBSERVATIONS",
        "closest_frame": None,
    }


def build_episode_final_assessments(
    episodes: list[dict],
    tracked_objects: dict[int, dict],
    *,
    fps: float,
) -> list[dict[str, Any]]:
    """Return one explainable, non-persisted assessment per closed episode."""
    if not math.isfinite(float(fps)) or fps <= 0:
        raise ValueError("FPS must be finite and positive.")
    # Import lazily to avoid a module cycle: video_processing calls this builder.
    from app.video_processing import calculate_cpa_metrics, qualifies_near_miss

    roles = _role_assignments(tracked_objects)
    assessments = []
    for episode in episodes:
        item = _base_assessment(episode, roles)
        video_id = str(episode["video_id"])
        interaction = item["interaction_id"]
        episode_id = item["episode_id"]
        if interaction != interaction_id(video_id, item["pedestrian_track_id"], item["vehicle_track_id"]):
            raise ValueError("Episode interaction identity does not match its tracks and video.")
        if episode_id != episode_identity(interaction, item["start_frame"]):
            raise ValueError("Episode identity does not match its pair and start frame.")
        start_frame, end_frame = item["start_frame"], item["end_frame"]
        start_time, end_time = item["start_time_seconds"], item["end_time_seconds"]
        if (
            start_frame < 0
            or end_frame < start_frame
            or not math.isfinite(start_time)
            or not math.isfinite(end_time)
            or start_time < 0
            or end_time < start_time
        ):
            raise ValueError("Episode boundaries are invalid.")

        ped_role = item["role_evidence"]["pedestrian_track"] or {}
        veh_role = item["role_evidence"]["vehicle_track"] or {}
        if ped_role.get("conflict") or veh_role.get("conflict"):
            item.update(status="ROLE_CONFLICT", reason="CONFLICTING_ROLE_EVIDENCE")
            assessments.append(item)
            continue
        if ped_role.get("role") != "pedestrian" or veh_role.get("role") != "vehicle":
            item.update(status="INSUFFICIENT_DATA", reason="ROAD_USER_ROLE_UNCERTAIN")
            assessments.append(item)
            continue

        try:
            ped_path, ped_observations = _path_for_episode(
                tracked_objects,
                item["pedestrian_track_id"],
                {0},
                start_frame,
                end_frame,
                start_time,
                end_time,
            )
            veh_path, veh_observations = _path_for_episode(
                tracked_objects,
                item["vehicle_track_id"],
                {2, 3, 5, 7},
                start_frame,
                end_frame,
                start_time,
                end_time,
            )
        except ValueError:
            item.update(
                status="INSUFFICIENT_DATA",
                reason="INCONSISTENT_TRACK_OBSERVATIONS",
            )
            assessments.append(item)
            continue

        ped_samples = {
            (obs["frame"], obs["time_seconds"])
            for obs in ped_observations
        }
        veh_samples = {
            (obs["frame"], obs["time_seconds"])
            for obs in veh_observations
        }

        synchronized_samples = ped_samples & veh_samples

        in_episode_samples = {
            (frame, timestamp)
            for frame, timestamp in synchronized_samples
            if start_frame <= frame <= end_frame
            and start_time <= timestamp <= end_time
        }

        item["episode_observation_count"] = len(
            in_episode_samples
        )

        item["pre_episode_context_observations"] = sum(
            1 for obs in (*ped_observations, *veh_observations)
            if obs["time_seconds"] < start_time
        )

        if (
            len(in_episode_samples)
            < MIN_SYNCHRONIZED_OBSERVATIONS
        ):
            assessments.append(item)
            continue

        synchronized_times = {
            timestamp
            for _, timestamp in synchronized_samples
        }
        frame_by_time = {
            timestamp: frame
            for frame, timestamp in synchronized_samples
        }

        episode_candidate_times = {
            timestamp
            for _, timestamp in in_episode_samples
        }

        ped_path = [
            point for point in ped_path
            if point[0] in synchronized_times
        ]
        veh_path = [
            point for point in veh_path
            if point[0] in synchronized_times
        ]

        unbounded = calculate_cpa_metrics(
            ped_path,
            veh_path,
            eligible_only=True,
        )

        if unbounded is None:
            unbounded = calculate_cpa_metrics(
                ped_path,
                veh_path,
            )

        bounded = calculate_cpa_metrics(
            ped_path,
            veh_path,
            candidate_times=episode_candidate_times,
            eligible_only=True,
        )

        if bounded is None:
            bounded = calculate_cpa_metrics(
                ped_path,
                veh_path,
                candidate_times=episode_candidate_times,
            )
        if bounded is None:
            if unbounded is not None:
                unbounded_frame = frame_by_time[unbounded["frame_time"]]
                if not start_frame <= unbounded_frame <= end_frame:
                    item.update(
                        status="OUTSIDE_EPISODE_BOUNDS",
                        reason="CLOSEST_APPROACH_OUTSIDE_EPISODE",
                        closest_frame=unbounded_frame,
                    )
                    assessments.append(item)
                    continue
            item.update(status="NOT_QUALIFIED", reason="NO_EPISODE_BOUNDED_CPA_CANDIDATE")
            assessments.append(item)
            continue

        closest_frame = frame_by_time[bounded["frame_time"]]
        if not start_frame <= closest_frame <= end_frame:
            item.update(
                status="OUTSIDE_EPISODE_BOUNDS",
                reason="CLOSEST_APPROACH_OUTSIDE_EPISODE",
                closest_frame=closest_frame,
            )
        else:
            if not qualifies_near_miss(bounded) and unbounded is not None and qualifies_near_miss(unbounded):
                pair_closest_frame = frame_by_time[unbounded["frame_time"]]
                if not start_frame <= pair_closest_frame <= end_frame:
                    item.update(
                        status="OUTSIDE_EPISODE_BOUNDS",
                        reason="PAIR_LEVEL_QUALIFYING_APPROACH_OUTSIDE_EPISODE",
                        closest_frame=pair_closest_frame,
                    )
                    assessments.append(item)
                    continue
            item["closest_frame"] = closest_frame
            item["metrics"] = {
                key: bounded[key]
                for key in ("frame_time", "t_cpa", "d_cpa", "closing_rate", "ttc", "risk_score")
            }
            qualifies = qualifies_near_miss(bounded)
            item.update(
                status="QUALIFIED" if qualifies else "NOT_QUALIFIED",
                reason="EXISTING_FINAL_THRESHOLDS_MET" if qualifies else "EXISTING_FINAL_THRESHOLDS_NOT_MET",
            )
        assessments.append(item)
    return assessments
