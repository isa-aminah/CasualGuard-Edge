
import math
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("training/v4_trajectory_test")

POINTS_FILE = BASE / "two_class_trajectory_points.csv"
EPISODES_FILE = BASE / "two_class_interaction_episodes.csv"
OUTPUT_FILE = BASE / "two_class_pet_analysis.csv"

MIN_TRACK_OBSERVATIONS = 3
MIN_ZONE_OBSERVATIONS = 2
MAX_FRAME_GAP = 2
GEOMETRY_TOLERANCE = 0.5


def segment_intersection(a, b, c, d):
    """Return intersection of two finite 2D line segments."""

    p = np.array(a, dtype=float)
    r = np.array(b, dtype=float) - p
    q = np.array(c, dtype=float)
    s = np.array(d, dtype=float) - q

    cross = lambda x, y: x[0] * y[1] - x[1] * y[0]

    denominator = cross(r, s)

    if abs(denominator) < 1e-10:
        return None

    t = cross(q - p, s) / denominator
    u = cross(q - p, r) / denominator

    if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
        return p + t * r

    return None


def find_path_intersections(person, vehicle):
    """Find intersections between observed centre trajectories."""

    intersections = []

    person = person.sort_values("frame").reset_index(drop=True)
    vehicle = vehicle.sort_values("frame").reset_index(drop=True)

    for i in range(len(person) - 1):
        p1 = person.iloc[i]
        p2 = person.iloc[i + 1]

        if p2.frame - p1.frame > MAX_FRAME_GAP:
            continue

        for j in range(len(vehicle) - 1):
            v1 = vehicle.iloc[j]
            v2 = vehicle.iloc[j + 1]

            if v2.frame - v1.frame > MAX_FRAME_GAP:
                continue

            point = segment_intersection(
                (p1.center_x, p1.center_y),
                (p2.center_x, p2.center_y),
                (v1.center_x, v1.center_y),
                (v2.center_x, v2.center_y)
            )

            if point is not None:
                intersections.append((float(point[0]), float(point[1])))

    return intersections


def zone_occupancy(track, x, y):
    """Find observed time interval when a box contains the conflict point."""

    inside = track[
        (track.x1 <= x + GEOMETRY_TOLERANCE)
        & (track.x2 >= x - GEOMETRY_TOLERANCE)
        & (track.y1 <= y + GEOMETRY_TOLERANCE)
        & (track.y2 >= y - GEOMETRY_TOLERANCE)
    ].sort_values("frame")

    if len(inside) < MIN_ZONE_OBSERVATIONS:
        return None

    frames = inside.frame.to_numpy(dtype=int)

    if np.any(np.diff(frames) > MAX_FRAME_GAP):
        return None

    return {
        "entry_time": float(inside.timestamp_sec.iloc[0]),
        "exit_time": float(inside.timestamp_sec.iloc[-1]),
        "entry_frame": int(inside.frame.iloc[0]),
        "exit_frame": int(inside.frame.iloc[-1]),
        "observations": len(inside)
    }


def analyse_episode(episode, points):
    person_id = int(episode.person_track_id)
    vehicle_id = int(episode.vehicle_track_id)

    person = points[
        (points.video == episode.video)
        & (points.track_id == person_id)
        & (points.segment_id == episode.person_segment_id)
        & (points.analysis_category == "Pedestrian")
    ].copy()

    vehicle = points[
        (points.video == episode.video)
        & (points.track_id == vehicle_id)
        & (points.segment_id == episode.vehicle_segment_id)
        & (points.analysis_category == "Vehicle")
    ].copy()

    result = {
        "video": episode.video,
        "person_track_id": person_id,
        "vehicle_track_id": vehicle_id,
        "person_segment_id": episode.person_segment_id,
        "vehicle_segment_id": episode.vehicle_segment_id,
        "event_type": episode.event_type,
        "episode_number": episode.episode_number,
        "pedestrian_eligibility_status":
            episode.pedestrian_eligibility_status,
        "person_observations": len(person),
        "vehicle_observations": len(vehicle),
        "conflict_x_px": "",
        "conflict_y_px": "",
        "person_zone_observations": 0,
        "vehicle_zone_observations": 0,
        "person_zone_entry_sec": "",
        "person_zone_exit_sec": "",
        "vehicle_zone_entry_sec": "",
        "vehicle_zone_exit_sec": "",
        "pet_sec": "",
        "pet_status": "NOT_ESTIMABLE",
        "pet_reason": ""
    }

    if len(person) < MIN_TRACK_OBSERVATIONS:
        result["pet_reason"] = "INSUFFICIENT_PERSON_TRAJECTORY"
        return result

    if len(vehicle) < MIN_TRACK_OBSERVATIONS:
        result["pet_reason"] = "INSUFFICIENT_VEHICLE_TRAJECTORY"
        return result

    intersections = find_path_intersections(person, vehicle)

    if not intersections:
        result["pet_reason"] = "NO_OBSERVED_PATH_INTERSECTION"
        return result

    candidates = []

    for x, y in intersections:
        p_zone = zone_occupancy(person, x, y)
        v_zone = zone_occupancy(vehicle, x, y)

        if p_zone is None or v_zone is None:
            continue

        candidates.append((x, y, p_zone, v_zone))

    if not candidates:
        result["pet_reason"] = "INSUFFICIENT_CONFLICT_ZONE_OCCUPANCY"
        return result

    # Select the candidate with the clearest separation between
    # the two observed occupancy intervals.
    def interval_gap(candidate):
        _, _, p, v = candidate

        if p["exit_time"] < v["entry_time"]:
            return v["entry_time"] - p["exit_time"]

        if v["exit_time"] < p["entry_time"]:
            return p["entry_time"] - v["exit_time"]

        return 0.0

    x, y, p_zone, v_zone = max(candidates, key=interval_gap)

    result.update({
        "conflict_x_px": x,
        "conflict_y_px": y,
        "person_zone_observations": p_zone["observations"],
        "vehicle_zone_observations": v_zone["observations"],
        "person_zone_entry_sec": p_zone["entry_time"],
        "person_zone_exit_sec": p_zone["exit_time"],
        "vehicle_zone_entry_sec": v_zone["entry_time"],
        "vehicle_zone_exit_sec": v_zone["exit_time"]
    })

    if p_zone["exit_time"] < v_zone["entry_time"]:
        pet = v_zone["entry_time"] - p_zone["exit_time"]

    elif v_zone["exit_time"] < p_zone["entry_time"]:
        pet = p_zone["entry_time"] - v_zone["exit_time"]

    else:
        result["pet_reason"] = "OVERLAPPING_ZONE_OCCUPANCY"
        result["pet_status"] = "SIMULTANEOUS_OCCUPANCY"
        return result

    if pet <= 0:
        result["pet_reason"] = "NON_POSITIVE_TIME_GAP"
        return result

    result["pet_sec"] = pet

    if str(episode.pedestrian_eligibility_status).upper() == "UNREVIEWED_V4_DETECTION":
        result["pet_status"] = "PROVISIONAL_PET_UNREVIEWED"
        result["pet_reason"] = "PEDESTRIAN_IDENTITY_REQUIRES_REVIEW"
    else:
        result["pet_status"] = "ESTIMATED_PET"
        result["pet_reason"] = "IMAGE_PLANE_ESTIMATE"

    return result


def main():
    points = pd.read_csv(POINTS_FILE)
    episodes = pd.read_csv(EPISODES_FILE)

    required = {
        "video", "track_id", "segment_id", "frame",
        "timestamp_sec", "analysis_category",
        "center_x", "center_y", "x1", "y1", "x2", "y2"
    }

    missing = required - set(points.columns)

    if missing:
        raise ValueError(f"Missing trajectory columns: {sorted(missing)}")

    results = [
        analyse_episode(episode, points)
        for episode in episodes.itertuples(index=False)
    ]

    output = pd.DataFrame(results)
    output.to_csv(OUTPUT_FILE, index=False)

    print("=" * 60)
    print("V4 PET ANALYSIS")
    print("=" * 60)
    print("Episodes analysed:", len(output))
    print("\nPET status counts:")
    print(output.pet_status.value_counts(dropna=False).to_string())
    print("\nPET reasons:")
    print(output.pet_reason.value_counts(dropna=False).to_string())
    print("\nOutput:", OUTPUT_FILE)
    print("Original trajectory and interaction files were not modified.")
    print("\nCOMPLETE.")


if __name__ == "__main__":
    main()
