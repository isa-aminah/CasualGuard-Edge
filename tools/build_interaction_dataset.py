
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

SPLITS = {
    "train": "training/tracking_batch/all_training_tracks.csv",
    "validation": "training/validation_tracking_batch/all_validation_tracks.csv",
    "test": "training/test_tracking_batch/all_test_tracks.csv",
}

OUTPUT_DIR = Path("training/interaction_dataset")

PERSON_ID = 0
VEHICLE_IDS = {2, 3, 5, 7}

MIN_TRACK_OBSERVATIONS = 5
MAX_SHARED_FRAME_GAP_SECONDS = 0.20
MIN_EPISODE_DURATION_SECONDS = 0.10


# ============================================================
# 2. TRACK ROLE IDENTIFICATION
# ============================================================

def identify_role(track):
    """Conservatively identify pedestrian or vehicle tracks."""

    if len(track) < MIN_TRACK_OBSERVATIONS:
        return "uncertain"

    classes = set(track["class_id"].astype(int).unique())

    if classes == {PERSON_ID}:
        return "pedestrian"

    if classes and classes.issubset(VEHICLE_IDS):
        return "vehicle"

    return "uncertain"


# ============================================================
# 3. UNIQUE EPISODE ID
# ============================================================

def generate_episode_id(
    split,
    video,
    pedestrian_id,
    vehicle_id,
    start_frame,
    end_frame,
):
    """Generate a deterministic ID unique to the source interaction."""

    video_hash = hashlib.sha1(
        str(video).encode("utf-8")
    ).hexdigest()[:10]

    split_label = "val" if split == "validation" else split

    return (
        f"{split_label}_{video_hash}"
        f"_P{int(pedestrian_id)}"
        f"_V{int(vehicle_id)}"
        f"_F{int(start_frame)}_{int(end_frame)}"
    )


# ============================================================
# 4. GEOMETRY AND MOTION FEATURES
# ============================================================

def calculate_features(episode):

    t = episode["timestamp_sec"].to_numpy(dtype=float)

    px = episode["center_x_p"].to_numpy(dtype=float)
    py = episode["center_y_p"].to_numpy(dtype=float)

    vx = episode["center_x_v"].to_numpy(dtype=float)
    vy = episode["center_y_v"].to_numpy(dtype=float)

    if len(t) < 2:
        return {}

    elapsed = np.diff(t)
    valid = elapsed > 0

    if not valid.any():
        return {}

    # Image-plane velocities.
    p_vx = np.diff(px)[valid] / elapsed[valid]
    p_vy = np.diff(py)[valid] / elapsed[valid]

    v_vx = np.diff(vx)[valid] / elapsed[valid]
    v_vy = np.diff(vy)[valid] / elapsed[valid]

    p_speed = np.hypot(p_vx, p_vy)
    v_speed = np.hypot(v_vx, v_vy)

    # Relative positions.
    relative_x = px - vx
    relative_y = py - vy

    observed_distance = np.hypot(
        relative_x,
        relative_y
    )

    relative_speed = np.hypot(
        v_vx - p_vx,
        v_vy - p_vy
    )

    min_distance_index = int(
        np.argmin(observed_distance)
    )

    # --------------------------------------------------------
    # CPA PROXY
    # --------------------------------------------------------

    cpa_times = []
    cpa_distances = []
    closing_rates = []

    for i in range(len(t) - 1):

        dt = t[i + 1] - t[i]

        if dt <= 0:
            continue

        rx = relative_x[i]
        ry = relative_y[i]

        rvx = (relative_x[i + 1] - rx) / dt
        rvy = (relative_y[i + 1] - ry) / dt

        denominator = rvx * rvx + rvy * rvy

        if denominator <= 1e-9:
            continue

        tcpa = -(rx * rvx + ry * rvy) / denominator

        if tcpa < 0:
            continue

        dcpa = np.hypot(
            rx + rvx * tcpa,
            ry + rvy * tcpa
        )

        distance = np.hypot(rx, ry)

        closing_rate = (
            -(rx * rvx + ry * rvy) / distance
            if distance > 1e-9
            else np.nan
        )

        cpa_times.append(tcpa)
        cpa_distances.append(dcpa)
        closing_rates.append(closing_rate)

    # --------------------------------------------------------
    # BOUNDING BOX SEPARATION
    # --------------------------------------------------------

    horizontal_gap = np.maximum(
        0,
        np.maximum(
            episode["x1_p"].to_numpy() -
            episode["x2_v"].to_numpy(),

            episode["x1_v"].to_numpy() -
            episode["x2_p"].to_numpy()
        )
    )

    vertical_gap = np.maximum(
        0,
        np.maximum(
            episode["y1_p"].to_numpy() -
            episode["y2_v"].to_numpy(),

            episode["y1_v"].to_numpy() -
            episode["y2_p"].to_numpy()
        )
    )

    box_separation = np.hypot(
        horizontal_gap,
        vertical_gap
    )

    # --------------------------------------------------------
    # FEATURE RECORD
    # --------------------------------------------------------

    features = {
        "episode_duration_sec": float(t[-1] - t[0]),

        "shared_frame_count": int(len(t)),

        "mean_shared_gap_sec": float(np.mean(elapsed)),
        "max_shared_gap_sec": float(np.max(elapsed)),

        "min_center_distance_px": float(
            np.min(observed_distance)
        ),

        "mean_center_distance_px": float(
            np.mean(observed_distance)
        ),

        "center_distance_std_px": float(
            np.std(observed_distance)
        ),

        "min_bbox_separation_px": float(
            np.min(box_separation)
        ),

        "pedestrian_mean_speed_px_sec": float(
            np.mean(p_speed)
        ),

        "pedestrian_max_speed_px_sec": float(
            np.max(p_speed)
        ),

        "vehicle_mean_speed_px_sec": float(
            np.mean(v_speed)
        ),

        "vehicle_max_speed_px_sec": float(
            np.max(v_speed)
        ),

        "relative_mean_speed_px_sec": float(
            np.mean(relative_speed)
        ),

        "relative_max_speed_px_sec": float(
            np.max(relative_speed)
        ),

        "closest_observed_frame": int(
            episode.iloc[min_distance_index]["frame"]
        ),
    }

    # CPA estimates are optional and can be unavailable.
    if cpa_distances:

        best = int(np.argmin(cpa_distances))

        features["t_cpa_proxy_sec"] = float(
            cpa_times[best]
        )

        features["d_cpa_proxy_px"] = float(
            cpa_distances[best]
        )

        features["closing_rate_px_sec"] = float(
            closing_rates[best]
        )

        features["cpa_estimable"] = True

    else:

        features["t_cpa_proxy_sec"] = np.nan
        features["d_cpa_proxy_px"] = np.nan
        features["closing_rate_px_sec"] = np.nan

        features["cpa_estimable"] = False

    return features


# ============================================================
# 5. BUILD INTERACTION EPISODES
# ============================================================

def build_split(split, csv_path):

    print(
        f"\nProcessing {split}: {csv_path}",
        flush=True
    )

    df = pd.read_csv(csv_path)

    required = {
        "video",
        "frame",
        "timestamp_sec",
        "track_id",
        "class_id",
        "class_name",
        "confidence",
        "center_x",
        "center_y",
        "x1",
        "y1",
        "x2",
        "y2",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {csv_path}: {sorted(missing)}"
        )

    records = []

    video_groups = list(
        df.groupby("video", sort=True)
    )

    total_videos = len(video_groups)

    # Correct validation split name.
    split_label = (
        "val" if split == "validation" else split
    )

    for video_index, (video, video_df) in enumerate(
        video_groups,
        start=1
    ):

        print(
            f"  {split_label}: "
            f"video {video_index}/{total_videos} - {video}",
            flush=True
        )

        pedestrian_tracks = {}
        vehicle_tracks = {}

        # ----------------------------------------------------
        # IDENTIFY TRACK ROLES
        # ----------------------------------------------------

        for track_id, track in video_df.groupby("track_id"):

            role = identify_role(track)

            if role == "pedestrian":
                pedestrian_tracks[track_id] = track

            elif role == "vehicle":
                vehicle_tracks[track_id] = track

        # ----------------------------------------------------
        # PAIR PEDESTRIANS WITH VEHICLES
        # ----------------------------------------------------

        for pedestrian_id, pedestrian in pedestrian_tracks.items():

            p = pedestrian[
                [
                    "frame",
                    "timestamp_sec",
                    "center_x",
                    "center_y",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                    "confidence",
                ]
            ].copy()

            p = p.rename(columns={
                "center_x": "center_x_p",
                "center_y": "center_y_p",
                "x1": "x1_p",
                "y1": "y1_p",
                "x2": "x2_p",
                "y2": "y2_p",
                "confidence": "confidence_p",
            })

            for vehicle_id, vehicle in vehicle_tracks.items():

                v = vehicle[
                    [
                        "frame",
                        "timestamp_sec",
                        "center_x",
                        "center_y",
                        "x1",
                        "y1",
                        "x2",
                        "y2",
                        "confidence",
                        "class_id",
                        "class_name",
                    ]
                ].copy()

                v = v.rename(columns={
                    "center_x": "center_x_v",
                    "center_y": "center_y_v",
                    "x1": "x1_v",
                    "y1": "y1_v",
                    "x2": "x2_v",
                    "y2": "y2_v",
                    "confidence": "confidence_v",
                })

                # Only shared video frames are retained.
                shared = p.merge(
                    v,
                    on=["frame", "timestamp_sec"],
                    how="inner"
                ).sort_values("timestamp_sec")

                if len(shared) < 2:
                    continue

                times = shared[
                    "timestamp_sec"
                ].to_numpy()

                # Split at long observation gaps.
                boundaries = np.where(
                    np.diff(times) >
                    MAX_SHARED_FRAME_GAP_SECONDS
                )[0] + 1

                segments = np.split(
                    np.arange(len(shared)),
                    boundaries
                )

                # ------------------------------------------------
                # CREATE INDIVIDUAL EPISODES
                # ------------------------------------------------

                for segment in segments:

                    episode = shared.iloc[segment].copy()

                    if len(episode) < 2:
                        continue

                    times = episode[
                        "timestamp_sec"
                    ].to_numpy()

                    duration = times[-1] - times[0]

                    if duration < MIN_EPISODE_DURATION_SECONDS:
                        continue

                    features = calculate_features(episode)

                    if not features:
                        continue

                    vehicle_class = (
                        episode["class_name"]
                        .mode()
                        .iloc[0]
                    )

                    start_frame = int(
                        episode["frame"].iloc[0]
                    )

                    end_frame = int(
                        episode["frame"].iloc[-1]
                    )

                    episode_id = generate_episode_id(
                        split=split,
                        video=video,
                        pedestrian_id=pedestrian_id,
                        vehicle_id=vehicle_id,
                        start_frame=start_frame,
                        end_frame=end_frame,
                    )

                    record = {
                        "episode_id": episode_id,

                        "split": split_label,

                        "video": video,

                        "pedestrian_track_id": int(
                            pedestrian_id
                        ),

                        "vehicle_track_id": int(
                            vehicle_id
                        ),

                        "vehicle_class": vehicle_class,

                        "start_frame": start_frame,
                        "end_frame": end_frame,

                        "start_time_sec": float(times[0]),
                        "end_time_sec": float(times[-1]),

                        "mean_pedestrian_confidence": float(
                            episode["confidence_p"].mean()
                        ),

                        "mean_vehicle_confidence": float(
                            episode["confidence_v"].mean()
                        ),
                    }

                    record.update(features)

                    # Ground-truth labels remain blank.
                    record["near_miss_label"] = ""
                    record["severity_label"] = ""

                    record["annotation_status"] = "UNREVIEWED"
                    record["reviewer"] = ""
                    record["review_notes"] = ""

                    records.append(record)

    # --------------------------------------------------------
    # SAVE SPLIT DATASET
    # --------------------------------------------------------

    result = pd.DataFrame(records)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR /
        f"{split}_interaction_episodes.csv"
    )

    result.to_csv(
        output_path,
        index=False
    )

    print(
        f"\n{split_label.upper()} RESULTS",
        flush=True
    )

    print(
        "Episodes generated:",
        len(result),
        flush=True
    )

    print(
        "Videos represented:",
        result["video"].nunique()
        if not result.empty else 0,
        flush=True
    )

    print(
        "Unique episode IDs:",
        result["episode_id"].nunique()
        if not result.empty else 0,
        flush=True
    )

    print(
        "Saved:",
        output_path,
        flush=True
    )

    return result


# ============================================================
# 6. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    summaries = []

    for split, csv_path in SPLITS.items():

        result = build_split(
            split,
            csv_path
        )

        split_label = (
            "val" if split == "validation" else split
        )

        summaries.append({
            "split": split_label,
            "episodes": len(result),
            "videos": (
                result["video"].nunique()
                if not result.empty else 0
            ),
            "unique_episode_ids": (
                result["episode_id"].nunique()
                if not result.empty else 0
            ),
        })

    summary = pd.DataFrame(summaries)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_path = (
        OUTPUT_DIR / "dataset_generation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("DATASET GENERATION SUMMARY")
    print("=" * 65)

    print(
        summary.to_string(index=False)
    )

    print(
        "\nSummary saved:",
        summary_path
    )

    print("\nDATASET GENERATION COMPLETED")
