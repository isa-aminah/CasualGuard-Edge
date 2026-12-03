
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

TRACKS_FILE = (
    ROOT / "training" / "test_tracking_batch" / "all_test_tracks.csv"
)

LABELS_FILE = (
    ROOT / "training" / "algorithm_comparison"
    / "reviewed_track_feature_dataset.csv"
)

OUTPUT_DIR = (
    ROOT / "training" / "algorithm_comparison"
    / "experiment2_features"
)

OUTPUT_FILE = OUTPUT_DIR / "experiment2_feature_dataset.csv"


def safe_mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else 0.0


def safe_std(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.std(values)) if len(values) else 0.0


def safe_median(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else 0.0


def safe_max(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.max(values)) if len(values) else 0.0


def extract_features(group):
    group = group.sort_values(
        ["timestamp_sec", "frame"]
    ).copy()

    t = group["timestamp_sec"].to_numpy(dtype=float)
    x = group["center_x"].to_numpy(dtype=float)
    y = group["center_y"].to_numpy(dtype=float)
    w = group["width"].to_numpy(dtype=float)
    h = group["height"].to_numpy(dtype=float)
    confidence = group["confidence"].to_numpy(dtype=float)

    n = len(group)

    # Remove invalid observations.
    valid = (
        np.isfinite(t)
        & np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(w)
        & np.isfinite(h)
    )

    t, x, y, w, h = (
        arr[valid] for arr in (t, x, y, w, h)
    )

    if len(t) < 1:
        return {}

    dt = np.diff(t)
    dx = np.diff(x)
    dy = np.diff(y)

    valid_steps = np.isfinite(dt) & (dt > 0)

    dt = dt[valid_steps]
    dx = dx[valid_steps]
    dy = dy[valid_steps]

    vx = dx / dt if len(dt) else np.array([])
    vy = dy / dt if len(dt) else np.array([])

    speed = np.sqrt(vx ** 2 + vy ** 2)

    # Acceleration between consecutive velocity estimates.
    if len(speed) >= 2:
        accel_dt = (dt[1:] + dt[:-1]) / 2
        valid_accel = accel_dt > 0

        ax = np.diff(vx)[valid_accel] / accel_dt[valid_accel]
        ay = np.diff(vy)[valid_accel] / accel_dt[valid_accel]

        acceleration = np.sqrt(ax ** 2 + ay ** 2)
    else:
        acceleration = np.array([])

    # Direction changes between consecutive movement vectors.
    if len(vx) >= 2:
        v1 = np.column_stack((vx[:-1], vy[:-1]))
        v2 = np.column_stack((vx[1:], vy[1:]))

        dot = np.sum(v1 * v2, axis=1)
        norm = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)

        cos_angle = np.divide(
            dot,
            norm,
            out=np.ones_like(dot),
            where=norm > 1e-9
        )

        turn_angles = np.degrees(
            np.arccos(np.clip(cos_angle, -1, 1))
        )
    else:
        turn_angles = np.array([])

    # Overall path and displacement.
    path_length = float(np.sum(np.sqrt(dx ** 2 + dy ** 2)))

    if len(x) >= 2:
        net_displacement = float(
            np.sqrt((x[-1] - x[0]) ** 2 + (y[-1] - y[0]) ** 2)
        )
    else:
        net_displacement = 0.0

    straightness = (
        net_displacement / path_length
        if path_length > 1e-9 else 0.0
    )

    # Bounding-box size changes.
    width_change = np.diff(w) if len(w) >= 2 else np.array([])
    height_change = np.diff(h) if len(h) >= 2 else np.array([])

    aspect_ratio = np.divide(
        w,
        h,
        out=np.zeros_like(w),
        where=h > 1e-9
    )

    # Normalize motion by average bounding-box height.
    avg_height = safe_mean(h)
    normalized_speed = (
        speed / avg_height
        if avg_height > 1e-9 else np.zeros_like(speed)
    )

    duration = float(t[-1] - t[0]) if len(t) >= 2 else 0.0

    return {
        "frame_observations": int(n),
        "motion_duration_sec": duration,
        "net_displacement_px": net_displacement,
        "trajectory_straightness": straightness,
        "horizontal_motion_px": safe_mean(np.abs(dx)),
        "vertical_motion_px": safe_mean(np.abs(dy)),
        "mean_velocity_x": safe_mean(vx),
        "mean_velocity_y": safe_mean(vy),
        "std_velocity_x": safe_std(vx),
        "std_velocity_y": safe_std(vy),
        "median_speed_px_sec": safe_median(speed),
        "speed_p90_px_sec": (
            float(np.percentile(speed, 90))
            if len(speed) else 0.0
        ),
        "speed_cv": (
            safe_std(speed) / safe_mean(speed)
            if safe_mean(speed) > 1e-9 else 0.0
        ),
        "mean_acceleration_px_sec2": safe_mean(acceleration),
        "max_acceleration_px_sec2": safe_max(acceleration),
        "mean_turn_angle_deg": safe_mean(turn_angles),
        "std_turn_angle_deg": safe_std(turn_angles),
        "mean_normalized_speed": safe_mean(normalized_speed),
        "std_width_change_px": safe_std(width_change),
        "std_height_change_px": safe_std(height_change),
        "mean_aspect_ratio_temporal": safe_mean(aspect_ratio),
        "std_aspect_ratio_temporal": safe_std(aspect_ratio),
        "mean_confidence_frame": safe_mean(confidence),
        "std_confidence_frame": safe_std(confidence),
    }


def main():
    print("Loading tracking records...")
    tracks = pd.read_csv(TRACKS_FILE)

    print("Loading manually reviewed labels...")
    labels = pd.read_csv(LABELS_FILE)

    required_track_columns = {
        "video", "track_id", "frame", "timestamp_sec",
        "center_x", "center_y", "width", "height", "confidence"
    }

    missing = required_track_columns - set(tracks.columns)

    if missing:
        raise ValueError(
            f"Missing tracking columns: {sorted(missing)}"
        )

    required_label_columns = {
        "video", "track_id", "target"
    }

    missing = required_label_columns - set(labels.columns)

    if missing:
        raise ValueError(
            f"Missing label columns: {sorted(missing)}"
        )

    # Use only manually reviewed definitive labels.
    labels = labels[
        labels["target"].isin(
            ["PEDESTRIAN", "VEHICLE", "OCCUPANT"]
        )
    ].copy()

    labels["track_id"] = labels["track_id"].astype(str)
    tracks["track_id"] = tracks["track_id"].astype(str)

    print("Calculating frame-level motion features...")

    feature_rows = []

    for (video, track_id), group in tracks.groupby(
        ["video", "track_id"], sort=False
    ):
        row = {
            "video": video,
            "track_id": track_id,
        }

        row.update(extract_features(group))
        feature_rows.append(row)

    motion_features = pd.DataFrame(feature_rows)

    # Keep only non-target-derived existing numeric features.
    existing_features = [
        "track_observations",
        "duration_sec",
        "mean_confidence",
        "std_confidence",
        "mean_width",
        "std_width",
        "mean_height",
        "std_height",
        "mean_bbox_area",
        "mean_aspect_ratio",
        "std_center_x",
        "std_center_y",
        "path_length_px",
        "mean_speed_px_sec",
        "std_speed_px_sec",
        "max_speed_px_sec",
    ]

    available_existing = [
        col for col in existing_features if col in labels.columns
    ]

    base = labels[
        ["video", "track_id", "target"] + available_existing
    ].copy()

    result = base.merge(
        motion_features,
        on=["video", "track_id"],
        how="left",
        validate="one_to_one"
    )

    # Fill unavailable motion measurements for very short tracks.
    feature_columns = [
        col for col in result.columns
        if col not in ["video", "track_id", "target"]
    ]

    result[feature_columns] = (
        result[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False)

    print("\nEXPERIMENT 2 FEATURE AUDIT")
    print("--------------------------")
    print("Definitive manual labels:", len(labels))
    print("Output tracks:", len(result))
    print("Unique videos:", result["video"].nunique())
    print("\nClass distribution:")
    print(result["target"].value_counts().to_string())
    print("\nMissing feature values:", int(
        result[feature_columns].isna().sum().sum()
    ))
    print("Duplicate video-track pairs:", int(
        result.duplicated(["video", "track_id"]).sum()
    ))
    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
