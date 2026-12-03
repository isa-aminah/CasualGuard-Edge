import re
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd

LABEL_DIR = Path("runs/detect/runs/track/v4_bytetrack_sample1/labels")
VIDEO_PATH = Path(r"E:\download\Video Datasets\(Brindavana) Sample 1.mp4")
OUTPUT_DIR = Path("training/v4_trajectory_test")

VIDEO_NAME = VIDEO_PATH.name
MAX_GAP_FRAMES = 5
CLASS_NAMES = {0: "Pedestrian", 1: "Vehicle"}

def main():
    if not LABEL_DIR.exists():
        raise FileNotFoundError(f"Labels directory not found: {LABEL_DIR}")
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError("Could not open source video")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if fps <= 0 or width <= 0 or height <= 0:
        raise RuntimeError("Invalid video metadata")

    records = []
    label_files = sorted(LABEL_DIR.glob("*.txt"))

    for path in label_files:
        match = re.search(r"_(\d+)\.txt$", path.name)
        if not match:
            print(f"Skipping unrecognized filename: {path.name}")
            continue

        frame = int(match.group(1))

        for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            values = line.split()
            if not values:
                continue
            if len(values) != 7:
                raise ValueError(f"{path.name}, line {line_number}: expected 7 columns")

            class_id = int(float(values[0]))
            if class_id not in CLASS_NAMES:
                raise ValueError(f"Unexpected class {class_id} in {path.name}")

            xc, yc, bw, bh, confidence, track_id = map(float, values[1:])
            x1 = (xc - bw / 2) * width
            y1 = (yc - bh / 2) * height
            x2 = (xc + bw / 2) * width
            y2 = (yc + bh / 2) * height

            records.append({
                "video": VIDEO_NAME,
                "track_id": int(track_id),
                "frame": frame,
                "timestamp_sec": (frame - 1) / fps,
                "detection_class": CLASS_NAMES[class_id],
                "confidence": confidence,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "center_x": (x1 + x2) / 2,
                "center_y": (y1 + y2) / 2,
                "width": x2 - x1,
                "height": y2 - y1
            })

    if not records:
        raise RuntimeError("No detections were read from the label files")

    df = pd.DataFrame(records).sort_values(
        ["track_id", "frame"]
    ).reset_index(drop=True)

    # Track-level class summary and segmentation.
    df["majority_class"] = ""
    df["class_status"] = ""
    df["class_purity"] = 0.0
    df["track_average_confidence"] = 0.0
    df["analysis_role"] = ""
    df["analysis_category"] = ""
    df["source_analysis_role"] = ""
    df["vehicle_subtype"] = ""
    df["pedestrian_eligibility_status"] = ""
    df["segment_id"] = 0
    df["point_in_segment"] = 0
    df["gap_from_previous_frames"] = 0
    df["segment_break"] = False

    summaries = []

    for track_id, group in df.groupby("track_id", sort=False):
        group = group.sort_values("frame")
        counts = Counter(group["detection_class"])
        majority_class, majority_count = counts.most_common(1)[0]
        purity = majority_count / len(group)
        average_confidence = group["confidence"].mean()

        mixed_class_track = len(counts) > 1
        category = "REVIEW_EXCLUDED" if mixed_class_track else majority_class
        role = "REVIEW_REQUIRED" if mixed_class_track else (
            "PERSON_CANDIDATE" if category == "Pedestrian" else "VEHICLE"
        )
        status = "REVIEW_REQUIRED" if mixed_class_track else "STABLE"

        indices = group.index.tolist()
        previous_frame = None
        segment_id = 0
        point_in_segment = 0
        segment_count = 0

        for idx in indices:
            frame = int(df.at[idx, "frame"])
            gap = 0 if previous_frame is None else frame - previous_frame
            is_break = previous_frame is None or gap > MAX_GAP_FRAMES

            if is_break:
                segment_id += 1
                point_in_segment = 0
                segment_count += 1

            point_in_segment += 1
            df.at[idx, "majority_class"] = majority_class
            df.at[idx, "class_status"] = status
            df.at[idx, "class_purity"] = purity
            df.at[idx, "track_average_confidence"] = average_confidence
            df.at[idx, "analysis_role"] = role
            df.at[idx, "analysis_category"] = category
            df.at[idx, "source_analysis_role"] = role
            df.at[idx, "vehicle_subtype"] = "Unknown" if category == "Vehicle" else ""
            df.at[idx, "pedestrian_eligibility_status"] = (
                "REVIEW_REQUIRED" if category == "REVIEW_EXCLUDED" else ("UNREVIEWED_V4_DETECTION" if category == "Pedestrian" else "NOT_APPLICABLE")
            )
            df.at[idx, "segment_id"] = segment_id
            df.at[idx, "point_in_segment"] = point_in_segment
            df.at[idx, "gap_from_previous_frames"] = gap
            df.at[idx, "segment_break"] = is_break
            previous_frame = frame

        summaries.append({
            "video": VIDEO_NAME,
            "track_id": int(track_id),
            "detections": len(group),
            "unique_frames": group["frame"].nunique(),
            "first_frame": int(group["frame"].min()),
            "last_frame": int(group["frame"].max()),
            "majority_class": majority_class,
            "class_counts": ";".join(f"{k}:{v}" for k, v in sorted(counts.items())),
            "class_purity": purity,
            "average_confidence": average_confidence,
            "analysis_role": role,
            "class_status": status,
            "motion_eligible": group["frame"].nunique() >= 2,
            "analysis_category": category,
            "source_analysis_role": role,
            "vehicle_subtype": "Unknown" if category == "Vehicle" else "",
            "pedestrian_eligibility_status": (
                "REVIEW_REQUIRED" if category == "REVIEW_EXCLUDED" else ("UNREVIEWED_V4_DETECTION" if category == "Pedestrian" else "NOT_APPLICABLE")
            ),
            "segment_count": segment_count
        })

    points = df[[
        "video", "track_id", "analysis_role", "majority_class", "class_status",
        "class_purity", "track_average_confidence", "frame", "timestamp_sec",
        "segment_id", "point_in_segment", "gap_from_previous_frames", "segment_break",
        "detection_class", "confidence", "x1", "y1", "x2", "y2",
        "center_x", "center_y", "width", "height", "analysis_category",
        "source_analysis_role", "vehicle_subtype", "pedestrian_eligibility_status"
    ]].copy()

    # Calculate image-plane velocity within each continuous segment.
    motion_rows = []
    for (track_id, segment_id), group in points.groupby(["track_id", "segment_id"]):
        group = group.sort_values("frame").reset_index(drop=True)
        times = group["timestamp_sec"].to_numpy()
        xs = group["center_x"].to_numpy()
        ys = group["center_y"].to_numpy()
        valid = len(group) >= 2 and len(np.unique(times)) >= 2

        if valid:
            vx = np.gradient(xs, times)
            vy = np.gradient(ys, times)
        else:
            vx = np.full(len(group), np.nan)
            vy = np.full(len(group), np.nan)

        for i, row in group.iterrows():
            speed = float(np.hypot(vx[i], vy[i])) if valid else np.nan
            direction = float(np.degrees(np.arctan2(vy[i], vx[i]))) if valid else np.nan

            motion_rows.append({
                "video": row["video"],
                "track_id": int(track_id),
                "analysis_role": row["analysis_role"],
                "majority_class": row["majority_class"],
                "class_status": row["class_status"],
                "class_purity": row["class_purity"],
                "frame": int(row["frame"]),
                "timestamp_sec": row["timestamp_sec"],
                "segment_id": int(segment_id),
                "point_in_segment": int(row["point_in_segment"]),
                "center_x": row["center_x"],
                "center_y": row["center_y"],
                "velocity_x_px_sec": float(vx[i]) if valid else np.nan,
                "velocity_y_px_sec": float(vy[i]) if valid else np.nan,
                "speed_px_sec": speed,
                "direction_deg": direction,
                "velocity_valid": bool(valid),
                "analysis_category": row["analysis_category"],
                "source_analysis_role": row["source_analysis_role"],
                "vehicle_subtype": row["vehicle_subtype"],
                "pedestrian_eligibility_status": row["pedestrian_eligibility_status"]
            })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    points.to_csv(OUTPUT_DIR / "two_class_trajectory_points.csv", index=False)
    pd.DataFrame(motion_rows).to_csv(
        OUTPUT_DIR / "two_class_trajectory_motion.csv", index=False
    )
    pd.DataFrame(summaries).to_csv(
        OUTPUT_DIR / "two_class_track_summary.csv", index=False
    )

    print("\nVIDEO METADATA")
    print(f"Resolution: {width}x{height} | FPS: {fps:.5f} | Frames: {total_frames}")
    print("\nGENERATION SUMMARY")
    print(f"Label files: {len(label_files)}")
    print(f"Detections: {len(points)}")
    print(f"Unique tracks: {points['track_id'].nunique()}")
    print(f"Track segments: {points.groupby(['track_id','segment_id']).ngroups}")
    print(f"Class counts: {points['detection_class'].value_counts().to_dict()}")
    print(f"Tracks requiring class review: {(pd.DataFrame(summaries)['class_status'] == 'REVIEW_REQUIRED').sum()}")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")
    print("\nCreated:")
    print(" - two_class_trajectory_points.csv")
    print(" - two_class_trajectory_motion.csv")
    print(" - two_class_track_summary.csv")

if __name__ == "__main__":
    main()
