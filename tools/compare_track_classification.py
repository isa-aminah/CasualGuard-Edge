
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "training/test_tracking_batch/all_test_tracks.csv"
OUTPUT = ROOT / "training/classification_comparison"

CLASS_NAMES = {
    0: "Person",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

VEHICLE_IDS = {2, 3, 5, 7}
MIN_OBSERVATIONS = 5
MIN_CLASS_SHARE = 0.70


def classify_track(group):
    valid = group[group["class_id"].isin(CLASS_NAMES)].copy()

    if len(valid) < MIN_OBSERVATIONS:
        return "uncertain"

    valid["confidence"] = pd.to_numeric(
        valid["confidence"], errors="coerce"
    ).fillna(0.0)

    valid["confidence"] = valid["confidence"].clip(lower=0)

    scores = valid.groupby("class_id")["confidence"].sum().to_dict()
    total = sum(scores.values())

    if total <= 0:
        return "uncertain"

    person_score = scores.get(0, 0)
    vehicle_score = sum(
        scores.get(class_id, 0) for class_id in VEHICLE_IDS
    )

    if person_score > 0 and vehicle_score > 0:
        return "uncertain"

    if person_score / total >= MIN_CLASS_SHARE:
        return "pedestrian"

    if vehicle_score / total >= MIN_CLASS_SHARE:
        return "vehicle"

    return "uncertain"


def main():
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT)

    required = {
        "video", "track_id", "class_id", "confidence"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df["class_id"] = pd.to_numeric(
        df["class_id"], errors="coerce"
    )

    df = df[df["class_id"].isin(CLASS_NAMES)].copy()
    df["class_id"] = df["class_id"].astype(int)

    group_columns = ["video", "track_id"]

    track_rows = []

    for (video, track_id), group in df.groupby(group_columns):
        labels = sorted(group["class_id"].unique().tolist())

        raw_majority_id = (
            group["class_id"].value_counts().index[0]
        )

        track_rows.append({
            "video": video,
            "track_id": track_id,
            "observations": len(group),
            "raw_class_count": len(labels),
            "raw_class_labels": "|".join(
                CLASS_NAMES[x] for x in labels
            ),
            "raw_majority_class": CLASS_NAMES[raw_majority_id],
            "raw_class_inconsistent": len(labels) > 1,
            "weighted_track_class": classify_track(group),
        })

    tracks = pd.DataFrame(track_rows)

    # Observation-level raw YOLO label distribution.
    raw_counts = (
        df["class_id"]
        .map(CLASS_NAMES)
        .value_counts()
        .rename_axis("class")
        .reset_index(name="observation_count")
    )

    # Track-level classification distribution.
    final_counts = (
        tracks["weighted_track_class"]
        .value_counts()
        .rename_axis("classification")
        .reset_index(name="track_count")
    )

    total_tracks = len(tracks)
    inconsistent = int(tracks["raw_class_inconsistent"].sum())

    summary = pd.DataFrame([{
        "videos": df["video"].nunique(),
        "detection_observations": len(df),
        "unique_video_tracks": total_tracks,
        "class_inconsistent_tracks": inconsistent,
        "class_inconsistent_track_percent": (
            100 * inconsistent / total_tracks
            if total_tracks else 0
        ),
        "pedestrian_tracks": int(
            (tracks["weighted_track_class"] == "pedestrian").sum()
        ),
        "vehicle_tracks": int(
            (tracks["weighted_track_class"] == "vehicle").sum()
        ),
        "uncertain_tracks": int(
            (tracks["weighted_track_class"] == "uncertain").sum()
        ),
    }])

    # Save all results.
    tracks.to_csv(
        OUTPUT / "track_classification_details.csv", index=False
    )

    raw_counts.to_csv(
        OUTPUT / "raw_yolo_observation_counts.csv", index=False
    )

    final_counts.to_csv(
        OUTPUT / "weighted_track_classification_counts.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT / "classification_comparison_summary.csv",
        index=False
    )

    print("\n========== CLASSIFICATION COMPARISON ==========")
    print(summary.to_string(index=False))

    print("\nRAW YOLO OBSERVATION COUNTS")
    print(raw_counts.to_string(index=False))

    print("\nWEIGHTED TRACK CLASSIFICATION")
    print(final_counts.to_string(index=False))

    print("\nSaved results to:", OUTPUT)


if __name__ == "__main__":
    main()
