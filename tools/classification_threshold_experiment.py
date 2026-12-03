
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "training/test_tracking_batch/all_test_tracks.csv"
OUTPUT = ROOT / "training/classification_comparison"

VEHICLE_IDS = {2, 3, 5, 7}
VALID_IDS = {0, 2, 3, 5, 7}

CONFIGS = [
    (5, 0.70),
    (3, 0.70),
    (5, 0.60),
    (3, 0.60),
    (5, 0.80),
]


def classify(group, min_observations, min_share):
    if len(group) < min_observations:
        return "uncertain"

    scores = group.groupby("class_id")["confidence"].sum().to_dict()
    total = sum(scores.values())

    if total <= 0:
        return "uncertain"

    person = scores.get(0, 0)
    vehicle = sum(scores.get(cid, 0) for cid in VEHICLE_IDS)

    if person > 0 and vehicle > 0:
        return "uncertain"

    if person / total >= min_share:
        return "pedestrian"

    if vehicle / total >= min_share:
        return "vehicle"

    return "uncertain"


def main():
    df = pd.read_csv(INPUT)

    df["class_id"] = pd.to_numeric(
        df["class_id"], errors="coerce"
    )
    df["confidence"] = pd.to_numeric(
        df["confidence"], errors="coerce"
    ).fillna(0).clip(lower=0)

    df = df[df["class_id"].isin(VALID_IDS)].copy()
    df["class_id"] = df["class_id"].astype(int)

    results = []

    for min_obs, min_share in CONFIGS:
        counts = {
            "pedestrian": 0,
            "vehicle": 0,
            "uncertain": 0,
        }

        for _, group in df.groupby(["video", "track_id"]):
            result = classify(group, min_obs, min_share)
            counts[result] += 1

        total = sum(counts.values())

        results.append({
            "min_observations": min_obs,
            "min_class_share": min_share,
            "total_tracks": total,
            "pedestrian_tracks": counts["pedestrian"],
            "vehicle_tracks": counts["vehicle"],
            "uncertain_tracks": counts["uncertain"],
            "uncertain_percent": round(
                counts["uncertain"] / total * 100, 2
            ) if total else 0,
        })

    result_df = pd.DataFrame(results)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    result_df.to_csv(
        OUTPUT / "classification_threshold_comparison.csv",
        index=False
    )

    print("\nCLASSIFICATION THRESHOLD EXPERIMENT")
    print(result_df.to_string(index=False))

    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()
