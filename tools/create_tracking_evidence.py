from pathlib import Path
import shutil
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"

SPLITS = {
    "Training": ROOT / "training/tracking_batch/all_training_tracks.csv",
    "Validation": ROOT / "training/validation_tracking_batch/all_validation_tracks.csv",
    "Testing": ROOT / "training/test_tracking_batch/all_test_tracks.csv",
}

out = EVIDENCE / "01_dataset_and_splits"
out.mkdir(parents=True, exist_ok=True)

frames = []
summary = []

for split, path in SPLITS.items():
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    df["dataset_split"] = split
    frames.append(df)

    summary.append({
        "split": split,
        "videos": df["video"].nunique(),
        "detection_records": len(df),
        "unique_tracks_video_level": (
            df[["video", "track_id"]].drop_duplicates().shape[0]
            if "track_id" in df.columns else None
        )
    })

all_data = pd.concat(frames, ignore_index=True)
summary_df = pd.DataFrame(summary)
summary_df.to_csv(out / "dataset_split_summary.csv", index=False)

class_col = "class_name" if "class_name" in all_data.columns else None
if class_col:
    class_counts = (
        all_data.groupby(["dataset_split", class_col])
        .size().rename("detection_records").reset_index()
    )
    class_counts.to_csv(out / "class_distribution_by_split.csv", index=False)

    pivot = class_counts.pivot(
        index=class_col, columns="dataset_split",
        values="detection_records"
    ).fillna(0)

    ax = pivot.plot(kind="bar", figsize=(11, 6))
    ax.set_title("Detected Object Classes Across Dataset Splits")
    ax.set_xlabel("Detected class")
    ax.set_ylabel("Detection records")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out / "class_distribution_by_split.png", dpi=200)
    plt.close()

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(summary_df["split"], summary_df["videos"])
ax.set_title("Dataset Split: 112 Source Videos")
ax.set_ylabel("Number of videos")
ax.set_ylim(0, max(summary_df["videos"]) * 1.25)
for i, value in enumerate(summary_df["videos"]):
    ax.text(i, value + 1, str(value), ha="center")
plt.tight_layout()
plt.savefig(out / "dataset_video_split.png", dpi=200)
plt.close()

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(summary_df["split"], summary_df["detection_records"])
ax.set_title("YOLO26n + ByteTrack Detection Records")
ax.set_ylabel("Detection records")
for i, value in enumerate(summary_df["detection_records"]):
    ax.text(i, value, f"{value:,}", ha="center", va="bottom")
plt.tight_layout()
plt.savefig(out / "detection_records_by_split.png", dpi=200)
plt.close()

validation_sheet = (
    ROOT / "training/validation_tracking_batch/evidence/"
    "validation_visual_contact_sheet.jpg"
)
if validation_sheet.exists():
    target = EVIDENCE / "03_validation" / "validation_visual_contact_sheet.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(validation_sheet, target)

report = [
    "# Dataset and Tracking Summary",
    "",
    "## Dataset split",
    "",
    "| Split | Videos | Detection records |", "|---|---:|---:|", *["| " + str(r.split) + " | " + str(r.videos) + " | " + f"{r.detection_records:,}" + " |" for r in summary_df.itertuples()],
    "",
    "## Detection configuration",
    "",
    "- Detector: YOLO26n",
    "- Tracker: ByteTrack",
    "- Confidence threshold: 0.25",
    "- Image size: 640",
    "- Processing device: CUDA GPU (device 0)",
    "- Classes: Person, Car, Motorcycle, Bus, Truck",
    "",
    "## Interpretation",
    "",
    "Detection records represent object detections across video frames. "
    "They are not unique objects, manually verified detections, or "
    "near-miss ground-truth labels.",
    "",
    "Training, validation and testing were processed into separate folders. "
    "The test split is held out for final evaluation.",
]

(EVIDENCE / "08_reports_and_metrics").mkdir(parents=True, exist_ok=True)
(ROOT / "evidence/08_reports_and_metrics/TRACKING_SUMMARY.md").write_text(
    "\n".join(report), encoding="utf-8"
)

print("\n=== EVIDENCE GENERATED ===")
print(summary_df.to_string(index=False))
print("\nTotal videos:", summary_df["videos"].sum())
print("Total detection records:", summary_df["detection_records"].sum())
print("Evidence folder:", EVIDENCE)

