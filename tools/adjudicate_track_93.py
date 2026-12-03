import pandas as pd
import shutil
from pathlib import Path

BASE = Path("training/tracking_batch")
VIDEO = "(Brindavana) Sample 19.mp4"
TRACK_ID = 93

files = {
    "visual": BASE / "occupant_visual_review_labels_v2.csv",
    "reference": BASE / "person_track_review_reference.csv",
    "corrected": BASE / "person_classification_corrected.csv"
}

# Validate all files before making changes
for path in files.values():
    if not path.exists():
        raise FileNotFoundError(path)

visual = pd.read_csv(files["visual"])
reference = pd.read_csv(files["reference"])
corrected = pd.read_csv(files["corrected"])

KEYS = ["video", "person_track_id"]

def find_record(df, name):
    matches = (
        (df["video"] == VIDEO) &
        (df["person_track_id"] == TRACK_ID)
    )

    if matches.sum() != 1:
        raise ValueError(
            f"{name}: Expected exactly one record, found {matches.sum()}"
        )

    return matches

v = find_record(visual, "Visual review")
r = find_record(reference, "Reference")
c = find_record(corrected, "Corrected")

# Verify expected original values
if visual.loc[v, "manual_label"].iloc[0] != "PEDESTRIAN":
    raise ValueError("Unexpected visual review label. Stopping.")

if reference.loc[r, "review_label"].iloc[0] != "PEDESTRIAN":
    raise ValueError("Unexpected reference label. Stopping.")

if corrected.loc[c, "classification_status"].iloc[0] != "REVIEWED_OCCUPANT":
    raise ValueError("Unexpected corrected classification. Stopping.")

# Create backups without overwriting existing backups
for path in files.values():
    backup = path.with_name(path.stem + ".pre_track93_adjudication.bak")

    if backup.exists():
        raise FileExistsError(
            f"Backup already exists: {backup}. Stopping safely."
        )

    shutil.copy2(path, backup)
    print("Backup created:", backup)

# Update visual review
visual.loc[v, "manual_label"] = "OCCUPANT"
visual.loc[v, "review_notes"] = (
    "Adjudicated using original video frames 71, 80, 90, 97, 105 and 108. "
    "Person visibly seated on and riding a motorcycle; not an independent pedestrian."
)

# Update reference
reference.loc[r, "review_label"] = "OCCUPANT"
reference.loc[r, "review_source"] = (
    "manual_high_resolution_video_adjudication"
)

# Corrected classification status is already OCCUPANT
corrected.loc[c, "analytical_category"] = "Vehicle"
corrected.loc[c, "correction_note"] = (
    "Visually adjudicated as OCCUPANT. Person is riding a motorcycle. "
    "Evidence: original video frames 71, 80, 90, 97, 105 and 108. "
    "Track 93 is not an independent pedestrian."
)

# Save corrected records
visual.to_csv(files["visual"], index=False)
reference.to_csv(files["reference"], index=False)
corrected.to_csv(files["corrected"], index=False)

print("\n========== ADJUDICATION COMPLETE ==========")
print("Video:", VIDEO)
print("Person track:", TRACK_ID)
print("Final label: OCCUPANT")
print("Analytical category: Vehicle")
print("Original classification status: REVIEWED_OCCUPANT")
print("Backups preserved.")
