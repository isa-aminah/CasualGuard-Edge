from pathlib import Path
import csv
import shutil
import sys

ROOT = Path.cwd()
SOURCE = ROOT / "training/combined_multiclass_v3/final_six_class"
CANDIDATE = ROOT / "training/two_class_v4_candidate"
DEST = ROOT / "training/two_class_v4_final"
REVIEW = CANDIDATE / "occupant_review.csv"

if DEST.exists():
    sys.exit(f"STOP: {DEST} already exists. Nothing was overwritten.")

if not REVIEW.exists() or not (SOURCE / "data.yaml").exists():
    sys.exit("STOP: Required review CSV or original V3 dataset is missing.")

with REVIEW.open(newline="", encoding="utf-8-sig") as f:
    reviews = list(csv.DictReader(f))

required = {"split", "image", "original_label_line", "review_decision", "review_status"}
if not reviews or not required.issubset(reviews[0].keys()):
    sys.exit("STOP: Review CSV is missing required columns.")

if len(reviews) != 358:
    sys.exit(f"STOP: Expected 358 review records, found {len(reviews)}.")

if any(r["review_status"] != "REVIEWED" for r in reviews):
    sys.exit("STOP: Some review records are not marked REVIEWED.")

allowed = {"PEDESTRIAN", "OCCUPANT_RIDER", "UNCERTAIN"}
if any(r["review_decision"] not in allowed for r in reviews):
    sys.exit("STOP: Missing or invalid review decision.")

if not CANDIDATE.exists():
    sys.exit("STOP: Candidate dataset not found.")

# Copy candidate first. V3 and the candidate remain unchanged.
shutil.copytree(CANDIDATE, DEST)

restored = {"train": 0, "val": 0}
excluded = {"train": 0, "val": 0}
correction_log = []

# Group decisions by source image.
grouped = {}
for r in reviews:
    key = (r["split"], r["image"])
    grouped.setdefault(key, []).append(r)

for (split, image_name), rows in grouped.items():
    source_label = SOURCE / "labels" / split / (Path(image_name).stem + ".txt")
    final_label = DEST / "labels" / split / (Path(image_name).stem + ".txt")

    if not source_label.exists() or not final_label.exists():
        sys.exit(f"STOP: Missing source or candidate label for {split}/{image_name}")

    original_lines = source_label.read_text(encoding="utf-8").splitlines()
    final_lines = final_label.read_text(encoding="utf-8").splitlines()

    for r in rows:
        line_no = int(r["original_label_line"])
        if line_no < 1 or line_no > len(original_lines):
            sys.exit(f"STOP: Invalid original line number for {image_name}: {line_no}")

        parts = original_lines[line_no - 1].split()
        if len(parts) < 5 or int(parts[0]) != 0:
            sys.exit(f"STOP: Expected original Person box at {image_name}, line {line_no}")

        decision = r["review_decision"]

        if decision in {"PEDESTRIAN", "UNCERTAIN"}:
            # V4 class 0 = Pedestrian. Preserve original box coordinates.
            restored_line = "0 " + " ".join(parts[1:])
            final_lines.append(restored_line)
            restored[split] += 1
            action = "RESTORED_AS_PEDESTRIAN" if decision == "PEDESTRIAN" else "RESTORED_AS_PEDESTRIAN_UNCERTAIN"
        else:
            excluded[split] += 1
            action = "EXCLUDED_OCCUPANT_RIDER"

        correction_log.append({
            "split": split,
            "image": image_name,
            "original_label_line": line_no,
            "review_decision": decision,
            "action": action
        })

    final_label.write_text("\n".join(final_lines) + ("\n" if final_lines else ""), encoding="utf-8")

# Save an explicit audit trail.
with (DEST / "label_correction_log.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "split", "image", "original_label_line", "review_decision", "action"
    ])
    writer.writeheader()
    writer.writerows(correction_log)

print("========== V4 FINAL LABEL CORRECTION ==========")
print("Review records:", len(reviews))
print("Restored pedestrians:", sum(restored.values()))
print("Excluded occupants/riders:", sum(excluded.values()))
print("Uncertain cases restored conservatively:", sum(
    1 for r in reviews if r["review_decision"] == "UNCERTAIN"
))
print("Correction log:", DEST / "label_correction_log.csv")
print("Final dataset:", DEST)
print("\nBy split:")
for split in ("train", "val"):
    print(f"{split.upper()}: restored={restored[split]}, excluded={excluded[split]}")

print("\nV3 and candidate datasets were not modified.")
print("NEXT: Run a dataset integrity audit before training.")
