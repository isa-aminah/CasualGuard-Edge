from pathlib import Path
from collections import Counter
import yaml
import sys

ROOT = Path.cwd()
DATA = ROOT / "training/two_class_v4_final"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
errors = []
counts = {}
all_stems = {}

for split in ("train", "val"):
    image_dir = DATA / "images" / split
    label_dir = DATA / "labels" / split

    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    labels = sorted(label_dir.glob("*.txt"))
    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    orphan_labels = label_stems - image_stems

    if missing_labels:
        errors.append(f"{split}: {len(missing_labels)} images missing labels")
    if orphan_labels:
        errors.append(f"{split}: {len(orphan_labels)} labels without images")

    class_counts = Counter()
    box_count = 0

    for label in labels:
        for line_no, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.split()
            if len(parts) != 5:
                errors.append(f"{label.name}:{line_no}: expected 5 fields")
                continue
            try:
                cls = int(parts[0])
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                errors.append(f"{label.name}:{line_no}: non-numeric value")
                continue

            if cls not in (0, 1):
                errors.append(f"{label.name}:{line_no}: invalid class {cls}")
                continue
            if not all(0 <= v <= 1 for v in (x, y, w, h)) or w <= 0 or h <= 0:
                errors.append(f"{label.name}:{line_no}: invalid normalized box")
                continue

            class_counts[cls] += 1
            box_count += 1

    counts[split] = {
        "images": len(images),
        "label_files": len(labels),
        "boxes": box_count,
        "pedestrian": class_counts[0],
        "vehicle": class_counts[1],
        "empty_labels": sum(1 for p in labels if not p.read_text(encoding="utf-8").strip())
    }
    all_stems[split] = image_stems

overlap = all_stems["train"] & all_stems["val"]
if overlap:
    errors.append(f"Train/validation filename overlap: {len(overlap)}")

yaml_path = DATA / "data.yaml"
if not yaml_path.exists():
    errors.append("data.yaml missing")
else:
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if config.get("nc") != 2 or config.get("names") != {0: "Pedestrian", 1: "Vehicle"}:
        errors.append("data.yaml class configuration is incorrect")

print("========== V4 FINAL DATASET AUDIT ==========")
for split, result in counts.items():
    print(f"\n{split.upper()}:")
    for key, value in result.items():
        print(f"  {key}: {value}")

print("\nTrain/validation filename overlap:", len(overlap))
print("Audit errors:", len(errors))
for error in errors[:30]:
    print("ERROR:", error)

if errors:
    print("\nRESULT: FAIL — do not train yet.")
    sys.exit(1)
else:
    print("\nRESULT: PASS — structural integrity checks passed.")
