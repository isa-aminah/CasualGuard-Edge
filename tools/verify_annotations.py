"""Validate YOLO labels and write JSON/CSV dataset-quality reports."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from pipeline_common import CLASSES, MANUAL_LABELS, PROJECT_ROOT, TRAIN_IMAGES, VERIFICATION_DIR


def validate_file(label_path: Path, image: Path | None) -> list[str]:
    errors = []
    if not label_path.exists():
        return ["missing label file"]
    text = label_path.read_text(encoding="utf-8")
    if not text.strip():
        return ["unexpected empty label file"]
    seen = set()
    for number, line in enumerate(text.splitlines(), 1):
        fields = line.split()
        if len(fields) != 5:
            errors.append(f"line {number}: expected 5 fields, found {len(fields)}")
            continue
        try:
            cid = int(fields[0])
            xc, yc, bw, bh = map(float, fields[1:])
        except ValueError:
            errors.append(f"line {number}: non-numeric value")
            continue
        if cid not in CLASSES:
            errors.append(f"line {number}: invalid class ID {cid}")
        if not all(math.isfinite(v) for v in (xc, yc, bw, bh)):
            errors.append(f"line {number}: non-finite coordinate")
            continue
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            errors.append(f"line {number}: normalized values out of range")
        if xc-bw/2 < -1e-6 or xc+bw/2 > 1+1e-6 or yc-bh/2 < -1e-6 or yc+bh/2 > 1+1e-6:
            errors.append(f"line {number}: box crosses image boundary")
        row = tuple(fields)
        if row in seen:
            errors.append(f"line {number}: duplicate annotation")
        seen.add(row)
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="training/reports/annotation_validation")
    args = parser.parse_args()
    output = PROJECT_ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in TRAIN_IMAGES.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    invalid, empty = [], []
    counts = Counter()
    verified_valid = 0
    for image in images:
        label = MANUAL_LABELS / f"{image.stem}.txt"
        if not label.exists():
            continue
        if label.stat().st_size == 0:
            empty.append(image.name)
            continue
        errors = validate_file(label, image)
        if errors:
            invalid.append({"image": image.name, "errors": errors})
            continue
        for line in label.read_text(encoding="utf-8").splitlines():
            counts[int(line.split()[0])] += 1
        marker = VERIFICATION_DIR / f"{image.stem}.verified"
        if marker.exists():
            verified_valid += 1
    report = {
        "total_images": len(images),
        "images_with_annotations": sum(1 for image in images if (MANUAL_LABELS / f"{image.stem}.txt").exists()),
        "verified_images": verified_valid,
        "unverified_images": len(images) - verified_valid,
        "total_bounding_boxes": sum(counts.values()),
        "boxes_per_class": {CLASSES[i]: counts[i] for i in CLASSES},
        "invalid_labels": invalid,
        "empty_annotation_files": empty,
        "missing_images": [],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "report.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["metric", "value"])
        for key, value in report.items():
            if isinstance(value, (list, dict)):
                continue
            writer.writerow([key, value])
    print(json.dumps(report, indent=2))
    print(f"Report: {(output / 'report.json').resolve()}")


if __name__ == "__main__":
    main()
