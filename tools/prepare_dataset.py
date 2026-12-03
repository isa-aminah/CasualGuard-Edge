"""Safely copy verified labels and images into a YOLO dataset layout."""

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from pipeline_common import CLASSES, PROJECT_ROOT
from verify_annotations import validate_file


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-images", default="training/frames/train")
    parser.add_argument("--train-labels", default="training/annotations/train")
    parser.add_argument("--verification", default="training/verification/train")
    parser.add_argument("--output", default="training/dataset")
    parser.add_argument("--allow-empty-labels", action="store_true")
    return parser.parse_args()


def copy_split(images_dir: Path, labels_dir: Path, verification_dir: Path | None, output: Path, split: str,
               verified_only: bool, allow_empty: bool) -> tuple[int, Counter]:
    count, distributions = 0, Counter()
    for image in sorted(p for p in images_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
        label = labels_dir / f"{image.stem}.txt"
        if verified_only and not ((verification_dir / f"{image.stem}.verified").exists()
                                  if verification_dir else False):
            continue
        if not label.exists() and not allow_empty:
            continue
        if label.exists():
            errors = validate_file(label, image)
            if errors or (not label.read_text(encoding="utf-8").strip() and not allow_empty):
                continue
        shutil.copy2(image, output / "images" / split / image.name)
        target_label = output / "labels" / split / f"{image.stem}.txt"
        if label.exists():
            shutil.copy2(label, target_label)
        elif allow_empty:
            target_label.touch()
        if label.exists():
            for line in label.read_text(encoding="utf-8").splitlines():
                distributions[int(line.split()[0])] += 1
        count += 1
    return count, distributions


def main() -> None:
    args = parse_args()
    output = PROJECT_ROOT / args.output
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)
    train_count, train_counts = copy_split(PROJECT_ROOT / args.train_images,
                                           PROJECT_ROOT / args.train_labels,
                                           PROJECT_ROOT / args.verification,
                                           output, "train", True, args.allow_empty_labels)
    # Validation/test images are opt-in because independently verified ground truth is required.
    val_count, val_counts = 0, Counter()
    test_count, test_counts = 0, Counter()
    for split in ("val", "test"):
        images_dir, labels_dir = PROJECT_ROOT / "training" / "frames" / split, PROJECT_ROOT / "training" / "annotations" / split
        if images_dir.exists():
            count, counts = copy_split(images_dir, labels_dir, None, output, split, False, False)
            if split == "val": val_count, val_counts = count, counts
            else: test_count, test_counts = count, counts
    yaml = (
        f"path: {output.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {name}\n" for i, name in CLASSES.items())
    )
    (output / "data.yaml").write_text(yaml, encoding="utf-8")
    report = {
        "train_images": train_count, "val_images": val_count, "test_images": test_count,
        "train_boxes_per_class": {CLASSES[i]: train_counts[i] for i in CLASSES},
    }
    reports = PROJECT_ROOT / "training" / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "dataset_preparation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Dataset: {output.resolve()}")
    print(f"Configuration: {(output / 'data.yaml').resolve()}")


if __name__ == "__main__":
    main()
