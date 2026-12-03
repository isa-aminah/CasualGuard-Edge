from pathlib import Path
import shutil
import csv
import yaml

ROOT = Path.cwd()
SOURCE = ROOT / "training/combined_multiclass_v3/final_six_class"
DEST = ROOT / "training/two_class_v4_candidate"

# V3: 0 Person, 1 Car, 2 Motorcycle, 3 Bus, 4 Truck, 5 Auto-rickshaw
VEHICLE_IDS = {1, 2, 3, 4, 5}

def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])

def occupant_candidate(person, vehicles):
    px1, py1, px2, py2 = person
    person_area = area(person)
    if person_area <= 0:
        return False, ""

    pcx = (px1 + px2) / 2
    pcy = (py1 + py2) / 2

    for vehicle in vehicles:
        vx1, vy1, vx2, vy2 = vehicle

        center_inside = (
            vx1 <= pcx <= vx2 and vy1 <= pcy <= vy2
        )

        ix1 = max(px1, vx1)
        iy1 = max(py1, vy1)
        ix2 = min(px2, vx2)
        iy2 = min(py2, vy2)

        intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        coverage = intersection / person_area

        if center_inside or coverage >= 0.50:
            return True, f"center_inside={center_inside};person_overlap={coverage:.3f}"

    return False, ""

if DEST.exists():
    raise SystemExit(
        f"STOP: destination already exists: {DEST}\n"
        "Do not overwrite it. Rename or inspect it first."
    )

if not (SOURCE / "data.yaml").exists():
    raise SystemExit("ERROR: V3 data.yaml not found.")

stats = {
    "train": {"images": 0, "pedestrian": 0, "vehicle": 0},
    "val": {"images": 0, "pedestrian": 0, "vehicle": 0},
}

occupant_rows = []
errors = []

for split in ("train", "val"):
    image_dir = SOURCE / "images" / split
    label_dir = SOURCE / "labels" / split

    out_images = DEST / "images" / split
    out_labels = DEST / "labels" / split
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    for image in sorted(image_dir.glob("*")):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        label = label_dir / f"{image.stem}.txt"
        if not label.exists():
            errors.append(f"Missing label: {label}")
            continue

        records = []
        vehicles = []

        for line_no, line in enumerate(label.read_text().splitlines(), 1):
            parts = line.split()
            if len(parts) < 5:
                errors.append(f"Invalid label: {label}, line {line_no}")
                continue

            try:
                class_id = int(parts[0])
                values = list(map(float, parts[1:5]))
            except ValueError:
                errors.append(f"Invalid numbers: {label}, line {line_no}")
                continue

            if class_id not in range(6):
                errors.append(f"Invalid class ID: {label}, line {line_no}")
                continue

            x, y, w, h = values
            box = (x - w/2, y - h/2, x + w/2, y + h/2)

            records.append((class_id, values, box, line_no))

            if class_id in VEHICLE_IDS:
                vehicles.append(box)

        output_lines = []

        for class_id, values, box, line_no in records:
            if class_id == 0:
                flagged, reason = occupant_candidate(box, vehicles)

                if flagged:
                    occupant_rows.append([
                        split, image.name, line_no,
                        "POSSIBLE_OCCUPANT", reason,
                        "REVIEW_REQUIRED"
                    ])
                    # Exclude candidate from provisional pedestrian labels.
                    continue

                new_class = 0
                stats[split]["pedestrian"] += 1

            else:
                new_class = 1
                stats[split]["vehicle"] += 1

            output_lines.append(
                str(new_class) + " " +
                " ".join(f"{v:.8f}" for v in values)
            )

        shutil.copy2(image, out_images / image.name)
        (out_labels / label.name).write_text(
            "\n".join(output_lines) + ("\n" if output_lines else "")
        )

        stats[split]["images"] += 1

    print(f"{split.upper()} conversion completed.")

DEST.mkdir(parents=True, exist_ok=True)

with (DEST / "occupant_review.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "split", "image", "original_label_line",
        "flag", "reason", "review_status"
    ])
    writer.writerows(occupant_rows)

data_yaml = {
    "path": str(DEST.resolve()).replace("\\", "/"),
    "train": "images/train",
    "val": "images/val",
    "nc": 2,
    "names": {
        0: "Pedestrian",
        1: "Vehicle"
    }
}

with (DEST / "data.yaml").open("w", encoding="utf-8") as f:
    yaml.safe_dump(data_yaml, f, sort_keys=False)

with (DEST / "conversion_errors.txt").open("w", encoding="utf-8") as f:
    f.write("\n".join(errors))

print("\n========== V4 CONVERSION REPORT ==========")
print(f"Destination: {DEST}")
print(f"Possible occupants flagged: {len(occupant_rows)}")
print(f"Conversion errors: {len(errors)}")

for split, values in stats.items():
    print(f"\n{split.upper()}:")
    for key, value in values.items():
        print(f"  {key}: {value}")

if errors:
    print("\nRESULT: REVIEW ERRORS BEFORE TRAINING")
else:
    print("\nRESULT: CONVERSION COMPLETED")
    print("NOTE: Occupant candidates require visual audit before final training.")
