
from pathlib import Path
import csv
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "training/fresh_dataset/images/train"

# Separate output: existing experiment remains untouched.
OUT = ROOT / "training/fresh_dataset/experiments/rider_combined_768_conf025_v2"
LABEL_DIR = OUT / "labels"
PREVIEW_DIR = OUT / "previews"
SUMMARY = OUT / "summary.csv"

PERSON = 0
MOTORCYCLE = 3

PERSON_ID = 0
CAR_ID = 1
MOTORCYCLE_ID = 2
BUS_ID = 3
TRUCK_ID = 4

CLASS_MAP = {
    0: PERSON_ID,
    2: CAR_ID,
    3: MOTORCYCLE_ID,
    5: BUS_ID,
    7: TRUCK_ID,
}

IMAGE_SIZE = 768
CONFIDENCE = 0.25
DEVICE = 0

# Conservative geometric candidate thresholds.
MIN_HORIZONTAL_OVERLAP = 0.35
MAX_CENTER_MARGIN = 0.12
UPPER_BODY_MARGIN = 0.70
LOWER_BODY_MARGIN = 0.15


def horizontal_overlap_over_person(person_box, motorcycle_box):
    px1, _, px2, _ = person_box
    mx1, _, mx2, _ = motorcycle_box

    intersection = max(0, min(px2, mx2) - max(px1, mx1))
    return intersection / max(1, px2 - px1)


def is_rider(person_box, motorcycle_box):
    px1, _, px2, py2 = person_box
    mx1, my1, mx2, my2 = motorcycle_box

    person_center_x = (px1 + px2) / 2

    motorcycle_width = max(1, mx2 - mx1)
    motorcycle_height = max(1, my2 - my1)

    overlap = horizontal_overlap_over_person(
        person_box, motorcycle_box
    )

    center_near = (
        mx1 - MAX_CENTER_MARGIN * motorcycle_width
        <= person_center_x
        <= mx2 + MAX_CENTER_MARGIN * motorcycle_width
    )

    lower_body_near = (
        my1 - UPPER_BODY_MARGIN * motorcycle_height
        <= py2
        <= my2 + LOWER_BODY_MARGIN * motorcycle_height
    )

    return (
        overlap >= MIN_HORIZONTAL_OVERLAP
        and center_near
        and lower_body_near
    )


def to_yolo(class_id, box, width, height):
    x1, y1, x2, y2 = box

    xc = ((x1 + x2) / 2) / width
    yc = ((y1 + y2) / 2) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height

    return (
        f"{class_id} {xc:.6f} {yc:.6f} "
        f"{bw:.6f} {bh:.6f}"
    )


def clip_box(box, width, height):
    x1, y1, x2, y2 = box

    x1 = max(0, min(int(x1), width - 1))
    x2 = max(0, min(int(x2), width))
    y1 = max(0, min(int(y1), height - 1))
    y2 = max(0, min(int(y2), height))

    if x2 <= x1 or y2 <= y1:
        return None

    return (x1, y1, x2, y2)


def main():
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if len(images) < 30:
        raise RuntimeError("At least 30 training images are required.")

    selected = [
        images[round(i * (len(images) - 1) / 29)]
        for i in range(30)
    ]

    model = YOLO("yolo26n.pt")

    summary_rows = []
    total_associations = 0
    class_counts = {i: 0 for i in range(5)}

    for image_index, image_path in enumerate(selected, start=1):
        image = cv2.imread(str(image_path))

        if image is None:
            print("Unreadable:", image_path.name)
            continue

        height, width = image.shape[:2]

        result = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device=DEVICE,
            verbose=False
        )[0]

        detections = []

        for box in result.boxes:
            coco_id = int(box.cls.item())

            if coco_id not in CLASS_MAP:
                continue

            coordinates = tuple(
                map(float, box.xyxy[0].tolist())
            )

            detections.append({
                "class_id": CLASS_MAP[coco_id],
                "original_box": coordinates,
                "output_box": coordinates,
                "confidence": float(box.conf.item()),
                "matched": False,
                "rider_count": 0,
            })

        people = [
            d for d in detections
            if d["class_id"] == PERSON_ID
        ]

        motorcycles = [
            d for d in detections
            if d["class_id"] == MOTORCYCLE_ID
        ]

        # Match against immutable original boxes.
        # Do not expand a motorcycle box during matching.
        for person in people:
            candidates = []

            for motorcycle in motorcycles:
                original_moto_box = motorcycle["original_box"]

                if is_rider(
                    person["original_box"],
                    original_moto_box
                ):
                    overlap = horizontal_overlap_over_person(
                        person["original_box"],
                        original_moto_box
                    )
                    candidates.append((overlap, motorcycle))

            if not candidates:
                continue

            # Select the motorcycle with the greatest
            # horizontal overlap using original boxes.
            _, chosen = max(
                candidates,
                key=lambda item: item[0]
            )

            px1, py1, px2, py2 = person["original_box"]
            mx1, my1, mx2, my2 = chosen["output_box"]

            chosen["output_box"] = (
                min(mx1, px1),
                min(my1, py1),
                max(mx2, px2),
                max(my2, py2),
            )

            chosen["rider_count"] += 1
            person["matched"] = True
            total_associations += 1

        output_detections = [
            d for d in detections
            if not (
                d["class_id"] == PERSON_ID
                and d["matched"]
            )
        ]

        preview = image.copy()
        label_lines = []

        for detection in output_detections:
            class_id = detection["class_id"]

            box = clip_box(
                detection["output_box"],
                width,
                height
            )

            if box is None:
                continue

            x1, y1, x2, y2 = box

            label_lines.append(
                to_yolo(class_id, box, width, height)
            )
            class_counts[class_id] += 1

            is_combined = (
                class_id == MOTORCYCLE_ID
                and detection["rider_count"] > 0
            )

            summary_rows.append({
                "image": image_path.name,
                "class_id": class_id,
                "confidence": round(
                    detection["confidence"], 4
                ),
                "rider_merged": is_combined,
                "rider_count": detection["rider_count"],
                "box_x1": x1,
                "box_y1": y1,
                "box_x2": x2,
                "box_y2": y2,
            })

            color = (0, 255, 0) if is_combined else (255, 180, 0)

            cv2.rectangle(
                preview, (x1, y1), (x2, y2), color, 2
            )

            label = f"{class_id}:{detection['confidence']:.2f}"

            if is_combined:
                label += f" riders:{detection['rider_count']}"

            cv2.putText(
                preview,
                label,
                (x1, max(18, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1
            )

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        label_path.write_text(
            "\n".join(label_lines)
            + ("\n" if label_lines else ""),
            encoding="utf-8"
        )

        cv2.imwrite(
            str(PREVIEW_DIR / f"{image_path.stem}_preview.jpg"),
            preview
        )

        if image_index % 5 == 0:
            print(f"Processed {image_index}/30")

    with SUMMARY.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        fieldnames = [
            "image",
            "class_id",
            "confidence",
            "rider_merged",
            "rider_count",
            "box_x1",
            "box_y1",
            "box_x2",
            "box_y2",
        ]

        writer = csv.DictWriter(
            file, fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    merged_rows = [
        row for row in summary_rows
        if row["rider_merged"]
    ]

    merged_images = len({
        row["image"] for row in merged_rows
    })

    print("\nV2 EXPERIMENT COMPLETE")
    print("Images processed:", len(selected))
    print("Total output detections:", len(summary_rows))
    print("Actual matched Person detections:", total_associations)
    print("Combined Motorcycle detections:", len(merged_rows))
    print("Images with combined motorcycles:", merged_images)
    print("Class counts:", class_counts)
    print("Output folder:", OUT)
    print("\nThese are experimental pseudo-labels, not verified ground truth.")


if __name__ == "__main__":
    main()
