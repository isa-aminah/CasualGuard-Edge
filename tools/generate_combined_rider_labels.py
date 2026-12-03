
from pathlib import Path
import csv
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "training/fresh_dataset/images/train"

OUT = ROOT / "training/fresh_dataset/experiments/rider_combined_768_conf025"
LABEL_DIR = OUT / "labels"
PREVIEW_DIR = OUT / "previews"
SUMMARY = OUT / "summary.csv"

# COCO IDs
PERSON = 0
MOTORCYCLE = 3

# Our custom IDs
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

def intersection_over_person(a, b):
    """Fraction of person box covered horizontally by motorcycle box."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    intersection = max(0, min(ax2, bx2) - max(ax1, bx1))
    return intersection / max(1, ax2 - ax1)


def is_rider(person_box, motorcycle_box):
    """
    Conservative geometric candidate rule.
    This proposes associations; it does not prove that the
    person is actually riding the motorcycle.
    """
    px1, py1, px2, py2 = person_box
    mx1, my1, mx2, my2 = motorcycle_box

    person_cx = (px1 + px2) / 2
    person_bottom = py2

    moto_width = max(1, mx2 - mx1)
    moto_height = max(1, my2 - my1)

    horizontal_overlap = intersection_over_person(
        person_box, motorcycle_box
    )

    center_near_motorcycle = (
        mx1 - 0.12 * moto_width
        <= person_cx
        <= mx2 + 0.12 * moto_width
    )

    lower_body_near_motorcycle = (
        my1 - 0.70 * moto_height
        <= person_bottom
        <= my2 + 0.15 * moto_height
    )

    return (
        horizontal_overlap >= 0.35
        and center_near_motorcycle
        and lower_body_near_motorcycle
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


def main():
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if len(images) < 30:
        raise RuntimeError("At least 30 training images are required.")

    # Same 30-image sampling method used in the earlier experiment.
    selected = [
        images[round(i * (len(images) - 1) / 29)]
        for i in range(30)
    ]

    model = YOLO("yolo26n.pt")

    rows = []
    counts = {i: 0 for i in range(5)}
    matched_pairs = 0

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

            x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())

            detections.append({
                "class_id": CLASS_MAP[coco_id],
                "box": (x1, y1, x2, y2),
                "confidence": float(box.conf.item()),
                "matched": False,
            })

        people = [
            d for d in detections if d["class_id"] == PERSON_ID
        ]
        motorcycles = [
            d for d in detections if d["class_id"] == MOTORCYCLE_ID
        ]

        # Associate each person with at most one motorcycle.
        # Each motorcycle can absorb multiple associated riders.
        for person in people:
            candidates = [
                moto for moto in motorcycles
                if is_rider(person["box"], moto["box"])
            ]

            if not candidates:
                continue

            # Choose the candidate with greatest horizontal overlap.
            chosen = max(
                candidates,
                key=lambda moto: intersection_over_person(
                    person["box"], moto["box"]
                )
            )

            mx1, my1, mx2, my2 = chosen["box"]
            px1, py1, px2, py2 = person["box"]

            chosen["box"] = (
                min(mx1, px1),
                min(my1, py1),
                max(mx2, px2),
                max(my2, py2),
            )

            chosen["confidence"] = max(
                chosen["confidence"], person["confidence"]
            )
            person["matched"] = True
            matched_pairs += 1

        output_detections = [
            d for d in detections
            if not (d["class_id"] == PERSON_ID and d["matched"])
        ]

        label_lines = []
        preview = image.copy()

        for detection in output_detections:
            cid = detection["class_id"]
            x1, y1, x2, y2 = detection["box"]

            x1 = max(0, min(int(x1), width - 1))
            x2 = max(0, min(int(x2), width))
            y1 = max(0, min(int(y1), height - 1))
            y2 = max(0, min(int(y2), height))

            if x2 <= x1 or y2 <= y1:
                continue

            box = (x1, y1, x2, y2)
            label_lines.append(to_yolo(cid, box, width, height))
            counts[cid] += 1

            rows.append({
                "image": image_path.name,
                "class_id": cid,
                "confidence": round(detection["confidence"], 4),
                "rider_merged": detection["class_id"] == MOTORCYCLE_ID,
            })

            cv2.rectangle(
                preview, (x1, y1), (x2, y2), (0, 255, 0), 2
            )
            cv2.putText(
                preview,
                f"{cid}: {detection['confidence']:.2f}",
                (x1, max(18, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 0), 1
            )

        label_path = LABEL_DIR / f"{image_path.stem}.txt"
        label_path.write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""),
            encoding="utf-8"
        )

        cv2.imwrite(
            str(PREVIEW_DIR / f"{image_path.stem}_preview.jpg"),
            preview
        )

        if image_index % 5 == 0:
            print(f"Processed {image_index}/30")

    with SUMMARY.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image", "class_id", "confidence", "rider_merged"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nEXPERIMENT COMPLETE")
    print("Images processed:", len(selected))
    print("Total output detections:", len(rows))
    print("Person-motorcycle associations:", matched_pairs)
    print("Class counts:", counts)
    print("Labels:", LABEL_DIR)
    print("Previews:", PREVIEW_DIR)
    print("Summary:", SUMMARY)
    print("\nThese are experimental pseudo-labels, not verified ground truth.")


if __name__ == "__main__":
    main()
