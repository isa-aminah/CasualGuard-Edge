
from pathlib import Path
import csv
import cv2
from ultralytics import YOLO

# Project paths
ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "training" / "fresh_dataset" / "images" / "train"
LABEL_DIR = ROOT / "training" / "fresh_dataset" / "labels" / "train"
REVIEW_DIR = ROOT / "training" / "fresh_dataset" / "metadata" / "preview"
SUMMARY_FILE = ROOT / "training" / "fresh_dataset" / "metadata" / "prediction_summary.csv"

# COCO IDs mapped to our six-class dataset IDs
CLASS_MAP = {
    0: 0,  # Person
    2: 1,  # Car
    3: 2,  # Motorcycle
    5: 3,  # Bus
    7: 4,  # Truck
}

CONFIDENCE = 0.25
IMAGE_SIZE = 512
DEVICE = 0  # NVIDIA GPU

def main():
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO("yolo26n.pt")

    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not images:
        raise RuntimeError(f"No images found in {IMAGE_DIR}")

    print(f"Images found: {len(images)}")
    print("Generating fresh COCO predictions...")

    summary = []
    class_counts = {cid: 0 for cid in CLASS_MAP.values()}

    for index, image_path in enumerate(images, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"WARNING: Cannot read {image_path.name}")
            continue

        height, width = image.shape[:2]

        result = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device=DEVICE,
            verbose=False
        )[0]

        label_lines = []
        detections = []

        for box in result.boxes:
            coco_id = int(box.cls.item())

            if coco_id not in CLASS_MAP:
                continue

            class_id = CLASS_MAP[coco_id]
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            confidence = float(box.conf.item())

            x1 = max(0, min(x1, width))
            x2 = max(0, min(x2, width))
            y1 = max(0, min(y1, height))
            y2 = max(0, min(y2, height))

            if x2 <= x1 or y2 <= y1:
                continue

            xc = ((x1 + x2) / 2) / width
            yc = ((y1 + y2) / 2) / height
            bw = (x2 - x1) / width
            bh = (y2 - y1) / height

            label_lines.append(
                f"{class_id} {xc:.6f} {yc:.6f} "
                f"{bw:.6f} {bh:.6f}"
            )

            detections.append((class_id, confidence))
            class_counts[class_id] += 1

            summary.append({
                "image": image_path.name,
                "class_id": class_id,
                "confidence": round(confidence, 4),
                "x_center": round(xc, 6),
                "y_center": round(yc, 6),
                "width": round(bw, 6),
                "height": round(bh, 6)
            })

        # Only create files in the fresh dataset folder.
        label_path = LABEL_DIR / f"{image_path.stem}.txt"
        label_path.write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""),
            encoding="utf-8"
        )

        # Save preview images for inspection.
        if index <= 30:
            preview = result.plot()
            cv2.imwrite(
                str(REVIEW_DIR / f"{image_path.stem}_preview.jpg"),
                preview
            )

        if index % 50 == 0 or index == len(images):
            print(f"Processed {index}/{len(images)}")

    with SUMMARY_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image", "class_id", "confidence",
                "x_center", "y_center", "width", "height"
            ]
        )
        writer.writeheader()
        writer.writerows(summary)

    print("\nFRESH PREDICTION SUMMARY")
    print(f"Images processed: {len(images)}")
    print(f"Total detections: {len(summary)}")

    for cid, count in class_counts.items():
        print(f"Class {cid}: {count}")

    print(f"\nLabels: {LABEL_DIR}")
    print(f"Previews: {REVIEW_DIR}")
    print(f"Summary: {SUMMARY_FILE}")
    print("\nAuto-rickshaw is not included yet.")

if __name__ == "__main__":
    main()
