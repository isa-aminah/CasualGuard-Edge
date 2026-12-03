
from pathlib import Path
import csv
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "training/fresh_dataset/images/train"
EXPERIMENT_DIR = ROOT / "training/fresh_dataset/experiments"

# COCO class IDs -> CAUSALGUARD class IDs
CLASS_MAP = {
    0: 0,  # Person
    2: 1,  # Car
    3: 2,  # Motorcycle
    5: 3,  # Bus
    7: 4,  # Truck
}

CONFIGS = [
    {"name": "baseline", "imgsz": 512, "conf": 0.25},
    {"name": "img768_conf025", "imgsz": 768, "conf": 0.25},
    {"name": "img768_conf015", "imgsz": 768, "conf": 0.15},
]

def main():
    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if len(images) < 30:
        raise RuntimeError("Fewer than 30 training images found.")

    # Select 30 images spread across the sorted training collection.
    selected = [images[round(i * (len(images) - 1) / 29)] for i in range(30)]

    model = YOLO("yolo26n.pt")

    for config in CONFIGS:
        name = config["name"]
        out = EXPERIMENT_DIR / name
        labels_dir = out / "labels"
        previews_dir = out / "previews"

        labels_dir.mkdir(parents=True, exist_ok=True)
        previews_dir.mkdir(parents=True, exist_ok=True)

        csv_rows = []
        class_counts = {cid: 0 for cid in CLASS_MAP.values()}

        print(f"\nRunning: {name}")

        for index, image_path in enumerate(selected, start=1):
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Unreadable: {image_path.name}")
                continue

            height, width = image.shape[:2]

            result = model.predict(
                source=image,
                imgsz=config["imgsz"],
                conf=config["conf"],
                device=0,
                verbose=False
            )[0]

            lines = []
            preview = image.copy()

            for box in result.boxes:
                coco_id = int(box.cls.item())
                if coco_id not in CLASS_MAP:
                    continue

                class_id = CLASS_MAP[coco_id]
                confidence = float(box.conf.item())
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                x1 = max(0, min(x1, width - 1))
                x2 = max(0, min(x2, width))
                y1 = max(0, min(y1, height - 1))
                y2 = max(0, min(y2, height))

                if x2 <= x1 or y2 <= y1:
                    continue

                xc = ((x1 + x2) / 2) / width
                yc = ((y1 + y2) / 2) / height
                bw = (x2 - x1) / width
                bh = (y2 - y1) / height

                lines.append(
                    f"{class_id} {xc:.6f} {yc:.6f} "
                    f"{bw:.6f} {bh:.6f}"
                )

                class_counts[class_id] += 1

                csv_rows.append({
                    "image": image_path.name,
                    "class_id": class_id,
                    "confidence": round(confidence, 4)
                })

                cv2.rectangle(
                    preview, (x1, y1), (x2, y2), (0, 255, 0), 2
                )
                cv2.putText(
                    preview,
                    f"{class_id}: {confidence:.2f}",
                    (x1, max(18, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1
                )

            (labels_dir / f"{image_path.stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8"
            )

            cv2.imwrite(
                str(previews_dir / f"{image_path.stem}_preview.jpg"),
                preview
            )

            if index % 10 == 0:
                print(f"Processed {index}/30")

        with (out / "summary.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=["image", "class_id", "confidence"]
            )
            writer.writeheader()
            writer.writerows(csv_rows)

        print(f"Total detections: {len(csv_rows)}")
        print("Class counts:", class_counts)
        print(f"Saved experiment: {out}")

    print("\nAll three 30-image experiments completed.")
    print("These are experimental pseudo-labels, not ground truth.")

if __name__ == "__main__":
    main()
