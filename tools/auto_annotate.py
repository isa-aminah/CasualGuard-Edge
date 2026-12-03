
"""Generate resumable YOLO prelabels for training frames only."""

import argparse
import csv
import logging
from pathlib import Path

from ultralytics import YOLO

from pipeline_common import CLASSES, PROJECT_ROOT

COCO_TO_CUSTOM = {0: 0, 2: 1, 3: 2, 5: 3, 7: 4}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--force", action="store_true", help="Regenerate existing prelabels.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    split = args.split
    images_dir = PROJECT_ROOT / "training" / "frames" / split
    manual_dir = PROJECT_ROOT / "training" / "annotations" / split
    verification_dir = PROJECT_ROOT / "training" / "verification" / split

    if split == "train":
        prelabels_dir = PROJECT_ROOT / "training" / "prelabels"
    else:
        prelabels_dir = PROJECT_ROOT / "training" / "prelabels" / split

    prelabels_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=prelabels_dir / "auto_annotate.log", level=logging.ERROR,
                        format="%(asctime)s %(levelname)s %(message)s")
    images = sorted(p for p in images_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    model = YOLO(args.model)
    summary_path = prelabels_dir / "prediction_summary.csv"
    counts = [0] * len(CLASSES)
    processed = total = 0
    with summary_path.open("w", newline="", encoding="utf-8") as summary:
        writer = csv.writer(summary)
        writer.writerow(["image", "class_id", "class_name", "confidence"])
        for index, image in enumerate(images, 1):
            output = prelabels_dir / f"{image.stem}.txt"
            manual = manual_dir / f"{image.stem}.txt"
            verified = verification_dir / f"{image.stem}.verified"
            if verified.exists() or manual.exists():
                continue

            if output.exists() and not args.force:
                continue
            try:
                result = model.predict(source=str(image), device=args.device, imgsz=args.imgsz,
                                       conf=args.conf, iou=args.iou, verbose=False)[0]
                rows = []
                for prediction in result.boxes:
                    coco_id = int(prediction.cls.item())
                    if coco_id not in COCO_TO_CUSTOM:
                        continue
                    class_id = COCO_TO_CUSTOM[coco_id]
                    confidence = float(prediction.conf.item())
                    x, y, w, h = prediction.xywhn[0].tolist()
                    rows.append(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {confidence:.6f}")
                    writer.writerow([image.name, class_id, CLASSES[class_id], f"{confidence:.4f}"])
                    counts[class_id] += 1
                tmp = output.with_suffix(".txt.tmp")
                tmp.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
                tmp.replace(output)
                processed += 1
                total += len(rows)
            except Exception as error:  # Keep the resumable batch moving and preserve the error.
                logging.exception("Failed to annotate %s", image)
                print(f"ERROR {image.name}: {error}")
            if index % 25 == 0:
                print(f"Progress {index}/{len(images)} | predictions {total}")
    print(f"Completed: processed={processed}, predictions={total}")
    print("Class counts:", {CLASSES[i]: count for i, count in enumerate(counts)})
    print(f"Summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
