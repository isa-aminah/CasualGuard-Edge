
import csv
import re
import sys
import traceback
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = PROJECT_ROOT / "training" / "video_split.csv"
MODEL_PATH = PROJECT_ROOT / "yolo26n.pt"

OUTPUT_DIR = PROJECT_ROOT / "training" / "validation_tracking_batch"
VIDEO_OUTPUT_DIR = OUTPUT_DIR / "videos"
CSV_OUTPUT_DIR = OUTPUT_DIR / "csv"

TRACKER = "bytetrack.yaml"
IMAGE_SIZE = 640
CONFIDENCE = 0.25
DEVICE = "0"

FPS_FALLBACK = 30.0

# Correct COCO class mapping
CLASS_NAMES = {
    0: "Person",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

FIELDS = [
    "video", "frame", "timestamp_sec", "track_id",
    "class_id", "class_name", "x1", "y1", "x2", "y2",
    "confidence", "center_x", "center_y", "width", "height"
]


def safe_name(filename):
    name = Path(filename).stem
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")


def read_validation_videos():
    with SPLIT_FILE.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    validation = [
        row for row in rows
        if row["split"].strip().lower() == "val"
    ]

    return validation


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CSV_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    videos = read_validation_videos()

    print("Validation videos:", len(videos))
    print("Model:", MODEL_PATH)
    print("Output:", OUTPUT_DIR)

    model = YOLO(str(MODEL_PATH))

    consolidated_path = OUTPUT_DIR / "all_validation_tracks.csv"
    summary_path = OUTPUT_DIR / "validation_processing_summary.csv"

    total_detections = 0
    processed_videos = 0
    failed_videos = []

    with consolidated_path.open(
        "w", encoding="utf-8", newline=""
    ) as consolidated_file:

        writer = csv.DictWriter(
            consolidated_file,
            fieldnames=FIELDS
        )
        writer.writeheader()

        for index, item in enumerate(videos, start=1):
            video_path = Path(item["full_path"])

            print("\n" + "=" * 65)
            print(f"[{index}/{len(videos)}] {video_path.name}")

            if not video_path.exists():
                print("SKIPPED: Video file not found")
                failed_videos.append({
                    "video": video_path.name,
                    "reason": "File not found"
                })
                continue

            name = safe_name(video_path.name)
            video_csv_path = CSV_OUTPUT_DIR / f"{name}_tracks.csv"
            video_output_path = VIDEO_OUTPUT_DIR / name

            frame_count = 0
            detection_count = 0

            try:
                with video_csv_path.open(
                    "w", encoding="utf-8", newline=""
                ) as video_file:

                    video_writer = csv.DictWriter(
                        video_file,
                        fieldnames=FIELDS
                    )
                    video_writer.writeheader()

                    results = model.track(
                        source=str(video_path),
                        stream=True,
                        persist=False,
                        tracker=TRACKER,
                        imgsz=IMAGE_SIZE,
                        conf=CONFIDENCE,
                        device=DEVICE,
                        classes=list(CLASS_NAMES.keys()),
                        save=True,
                        save_txt=False,
                        project=str(VIDEO_OUTPUT_DIR),
                        name=name,
                        exist_ok=True,
                        verbose=False
                    )

                    for frame_index, result in enumerate(results, start=1):
                        frame_count = frame_index

                        if result.boxes is None:
                            continue

                        boxes = result.boxes

                        if boxes.id is None:
                            continue

                        xyxy = boxes.xyxy.cpu().tolist()
                        classes = boxes.cls.cpu().tolist()
                        confidences = boxes.conf.cpu().tolist()
                        track_ids = boxes.id.int().cpu().tolist()

                        height, width = result.orig_shape
                        fps = result.speed.get("fps", None)

                        # Use source FPS from video metadata when available
                        if not hasattr(main, "_fps_cache"):
                            main._fps_cache = {}

                        if str(video_path) not in main._fps_cache:
                            import cv2
                            cap = cv2.VideoCapture(str(video_path))
                            source_fps = cap.get(cv2.CAP_PROP_FPS)
                            cap.release()
                            main._fps_cache[str(video_path)] = (
                                source_fps if source_fps > 0 else FPS_FALLBACK
                            )

                        source_fps = main._fps_cache[str(video_path)]

                        for box, class_id, confidence, track_id in zip(
                            xyxy, classes, confidences, track_ids
                        ):
                            class_id = int(class_id)

                            if class_id not in CLASS_NAMES:
                                continue

                            x1, y1, x2, y2 = map(float, box)

                            row = {
                                "video": video_path.name,
                                "frame": frame_index,
                                "timestamp_sec": round(
                                    (frame_index - 1) / source_fps, 4
                                ),
                                "track_id": int(track_id),
                                "class_id": class_id,
                                "class_name": CLASS_NAMES[class_id],
                                "x1": round(x1, 2),
                                "y1": round(y1, 2),
                                "x2": round(x2, 2),
                                "y2": round(y2, 2),
                                "confidence": round(float(confidence), 5),
                                "center_x": round((x1 + x2) / 2, 2),
                                "center_y": round((y1 + y2) / 2, 2),
                                "width": round(x2 - x1, 2),
                                "height": round(y2 - y1, 2),
                            }

                            writer.writerow(row)
                            video_writer.writerow(row)
                            detection_count += 1

                        if frame_index % 1000 == 0:
                            print(
                                f"  Processed {frame_index} frames..."
                            )

                processed_videos += 1
                total_detections += detection_count

                print("Frames:", frame_count)
                print("Detections:", detection_count)
                print("CSV:", video_csv_path)

            except Exception as error:
                print("ERROR:", error)
                traceback.print_exc()

                failed_videos.append({
                    "video": video_path.name,
                    "reason": str(error)
                })

    with summary_path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        summary_writer = csv.DictWriter(
            f,
            fieldnames=["video", "reason"]
        )
        summary_writer.writeheader()
        summary_writer.writerows(failed_videos)

    print("\n" + "=" * 65)
    print("BATCH TRACKING FINISHED")
    print("Videos in validation split:", len(videos))
    print("Successfully processed:", processed_videos)
    print("Failed or skipped:", len(failed_videos))
    print("Total detections:", total_detections)
    print("Combined CSV:", consolidated_path)
    print("Per-video CSV folder:", CSV_OUTPUT_DIR)
    print("Failure report:", summary_path)


if __name__ == "__main__":
    main()
