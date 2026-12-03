
from pathlib import Path
import cv2
import pandas as pd
import math

MANIFEST = Path("training/annotation_pilot/pilot_annotation_manifest.csv")
TRACKS = Path("training/tracking_batch/all_training_tracks.csv")
OUTPUT = Path("training/annotation_pilot/annotated_clips")

OUTPUT.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(MANIFEST)
tracks = pd.read_csv(TRACKS)

# Keep only the columns needed for drawing
required = [
    "video", "frame", "track_id", "class_name",
    "x1", "y1", "x2", "y2", "confidence"
]
tracks = tracks[required].copy()

# Group tracking records by source video
track_groups = {
    name: group for name, group in tracks.groupby("video")
}

for index, row in manifest.iterrows():
    review_id = row["review_id"]
    video_name = row["video"]
    source = Path(row["video_path"])

    pedestrian_id = int(row["episode_id"].split("_P")[1].split("_")[0])
    vehicle_id = int(row["episode_id"].split("_V")[1].split("_")[0])

    print(
        f"[{index + 1}/{len(manifest)}] "
        f"Preparing {review_id}",
        flush=True
    )

    if not source.exists() or video_name not in track_groups:
        print("  SKIPPED: source video or tracking records missing")
        continue

    cap = cv2.VideoCapture(str(source))

    if not cap.isOpened():
        print("  FAILED: could not open video")
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or width <= 0 or height <= 0:
        print("  FAILED: invalid video properties")
        cap.release()
        continue

    # Tracking frame numbers are 1-based.
    start_frame = max(
        1, math.floor(float(row["clip_start_sec"]) * fps) + 1
    )
    end_frame = min(
        total_frames,
        math.ceil(float(row["clip_end_sec"]) * fps) + 1
    )

    if end_frame < start_frame:
        print("  FAILED: invalid frame range")
        cap.release()
        continue

    # Build frame -> detections lookup for this video
    video_tracks = track_groups[video_name]
    frame_groups = {
        int(frame): group
        for frame, group in video_tracks.groupby("frame")
    }

    output_path = OUTPUT / f"{review_id}.mp4"

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        print("  FAILED: could not create output video")
        cap.release()
        continue

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame - 1)

    written = 0

    for frame_number in range(start_frame, end_frame + 1):
        ok, frame = cap.read()

        if not ok:
            break

        detections = frame_groups.get(frame_number)

        if detections is not None:
            for detection in detections.itertuples(index=False):
                track_id = int(detection.track_id)

                x1 = max(0, min(width - 1, int(detection.x1)))
                y1 = max(0, min(height - 1, int(detection.y1)))
                x2 = max(0, min(width - 1, int(detection.x2)))
                y2 = max(0, min(height - 1, int(detection.y2)))

                if x2 <= x1 or y2 <= y1:
                    continue

                if track_id == pedestrian_id:
                    color = (0, 165, 255)
                    label = f"TARGET PERSON P{track_id}"
                    thickness = 3

                elif track_id == vehicle_id:
                    color = (0, 255, 0)
                    label = f"TARGET VEHICLE V{track_id}"
                    thickness = 3

                else:
                    color = (255, 200, 0)
                    label = f"{detection.class_name} ID:{track_id}"
                    thickness = 1

                cv2.rectangle(
                    frame, (x1, y1), (x2, y2), color, thickness
                )

                text_y = max(18, y1 - 7)

                cv2.putText(
                    frame,
                    label,
                    (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA
                )

        cv2.putText(
            frame,
            f"{review_id} | Frame {frame_number}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        writer.write(frame)
        written += 1

    writer.release()
    cap.release()

    if written:
        print(f"  OK: {written} frames -> {output_path}")
    else:
        print("  FAILED: no frames written")

print("\nANNOTATED CLIP GENERATION COMPLETE")
print("Output directory:", OUTPUT)
