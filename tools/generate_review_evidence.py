
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

VIDEO_ROOT = Path(r"E:\download\Video Datasets")

QUEUE_PATH = (
    ROOT / "training/tracking_batch/review_batch_01.csv"
)

TRACKS_PATH = (
    ROOT / "training/tracking_batch/all_training_tracks_classified_v3.csv"
)

OUTPUT_DIR = (
    ROOT / "training/tracking_batch/review_evidence/batch_01"
)

FRAMES_PER_TRACK = 5
THUMB_WIDTH = 480

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

print("Loading review queue and tracking data...")

queue = pd.read_csv(QUEUE_PATH)
tracks = pd.read_csv(TRACKS_PATH)

required_columns = {
    "video", "track_id", "frame", "class_name",
    "x1", "y1", "x2", "y2"
}

missing_columns = required_columns - set(tracks.columns)

if missing_columns:
    raise ValueError(
        f"Missing tracking columns: {sorted(missing_columns)}"
    )

manifest = []
failed = []

# ============================================================
# PROCESS EACH TRACK
# ============================================================

for index, item in queue.iterrows():

    video_name = item["video"]
    track_id = int(item["person_track_id"])

    print(
        f"\n[{index + 1}/{len(queue)}] "
        f"{video_name} | Track {track_id}"
    )

    # Find detections belonging to this track.
    records = tracks[
        (tracks["video"] == video_name)
        & (tracks["track_id"] == track_id)
        & (tracks["class_name"] == "Person")
    ].copy()

    records = records.sort_values("frame")
    records = records.drop_duplicates("frame")

    if records.empty:
        failed.append({
            "video": video_name,
            "track_id": track_id,
            "reason": "No Person detections"
        })
        print("  WARNING: No detections found.")
        continue

    # --------------------------------------------------------
    # SELECT UP TO 5 EVENLY SPACED VALID DETECTIONS
    # --------------------------------------------------------

    number_to_select = min(
        FRAMES_PER_TRACK,
        len(records)
    )

    positions = np.linspace(
        0,
        len(records) - 1,
        num=number_to_select
    )

    positions = np.round(positions).astype(int)
    positions = np.unique(positions)

    selected = records.iloc[positions].copy()

    # --------------------------------------------------------
    # OPEN ORIGINAL VIDEO
    # --------------------------------------------------------

    video_path = VIDEO_ROOT / video_name

    if not video_path.is_file():
        failed.append({
            "video": video_name,
            "track_id": track_id,
            "reason": "Original video not found"
        })
        print("  WARNING: Original video not found.")
        continue

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        failed.append({
            "video": video_name,
            "track_id": track_id,
            "reason": "Could not open video"
        })
        print("  WARNING: Could not open video.")
        continue

    # Create a separate folder for each track.
    track_folder = OUTPUT_DIR / f"track_{index + 1:02d}"
    track_folder.mkdir(parents=True, exist_ok=True)

    images = []

    # --------------------------------------------------------
    # EXTRACT AND ANNOTATE SELECTED FRAMES
    # --------------------------------------------------------

    for _, row in selected.iterrows():

        frame_number = int(row["frame"])

        # CSV frame numbers are 1-based.
        # OpenCV frame positions are 0-based.
        frame_position = frame_number - 1

        if frame_position < 0:
            failed.append({
                "video": video_name,
                "track_id": track_id,
                "reason": f"Invalid frame number: {frame_number}"
            })
            continue

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_position
        )

        success, frame = cap.read()

        if not success:
            failed.append({
                "video": video_name,
                "track_id": track_id,
                "reason": f"Could not read frame {frame_number}"
            })
            continue

        height, width = frame.shape[:2]

        # Clamp bounding-box coordinates to image boundaries.
        x1 = max(0, min(width - 1, round(float(row["x1"]))))
        y1 = max(0, min(height - 1, round(float(row["y1"]))))
        x2 = max(0, min(width - 1, round(float(row["x2"]))))
        y2 = max(0, min(height - 1, round(float(row["y2"]))))

        if x2 <= x1 or y2 <= y1:
            failed.append({
                "video": video_name,
                "track_id": track_id,
                "reason": f"Invalid bounding box at frame {frame_number}"
            })
            continue

        # Draw bounding box.
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Add track ID and frame number.
        cv2.putText(
            frame,
            f"Track {track_id} | Frame {frame_number}",
            (max(5, x1), max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        # Convert BGR to RGB.
        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(rgb)

        # Save full-resolution annotated frame.
        frame_path = (
            track_folder
            / f"frame_{frame_number:06d}.jpg"
        )

        image.save(
            frame_path,
            quality=95
        )

        images.append(image)

        manifest.append({
            "video": video_name,
            "person_track_id": track_id,
            "frame": frame_number,
            "image_path": str(frame_path.relative_to(ROOT))
        })

    cap.release()

    # --------------------------------------------------------
    # GENERATE CONTACT SHEET
    # --------------------------------------------------------

    if not images:
        failed.append({
            "video": video_name,
            "track_id": track_id,
            "reason": "No frames successfully extracted"
        })
        continue

    thumbnails = []

    for image in images:

        thumb_height = round(
            image.height * THUMB_WIDTH / image.width
        )

        thumbnail = image.resize(
            (THUMB_WIDTH, thumb_height)
        )

        thumbnails.append(thumbnail)

    # Two columns.
    rows = [
        thumbnails[i:i + 2]
        for i in range(0, len(thumbnails), 2)
    ]

    sheet_width = THUMB_WIDTH * 2

    sheet_height = sum(
        max(img.height for img in row) + 40
        for row in rows
    )

    sheet = Image.new(
        "RGB",
        (sheet_width, sheet_height),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    y_offset = 0

    for row_index, row in enumerate(rows):

        row_height = max(
            img.height for img in row
        )

        for col_index, thumbnail in enumerate(row):

            x_offset = col_index * THUMB_WIDTH

            view_number = (
                row_index * 2 + col_index + 1
            )

            draw.text(
                (x_offset + 8, y_offset + 8),
                f"Track {track_id} | View {view_number}",
                fill="black"
            )

            sheet.paste(
                thumbnail,
                (x_offset, y_offset + 40)
            )

        y_offset += row_height + 40

    contact_sheet_path = (
        track_folder / "contact_sheet.jpg"
    )

    sheet.save(
        contact_sheet_path,
        quality=92
    )

    print(
        f"  Extracted {len(images)} frames."
    )

# ============================================================
# SAVE OUTPUT FILES
# ============================================================

manifest_path = OUTPUT_DIR / "frame_manifest.csv"

pd.DataFrame(manifest).to_csv(
    manifest_path,
    index=False
)

failure_path = OUTPUT_DIR / "extraction_failures.csv"

pd.DataFrame(
    failed,
    columns=["video", "track_id", "reason"]
).to_csv(
    failure_path,
    index=False
)

# ============================================================
# FINAL SUMMARY
# ============================================================

successful_tracks = len({
    (item["video"], item["person_track_id"])
    for item in manifest
})

print("\n" + "=" * 50)
print("       EXTRACTION SUMMARY")
print("=" * 50)

print("Tracks requested:", len(queue))
print("Tracks with extracted frames:", successful_tracks)
print("Frames extracted:", len(manifest))
print("Failures:", len(failed))

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nFrame manifest:")
print(manifest_path)

print("\nFailure report:")
print(failure_path)

print("\nExtraction completed.")
