import cv2
import pandas as pd
import numpy as np
from pathlib import Path

SPLIT_FILE = Path("training/video_split.csv")

CONFIG = {
    "train": {
        "csv": "training/tracking_batch/all_training_tracks.csv",
        "output": "evidence/02_training/training_tracking_contact_sheet.jpg",
    },
    "test": {
        "csv": "training/test_tracking_batch/all_test_tracks.csv",
        "output": "evidence/04_testing/testing_tracking_contact_sheet.jpg",
    },
}

TILE_W, TILE_H = 640, 390
MAX_VIDEOS = 4
FRAMES_PER_VIDEO = 2

def generate_sheet(split_name, config):
    print(f"\nGenerating {split_name.upper()} contact sheet...")

    tracks = pd.read_csv(config["csv"])
    splits = pd.read_csv(SPLIT_FILE)

    video_paths = dict(zip(splits["video"], splits["full_path"]))

    # Select videos with the most detection records.
    video_counts = tracks["video"].value_counts()
    selected_videos = video_counts.head(MAX_VIDEOS).index.tolist()

    tiles = []

    for video_name in selected_videos:
        if video_name not in video_paths:
            print(f"  Missing path entry: {video_name}")
            continue

        video_path = Path(str(video_paths[video_name]))

        if not video_path.exists():
            print(f"  Video not found: {video_path}")
            continue

        video_rows = tracks[tracks["video"] == video_name]
        available_frames = sorted(video_rows["frame"].unique())

        if not available_frames:
            continue

        positions = np.linspace(
            0, len(available_frames) - 1,
            min(FRAMES_PER_VIDEO, len(available_frames)),
            dtype=int
        )

        cap = cv2.VideoCapture(str(video_path))

        for position in positions:
            frame_number = int(available_frames[position])

            # CSV frame numbers are 1-based; OpenCV positions are 0-based.
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number - 1)
            success, frame = cap.read()

            if not success:
                print(f"  Could not read {video_name}, frame {frame_number}")
                continue

            detections = video_rows[video_rows["frame"] == frame_number]

            for _, row in detections.iterrows():
                x1, y1 = int(row["x1"]), int(row["y1"])
                x2, y2 = int(row["x2"]), int(row["y2"])

                label = f'{row["class_name"]} ID:{int(row["track_id"])}'
                confidence = float(row["confidence"])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
                cv2.putText(
                    frame,
                    f"{label} {confidence:.2f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    2
                )

            frame = cv2.resize(frame, (TILE_W, TILE_H - 30))

            tile = np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8)
            tile[30:, :] = frame

            caption = f"{video_name} | Frame {frame_number} | Detections: {len(detections)}"
            cv2.putText(
                tile, caption[:85], (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (255, 255, 255), 1
            )

            tiles.append(tile)

        cap.release()

    if not tiles:
        print(f"No frames generated for {split_name}.")
        return

    columns = 2
    rows = (len(tiles) + columns - 1) // columns

    sheet = np.zeros(
        (rows * TILE_H, columns * TILE_W, 3),
        dtype=np.uint8
    )

    for index, tile in enumerate(tiles):
        y = (index // columns) * TILE_H
        x = (index % columns) * TILE_W
        sheet[y:y + TILE_H, x:x + TILE_W] = tile

    output = Path(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])

    print(f"Saved: {output}")
    print(f"Frames displayed: {len(tiles)}")

for split_name, config in CONFIG.items():
    generate_sheet(split_name, config)

print("\nContact sheet generation complete.")
