
import cv2
import pandas as pd
import numpy as np
from pathlib import Path

VIDEO = r"E:\download\Video Datasets\(Brindavana) Sample 1.mp4"
BASE = Path("training/v4_trajectory_test")

POINTS = BASE / "two_class_trajectory_points.csv"
SUMMARY = BASE / "two_class_track_summary.csv"
OUTPUT = BASE / "pedestrian_review_sheets"

OUTPUT.mkdir(parents=True, exist_ok=True)

points = pd.read_csv(POINTS)
summary = pd.read_csv(SUMMARY)

tracks = summary[summary["majority_class"] == "Pedestrian"]

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise RuntimeError("Cannot open source video")

for track in tracks.itertuples(index=False):

    track_id = int(track.track_id)

    target = points[points["track_id"] == track_id].copy()

    if target.empty:
        continue

    frames = sorted(target["frame"].unique())

    indices = np.linspace(
        0, len(frames) - 1,
        min(5, len(frames)),
        dtype=int
    )

    selected_frames = [frames[i] for i in indices]

    panels = []

    for frame_number in selected_frames:

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
        ok, image = cap.read()

        if not ok:
            continue

        current = points[points["frame"] == frame_number]

        for row in current.itertuples():

            x1, y1, x2, y2 = map(
                int, [row.x1, row.y1, row.x2, row.y2]
            )

            is_target = int(row.track_id) == track_id

            color = (0, 0, 255) if is_target else (0, 255, 0)
            thickness = 3 if is_target else 1

            cv2.rectangle(
                image, (x1, y1), (x2, y2),
                color, thickness
            )

            label = f"{row.detection_class} ID:{row.track_id}"

            cv2.putText(
                image, label,
                (x1, max(18, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42, color, 1
            )

        image = cv2.resize(image, (640, 360))

        cv2.putText(
            image,
            f"TARGET TRACK {track_id} | FRAME {frame_number}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (255, 255, 0), 2
        )

        panels.append(image)

    if not panels:
        continue

    while len(panels) < 5:
        panels.append(np.zeros_like(panels[0]))

    sheet = np.vstack([
        np.hstack(panels[:3]),
        np.hstack([panels[3], panels[4], np.zeros_like(panels[0])])
    ])

    output_file = OUTPUT / f"track_{track_id}_review.jpg"

    cv2.imwrite(str(output_file), sheet)

    print("Created:", output_file)

cap.release()

print("\nReview sheets generated:", len(tracks))
print("Output folder:", OUTPUT)
