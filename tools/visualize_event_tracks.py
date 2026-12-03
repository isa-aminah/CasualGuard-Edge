
from pathlib import Path
import cv2
import pandas as pd

VIDEO = Path(
    r"E:\download\Video Datasets\(Jalahalli) Sample 2.mp4"
)

TRACKS = Path(
    "training/tracking_batch/all_training_tracks_classified_v3.csv"
)

OUTPUT = Path(
    "training/two_class_dataset/event_review_batch_01_corrected/"
    "EVENT_002_tracked_frames"
)

PERSON_ID = 6
VEHICLE_ID = 92

START_FRAME = 34
END_FRAME = 56

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(TRACKS)

selected = df[
    (df["video"] == "(Jalahalli) Sample 2.mp4")
    & (df["track_id"].isin([PERSON_ID, VEHICLE_ID]))
    & (df["frame"].between(START_FRAME, END_FRAME))
].copy()

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Could not open video.")

for frame_number in range(START_FRAME, END_FRAME + 1):

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number - 1)
    success, frame = cap.read()

    if not success:
        print("Failed frame:", frame_number)
        continue

    rows = selected[selected["frame"] == frame_number]

    for _, row in rows.iterrows():

        x1 = int(round(row["x1"]))
        y1 = int(round(row["y1"]))
        x2 = int(round(row["x2"]))
        y2 = int(round(row["y2"]))

        if row["track_id"] == PERSON_ID:
            color = (0, 255, 0)
            label = "PEDESTRIAN ID 6"
        else:
            color = (0, 0, 255)
            label = f"VEHICLE ID 92 - {row['class_name']}"

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        cv2.putText(
            frame,
            label,
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        )

    cv2.putText(
        frame,
        f"EVENT 002 | FRAME {frame_number}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.imwrite(
        str(OUTPUT / f"frame_{frame_number:03d}.jpg"),
        frame
    )

cap.release()

print("Annotated frames saved:", OUTPUT)
print("Total frames:", len(list(OUTPUT.glob("*.jpg"))))
