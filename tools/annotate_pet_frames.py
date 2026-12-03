
import cv2
import pandas as pd
import os

video = r"E:\download\Video Datasets\(Brindavana) Sample 1.mp4"

points_file = "training/v4_trajectory_test/two_class_trajectory_points.csv"

output_dir = "training/v4_trajectory_test/pet_review_frames/annotated"

os.makedirs(output_dir, exist_ok=True)

df = pd.read_csv(points_file)

frames = [202, 398, 402, 433, 435, 566]

cap = cv2.VideoCapture(video)

if not cap.isOpened():
    raise RuntimeError("Could not open source video")

for frame_number in frames:

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    success, image = cap.read()

    if not success:
        print("Could not read frame:", frame_number)
        continue

    rows = df[df["frame"] == frame_number]

    for row in rows.itertuples():

        x1 = int(row.x1)
        y1 = int(row.y1)
        x2 = int(row.x2)
        y2 = int(row.y2)

        label = f"{row.detection_class} ID:{row.track_id}"

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            label,
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1
        )

    output_path = os.path.join(
        output_dir,
        f"annotated_{frame_number}.jpg"
    )

    cv2.imwrite(output_path, image)

    print("Saved:", output_path)

cap.release()

print("\nAll annotation frames generated.")
