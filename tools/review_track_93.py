import cv2
import pandas as pd
from pathlib import Path
from PIL import Image, ImageDraw
import math

VIDEO = Path(r"E:\download\Video Datasets\(Brindavana) Sample 19.mp4")
CSV = Path("training/tracking_batch/all_training_tracks.csv")
OUTPUT = Path("project_evidence/track_93_review")

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV)

video_name = VIDEO.name

data = df[
    (df["video"] == video_name) &
    (df["track_id"].isin([67, 93])) &
    (df["frame"].between(71, 108))
].copy()

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Could not open original video")

fps = cap.get(cv2.CAP_PROP_FPS)

frames_to_review = sorted(data["frame"].unique())

tiles = []

for frame_no in frames_to_review:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_no))
    success, frame = cap.read()

    if not success:
        continue

    for _, row in data[data["frame"] == frame_no].iterrows():
        x1, y1, x2, y2 = map(
            int, [row["x1"], row["y1"], row["x2"], row["y2"]]
        )

        track_id = int(row["track_id"])
        class_name = row["class_name"]

        color = (0, 255, 0) if track_id == 93 else (255, 180, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"ID {track_id}: {class_name}"

        cv2.putText(
            frame, label, (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
        )

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame_rgb)

    image.thumbnail((320, 200))

    tile = Image.new("RGB", (340, 235), "white")
    tile.paste(image, ((340-image.width)//2, 25))

    draw = ImageDraw.Draw(tile)
    draw.text((8, 5), f"Frame {frame_no} | {frame_no/fps:.2f}s", fill="black")

    tiles.append(tile)

cap.release()

columns = 3
rows = math.ceil(len(tiles) / columns)

sheet = Image.new(
    "RGB", (columns * 340, rows * 235), "white"
)

for index, tile in enumerate(tiles):
    x = (index % columns) * 340
    y = (index // columns) * 235
    sheet.paste(tile, (x, y))

output_file = OUTPUT / "track_93_track_67_contact_sheet.jpg"

sheet.save(output_file, quality=95)

print("Review sheet created:", output_file)
print("Frames included:", len(tiles))
print("FPS:", fps)
