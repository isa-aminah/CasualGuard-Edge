
import cv2
import csv
from pathlib import Path
from collections import defaultdict

IMAGE_DIR = Path("training/frames/train")
OUTPUT = Path("training/dataset_review/redundancy_analysis.csv")

# Group frames by their original video name
groups = defaultdict(list)

for image in IMAGE_DIR.glob("*.jpg"):
    name = image.stem
    video_name = name.rsplit("_frame_", 1)[0]
    frame_number = int(name.rsplit("_frame_", 1)[1])
    groups[video_name].append((frame_number, image))

rows = []

for video_name, frames in groups.items():
    frames.sort(key=lambda x: x[0])

    previous_hash = None

    for frame_number, image_path in frames:
        image = cv2.imread(str(image_path))

        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (64, 64))

        # Average hash
        mean_value = resized.mean()
        current_hash = resized > mean_value

        similarity = None

        if previous_hash is not None:
            similarity = float(
                (current_hash == previous_hash).mean()
            )

        rows.append({
            "video": video_name,
            "frame": image_path.name,
            "similarity_to_previous": similarity
        })

        previous_hash = current_hash

with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "video",
            "frame",
            "similarity_to_previous"
        ]
    )
    writer.writeheader()
    writer.writerows(rows)

print("REDUNDANCY ANALYSIS COMPLETE")
print("Frames analysed:", len(rows))
print("Videos analysed:", len(groups))
print("Output:", OUTPUT.resolve())

