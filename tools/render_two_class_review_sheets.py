import csv
import cv2
import numpy as np
from pathlib import Path

BASE = Path("training/two_class_dataset")
POINTS_FILE = BASE / "two_class_trajectory_points.csv"
SAMPLE_FILE = BASE / "two_class_visual_review_sample.csv"
SPLIT_FILE = Path("training/video_split.csv")

OUTPUT_DIR = BASE / "visual_review"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

episodes = read_csv(SAMPLE_FILE)
points = read_csv(POINTS_FILE)
video_rows = read_csv(SPLIT_FILE)

video_paths = {
    row["video"]: Path(row["full_path"])
    for row in video_rows
}

# Index trajectory observations by video, track and segment.
track_data = {}

for row in points:
    key = (
        row["video"],
        row["track_id"],
        row["segment_id"]
    )
    track_data.setdefault(key, {})[int(row["frame"])] = row

def draw_box(image, row, color, label):
    h, w = image.shape[:2]

    x_scale = w / original_width
    y_scale = h / original_height

    x1 = int(float(row["x1"]) * x_scale)
    y1 = int(float(row["y1"]) * y_scale)
    x2 = int(float(row["x2"]) * x_scale)
    y2 = int(float(row["y2"]) * y_scale)

    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    cv2.putText(
        image,
        label,
        (x1, max(20, y1 - 7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2
    )

def render_frame(video_path, frame_number, person_row, vehicle_row, caption):
    global original_width, original_height

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_number - 1))
    success, frame = cap.read()
    cap.release()

    # Fallback: some MP4 files fail direct seeking near the final frames.
    if not success:
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot reopen video: {video_path}")

        success = False

        for _ in range(frame_number):
            success, frame = cap.read()

            if not success:
                break

        cap.release()

    if not success:
        raise RuntimeError(f"Cannot decode frame {frame_number}")

    original_height, original_width = frame.shape[:2]

    frame = cv2.resize(frame, (640, 360))

    draw_box(frame, person_row, (0, 255, 0), "PEDESTRIAN")
    draw_box(frame, vehicle_row, (0, 0, 255), "VEHICLE")

    cv2.rectangle(frame, (0, 0), (640, 30), (20, 20, 20), -1)
    cv2.putText(
        frame,
        caption[:95],
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1
    )

    return frame

rendered = []
errors = []

for index, episode in enumerate(episodes, 1):
    video = episode["video"]

    person_key = (
        video,
        episode["person_track_id"],
        episode["person_segment_id"]
    )

    vehicle_key = (
        video,
        episode["vehicle_track_id"],
        episode["vehicle_segment_id"]
    )

    person_frames = track_data.get(person_key, {})
    vehicle_frames = track_data.get(vehicle_key, {})

    start = int(episode["start_frame"])
    end = int(episode["end_frame"])

    common = sorted(
        frame for frame in set(person_frames) & set(vehicle_frames)
        if start <= frame <= end
    )

    if len(common) < 3:
        errors.append(
            f"Episode {index}: fewer than 3 shared frames"
        )
        continue

    chosen = [
        common[0],
        common[len(common) // 2],
        common[-1]
    ]

    video_path = video_paths.get(video)

    if video_path is None or not video_path.is_file():
        errors.append(f"Episode {index}: video not found: {video}")
        continue

    frames = []

    try:
        for position, frame_number in enumerate(chosen, 1):
            caption = (
                f"EP {index} | {episode['event_type']} | "
                f"{episode['vehicle_subtype']} | "
                f"P{episode['person_track_id']} "
                f"V{episode['vehicle_track_id']} | "
                f"Frame {frame_number} ({position}/3)"
            )

            image = render_frame(
                video_path,
                frame_number,
                person_frames[frame_number],
                vehicle_frames[frame_number],
                caption
            )

            frames.append(image)

        rendered.append((index, frames, episode))

    except Exception as exc:
        errors.append(f"Episode {index}: {exc}")

# Four episodes per sheet; each episode occupies one row.
page_size = 4
page_count = (len(rendered) + page_size - 1) // page_size

for page in range(page_count):
    batch = rendered[page * page_size:(page + 1) * page_size]

    sheet = np.full(
        (390 * len(batch), 1920, 3),
        245,
        dtype=np.uint8
    )

    for row_index, (episode_number, frames, episode) in enumerate(batch):
        y = row_index * 390

        title = (
            f"EPISODE {episode_number} | "
            f"{episode['event_type']} | "
            f"{episode['vehicle_subtype']} | "
            f"{episode['video']}"
        )

        cv2.putText(
            sheet,
            title[:150],
            (8, y + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2
        )

        for col, frame in enumerate(frames):
            x = col * 640
            sheet[y + 30:y + 390, x:x + 640] = frame

    output = OUTPUT_DIR / f"review_sheet_{page + 1:02d}.jpg"

    success = cv2.imwrite(
        str(output),
        sheet,
        [cv2.IMWRITE_JPEG_QUALITY, 92]
    )

    if success:
        print("CREATED:", output)
    else:
        errors.append(f"Could not save {output}")

print("\n" + "=" * 60)
print("VISUAL REVIEW GENERATION")
print("=" * 60)
print("Episodes selected:", len(episodes))
print("Episodes rendered:", len(rendered))
print("Sheets created:", page_count)
print("Output folder:", OUTPUT_DIR)

if errors:
    print("\nWARNINGS:")
    for error in errors:
        print("-", error)

print("\nCOMPLETE.")
