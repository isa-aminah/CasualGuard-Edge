
from pathlib import Path
import cv2
import pandas as pd
import numpy as np
import math
import re

from PIL import Image, ImageDraw, ImageFont

# --------------------------------------------------
# PATHS
# --------------------------------------------------

VIDEO_DIR = Path(r"E:\download\Video Datasets")

DATA_DIR = Path("training/two_class_dataset")

INPUT_FILE = (
    DATA_DIR /
    "two_class_interaction_episodes_verified_pedestrians.csv"
)

# Create a separate corrected package.
OUTPUT_DIR = DATA_DIR / "event_review_batch_01_corrected"

FRAMES_DIR = OUTPUT_DIR / "episode_frames"
SHEETS_DIR = OUTPUT_DIR / "contact_sheets"

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

CONTEXT_SECONDS = 1.5
MAX_FRAMES_PER_EPISODE = 7


def get_font(size=20):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def select_event_frames(first, last, start, end, fps):
    """
    Always include exact event start and end frames.
    Include context before and after the event.
    """

    context_frames = max(1, round(CONTEXT_SECONDS * fps))

    pre_mid = round((first + start - 1) / 2)
    event_mid = round((start + end) / 2)
    post_mid = round((end + 1 + last) / 2)

    anchors = [
        first,
        pre_mid,
        start,
        event_mid,
        end,
        post_mid,
        last
    ]

    # Keep unique valid positions.
    selected = sorted({
        max(first, min(last, int(frame)))
        for frame in anchors
    })

    # If there are fewer than 7 frames, fill remaining positions.
    if len(selected) < MAX_FRAMES_PER_EPISODE:
        candidates = np.linspace(
            first,
            last,
            MAX_FRAMES_PER_EPISODE
        )

        for candidate in candidates:
            candidate = int(round(candidate))

            if candidate not in selected:
                selected.append(candidate)

            if len(selected) >= MAX_FRAMES_PER_EPISODE:
                break

    selected = sorted(set(selected))

    # Ensure exact event boundaries are never lost.
    if start not in selected:
        selected.append(start)

    if end not in selected:
        selected.append(end)

    return sorted(set(selected))


def extract_episode_frames(row, episode_ref):

    video_name = str(row["video"])
    video_path = VIDEO_DIR / video_name

    if not video_path.exists():
        return [], "VIDEO_NOT_FOUND"

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return [], "VIDEO_OPEN_FAILED"

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps <= 0 or total_frames <= 0:
        cap.release()
        return [], "INVALID_VIDEO_METADATA"

    start = int(row["start_frame"])
    end = int(row["end_frame"])

    if start < 1 or end < start or end > total_frames:
        cap.release()
        return [], "INVALID_EVENT_FRAME_RANGE"

    context = max(1, round(CONTEXT_SECONDS * fps))

    first = max(1, start - context)
    last = min(total_frames, end + context)

    positions = select_event_frames(
        first,
        last,
        start,
        end,
        fps
    )

    episode_folder = FRAMES_DIR / episode_ref
    episode_folder.mkdir(parents=True, exist_ok=True)

    images = []
    extracted_positions = []

    for frame_number in positions:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_number - 1
        )

        success, frame = cap.read()

        if not success:
            continue

        timestamp = (frame_number - 1) / fps

        image = Image.fromarray(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )

        draw = ImageDraw.Draw(image)

        if start <= frame_number <= end:
            label_type = "EVENT FRAME"
        elif frame_number < start:
            label_type = "BEFORE EVENT"
        else:
            label_type = "AFTER EVENT"

        label = (
            f"{episode_ref} | Frame {frame_number} | "
            f"{timestamp:.2f}s | {label_type}"
        )

        draw.rectangle(
            [0, 0, image.width, 42],
            fill=(0, 0, 0)
        )

        draw.text(
            (12, 9),
            label,
            fill=(255, 255, 255),
            font=get_font(18)
        )

        output_path = (
            episode_folder /
            f"frame_{frame_number:06d}.jpg"
        )

        image.save(output_path, quality=92)

        images.append(image)
        extracted_positions.append(frame_number)

    cap.release()

    # Validate that exact event frames were extracted.
    if start not in extracted_positions:
        return images, "EVENT_START_FRAME_NOT_EXTRACTED"

    if end not in extracted_positions:
        return images, "EVENT_END_FRAME_NOT_EXTRACTED"

    return images, None


def create_contact_sheet(images, episode_ref, output_path):

    if not images:
        return

    thumb_width = 480
    thumb_height = 300
    label_height = 35
    columns = 2

    rows = math.ceil(len(images) / columns)

    sheet = Image.new(
        "RGB",
        (
            columns * thumb_width,
            rows * (thumb_height + label_height)
        ),
        (25, 30, 40)
    )

    draw = ImageDraw.Draw(sheet)

    for index, image in enumerate(images):

        image.thumbnail((thumb_width, thumb_height))

        x = (index % columns) * thumb_width

        y = (index // columns) * (
            thumb_height + label_height
        )

        sheet.paste(image, (x, y))

        draw.text(
            (x + 8, y + thumb_height + 5),
            f"{episode_ref} - View {index + 1}",
            fill=(255, 255, 255),
            font=get_font(18)
        )

    sheet.save(output_path, quality=90)


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)

    episodes = pd.read_csv(INPUT_FILE)

    verified = episodes[
        episodes["pedestrian_eligibility_status"]
        == "INCLUDE_REVIEWED_PEDESTRIAN"
    ].copy()

    print("CORRECTED EVENT REVIEW PACKAGE")
    print("=" * 55)
    print("Verified episodes:", len(verified))

    review_rows = []
    failures = []

    for index, (_, row) in enumerate(
        verified.iterrows(),
        start=1
    ):

        episode_ref = f"EVENT_{index:03d}"

        print(
            f"[{index}/{len(verified)}] "
            f"Processing {episode_ref}"
        )

        images, error = extract_episode_frames(
            row,
            episode_ref
        )

        if error:
            failures.append({
                "episode_ref": episode_ref,
                "video": row["video"],
                "start_frame": row["start_frame"],
                "end_frame": row["end_frame"],
                "error": error
            })

        sheet_path = (
            SHEETS_DIR /
            f"{episode_ref}_contact_sheet.jpg"
        )

        if images:
            create_contact_sheet(
                images,
                episode_ref,
                sheet_path
            )

        record = row.to_dict()

        record["episode_ref"] = episode_ref
        record["contact_sheet"] = (
            str(sheet_path) if images else ""
        )
        record["frames_extracted"] = len(images)
        record["manual_review_label"] = ""
        record["reviewer_notes"] = ""

        review_rows.append(record)

    review_df = pd.DataFrame(review_rows)

    first_columns = [
        "episode_ref",
        "video",
        "person_track_id",
        "vehicle_track_id",
        "event_type",
        "start_frame",
        "end_frame",
        "start_timestamp_sec",
        "end_timestamp_sec",
        "observation_count",
        "minimum_ttc_proxy_sec",
        "median_ttc_proxy_sec",
        "maximum_closing_speed_px_sec",
        "minimum_bbox_separation_px",
        "minimum_predicted_cpa_distance_px",
        "contact_sheet",
        "frames_extracted",
        "manual_review_label",
        "reviewer_notes"
    ]

    ordered = [
        column for column in first_columns
        if column in review_df.columns
    ]

    ordered += [
        column for column in review_df.columns
        if column not in ordered
    ]

    review_df = review_df[ordered]

    review_file = OUTPUT_DIR / "manual_event_review.csv"

    review_df.to_csv(review_file, index=False)

    failure_file = OUTPUT_DIR / "extraction_failures.csv"

    pd.DataFrame(failures).to_csv(
        failure_file,
        index=False
    )

    print("\n" + "=" * 55)
    print("CORRECTED PACKAGE SUMMARY")
    print("=" * 55)

    print("Episodes:", len(review_df))
    print(
        "Contact sheets:",
        review_df["contact_sheet"].ne("").sum()
    )
    print("Extraction failures:", len(failures))
    print("Review CSV:", review_file)
    print("Contact sheets:", SHEETS_DIR)

    if failures:
        print("\nFAILURES:")
        print(pd.DataFrame(failures).to_string(index=False))
    else:
        print("\nAll episode boundary frames extracted successfully.")


if __name__ == "__main__":
    main()
