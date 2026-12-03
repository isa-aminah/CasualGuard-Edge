import csv
import cv2
from pathlib import Path

BASE = Path("training/two_class_dataset_corrected")
OUTPUT = BASE / "review_clips"
OUTPUT.mkdir(parents=True, exist_ok=True)

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

episodes = read_csv(BASE / "corrected_interaction_episodes.csv")
points = read_csv(BASE / "corrected_trajectory_points.csv")
videos = read_csv(Path("training/video_split.csv"))

video_paths = {r["video"]: Path(r["full_path"]) for r in videos}

tracks = {}
for r in points:
    key = (r["video"], r["track_id"], r["segment_id"], int(r["frame"]))
    tracks[key] = r

def draw_box(frame, row, color, label):
    h, w = frame.shape[:2]
    x1 = int(float(row["x1"]) * w / original_w)
    x2 = int(float(row["x2"]) * w / original_w)
    y1 = int(float(row["y1"]) * h / original_h)
    y2 = int(float(row["y2"]) * h / original_h)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

success_count = 0
errors = []

for i, ep in enumerate(episodes, 1):
    video_path = video_paths.get(ep["video"])

    try:
        if video_path is None or not video_path.is_file():
            raise RuntimeError("Source video not found")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError("Cannot open source video")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or total <= 0:
            cap.release()
            raise RuntimeError("Invalid video properties")

        start = int(ep["start_frame"])
        end = int(ep["end_frame"])
        midpoint = (start + end) // 2

        length = max(1, round(5 * fps))
        first = max(1, midpoint - length // 2)
        last = min(total, first + length - 1)
        first = max(1, last - length + 1)

        # Sequential decoding avoids unreliable final-frame seeking.
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        frame_number = 0
        writer = None
        written = 0

        output_path = OUTPUT / f"episode_{i:02d}.mp4"

        while frame_number < last:
            ok, frame = cap.read()
            if not ok:
                break

            frame_number += 1

            if frame_number < first:
                continue

            if writer is None:
                original_h, original_w = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (original_w, original_h)
                )
                if not writer.isOpened():
                    raise RuntimeError("Cannot create output video")

            original_h, original_w = frame.shape[:2]

            person_key = (
                ep["video"], ep["person_track_id"],
                ep["person_segment_id"], frame_number
            )
            vehicle_key = (
                ep["video"], ep["vehicle_track_id"],
                ep["vehicle_segment_id"], frame_number
            )

            person = tracks.get(person_key)
            vehicle = tracks.get(vehicle_key)

            if person:
                draw_box(frame, person, (0, 255, 0), "PEDESTRIAN")
            if vehicle:
                draw_box(frame, vehicle, (0, 0, 255), "VEHICLE")

            title = (
                f"EP {i} | {ep['event_type']} | "
                f"{ep['vehicle_subtype']} | FRAME {frame_number}"
            )
            cv2.rectangle(frame, (0, 0), (original_w, 35), (20, 20, 20), -1)
            cv2.putText(frame, title[:120], (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (255, 255, 255), 2)

            writer.write(frame)
            written += 1

        cap.release()

        if writer is not None:
            writer.release()

        if written == 0:
            output_path.unlink(missing_ok=True)
            raise RuntimeError("No frames were written")

        success_count += 1
        print(f"CREATED: {output_path.name} ({written} frames)")

    except Exception as e:
        errors.append(f"Episode {i}: {e}")
        print(f"FAILED: Episode {i}: {e}")

print("\n" + "=" * 55)
print("REVIEW CLIP GENERATION")
print("=" * 55)
print("Episodes:", len(episodes))
print("Clips created:", success_count)
print("Errors:", len(errors))
print("Output folder:", OUTPUT)

for error in errors:
    print("WARNING:", error)

print("COMPLETE")
