import csv
import cv2
import numpy as np
from pathlib import Path

BASE = Path("training/validation_tracking_batch")
CANDIDATES = BASE / "validation_occupant_association_candidates.csv"
TRACKS = BASE / "all_validation_tracks.csv"
SPLITS = Path("training/video_split.csv")
OUT = BASE / "evidence/occupant_review"

OUT.mkdir(parents=True, exist_ok=True)

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

candidates = read_csv(CANDIDATES)
tracks = read_csv(TRACKS)
splits = read_csv(SPLITS)

video_paths = {r["video"]: Path(r["full_path"]) for r in splits}

# Prioritise persistent spatial associations.
selected = [
    r for r in candidates
    if int(r["shared_frames"]) >= 5
    and float(r["person_center_inside_vehicle_pct"]) >= 80
    and float(r["overlap_frames_pct"]) >= 80
][:20]

track_index = {}
for r in tracks:
    key = (r["video"], r["class_name"], r["track_id"])
    track_index.setdefault(key, {})[int(r["frame"])] = r

def get_frame(path, number):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, number - 1)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.resize(frame, (640, 360))

def draw_box(frame, row, colour, label):
    h, w = frame.shape[:2]
    sx, sy = w / float(row["width"] if False else 1), h / float(row["height"] if False else 1)
    # CSV coordinates are in the original video coordinate system.
    # Recover scale using the original dimensions stored below.
    x1 = int(float(row["x1"]) * scale_x)
    y1 = int(float(row["y1"]) * scale_y)
    x2 = int(float(row["x2"]) * scale_x)
    y2 = int(float(row["y2"]) * scale_y)
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
    cv2.putText(frame, label, (x1, max(18, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)

review_rows = []
sheets = []
errors = []

for number, pair in enumerate(selected, 1):
    video = pair["video"]
    person_id = pair["person_track_id"]
    vehicle_id = pair["vehicle_track_id"]
    vehicle_cls = pair["vehicle_class"]

    person_frames = track_index.get((video, "Person", person_id), {})
    vehicle_frames = track_index.get((video, vehicle_cls, vehicle_id), {})
    common = sorted(set(person_frames) & set(vehicle_frames))

    if len(common) < 3:
        errors.append(f"Pair {number}: fewer than 3 common frames")
        continue

    chosen = [common[0], common[len(common)//2], common[-1]]
    path = video_paths.get(video)

    if path is None or not path.is_file():
        errors.append(f"Pair {number}: source video unavailable")
        continue

    cap = cv2.VideoCapture(str(path))
    original_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if not original_w or not original_h:
        errors.append(f"Pair {number}: could not read video dimensions")
        continue

    scale_x, scale_y = 640 / original_w, 360 / original_h
    frames = []

    for frame_no in chosen:
        frame = get_frame(path, frame_no)
        if frame is None:
            continue

        draw_box(frame, person_frames[frame_no], (0, 255, 0), "PERSON")
        draw_box(frame, vehicle_frames[frame_no], (0, 0, 255), "VEHICLE")

        caption = f"PAIR {number} | P{person_id} | {vehicle_cls} V{vehicle_id} | FRAME {frame_no}"
        cv2.rectangle(frame, (0, 0), (640, 27), (20, 20, 20), -1)
        cv2.putText(frame, caption[:95], (7, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        frames.append(frame)

    if len(frames) != 3:
        errors.append(f"Pair {number}: could not render all 3 frames")
        continue

    sheets.append((number, frames))
    review_rows.append({
        "pair_number": number,
        "video": video,
        "person_track_id": person_id,
        "vehicle_track_id": vehicle_id,
        "vehicle_class": vehicle_cls,
        "shared_frames": pair["shared_frames"],
        "center_inside_pct": pair["person_center_inside_vehicle_pct"],
        "overlap_pct": pair["overlap_frames_pct"],
        "mean_iou": pair["mean_iou"],
        "manual_label": "PENDING",
        "review_notes": ""
    })

page_size = 4
for start in range(0, len(sheets), page_size):
    batch = sheets[start:start + page_size]
    sheet = np.full((390 * len(batch), 1920, 3), 245, dtype=np.uint8)

    for row_idx, (pair_no, frames) in enumerate(batch):
        y = row_idx * 390
        cv2.putText(sheet, f"PAIR {pair_no}", (8, y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        for col, frame in enumerate(frames):
            sheet[y + 30:y + 390, col * 640:(col + 1) * 640] = frame

    out_file = OUT / f"validation_occupant_review_{start//page_size + 1:02d}.jpg"
    cv2.imwrite(str(out_file), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("CREATED:", out_file)

with (OUT / "validation_occupant_review_records.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    fields = list(review_rows[0].keys()) if review_rows else []
    if fields:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(review_rows)

print("\nSelected candidates:", len(selected))
print("Rendered candidates:", len(review_rows))
print("Review folder:", OUT)
if errors:
    print("Warnings:", errors)
