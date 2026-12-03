from pathlib import Path
import cv2

VIDEO = Path("runs/detect/runs/track/v4_bytetrack_sample1/(Brindavana) Sample 1.avi")
LABEL_DIR = Path("runs/detect/runs/track/v4_bytetrack_sample1/labels")
OUTPUT = Path("training/trajectories/class_switch_review.mp4")

FPS = 29.301965
EVENTS = {
    14: [125, 126],
    35: [280, 285],
    37: [293, 295],
    39: [311, 313, 317, 318],
    67: [377, 386, 388, 395],
    89: [552, 555],
}

TARGET_IDS = set(EVENTS)
WINDOW = 45  # 1.5 seconds before and after each event

cap = cv2.VideoCapture(str(VIDEO))
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
writer = cv2.VideoWriter(
    str(OUTPUT),
    cv2.VideoWriter_fourcc(*"mp4v"),
    FPS,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create output video")

# Build a frame-to-label lookup.
labels_by_frame = {}
for file in LABEL_DIR.glob("*.txt"):
    try:
        frame_no = int(file.stem.rsplit("_", 1)[-1])
        labels_by_frame[frame_no] = file
    except ValueError:
        continue

segments = []
for track_id, frames in EVENTS.items():
    for event_frame in frames:
        segments.append((
            max(1, event_frame - WINDOW),
            event_frame + WINDOW,
            track_id,
            event_frame
        ))

segments.sort()

written = 0

for start, end, focus_id, event_frame in segments:
    cap.set(cv2.CAP_PROP_POS_FRAMES, start - 1)
    current_frame = start

    while current_frame <= end:
        ok, frame = cap.read()
        if not ok:
            break

        label_file = labels_by_frame.get(current_frame)

        if label_file and label_file.exists():
            for line in label_file.read_text().splitlines():
                values = line.split()
                if len(values) != 7:
                    continue

                cls, xc, yc, bw, bh, conf, tid = values
                tid = int(float(tid))

                if tid not in TARGET_IDS:
                    continue

                cls = int(float(cls))
                xc, yc, bw, bh = map(float, (xc, yc, bw, bh))

                x1 = int((xc - bw / 2) * width)
                y1 = int((yc - bh / 2) * height)
                x2 = int((xc + bw / 2) * width)
                y2 = int((yc + bh / 2) * height)

                color = (0, 255, 255) if cls == 0 else (255, 150, 0)
                name = "PEDESTRIAN" if cls == 0 else "VEHICLE"

                thickness = 3 if tid == focus_id else 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

                text = f"ID {tid} | {name} | {float(conf):.2f}"
                cv2.putText(
                    frame, text, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    color, 2
                )

        cv2.putText(
            frame,
            f"FOCUS ID: {focus_id} | Transition frame: {event_frame} | Video frame: {current_frame}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        writer.write(frame)
        written += 1
        current_frame += 1

cap.release()
writer.release()

print("Review video:", OUTPUT)
print("Frames written:", written)
print("Duration (seconds):", round(written / FPS, 2))
print("Focus tracking IDs:", sorted(TARGET_IDS))
