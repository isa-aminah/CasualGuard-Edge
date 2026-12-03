import csv
import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = ROOT / "training" / "video_split.csv"
INTERVAL = 30

with open(SPLIT_FILE, encoding="utf-8-sig", newline="") as f:
    videos = list(csv.DictReader(f))

for split in ("val", "test"):
    selected = [v for v in videos if v["split"] == split]
    output = ROOT / "training" / "frames" / split
    output.mkdir(parents=True, exist_ok=True)

    total = 0

    for video in selected:
        source = Path(video["full_path"])
        if not source.exists():
            raise FileNotFoundError(source)

        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open: {source}")

        frame_index = 0
        saved = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % INTERVAL == 0:
                filename = f"{source.stem}_frame_{frame_index:06d}.jpg"
                destination = output / filename

                if destination.exists():
                    raise FileExistsError(
                        f"Refusing to overwrite: {destination}"
                    )

                if not cv2.imwrite(str(destination), frame):
                    raise RuntimeError(f"Failed to save: {destination}")

                saved += 1

            frame_index += 1

        cap.release()
        total += saved
        print(f"{split}: {source.name} -> {saved} frames")

    print(f"\n{split.upper()} TOTAL: {total} frames\n")

print("VALIDATION AND TEST EXTRACTION COMPLETED")
