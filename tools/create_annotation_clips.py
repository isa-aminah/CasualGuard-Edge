
from pathlib import Path
import subprocess
import pandas as pd
import shutil

MANIFEST = Path("training/annotation_pilot/pilot_annotation_manifest.csv")
OUTPUT_DIR = Path("training/annotation_pilot/clips")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if shutil.which("ffmpeg") is None:
    raise RuntimeError("FFmpeg was not found in PATH.")

df = pd.read_csv(MANIFEST)
results = []

for i, row in df.iterrows():
    review_id = row["review_id"]
    source = Path(row["video_path"])

    if not source.exists():
        print(f"[MISSING] {review_id}: {source}")
        results.append((review_id, False, "SOURCE_MISSING"))
        continue

    start = max(0.0, float(row["clip_start_sec"]))
    end = float(row["clip_end_sec"])
    duration = end - start

    if duration <= 0:
        results.append((review_id, False, "INVALID_DURATION"))
        continue

    output = OUTPUT_DIR / f"{review_id}.mp4"

    command = [
        "ffmpeg",
        "-y",
        "-ss", str(start),
        "-i", str(source),
        "-t", str(duration),
        "-an",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        str(output),
    ]

    process = subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True
    )

    success = (
        process.returncode == 0
        and output.exists()
        and output.stat().st_size > 0
    )

    results.append((
        review_id,
        success,
        "OK" if success else process.stderr[-1000:]
    ))

    print(
        f"[{i + 1}/{len(df)}] "
        f"{review_id}: {'OK' if success else 'FAILED'}",
        flush=True
    )

result_df = pd.DataFrame(
    results,
    columns=["review_id", "success", "message"]
)

result_df.to_csv(
    OUTPUT_DIR.parent / "clip_generation_results.csv",
    index=False
)

print("\nCLIP GENERATION SUMMARY")
print("Total:", len(result_df))
print("Successful:", int(result_df["success"].sum()))
print("Failed:", int((~result_df["success"]).sum()))
print("Output:", OUTPUT_DIR)
