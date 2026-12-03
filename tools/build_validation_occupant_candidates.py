import csv
import math
from collections import defaultdict
from pathlib import Path

SOURCE = Path("training/validation_tracking_batch/all_validation_tracks.csv")
OUTPUT = Path("training/validation_tracking_batch/validation_occupant_association_candidates.csv")

with SOURCE.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

tracks = defaultdict(dict)
frames = defaultdict(lambda: {"Person": [], "Vehicle": []})

vehicle_classes = {"Car", "Motorcycle", "Bus", "Truck"}

for r in rows:
    video = r["video"]
    frame = int(r["frame"])
    track_id = r["track_id"]
    cls = r["class_name"]

    if cls not in vehicle_classes and cls != "Person":
        continue

    box = {
        "x1": float(r["x1"]), "y1": float(r["y1"]),
        "x2": float(r["x2"]), "y2": float(r["y2"]),
        "cx": float(r["center_x"]), "cy": float(r["center_y"])
    }

    key = (video, cls, track_id)
    tracks[key][frame] = box

    category = "Person" if cls == "Person" else "Vehicle"
    frames[(video, frame)][category].append((track_id, cls, box))

# Calculate image-plane movement directions from consecutive observations.
velocities = {}

for key, observations in tracks.items():
    ordered = sorted(observations.items())
    previous = None

    for frame, box in ordered:
        if previous is not None:
            prev_frame, prev_box = previous
            gap = frame - prev_frame
            if gap > 0:
                velocities[(key, frame)] = (
                    (box["cx"] - prev_box["cx"]) / gap,
                    (box["cy"] - prev_box["cy"]) / gap
                )
        previous = (frame, box)

stats = defaultdict(lambda: {
    "shared": 0, "inside": 0, "overlap": 0,
    "iou_sum": 0.0, "co_motion": 0, "motion_n": 0
})

for (video, frame), group in frames.items():
    for person_id, _, p in group["Person"]:
        for vehicle_id, vehicle_cls, v in group["Vehicle"]:
            key = (video, person_id, vehicle_id, vehicle_cls)

            s = stats[key]
            s["shared"] += 1

            inside = (
                v["x1"] <= p["cx"] <= v["x2"] and
                v["y1"] <= p["cy"] <= v["y2"]
            )
            s["inside"] += int(inside)

            ix1, iy1 = max(p["x1"], v["x1"]), max(p["y1"], v["y1"])
            ix2, iy2 = min(p["x2"], v["x2"]), min(p["y2"], v["y2"])
            intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

            area_p = max(0, p["x2"] - p["x1"]) * max(0, p["y2"] - p["y1"])
            area_v = max(0, v["x2"] - v["x1"]) * max(0, v["y2"] - v["y1"])
            union = area_p + area_v - intersection
            iou = intersection / union if union > 0 else 0.0

            s["iou_sum"] += iou
            s["overlap"] += int(intersection > 0)

            pk = (video, "Person", person_id)
            vk = (video, vehicle_cls, vehicle_id)
            pv = velocities.get((pk, frame))
            vv = velocities.get((vk, frame))

            if pv is not None and vv is not None:
                mag_p = math.hypot(*pv)
                mag_v = math.hypot(*vv)

                if mag_p > 0 and mag_v > 0:
                    cosine = (pv[0] * vv[0] + pv[1] * vv[1]) / (mag_p * mag_v)
                    s["motion_n"] += 1
                    s["co_motion"] += int(cosine >= 0.7)

output_rows = []

for (video, person_id, vehicle_id, vehicle_cls), s in stats.items():
    if s["shared"] < 3:
        continue

    n = s["shared"]
    motion_n = s["motion_n"]

    output_rows.append({
        "video": video,
        "person_track_id": person_id,
        "vehicle_track_id": vehicle_id,
        "vehicle_class": vehicle_cls,
        "shared_frames": n,
        "person_center_inside_vehicle_pct": round(100 * s["inside"] / n, 2),
        "overlap_frames_pct": round(100 * s["overlap"] / n, 2),
        "mean_iou": round(s["iou_sum"] / n, 4),
        "co_motion_direction_match_pct": (
            round(100 * s["co_motion"] / motion_n, 2) if motion_n else 0
        ),
        "motion_comparisons": motion_n,
        "review_status": "NOT_MANUALLY_REVIEWED"
    })

output_rows.sort(
    key=lambda r: (
        r["person_center_inside_vehicle_pct"],
        r["overlap_frames_pct"],
        r["shared_frames"]
    ),
    reverse=True
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

fields = [
    "video", "person_track_id", "vehicle_track_id", "vehicle_class",
    "shared_frames", "person_center_inside_vehicle_pct",
    "overlap_frames_pct", "mean_iou",
    "co_motion_direction_match_pct", "motion_comparisons",
    "review_status"
]

with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(output_rows)

print("VALIDATION ASSOCIATION CANDIDATES")
print("Input detections:", len(rows))
print("Unique candidate pairs:", len(output_rows))
print("Output:", OUTPUT)

print("\nTop 15 candidates for visual review:")
for r in output_rows[:15]:
    print(
        r["video"],
        "| Person", r["person_track_id"],
        "| Vehicle", r["vehicle_track_id"],
        "|", r["vehicle_class"],
        "| shared", r["shared_frames"],
        "| centre-inside", r["person_center_inside_vehicle_pct"],
        "| overlap", r["overlap_frames_pct"],
        "| IoU", r["mean_iou"]
    )
