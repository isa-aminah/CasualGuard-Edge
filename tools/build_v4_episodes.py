import csv
from pathlib import Path
from collections import defaultdict

BASE = Path("training/v4_trajectory_test")
SOURCE = BASE / "two_class_interactions.csv"
OUTPUT = BASE / "two_class_interaction_episodes.csv"

with SOURCE.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

groups = defaultdict(list)

for row in rows:
    overlap = row["bbox_currently_overlapping"].strip().lower() == "true"
    closing = float(row["closing_speed_px_sec"])
    raw_ttc = row["ttc_aabb_proxy_sec"]

    if overlap:
        event_type = "CURRENT_OVERLAP"
    elif raw_ttc != "" and 0 < float(raw_ttc) <= 2 and closing > 0:
        event_type = "APPROACHING_RISK_CANDIDATE"
    else:
        continue

    key = (
        row["video"],
        row["person_track_id"],
        row["vehicle_track_id"],
        row["person_segment_id"],
        row["vehicle_segment_id"],
        event_type
    )

    groups[key].append(row)

episodes = []

for key, observations in groups.items():
    observations.sort(key=lambda r: int(r["frame"]))

    segments = []
    current = []

    for row in observations:
        frame = int(row["frame"])

        if current and frame - int(current[-1]["frame"]) > 5:
            segments.append(current)
            current = []

        current.append(row)

    if current:
        segments.append(current)

    for episode_number, segment in enumerate(segments, 1):
        ttcs = [
            float(r["ttc_aabb_proxy_sec"])
            for r in segment
            if r["ttc_aabb_proxy_sec"] != ""
        ]

        closings = [float(r["closing_speed_px_sec"]) for r in segment]
        separations = [float(r["bbox_separation_px"]) for r in segment]
        cpa_distances = [float(r["cpa_distance_px"]) for r in segment]

        episodes.append({
            "video": key[0],
            "person_track_id": key[1],
            "vehicle_track_id": key[2],
            "vehicle_subtype": segment[0]["vehicle_subtype"],
            "pedestrian_eligibility_status": segment[0]["pedestrian_eligibility_status"],
            "person_segment_id": key[3],
            "vehicle_segment_id": key[4],
            "event_type": key[5],
            "episode_number": episode_number,
            "start_frame": segment[0]["frame"],
            "end_frame": segment[-1]["frame"],
            "start_timestamp_sec": segment[0]["timestamp_sec"],
            "end_timestamp_sec": segment[-1]["timestamp_sec"],
            "observation_count": len(segment),
            "minimum_ttc_proxy_sec": min(ttcs) if ttcs else "",
            "median_ttc_proxy_sec": sorted(ttcs)[len(ttcs) // 2] if ttcs else "",
            "maximum_closing_speed_px_sec": max(closings),
            "minimum_bbox_separation_px": min(separations),
            "minimum_predicted_cpa_distance_px": min(cpa_distances)
        })

episodes.sort(
    key=lambda r: (
        r["event_type"],
        r["video"],
        int(r["start_frame"])
    )
)

fields = [
    "video", "person_track_id", "vehicle_track_id",
    "vehicle_subtype", "pedestrian_eligibility_status",
    "person_segment_id", "vehicle_segment_id",
    "event_type", "episode_number",
    "start_frame", "end_frame",
    "start_timestamp_sec", "end_timestamp_sec",
    "observation_count",
    "minimum_ttc_proxy_sec", "median_ttc_proxy_sec",
    "maximum_closing_speed_px_sec",
    "minimum_bbox_separation_px",
    "minimum_predicted_cpa_distance_px"
]

with OUTPUT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(episodes)

print("=" * 65)
print("TWO-CATEGORY INTERACTION EPISODES")
print("=" * 65)

for event_type in ("APPROACHING_RISK_CANDIDATE", "CURRENT_OVERLAP"):
    selected = [e for e in episodes if e["event_type"] == event_type]
    observations = sum(e["observation_count"] for e in selected)

    print(f"\n{event_type}")
    print("  Episodes:", len(selected))
    print("  Observations:", observations)
    print("  Episodes with >=3 observations:",
          sum(e["observation_count"] >= 3 for e in selected))
    print("  Episodes with >=5 observations:",
          sum(e["observation_count"] >= 5 for e in selected))

print("\nTotal episodes:", len(episodes))
print("Output:", OUTPUT)
print("\nThese are candidates, not verified near-miss ground truth.")
print("COMPLETE.")
