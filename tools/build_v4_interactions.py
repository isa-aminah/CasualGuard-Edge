import csv
import math
from pathlib import Path
from collections import defaultdict

BASE = Path("training/v4_trajectory_test")
POINTS_FILE = BASE / "two_class_trajectory_points.csv"
MOTION_FILE = BASE / "two_class_trajectory_motion.csv"
OUTPUT_FILE = BASE / "two_class_interactions.csv"

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def number(row, field):
    return float(row[field])

def valid_true(value):
    return str(value).strip().lower() in {"true", "1", "yes"}

points = read_csv(POINTS_FILE)
motion = read_csv(MOTION_FILE)

# Match motion estimates to their corresponding trajectory observations.
motion_lookup = {}

for row in motion:
    if not valid_true(row["velocity_valid"]):
        continue

    key = (
        row["video"],
        row["track_id"],
        row["frame"]
    )
    motion_lookup[key] = row

# Organize eligible observations by video and frame.
frames = defaultdict(lambda: {"Pedestrian": [], "Vehicle": []})

for point in points:
    key = (
        point["video"],
        point["track_id"],
        point["frame"]
    )

    motion_row = motion_lookup.get(key)

    if motion_row is None:
        continue

    category = point["analysis_category"]

    if category not in {"Pedestrian", "Vehicle"}:
        continue

    observation = {
        "point": point,
        "motion": motion_row
    }

    frames[(point["video"], point["frame"])][category].append(observation)

def calculate_interaction(person, vehicle):
    p = person["point"]
    v = vehicle["point"]
    pm = person["motion"]
    vm = vehicle["motion"]

    # Relative centre position and velocity.
    rx = number(p, "center_x") - number(v, "center_x")
    ry = number(p, "center_y") - number(v, "center_y")

    rvx = number(pm, "velocity_x_px_sec") - number(vm, "velocity_x_px_sec")
    rvy = number(pm, "velocity_y_px_sec") - number(vm, "velocity_y_px_sec")

    relative_speed = math.hypot(rvx, rvy)
    center_distance = math.hypot(rx, ry)

    # Axis-aligned bounding-box separation.
    gap_x = max(
        0.0,
        number(p, "x1") - number(v, "x2"),
        number(v, "x1") - number(p, "x2")
    )

    gap_y = max(
        0.0,
        number(p, "y1") - number(v, "y2"),
        number(v, "y1") - number(p, "y2")
    )

    separation = math.hypot(gap_x, gap_y)
    overlapping = gap_x == 0.0 and gap_y == 0.0

    # Radial closing speed: positive means centre distance is decreasing.
    if center_distance > 0:
        closing_speed = -(rx * rvx + ry * rvy) / center_distance
    else:
        closing_speed = 0.0

    # Signed time to closest point of approach.
    velocity_squared = rvx * rvx + rvy * rvy

    if velocity_squared > 1e-12:
        time_to_cpa = -(rx * rvx + ry * rvy) / velocity_squared
        cpa_x = rx + rvx * time_to_cpa
        cpa_y = ry + rvy * time_to_cpa
        cpa_distance = math.hypot(cpa_x, cpa_y)
    else:
        time_to_cpa = ""
        cpa_distance = center_distance

    # Constant-velocity, axis-aligned bounding-box TTC proxy.
    # Combined half-widths/heights define the overlap region.
    half_width = (number(p, "width") + number(v, "width")) / 2.0
    half_height = (number(p, "height") + number(v, "height")) / 2.0

    if overlapping:
        ttc = 0.0
    else:
        def axis_interval(position, velocity, extent):
            if abs(velocity) < 1e-12:
                if abs(position) <= extent:
                    return (-math.inf, math.inf)
                return None

            t1 = (-extent - position) / velocity
            t2 = (extent - position) / velocity
            return (min(t1, t2), max(t1, t2))

        x_interval = axis_interval(rx, rvx, half_width)
        y_interval = axis_interval(ry, rvy, half_height)

        if x_interval is None or y_interval is None:
            ttc = ""
        else:
            entry = max(x_interval[0], y_interval[0])
            exit_time = min(x_interval[1], y_interval[1])

            if exit_time >= max(entry, 0.0):
                ttc = max(entry, 0.0)
            else:
                ttc = ""

    return {
        "video": p["video"],
        "frame": p["frame"],
        "timestamp_sec": p["timestamp_sec"],
        "person_track_id": p["track_id"],
        "vehicle_track_id": v["track_id"],
        "vehicle_subtype": v["vehicle_subtype"],
        "pedestrian_eligibility_status": p["pedestrian_eligibility_status"],
        "person_segment_id": p["segment_id"],
        "vehicle_segment_id": v["segment_id"],
        "relative_x_person_minus_vehicle_px": rx,
        "relative_y_person_minus_vehicle_px": ry,
        "relative_vx_person_minus_vehicle_px_sec": rvx,
        "relative_vy_person_minus_vehicle_px_sec": rvy,
        "relative_speed_px_sec": relative_speed,
        "center_distance_px": center_distance,
        "bbox_gap_x_px": gap_x,
        "bbox_gap_y_px": gap_y,
        "bbox_separation_px": separation,
        "bbox_currently_overlapping": overlapping,
        "closing_speed_px_sec": closing_speed,
        "time_to_cpa_sec": time_to_cpa,
        "cpa_distance_px": cpa_distance,
        "ttc_aabb_proxy_sec": ttc
    }

results = []

for (video, frame), groups in frames.items():
    for person in groups["Pedestrian"]:
        for vehicle in groups["Vehicle"]:
            results.append(calculate_interaction(person, vehicle))

fields = [
    "video", "frame", "timestamp_sec",
    "person_track_id", "vehicle_track_id", "vehicle_subtype",
    "pedestrian_eligibility_status",
    "person_segment_id", "vehicle_segment_id",
    "relative_x_person_minus_vehicle_px",
    "relative_y_person_minus_vehicle_px",
    "relative_vx_person_minus_vehicle_px_sec",
    "relative_vy_person_minus_vehicle_px_sec",
    "relative_speed_px_sec", "center_distance_px",
    "bbox_gap_x_px", "bbox_gap_y_px", "bbox_separation_px",
    "bbox_currently_overlapping", "closing_speed_px_sec",
    "time_to_cpa_sec", "cpa_distance_px",
    "ttc_aabb_proxy_sec"
]

with OUTPUT_FILE.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

print("=" * 65)
print("TWO-CATEGORY INTERACTION GENERATION")
print("=" * 65)
print("Trajectory observations:", len(points))
print("Valid motion observations:", len(motion_lookup))
print("Video-frame groups:", len(frames))
print("Pedestrian-vehicle interaction rows:", len(results))
print("Output:", OUTPUT_FILE)
print("Categories: Pedestrian and Vehicle only")
print("Original files were not modified.")
print("\nCOMPLETE.")
