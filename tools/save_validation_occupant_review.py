import csv
from pathlib import Path
from collections import defaultdict

base = Path("training/validation_tracking_batch/evidence/occupant_review")

source = base / "validation_occupant_review_records.csv"
pair_output = base / "validation_occupant_review_records_reviewed.csv"
person_output = base / "validation_person_classification_reviewed.csv"

labels = {
    1: ("PEDESTRIAN", "Person appears independently beside the parked vehicle"),
    2: ("PEDESTRIAN", "Same person track; independently visible near vehicles"),
    3: ("UNCERTAIN", "Person and motorcycle are too small to confirm association"),
    4: ("UNCERTAIN", "Person and motorcycle association remains ambiguous"),
    5: ("PEDESTRIAN", "Person appears beside the truck"),
    6: ("PEDESTRIAN", "Person appears outside the truck"),
    7: ("UNCERTAIN", "Person-motorcycle association is visually ambiguous"),
    8: ("PEDESTRIAN", "Person appears independently beside the truck"),
    9: ("OCCUPANT", "Appears consistent with a motorcycle rider"),
    10: ("UNCERTAIN", "Person-motorcycle association is unclear"),
    11: ("PEDESTRIAN", "Person appears outside the truck"),
    12: ("UNCERTAIN", "Rider status cannot be confirmed from sampled frames"),
    13: ("PEDESTRIAN", "Person appears beside the truck"),
    14: ("PEDESTRIAN", "Person appears beside the vehicle"),
    15: ("OCCUPANT", "Appears consistent with a motorcycle rider"),
    16: ("UNCERTAIN", "Person position relative to the car is unclear"),
    17: ("OCCUPANT", "Appears consistent with a motorcycle rider"),
    18: ("PEDESTRIAN", "Person appears outside the car"),
    19: ("UNCERTAIN", "Same person track has another motorcycle association"),
    20: ("UNCERTAIN", "Person-motorcycle association remains unclear"),
}

with source.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    number = int(row["pair_number"])
    label, note = labels[number]
    row["manual_label"] = label
    row["review_notes"] = note

with pair_output.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

# Aggregate pair decisions by person track.
people = defaultdict(list)
for row in rows:
    key = (row["video"], row["person_track_id"])
    people[key].append(row)

person_rows = []
for (video, person_id), associations in people.items():
    person_labels = {r["manual_label"] for r in associations}

    if len(person_labels) != 1:
        label = "UNCERTAIN"
        note = "Conflicting pair-level review decisions"
    else:
        label = next(iter(person_labels))
        note = "Consistent visual review across associated candidate pairs"

    person_rows.append({
        "video": video,
        "person_track_id": person_id,
        "review_label": label,
        "associated_vehicle_tracks": ";".join(
            sorted({r["vehicle_class"] + ":" + r["vehicle_track_id"]
                    for r in associations})
        ),
        "candidate_pair_count": len(associations),
        "review_basis": "User-approved visual interpretation of three sampled frames per pair",
        "review_notes": note
    })

with person_output.open("w", encoding="utf-8-sig", newline="") as f:
    fields = list(person_rows[0].keys())
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(person_rows)

print("PAIR REVIEW SAVED:", pair_output)
print("UNIQUE PERSON REVIEW SAVED:", person_output)
print("\nPAIR LABEL COUNTS:")
for label in ("PEDESTRIAN", "OCCUPANT", "UNCERTAIN"):
    print(label, sum(r["manual_label"] == label for r in rows))

print("\nUNIQUE PERSON LABEL COUNTS:")
for label in ("PEDESTRIAN", "OCCUPANT", "UNCERTAIN"):
    print(label, sum(r["review_label"] == label for r in person_rows))

print("\nUnique reviewed person tracks:", len(person_rows))
