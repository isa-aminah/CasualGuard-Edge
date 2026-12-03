import csv
from pathlib import Path

path = Path("training/two_class_v4_candidate/occupant_review.csv")

with path.open("r", newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    fields = list(reader.fieldnames)
    rows = list(reader)

if len(rows) != 358:
    raise ValueError(f"Expected 358 records, found {len(rows)}")

for field in ("review_decision", "review_notes"):
    if field not in fields:
        fields.append(field)

for row in rows:
    row.setdefault("review_decision", "UNREVIEWED")
    row.setdefault("review_notes", "")

temp = path.with_suffix(".tmp")

with temp.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

temp.replace(path)

print("SUCCESS")
print("Records:", len(rows))
print("Columns:", ", ".join(fields))
