from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import csv
import math

root = Path.cwd()
source = root / "training/combined_multiclass_v3/final_six_class"
audit = root / "training/two_class_v4_candidate/occupant_review.csv"
output = root / "training/two_class_v4_candidate/occupant_audit_sheets"

with audit.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

font = ImageFont.load_default()
tile_w, tile_h = 420, 300
cols, rows_per_sheet = 3, 4
per_sheet = cols * rows_per_sheet

for split in ("train", "val"):
    split_rows = [r for r in rows if r["split"] == split]
    groups = {}

    for r in split_rows:
        groups.setdefault(r["image"], []).append(int(r["original_label_line"]))

    items = []

    for filename, flagged_lines in groups.items():
        image_path = source / "images" / split / filename
        label_path = source / "labels" / split / (Path(filename).stem + ".txt")

        if not image_path.exists() or not label_path.exists():
            print("MISSING:", filename)
            continue

        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size

        for line_no, line in enumerate(label_path.read_text().splitlines(), 1):
            parts = line.split()
            if len(parts) < 5:
                continue

            cls = int(parts[0])
            x, y, w, h = map(float, parts[1:5])

            x1 = int((x - w/2) * width)
            y1 = int((y - h/2) * height)
            x2 = int((x + w/2) * width)
            y2 = int((y + h/2) * height)

            if cls == 0 and line_no in flagged_lines:
                color, label = "red", "FLAGGED PERSON"
            elif cls in (1, 2, 3, 4, 5):
                color, label = "cyan", "VEHICLE"
            else:
                color, label = "lime", "PERSON"

            draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
            draw.text((x1, max(0, y1 - 12)), label, fill=color, font=font)

        image.thumbnail((tile_w - 12, tile_h - 38))
        items.append((filename, image.copy()))

    folder = output / split
    folder.mkdir(parents=True, exist_ok=True)

    for batch_no in range(math.ceil(len(items) / per_sheet)):
        batch = items[batch_no * per_sheet:(batch_no + 1) * per_sheet]
        sheet = Image.new("RGB", (cols * tile_w, rows_per_sheet * tile_h), "#202735")
        canvas = ImageDraw.Draw(sheet)

        for i, (filename, image) in enumerate(batch):
            x = (i % cols) * tile_w
            y = (i // cols) * tile_h
            canvas.text((x + 6, y + 5), filename[:58], fill="white", font=font)
            sheet.paste(image, (x + 6, y + 25))

        path = folder / f"{split}_audit_{batch_no + 1:02d}.jpg"
        sheet.save(path, quality=90)
        print("Saved:", path)

    print(f"{split}: {len(items)} images reviewed in contact sheets.")

print("\nAUDIT SHEETS CREATED:", output)
