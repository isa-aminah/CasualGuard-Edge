
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "training/fresh_dataset/experiments"

configs = [
    "baseline",
    "img768_conf025",
    "img768_conf015"
]

files = sorted((EXP / "baseline/previews").glob("*_preview.jpg"))

if not files:
    raise RuntimeError("No experiment previews found.")

# Select six evenly distributed images.
indices = np.linspace(0, len(files) - 1, min(6, len(files)), dtype=int)
selected = [files[i].name for i in indices]

thumb_w, thumb_h = 576, 330
header_h = 35
rows = len(selected)
cols = len(configs)

sheet = np.full(
    (rows * (thumb_h + header_h), cols * thumb_w, 3),
    245, dtype=np.uint8
)

for row, filename in enumerate(selected):
    for col, config in enumerate(configs):
        path = EXP / config / "previews" / filename
        image = cv2.imread(str(path))

        if image is None:
            continue

        image = cv2.resize(image, (thumb_w, thumb_h))

        x = col * thumb_w
        y = row * (thumb_h + header_h)

        sheet[y:y+header_h, x:x+thumb_w] = (35, 35, 35)
        cv2.putText(
            sheet, config, (x+8, y+24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (255, 255, 255), 2
        )

        sheet[y+header_h:y+header_h+thumb_h, x:x+thumb_w] = image

output = EXP / "comparison_contact_sheet.jpg"
cv2.imwrite(str(output), sheet)

print("Created:", output)
print("Images compared:", len(selected))
