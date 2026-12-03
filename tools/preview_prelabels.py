
import cv2
from pathlib import Path
import math

IMAGE_DIR = Path("training/frames/train")
LABEL_DIR = Path("training/prelabels")
OUTPUT_DIR = Path("training/dataset_review/auto_annotation")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = {
    0: "Person",
    1: "Car",
    2: "Motorcycle",
    3: "Bus",
    4: "Truck"
}

files = sorted(LABEL_DIR.glob("*.txt"))[:20]

thumbnails = []

for label_file in files:
    image_path = IMAGE_DIR / (label_file.stem + ".jpg")
    image = cv2.imread(str(image_path))

    if image is None:
        continue

    H, W = image.shape[:2]

    with open(label_file, "r") as f:
        for line in f:
            values = line.split()

            if len(values) != 6:
                continue

            class_id = int(values[0])
            xc, yc, bw, bh, confidence = map(float, values[1:])

            x1 = int((xc - bw / 2) * W)
            y1 = int((yc - bh / 2) * H)
            x2 = int((xc + bw / 2) * W)
            y2 = int((yc + bh / 2) * H)

            color = (0, 255, 0)

            cv2.rectangle(
                image, (x1, y1), (x2, y2), color, 2
            )

            label = f"{CLASSES[class_id]} {confidence:.2f}"

            cv2.putText(
                image, label,
                (x1, max(18, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45, color, 1
            )

    image = cv2.resize(image, (320, 180))
    cv2.putText(
        image, label_file.stem[:38],
        (5, 174), cv2.FONT_HERSHEY_SIMPLEX,
        0.30, (0, 255, 255), 1
    )

    thumbnails.append(image)

columns = 4
rows = []

for i in range(0, len(thumbnails), columns):
    group = thumbnails[i:i + columns]

    while len(group) < columns:
        group.append(
            255 * (0 * thumbnails[0])
        )

    rows.append(cv2.hconcat(group))

sheet = cv2.vconcat(rows)

output = OUTPUT_DIR / "first_20_predictions.jpg"
cv2.imwrite(str(output), sheet)

print("Preview images:", len(thumbnails))
print("Contact sheet:", output.resolve())
