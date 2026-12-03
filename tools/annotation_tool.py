"""OpenCV annotation tool with persistent verification metadata."""

import argparse
import copy
import math
from pathlib import Path

import cv2

from pipeline_common import CLASSES, PROJECT_ROOT

def get_split():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="train"
    )
    return parser.parse_args().split


SPLIT = get_split() if __name__ == "__main__" else "train"

TRAIN_IMAGES = PROJECT_ROOT / "training" / "frames" / SPLIT
MANUAL_LABELS = PROJECT_ROOT / "training" / "annotations" / SPLIT
VERIFICATION_DIR = PROJECT_ROOT / "training" / "verification" / SPLIT

if SPLIT == "train":
    PRELABELS = PROJECT_ROOT / "training" / "prelabels"
else:
    PRELABELS = PROJECT_ROOT / "training" / "prelabels" / SPLIT

WINDOW = "CAUSALGUARD Annotation Tool"
MAX_WIDTH, MAX_HEIGHT, MIN_BOX_SIZE = 1200, 700, 5

MANUAL_LABELS.mkdir(parents=True, exist_ok=True)
VERIFICATION_DIR.mkdir(parents=True, exist_ok=True)

images = sorted(
    p for p in TRAIN_IMAGES.glob("*")
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)
if not images:
    raise RuntimeError(f"No images found in {TRAIN_IMAGES.resolve()}")

index = selected_class = 0
selected_box = None
original = display = None
boxes, undo_stack = [], []
scale_x = scale_y = 1.0
drawing = editing = resizing = labels_modified = False
start_point = current_point = original_box = resize_corner = None
undo_stack = []


def manual_path() -> Path:
    return MANUAL_LABELS / f"{images[index].stem}.txt"


def prelabel_path() -> Path:
    return PRELABELS / f"{images[index].stem}.txt"


def verification_path() -> Path:
    return VERIFICATION_DIR / f"{images[index].stem}.verified"


def valid_label_file(path: Path, image: Path | None = None) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    seen = set()
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            values = line.split()
            if len(values) != 5:
                return False
            cid = int(values[0])
            xc, yc, bw, bh = map(float, values[1:])
            if cid not in CLASSES or not all(math.isfinite(v) for v in (xc, yc, bw, bh)):
                return False
            if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                return False
            if xc - bw / 2 < -1e-6 or xc + bw / 2 > 1 + 1e-6:
                return False
            if yc - bh / 2 < -1e-6 or yc + bh / 2 > 1 + 1e-6:
                return False
            row = (cid, xc, yc, bw, bh)
            if row in seen:
                return False
            seen.add(row)
        return True
    except (OSError, ValueError):
        return False


def verified_records() -> set[str]:
    valid = set()
    for image in images:
        marker = VERIFICATION_DIR / f"{image.stem}.verified"
        if marker.exists() and valid_label_file(MANUAL_LABELS / f"{image.stem}.txt", image):
            valid.add(image.stem)
        elif marker.exists():
            marker.unlink()
    return valid


def mark_modified() -> None:
    global labels_modified
    labels_modified = True
    marker = verification_path()
    if marker.exists():
        marker.unlink()


def record_undo() -> None:
    undo_stack.append(copy.deepcopy(boxes))
    if len(undo_stack) > 100:
        undo_stack.pop(0)


def to_original(x: int, y: int) -> tuple[int, int]:
    return int(x / scale_x), int(y / scale_y)


def read_yolo(path: Path, with_confidence: bool) -> list[dict]:
    result = []
    if not path.exists():
        return result
    height, width = original.shape[:2]
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            values = line.split()
            if len(values) != (6 if with_confidence else 5):
                continue
            cid = int(values[0])
            xc, yc, bw, bh = map(float, values[1:5])
            confidence = float(values[5]) if with_confidence else None
            if cid not in CLASSES or not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                continue
            if confidence is not None and not 0 <= confidence <= 1:
                continue
            x1 = max(0, int((xc - bw / 2) * width))
            y1 = max(0, int((yc - bh / 2) * height))
            x2 = min(width, int((xc + bw / 2) * width))
            y2 = min(height, int((yc + bh / 2) * height))
            if x2 > x1 and y2 > y1:
                result.append({"class_id": cid, "box": (x1, y1, x2, y2),
                               "confidence": confidence, "source": "YOLO" if confidence is not None else "SAVED"})
    except (OSError, ValueError):
        pass
    return result


def load_labels() -> list[dict]:
    manual_file = manual_path()
    completed_file = manual_file.with_suffix(".complete")

    # Once an image has been saved, use its saved annotations
    # as the complete source. Never re-add old AI predictions.
    if completed_file.exists():
        return read_yolo(manual_file, False)

    # Before the first complete save, combine manual labels
    # with AI predictions as before.
    manual = read_yolo(manual_file, False)
    predictions = read_yolo(prelabel_path(), True)

    if not manual:
        return predictions

    combined = list(manual)
    for prediction in predictions:
        if all(not overlap(prediction["box"], saved["box"]) for saved in manual):
            combined.append(prediction)

    return combined


def overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - intersection
    return intersection / union >= 0.45 if union else False


def save_labels() -> bool:
    global labels_modified
    height, width = original.shape[:2]
    path = manual_path()
    tmp = path.with_suffix(".txt.tmp")
    try:
        lines = []
        for item in boxes:
            x1, y1, x2, y2 = item["box"]
            if x2 <= x1 or y2 <= y1:
                continue
            lines.append(f"{item['class_id']} {(x1+x2)/(2*width):.6f} {(y1+y2)/(2*height):.6f} "
                         f"{(x2-x1)/width:.6f} {(y2-y1)/height:.6f}")
        tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        tmp.replace(path)

        # Mark this image as completely saved.
        completed_file = path.with_suffix(".complete")
        completed_file.write_text("complete\n", encoding="utf-8")

        labels_modified = False
        return True
    except OSError as error:
        print(f"Save error: {error}")
        return False


def mark_verified() -> bool:
    if not save_labels():
        print("Verification cancelled: labels could not be saved.")
        return False
    if not valid_label_file(manual_path(), images[index]):
        print("Verification cancelled: saved labels are invalid or empty.")
        return False
    try:
        verification_path().write_text(f"verified\n{images[index].name}\n", encoding="utf-8")
        print(f"VERIFIED: {images[index].name}")
        return True
    except OSError as error:
        print(f"Verification error: {error}")
        return False


def load_image() -> None:
    global original, display, boxes, selected_box, scale_x, scale_y, labels_modified
    global drawing, editing, resizing, undo_stack
    original = cv2.imread(str(images[index]))
    if original is None:
        raise RuntimeError(f"Cannot read image: {images[index]}")
    height, width = original.shape[:2]
    scale = min(MAX_WIDTH / width, MAX_HEIGHT / height, 1.0)
    display = cv2.resize(original, (max(1, int(width * scale)), max(1, int(height * scale))))
    scale_x, scale_y = display.shape[1] / width, display.shape[0] / height
    boxes = load_labels()
    selected_box, labels_modified, drawing, editing, resizing = None, False, False, False, False
    undo_stack = []


def draw_interface() -> None:
    canvas = display.copy()
    for i, item in enumerate(boxes):
        x1, y1, x2, y2 = item["box"]
        p1 = (int(x1 * scale_x), int(y1 * scale_y))
        p2 = (int(x2 * scale_x), int(y2 * scale_y))
        if item["source"] == "YOLO":
            color, text = (0, 255, 0), f"{CLASSES[item['class_id']]} {item.get('confidence', 0):.2f}"
        else:
            color, text = (255, 180, 0), CLASSES[item["class_id"]]
        if i == selected_box:
            color = (0, 255, 255)
        cv2.rectangle(canvas, p1, p2, color, 2)
        cv2.putText(canvas, text, (p1[0], max(18, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        if i == selected_box:
            for point in (p1, (p2[0], p1[1]), (p1[0], p2[1]), p2):
                cv2.circle(canvas, point, 5, (0, 255, 255), -1)
    if drawing and start_point and current_point:
        cv2.rectangle(canvas, start_point, current_point, (0, 255, 255), 2)
    verified = verified_records()
    status = f"{images[index].stem} | {index+1}/{len(images)} | VERIFIED {len(verified)} "
    status += f"| REVIEW {len(images)-len(verified)} | {'VERIFIED' if images[index].stem in verified else 'NEEDS REVIEW'}"
    status += f" | BOXES {len(boxes)}"
    status += " | UNSAVED" if labels_modified else ""
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 32), (30, 30, 30), -1)
    cv2.putText(canvas, status, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
    cv2.imshow(WINDOW, canvas)


def find_box(x: int, y: int) -> int | None:
    ox, oy = to_original(x, y)
    for i in range(len(boxes) - 1, -1, -1):
        x1, y1, x2, y2 = boxes[i]["box"]
        if x1 <= ox <= x2 and y1 <= oy <= y2:
            return i
    return None


def find_corner(item: dict, x: int, y: int) -> str | None:
    x1, y1, x2, y2 = item["box"]
    for name, point in {"tl": (x1, y1), "tr": (x2, y1), "bl": (x1, y2), "br": (x2, y2)}.items():
        px, py = int(point[0] * scale_x), int(point[1] * scale_y)
        if abs(px - x) <= 12 and abs(py - y) <= 12:
            return name
    return None


def mouse_callback(event, x, y, flags, param) -> None:
    global drawing, editing, resizing, start_point, current_point, selected_box, original_box, resize_corner
    x = min(max(x, 0), display.shape[1] - 1)
    y = min(max(y, 0), display.shape[0] - 1)
    if event == cv2.EVENT_LBUTTONDOWN:
        selected = find_box(x, y)
        if selected is not None:
            selected_box = selected
            original_box = boxes[selected]["box"]
            resize_corner = find_corner(boxes[selected], x, y)
            record_undo()
            resizing = resize_corner is not None
            editing = resize_corner is None
            start_point = (x, y)
        else:
            selected_box = None
            record_undo()
            drawing, start_point, current_point = True, (x, y), (x, y)
    elif event == cv2.EVENT_MOUSEMOVE:
        current_point = (x, y)
        if editing and selected_box is not None and original_box:
            dx, dy = to_original(x, y)[0] - to_original(*start_point)[0], to_original(x, y)[1] - to_original(*start_point)[1]
            x1, y1, x2, y2 = original_box
            w, h = original.shape[1], original.shape[0]
            boxes[selected_box]["box"] = (max(0, min(w, x1+dx)), max(0, min(h, y1+dy)),
                                          max(0, min(w, x2+dx)), max(0, min(h, y2+dy)))
        elif resizing and selected_box is not None and original_box:
            ox, oy = to_original(x, y)
            x1, y1, x2, y2 = original_box
            if resize_corner == "tl": x1, y1 = ox, oy
            elif resize_corner == "tr": x2, y1 = ox, oy
            elif resize_corner == "bl": x1, y2 = ox, oy
            else: x2, y2 = ox, oy
            boxes[selected_box]["box"] = (min(x1,x2), min(y1,y2), max(x1,x2), max(y1,y2))
            mark_modified()
    elif event == cv2.EVENT_LBUTTONUP:
        if drawing and start_point:
            x1, y1 = to_original(min(start_point[0], x), min(start_point[1], y))
            x2, y2 = to_original(max(start_point[0], x), max(start_point[1], y))
            if x2-x1 >= MIN_BOX_SIZE and y2-y1 >= MIN_BOX_SIZE:
                boxes.append({"class_id": selected_class, "box": (x1,y1,x2,y2),
                              "confidence": None, "source": "SAVED"})
                selected_box = len(boxes)-1
                mark_modified()
            else:
                if undo_stack: undo_stack.pop()
        elif editing or resizing:
            if boxes[selected_box]["box"] != original_box: mark_modified()
        drawing = editing = resizing = False
        start_point = current_point = original_box = resize_corner = None


def change_image(new_index: int) -> bool:
    global index
    if labels_modified and not save_labels():
        return False
    if not 0 <= new_index < len(images):
        return False
    index = new_index
    load_image()
    return True


def main() -> None:
    load_image()
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, mouse_callback)
    print("S save | V save+verify | N/P navigate | D delete | U undo | 0-5 class | Q/ESC quit")
    global selected_box
    try:
        while True:
            draw_interface()
            key = cv2.waitKey(20) & 0xFF
            if key == 255: continue
            if ord("0") <= key <= ord("5"):
                selected_class = key - ord("0")
                if selected_box is not None and boxes[selected_box]["class_id"] != selected_class:
                    record_undo(); boxes[selected_box]["class_id"] = selected_class
                    boxes[selected_box]["source"] = "SAVED"; boxes[selected_box]["confidence"] = None
                    mark_modified()
            elif key in (ord("d"), ord("D")):
                if selected_box is not None:
                    record_undo()
                    deleted = boxes.pop(selected_box)
                    selected_box = None
                    mark_modified()
                    print(f"DELETED: {deleted['class_id']} | unsaved changes")
                else:
                    print("Select a bounding box first.")
            elif key in (ord("u"), ord("U")) and undo_stack:
                boxes[:] = undo_stack.pop(); selected_box = None; mark_modified()
            elif key in (ord("s"), ord("S")):
                if save_labels():
                    print(f"SAVED: {manual_path()}")
                else:
                    print("SAVE FAILED")
            elif key in (ord("v"), ord("V")): mark_verified()
            elif key in (ord("n"), ord("N")): change_image(index + 1)
            elif key in (ord("p"), ord("P")): change_image(index - 1)
            elif key in (ord("q"), ord("Q"), 27):
                if labels_modified: save_labels()
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
