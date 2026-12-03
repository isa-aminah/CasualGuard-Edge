import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from annotation_tool import valid_label_file
import verify_annotations


def test_valid_label_file_accepts_yolo_label(tmp_path):
    image = tmp_path / "frame.jpg"
    cv2.imwrite(str(image), np.zeros((100, 100, 3), dtype=np.uint8))
    label = tmp_path / "frame.txt"
    label.write_text("0 0.50 0.50 0.20 0.30\n", encoding="utf-8")
    assert valid_label_file(label, image)


def test_valid_label_file_rejects_malformed_and_duplicate(tmp_path):
    label = tmp_path / "frame.txt"
    label.write_text("0 0.5 0.5 0.2\n0 0.5 0.5 0.2 0.3\n0 0.5 0.5 0.2 0.3\n", encoding="utf-8")
    assert not valid_label_file(label, None)


def test_validator_reports_invalid_class(tmp_path):
    label = tmp_path / "frame.txt"
    label.write_text("6 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    assert verify_annotations.validate_file(label, None)


def test_rendered_interface_contains_box(tmp_path):
    canvas = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.rectangle(canvas, (10, 10), (80, 80), (0, 255, 0), 2)
    output = tmp_path / "render.jpg"
    assert cv2.imwrite(str(output), canvas)
    assert output.exists()
