"""Shared constants and helpers for the CAUSALGUARD annotation pipeline."""

from pathlib import Path

CLASSES = {
    0: "Person",
    1: "Car",
    2: "Motorcycle",
    3: "Bus",
    4: "Truck",
    5: "Auto-rickshaw",
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_IMAGES = PROJECT_ROOT / "training" / "frames" / "train"
MANUAL_LABELS = PROJECT_ROOT / "training" / "annotations" / "train"
PRELABELS = PROJECT_ROOT / "training" / "prelabels"
VERIFICATION_DIR = PROJECT_ROOT / "training" / "verification" / "train"


def project_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)
