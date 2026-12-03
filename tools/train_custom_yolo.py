"""Launch conservative custom YOLO training without touching website models."""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

from pipeline_common import PROJECT_ROOT


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="training/dataset/data.yaml")
    parser.add_argument("--weights", default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--name", default="causalguard_edge")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = PROJECT_ROOT / args.data
    weights = PROJECT_ROOT / args.weights if (PROJECT_ROOT / args.weights).exists() else args.weights
    if not data.exists():
        raise SystemExit(f"Dataset configuration does not exist: {data}")
    model = YOLO(weights)
    project = PROJECT_ROOT / "training" / "runs"
    project.mkdir(parents=True, exist_ok=True)
    model.train(data=str(data), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                device=args.device, project=str(project), name=args.name, patience=20,
                workers=4, amp=True, cache=False, plots=True, save=True, resume=args.resume)


if __name__ == "__main__":
    main()
