from ultralytics import YOLO
from pathlib import Path

def main():
    weights = Path("yolo26n.pt")
    data = Path("training/combined_multiclass_v3/final_six_class/data.yaml")

    if not weights.exists():
        raise FileNotFoundError(weights)

    if not data.exists():
        raise FileNotFoundError(data)

    model = YOLO(str(weights))

    model.train(
        data=str(data.resolve()),
        epochs=100,
        imgsz=640,
        batch=2,
        device=0,
        workers=0,
        patience=20,
        optimizer="auto",
        pretrained=True,
        amp=True,
        cache=False,
        seed=42,
        deterministic=True,
        plots=True,
        project="runs/detect",
        name="causalguard_sixclass_v3_retry",
        exist_ok=False
    )

if __name__ == "__main__":
    main()
