from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "training" / "algorithm_comparison"
    / "reviewed_track_feature_dataset.csv"
)

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "road_user_xgboost.json"
METADATA_FILE = MODEL_DIR / "road_user_xgboost_metadata.json"

FEATURES = [
    "track_observations",
    "duration_sec",
    "mean_confidence",
    "std_confidence",
    "mean_width",
    "std_width",
    "mean_height",
    "std_height",
    "mean_bbox_area",
    "mean_aspect_ratio",
    "std_center_x",
    "std_center_y",
    "path_length_px",
    "mean_speed_px_sec",
    "std_speed_px_sec",
    "max_speed_px_sec",
]

LABEL_MAP = {
    "PEDESTRIAN": 0,
    "VEHICLE": 1,
}

PARAMETERS = {
    "n_estimators": 100,
    "max_depth": 2,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": 0,
}


def main():
    print("=" * 60)
    print("CAUSALGUARD-EDGE: FINAL XGBOOST TRAINING")
    print("=" * 60)

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    df = pd.read_csv(DATA_FILE)

    required = FEATURES + ["target", "video", "track_id"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if len(df) != 54:
        raise ValueError(f"Expected 54 reviewed tracks, found {len(df)}")

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    if X.isna().any().any():
        raise ValueError("Missing or invalid feature values detected.")

    labels = df["target"].astype(str).str.upper().replace({"OCCUPANT": "VEHICLE"})

    unknown = sorted(set(labels) - set(LABEL_MAP))
    if unknown:
        raise ValueError(f"Unknown target labels: {unknown}")

    y = labels.map(LABEL_MAP).astype(int)

    counts = labels.value_counts().to_dict()

    if counts != {"PEDESTRIAN": 30, "VEHICLE": 24}:
        raise ValueError(f"Unexpected class distribution: {counts}")

    print("Reviewed tracks:", len(df))
    print("Videos:", df["video"].nunique())
    print("Features:", len(FEATURES))
    print("Class distribution:", counts)
    print("XGBoost version:", xgboost.__version__)

    model = XGBClassifier(**PARAMETERS)

    print("\nTraining final model on all 54 reviewed tracks...")
    model.fit(X, y)

    model.save_model(str(MODEL_FILE))

    # Reload the saved model and verify prediction consistency.
    reloaded = XGBClassifier()
    reloaded.load_model(str(MODEL_FILE))

    original_predictions = model.predict(X)
    reloaded_predictions = reloaded.predict(X)

    if not np.array_equal(original_predictions, reloaded_predictions):
        raise RuntimeError("Saved model predictions do not match.")

    digest = hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()

    metadata = {
        "model_name": "CAUSALGUARD-EDGE XGBoost Road User Classifier",
        "model_file": MODEL_FILE.name,
        "algorithm": "XGBoost",
        "xgboost_version": xgboost.__version__,
        "feature_count": len(FEATURES),
        "features": FEATURES,
        "class_mapping": LABEL_MAP,
        "training_tracks": len(df),
        "training_videos": int(df["video"].nunique()),
        "class_distribution": counts,
        "training_dataset": str(DATA_FILE.relative_to(ROOT)),
        "training_dataset_sha256": digest,
        "parameters": PARAMETERS,
        "cross_validation_reference": {
            "method": "Leave-One-Video-Out",
            "accuracy": 0.9074,
            "balanced_accuracy": 0.9042,
            "macro_f1": 0.9058,
            "note": "Cross-validation results from the unified binary comparison, not training-set performance."
        },
    }

    METADATA_FILE.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    print("\nMODEL TRAINED AND SAVED")
    print("Model:", MODEL_FILE)
    print("Metadata:", METADATA_FILE)
    print("Reload verification: PASSED")
    print("Training dataset SHA256:", digest)
    print("\nNo training accuracy is reported as independent test performance.")


if __name__ == "__main__":
    main()
