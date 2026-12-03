
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from xgboost import XGBClassifier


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

MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "road_user_xgboost.json"
)

METADATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "road_user_xgboost_metadata.json"
)

_model = None


def _number(value, default=0.0):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _normalise_observation(obs):
    """
    Accept app observations:
        time, frame, x, y, box, confidence

    Or raw tracking CSV observations:
        timestamp_sec, frame, center_x, center_y,
        width, height, confidence
    """

    timestamp = obs.get("timestamp_sec", obs.get("time"))
    frame = obs.get("frame", 0)

    if timestamp is None:
        raise ValueError("Observation is missing its timestamp.")

    if "center_x" in obs and "center_y" in obs:
        x = _number(obs["center_x"])
        y = _number(obs["center_y"])
    else:
        x = _number(obs.get("x"))
        y = _number(obs.get("y"))

    if "width" in obs and "height" in obs:
        width = _number(obs["width"])
        height = _number(obs["height"])
    else:
        box = obs.get("box", [])

        if len(box) != 4:
            raise ValueError(
                "Observation must contain box=[x1,y1,x2,y2]."
            )

        x1, y1, x2, y2 = map(_number, box)

        width = x2 - x1
        height = y2 - y1

    if width <= 0 or height <= 0:
        raise ValueError("Bounding-box width and height must be positive.")

    return {
        "timestamp": _number(timestamp),
        "frame": _number(frame),
        "x": x,
        "y": y,
        "width": width,
        "height": height,
        "confidence": _number(obs.get("confidence")),
    }


def build_track_features(observations):
    """
    Calculate the exact 16 audited track-level features.

    Feature formulas match the reviewed 54-track dataset.
    """

    if observations is None or len(observations) == 0:
        raise ValueError("No observations supplied.")

    rows = [
        _normalise_observation(obs)
        for obs in observations
    ]

    rows.sort(
        key=lambda row: (
            row["timestamp"],
            row["frame"]
        )
    )

    t = np.asarray(
        [r["timestamp"] for r in rows],
        dtype=float
    )

    x = np.asarray(
        [r["x"] for r in rows],
        dtype=float
    )

    y = np.asarray(
        [r["y"] for r in rows],
        dtype=float
    )

    w = np.asarray(
        [r["width"] for r in rows],
        dtype=float
    )

    h = np.asarray(
        [r["height"] for r in rows],
        dtype=float
    )

    c = np.asarray(
        [r["confidence"] for r in rows],
        dtype=float
    )

    dt = np.diff(t)
    dx = np.diff(x)
    dy = np.diff(y)

    # Total centre displacement across consecutive observations.
    # Includes steps with duplicate timestamps, matching the audit.
    path_length = float(
        np.sum(np.sqrt(dx ** 2 + dy ** 2))
    )

    # Calculate speed only for positive elapsed-time steps.
    valid_steps = np.isfinite(dt) & (dt > 0)

    if np.any(valid_steps):
        speeds = np.sqrt(
            (dx[valid_steps] / dt[valid_steps]) ** 2
            +
            (dy[valid_steps] / dt[valid_steps]) ** 2
        )

        mean_speed = float(np.mean(speeds))
        std_speed = float(np.std(speeds))
        max_speed = float(np.max(speeds))

    else:
        mean_speed = 0.0
        std_speed = 0.0
        max_speed = 0.0

    features = {
        "track_observations": int(len(rows)),

        "duration_sec": (
            float(t[-1] - t[0])
            if len(rows) >= 2 else 0.0
        ),

        "mean_confidence": float(np.mean(c)),

        # Sample standard deviation, as confirmed in the audit.
        "std_confidence": (
            float(np.std(c, ddof=1))
            if len(c) >= 2 else 0.0
        ),

        "mean_width": float(np.mean(w)),
        "std_width": float(np.std(w)),

        "mean_height": float(np.mean(h)),
        "std_height": float(np.std(h)),

        "mean_bbox_area": float(np.mean(w * h)),
        "mean_aspect_ratio": float(np.mean(w / h)),

        "std_center_x": float(np.std(x)),
        "std_center_y": float(np.std(y)),

        "path_length_px": path_length,

        "mean_speed_px_sec": mean_speed,
        "std_speed_px_sec": std_speed,
        "max_speed_px_sec": max_speed,
    }

    if not all(
        math.isfinite(float(value))
        for value in features.values()
    ):
        raise ValueError("Feature calculation produced non-finite values.")

    return features


def load_model():
    """Load and validate the saved XGBoost model."""

    global _model

    if _model is not None:
        return _model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"XGBoost model not found: {MODEL_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found: {METADATA_PATH}"
        )

    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    if metadata.get("features") != FEATURES:
        raise ValueError(
            "Metadata feature order does not match classifier."
        )

    model = XGBClassifier()
    model.load_model(str(MODEL_PATH))

    model_features = model.get_booster().feature_names

    if model_features != FEATURES:
        raise ValueError(
            "Saved model feature order does not match classifier."
        )

    if model.classes_.tolist() != [0, 1]:
        raise ValueError(
            "Unexpected model class order. Expected [0, 1]."
        )

    _model = model

    return _model


def classify_track(observations, min_observations=5):
    """
    Classify a completed track as PEDESTRIAN or VEHICLE.

    Tracks with insufficient observations are marked uncertain.
    """

    if observations is None:
        raise ValueError("Observations cannot be None.")

    if len(observations) < min_observations:
        return {
            "label": "uncertain",
            "probability": None,
            "probabilities": None,
            "features": None,
            "reason": (
                f"Only {len(observations)} observations; "
                f"minimum is {min_observations}."
            ),
        }

    features = build_track_features(observations)

    model = load_model()

    X = pd.DataFrame(
        [[features[name] for name in FEATURES]],
        columns=FEATURES
    )

    prediction = int(model.predict(X)[0])

    probabilities = model.predict_proba(X)[0]

    label = (
        "VEHICLE"
        if prediction == 1
        else "PEDESTRIAN"
    )

    return {
        "label": label,

        "probability": float(
            probabilities[prediction]
        ),

        "probabilities": {
            "PEDESTRIAN": float(probabilities[0]),
            "VEHICLE": float(probabilities[1]),
        },

        "features": features,

        "reason": "xgboost",
    }


