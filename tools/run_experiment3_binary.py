from pathlib import Path
import warnings
import time

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = (
    ROOT / "training" / "algorithm_comparison"
    / "experiment2_features" / "experiment2_feature_dataset.csv"
)
OUTPUT_DIR = (
    ROOT / "training" / "algorithm_comparison"
    / "experiment3_binary_results"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["PEDESTRIAN", "VEHICLE"]
ID_COLUMNS = {"video", "track_id", "target"}


def make_models():
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=5000, class_weight="balanced", random_state=42
            )),
        ]),
        "svm_rbf": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf", C=1.0, gamma="scale",
                class_weight="balanced"
            )),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        ),
    }


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing input dataset: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    required = {"video", "track_id", "target"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # OCCUPANT is merged into VEHICLE for this binary experiment.
    df["target_binary"] = df["target"].replace({"OCCUPANT": "VEHICLE"})

    if set(df["target_binary"].unique()) != set(CLASSES):
        raise ValueError(
            f"Unexpected binary classes: {sorted(df['target_binary'].unique())}"
        )

    feature_columns = [c for c in df.columns if c not in ID_COLUMNS | {"target_binary"}]
    X = df[feature_columns].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        bad = X.columns[X.isna().any()].tolist()
        raise ValueError(f"Missing/non-numeric feature values in: {bad}")

    y = df["target_binary"].astype(str).to_numpy()
    videos = df["video"].astype(str).to_numpy()

    print("EXPERIMENT 3 — BINARY CLASSIFICATION")
    print("Tracks:", len(df))
    print("Videos:", len(np.unique(videos)))
    print("Features:", len(feature_columns))
    print("Class counts:")
    print(df["target_binary"].value_counts().to_string())
    print("Validation: Leave-One-Video-Out")

    logo = LeaveOneGroupOut()
    models = make_models()
    summary_rows = []
    class_rows = []
    prediction_rows = []
    video_rows = []

    for model_name, model in models.items():
        print(f"\nRunning: {model_name}")
        y_true_all, y_pred_all = [], []
        fold_times = []

        for fold, (train_idx, test_idx) in enumerate(
            logo.split(X, y, groups=videos), start=1
        ):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # A training fold must contain both classes.
            if len(np.unique(y_train)) != 2:
                raise ValueError(
                    f"{model_name}, fold {fold}: training fold lacks a class."
                )

            # XGBoost's sklearn wrapper requires numeric class labels.
            # Other estimators in this comparison accept the string labels.
            if model_name == "xgboost":
                label_to_int = {"PEDESTRIAN": 0, "VEHICLE": 1}
                int_to_label = {0: "PEDESTRIAN", 1: "VEHICLE"}
                y_train_fit = np.asarray([label_to_int[v] for v in y_train])
                model.fit(X_train, y_train_fit)
            else:
                int_to_label = None
                model.fit(X_train, y_train)

            start = time.perf_counter()
            y_pred = model.predict(X_test)
            if model_name == "xgboost":
                y_pred = np.asarray([int_to_label[int(v)] for v in y_pred])
            elapsed_ms = (time.perf_counter() - start) * 1000
            ms_per_track = elapsed_ms / max(len(test_idx), 1)
            fold_times.append(ms_per_track)

            y_true_all.extend(y_test.tolist())
            y_pred_all.extend(y_pred.tolist())

            video_name = videos[test_idx[0]]
            video_acc = accuracy_score(y_test, y_pred)
            video_rows.append({
                "algorithm": model_name,
                "video": video_name,
                "tracks": len(test_idx),
                "accuracy": video_acc,
                "prediction_time_ms_per_track": ms_per_track,
            })

            for local_i, original_i in enumerate(test_idx):
                prediction_rows.append({
                    "algorithm": model_name,
                    "video": videos[original_i],
                    "track_id": df.iloc[original_i]["track_id"],
                    "actual": y_test[local_i],
                    "predicted": y_pred[local_i],
                    "correct": bool(y_test[local_i] == y_pred[local_i]),
                })

        y_true_all = np.asarray(y_true_all)
        y_pred_all = np.asarray(y_pred_all)

        acc = accuracy_score(y_true_all, y_pred_all)
        bal_acc = balanced_accuracy_score(y_true_all, y_pred_all)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true_all, y_pred_all, labels=CLASSES, zero_division=0
        )
        macro_precision = float(np.mean(precision))
        macro_recall = float(np.mean(recall))
        macro_f1 = float(np.mean(f1))

        summary_rows.append({
            "algorithm": model_name,
            "tracks": len(y_true_all),
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "mean_prediction_time_ms_per_track": float(np.mean(fold_times)),
        })

        for i, class_name in enumerate(CLASSES):
            class_rows.append({
                "algorithm": model_name,
                "class": class_name,
                "precision": precision[i],
                "recall": recall[i],
                "f1": f1[i],
                "support": int(support[i]),
            })

        cm = confusion_matrix(y_true_all, y_pred_all, labels=CLASSES)
        pd.DataFrame(
            cm,
            index=[f"actual_{c}" for c in CLASSES],
            columns=[f"predicted_{c}" for c in CLASSES],
        ).to_csv(OUTPUT_DIR / f"{model_name}_confusion_matrix.csv")

        print(
            f"  accuracy={acc:.4f} | balanced_accuracy={bal_acc:.4f} "
            f"| macro_f1={macro_f1:.4f}"
        )

    summary = pd.DataFrame(summary_rows).sort_values(
        ["macro_f1", "balanced_accuracy"], ascending=False
    )
    summary.to_csv(OUTPUT_DIR / "experiment3_binary_summary.csv", index=False)
    pd.DataFrame(class_rows).to_csv(
        OUTPUT_DIR / "experiment3_binary_per_class_performance.csv", index=False
    )
    pd.DataFrame(prediction_rows).to_csv(
        OUTPUT_DIR / "experiment3_binary_out_of_video_predictions.csv", index=False
    )
    pd.DataFrame(video_rows).to_csv(
        OUTPUT_DIR / "experiment3_binary_per_video_results.csv", index=False
    )

    print("\nFINAL SUMMARY")
    print(summary.to_string(index=False))
    print(f"\nSaved results to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
