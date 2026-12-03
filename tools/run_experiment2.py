from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "training" / "algorithm_comparison"
    / "experiment2_features" / "experiment2_feature_dataset.csv"
)

OUTPUT_DIR = (
    ROOT / "training" / "algorithm_comparison"
    / "experiment2_results"
)

CLASSES = ["OCCUPANT", "PEDESTRIAN", "VEHICLE"]
ID_COLUMNS = {"video", "track_id", "target"}


def make_models():
    """Create matching binary classifiers for the two hierarchy stages."""
    return {
        "logistic_regression": {
            "stage1": Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=42
                ))
            ]),
            "stage2": Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=42
                ))
            ]),
            "sample_weights": False,
        },

        "svm_rbf": {
            "stage1": Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale",
                    class_weight="balanced"
                ))
            ]),
            "stage2": Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale",
                    class_weight="balanced"
                ))
            ]),
            "sample_weights": False,
        },

        "random_forest": {
            "stage1": RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ),
            "stage2": RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ),
            "sample_weights": False,
        },

        "xgboost": {
            "stage1": XGBClassifier(
                n_estimators=100,
                max_depth=2,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
                verbosity=0
            ),
            "stage2": XGBClassifier(
                n_estimators=100,
                max_depth=2,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
                verbosity=0
            ),
            "sample_weights": True,
        },

        "lightgbm": {
            "stage1": LGBMClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                num_leaves=7,
                verbosity=-1,
                random_state=42,
                n_jobs=-1
            ),
            "stage2": LGBMClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                num_leaves=7,
                verbosity=-1,
                random_state=42,
                n_jobs=-1
            ),
            "sample_weights": True,
        },
    }


def fit_model(model, X, y, use_weights):
    """Fit a model, applying balanced sample weights when requested."""
    if use_weights:
        weights = compute_sample_weight(
            class_weight="balanced",
            y=y
        )
        model.fit(X, y, sample_weight=weights)
    else:
        model.fit(X, y)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Experiment 2 feature dataset...")
    df = pd.read_csv(DATA_FILE)

    if len(df) != 54:
        raise ValueError(f"Expected 54 labelled tracks, found {len(df)}.")

    if df["video"].nunique() != 15:
        raise ValueError(
            f"Expected 15 videos, found {df['video'].nunique()}."
        )

    if set(df["target"].unique()) != set(CLASSES):
        raise ValueError(
            "Unexpected target classes: "
            f"{sorted(df['target'].unique())}"
        )

    # Only numeric feature columns are supplied to the models.
    # Video, track ID and target label are never model inputs.
    feature_columns = [
        col for col in df.columns if col not in ID_COLUMNS
    ]

    X = (
        df[feature_columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    y = df["target"].astype(str).to_numpy()
    videos = df["video"].astype(str).to_numpy()

    print("Tracks:", len(df))
    print("Videos:", len(np.unique(videos)))
    print("Features:", len(feature_columns))
    print("Classes:")
    print(df["target"].value_counts().to_string())

    unique_videos = sorted(np.unique(videos))
    all_predictions = []
    fold_results = []
    model_configs = make_models()
    model_names = list(model_configs.keys())

    for model_name in model_names:
        print(f"\nRunning hierarchical model: {model_name}")

        config = model_configs[model_name]
        predictions = np.empty(len(df), dtype=object)
        predictions[:] = None

        for fold_number, held_out_video in enumerate(
            unique_videos, start=1
        ):
            test_mask = videos == held_out_video
            train_mask = ~test_mask

            X_train = X.loc[train_mask]
            X_test = X.loc[test_mask]
            y_train = y[train_mask]
            y_test = y[test_mask]

            # Stage 1 encoding: 0 = HUMAN, 1 = VEHICLE.
            y_stage1 = np.where(y_train == "VEHICLE", 1, 0)

            # Stage 2 uses human training tracks only:
            # 0 = OCCUPANT, 1 = PEDESTRIAN.
            human_train_mask = y_train != "VEHICLE"
            X_human = X_train.loc[human_train_mask]
            y_human = y_train[human_train_mask]
            y_stage2 = np.where(y_human == "PEDESTRIAN", 1, 0)

            # Check numeric binary labels for both stages.
            if set(np.unique(y_stage1)) != {0, 1}:
                raise ValueError(
                    f"Stage 1 missing a class in fold {fold_number}: "
                    f"{held_out_video}"
                )

            if set(np.unique(y_stage2)) != {0, 1}:
                raise ValueError(
                    f"Stage 2 missing a class in fold {fold_number}: "
                    f"{held_out_video}"
                )

            stage1 = clone(config["stage1"])
            stage2 = clone(config["stage2"])

            fit_model(
                stage1, X_train, y_stage1, config["sample_weights"]
            )
            fit_model(
                stage2, X_human, y_stage2, config["sample_weights"]
            )

            start = time.perf_counter()

            stage1_predictions = stage1.predict(X_test)
            final_predictions = []

            for row_index, first_prediction in enumerate(
                stage1_predictions
            ):
                if int(first_prediction) == 1:
                    final_predictions.append("VEHICLE")
                else:
                    second_prediction = int(
                        stage2.predict(X_test.iloc[[row_index]])[0]
                    )
                    if second_prediction == 1:
                        final_predictions.append("PEDESTRIAN")
                    else:
                        final_predictions.append("OCCUPANT")

            elapsed = time.perf_counter() - start
            predictions[test_mask] = final_predictions

            fold_accuracy = accuracy_score(y_test, final_predictions)

            fold_results.append({
                "algorithm": model_name,
                "held_out_video": held_out_video,
                "test_tracks": int(test_mask.sum()),
                "accuracy": fold_accuracy,
                "prediction_time_ms_per_track": (
                    elapsed / int(test_mask.sum()) * 1000
                ),
            })

            print(
                f"  Fold {fold_number:02d}/{len(unique_videos)} "
                f"| {held_out_video} "
                f"| accuracy={fold_accuracy:.3f}"
            )

        if any(prediction is None for prediction in predictions):
            raise RuntimeError(
                f"Missing out-of-video predictions for {model_name}"
            )

        for i in range(len(df)):
            all_predictions.append({
                "algorithm": model_name,
                "video": videos[i],
                "track_id": df.iloc[i]["track_id"],
                "actual": y[i],
                "predicted": predictions[i],
            })

    pred_df = pd.DataFrame(all_predictions)
    fold_df = pd.DataFrame(fold_results)

    summary_rows = []
    class_rows = []

    for model_name in model_names:
        part = pred_df[pred_df["algorithm"] == model_name]
        actual = part["actual"]
        predicted = part["predicted"]

        summary_rows.append({
            "algorithm": model_name,
            "tracks": len(part),
            "videos": part["video"].nunique(),
            "accuracy": accuracy_score(actual, predicted),
            "balanced_accuracy": balanced_accuracy_score(
                actual, predicted
            ),
            "macro_precision": precision_score(
                actual, predicted,
                labels=CLASSES,
                average="macro",
                zero_division=0
            ),
            "macro_recall": recall_score(
                actual, predicted,
                labels=CLASSES,
                average="macro",
                zero_division=0
            ),
            "macro_f1": f1_score(
                actual, predicted,
                labels=CLASSES,
                average="macro",
                zero_division=0
            ),
            "mean_prediction_ms_per_track": (
                fold_df.loc[
                    fold_df["algorithm"] == model_name,
                    "prediction_time_ms_per_track"
                ].mean()
            ),
        })

        report = classification_report(
            actual,
            predicted,
            labels=CLASSES,
            output_dict=True,
            zero_division=0
        )

        for class_name in CLASSES:
            class_rows.append({
                "algorithm": model_name,
                "class": class_name,
                "precision": report[class_name]["precision"],
                "recall": report[class_name]["recall"],
                "f1_score": report[class_name]["f1-score"],
                "support": report[class_name]["support"],
            })

        cm = confusion_matrix(actual, predicted, labels=CLASSES)

        pd.DataFrame(
            cm, index=CLASSES, columns=CLASSES
        ).to_csv(
            OUTPUT_DIR / f"confusion_matrix_{model_name}.csv"
        )

        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(cm, interpolation="nearest")
        fig.colorbar(image, ax=ax)
        ax.set(
            xticks=np.arange(len(CLASSES)),
            yticks=np.arange(len(CLASSES)),
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            xlabel="Predicted label",
            ylabel="Actual label",
            title=f"{model_name} — Hierarchical"
        )
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

        for row in range(cm.shape[0]):
            for col in range(cm.shape[1]):
                ax.text(
                    col, row, str(cm[row, col]),
                    ha="center", va="center"
                )

        fig.tight_layout()
        fig.savefig(
            OUTPUT_DIR / f"confusion_matrix_{model_name}.png",
            dpi=160
        )
        plt.close(fig)

    summary = pd.DataFrame(summary_rows).sort_values(
        "macro_f1", ascending=False
    )
    class_performance = pd.DataFrame(class_rows)

    summary.to_csv(
        OUTPUT_DIR / "experiment2_summary.csv", index=False
    )
    class_performance.to_csv(
        OUTPUT_DIR / "experiment2_per_class_performance.csv",
        index=False
    )
    pred_df.to_csv(
        OUTPUT_DIR / "experiment2_out_of_video_predictions.csv",
        index=False
    )
    fold_df.to_csv(
        OUTPUT_DIR / "experiment2_per_video_results.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(summary["algorithm"], summary["macro_f1"])
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, 1)
    ax.set_title("Experiment 2: Hierarchical Model Comparison")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "experiment2_macro_f1.png", dpi=160)
    plt.close(fig)

    print("\nEXPERIMENT 2 RESULTS")
    print("====================")
    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )
    print("\nSaved results to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
