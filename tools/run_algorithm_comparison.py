
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

DATA = Path("training/algorithm_comparison/reviewed_track_feature_dataset.csv")
OUT = Path("training/algorithm_comparison/results")
OUT.mkdir(parents=True, exist_ok=True)

# Deliberately exclude absolute image positions, raw YOLO class shares,
# original detector labels, review-group fields and manual-review metadata.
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

TARGET = "target"
GROUP = "video"

df = pd.read_csv(DATA)

required = FEATURES + [TARGET, GROUP]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df = df.dropna(subset=required).copy()
df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=FEATURES).reset_index(drop=True)

encoder = LabelEncoder()
y = encoder.fit_transform(df[TARGET].astype(str))
X = df[FEATURES].astype(float)
groups = df[GROUP].astype(str)

classes = list(encoder.classes_)
videos = sorted(groups.unique())

if len(videos) < 3:
    raise ValueError("Not enough distinct videos for grouped validation.")

print("=" * 65)
print("ROAD-USER CLASSIFICATION: ALGORITHM COMPARISON")
print("=" * 65)
print("Samples:", len(df))
print("Videos:", len(videos))
print("Features:", len(FEATURES))
print("Classes:", classes)
print("\nClass distribution:")
print(df[TARGET].value_counts().to_string())

print("\nClass coverage across videos:")
coverage = pd.crosstab(groups, df[TARGET])
print((coverage > 0).sum().to_string())

# Models use identical training folds and feature columns.
def make_models():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                C=0.5,
                random_state=42
            )
        ),
        "SVM RBF": make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced"
            )
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=4,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=1
        ),
        "XGBoost": XGBClassifier(
            objective="multi:softprob",
            num_class=len(classes),
            eval_metric="mlogloss",
            n_estimators=100,
            max_depth=2,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            min_child_weight=2,
            tree_method="hist",
            random_state=42,
            n_jobs=1,
            verbosity=0
        ),
        "LightGBM": LGBMClassifier(
            objective="multiclass",
            num_class=len(classes),
            n_estimators=100,
            learning_rate=0.03,
            max_depth=3,
            num_leaves=7,
            min_child_samples=3,
            reg_lambda=2.0,
            verbosity=-1,
            random_state=42,
            n_jobs=1
        )
    }

all_predictions = []
fold_results = []
timing_results = []

for model_name in make_models():
    print("\n" + "=" * 65)
    print("RUNNING:", model_name)
    print("=" * 65)

    predictions_for_model = []
    total_fit_time = 0.0
    total_predict_time = 0.0

    for fold_number, held_out_video in enumerate(videos, start=1):
        test_mask = groups == held_out_video
        train_mask = ~test_mask

        X_train = X.loc[train_mask]
        X_test = X.loc[test_mask]
        y_train = y[train_mask.to_numpy()]
        y_test = y[test_mask.to_numpy()]

        if len(np.unique(y_train)) != len(classes):
            raise ValueError(
                f"{held_out_video}: training fold does not contain all classes. "
                "Grouped multiclass evaluation is not valid for this split."
            )

        model = make_models()[model_name]

        # Balance the training samples only; no test labels are used for fitting.
        sample_weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train
        )

        fit_start = time.perf_counter()

        if model_name in ["XGBoost", "LightGBM", "Random Forest"]:
            model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            model.fit(X_train, y_train)

        fit_seconds = time.perf_counter() - fit_start

        predict_start = time.perf_counter()
        y_pred = model.predict(X_test)
        predict_seconds = time.perf_counter() - predict_start

        total_fit_time += fit_seconds
        total_predict_time += predict_seconds

        fold_predictions = pd.DataFrame({
            "model": model_name,
            "video": groups.loc[test_mask].to_numpy(),
            "true_label": encoder.inverse_transform(y_test),
            "predicted_label": encoder.inverse_transform(y_pred)
        })

        predictions_for_model.append(fold_predictions)

        fold_results.append({
            "model": model_name,
            "held_out_video": held_out_video,
            "test_samples": len(y_test),
            "accuracy": accuracy_score(y_test, y_pred),
            "macro_f1": precision_recall_fscore_support(
                y_test, y_pred, average="macro", zero_division=0
            )[2],
            "fit_time_sec": fit_seconds,
            "prediction_time_sec": predict_seconds
        })

        print(
            f"Fold {fold_number:02d}/{len(videos)} | "
            f"{held_out_video} | "
            f"n={len(y_test)} | "
            f"fit={fit_seconds:.3f}s | "
            f"predict={predict_seconds:.4f}s"
        )

    oof = pd.concat(predictions_for_model, ignore_index=True)
    all_predictions.append(oof)

    total_y = encoder.transform(oof["true_label"])
    total_pred = encoder.transform(oof["predicted_label"])

    precision, recall, f1, support = precision_recall_fscore_support(
        total_y,
        total_pred,
        labels=np.arange(len(classes)),
        zero_division=0
    )

    macro_precision = float(np.mean(precision))
    macro_recall = float(np.mean(recall))
    macro_f1 = float(np.mean(f1))

    summary = {
        "model": model_name,
        "samples": len(oof),
        "videos": oof["video"].nunique(),
        "accuracy": accuracy_score(total_y, total_pred),
        "balanced_accuracy": balanced_accuracy_score(total_y, total_pred),
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "total_fit_time_sec": total_fit_time,
        "mean_fit_time_per_fold_sec": total_fit_time / len(videos),
        "total_prediction_time_sec": total_predict_time,
        "mean_prediction_ms_per_track": (
            total_predict_time / len(oof) * 1000
        )
    }

    for i, class_name in enumerate(classes):
        summary[f"{class_name.lower()}_precision"] = precision[i]
        summary[f"{class_name.lower()}_recall"] = recall[i]
        summary[f"{class_name.lower()}_f1"] = f1[i]
        summary[f"{class_name.lower()}_support"] = support[i]

    timing_results.append(summary)

    print(
        f"OOF macro F1: {macro_f1:.4f} | "
        f"balanced accuracy: {summary['balanced_accuracy']:.4f}"
    )

# Save all pooled out-of-video predictions.
predictions_df = pd.concat(all_predictions, ignore_index=True)
predictions_df.to_csv(OUT / "out_of_video_predictions.csv", index=False)

summary_df = pd.DataFrame(timing_results).sort_values(
    "macro_f1", ascending=False
)
summary_df.to_csv(OUT / "algorithm_comparison_summary.csv", index=False)

fold_df = pd.DataFrame(fold_results)
fold_df.to_csv(OUT / "per_video_fold_results.csv", index=False)

# Per-class report and confusion matrices.
per_class_rows = []

for model_name in summary_df["model"]:
    subset = predictions_df[predictions_df["model"] == model_name]
    yt = encoder.transform(subset["true_label"])
    yp = encoder.transform(subset["predicted_label"])

    precision, recall, f1, support = precision_recall_fscore_support(
        yt, yp, labels=np.arange(len(classes)), zero_division=0
    )

    for i, class_name in enumerate(classes):
        per_class_rows.append({
            "model": model_name,
            "class": class_name,
            "precision": precision[i],
            "recall": recall[i],
            "f1": f1[i],
            "support": support[i]
        })

    cm = confusion_matrix(
        yt, yp, labels=np.arange(len(classes))
    )

    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual_{c}" for c in classes],
        columns=[f"Predicted_{c}" for c in classes]
    )
    cm_df.to_csv(
        OUT / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.csv"
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, interpolation="nearest")
    ax.set_title(f"{model_name} — Out-of-Video Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_xticks(range(len(classes)), classes, rotation=25)
    ax.set_yticks(range(len(classes)), classes)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(
        OUT / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png",
        dpi=180
    )
    plt.close(fig)

pd.DataFrame(per_class_rows).to_csv(
    OUT / "per_class_performance.csv", index=False
)

# Comparison chart.
fig, ax = plt.subplots(figsize=(10, 5))
ordered = summary_df.sort_values("macro_f1", ascending=True)
ax.barh(ordered["model"], ordered["macro_f1"])
ax.set_xlabel("Macro F1-score")
ax.set_title("Road-User Classification: Leave-One-Video-Out Comparison")
ax.set_xlim(0, 1)
fig.tight_layout()
fig.savefig(OUT / "algorithm_comparison_macro_f1.png", dpi=180)
plt.close(fig)

print("\n" + "=" * 65)
print("COMPARISON COMPLETE")
print("=" * 65)
print("\nSUMMARY:")
print(summary_df[
    ["model", "accuracy", "balanced_accuracy",
     "macro_precision", "macro_recall", "macro_f1",
     "mean_prediction_ms_per_track"]
].to_string(index=False))

print("\nRESULTS SAVED TO:", OUT)
print("\nFiles:")
for path in sorted(OUT.iterdir()):
    print("-", path.name)

print(
    "\nRESEARCH LIMITATION: This is a small, stratified sample of "
    "54 manually labelled tracks from 15 videos. Results are exploratory "
    "and should not be interpreted as representative generalisation "
    "performance on unseen road scenes."
)

