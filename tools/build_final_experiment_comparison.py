from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "training" / "algorithm_comparison"

SOURCES = [
    ("Experiment 1 - Original 3-class", BASE / "results_experiment1" / "algorithm_comparison_summary.csv"),
    ("Experiment 2 - Hierarchical 3-class", BASE / "experiment2_results" / "experiment2_summary.csv"),
    ("Experiment 3 - Binary", BASE / "experiment3_binary_results" / "experiment3_binary_summary.csv"),
]

frames = []
for experiment, path in SOURCES:
    if not path.exists():
        raise FileNotFoundError(f"Missing summary file: {path}")

    df = pd.read_csv(path)
    model_col = "algorithm" if "algorithm" in df.columns else "model"
    time_col = (
        "mean_prediction_time_ms_per_track"
        if "mean_prediction_time_ms_per_track" in df.columns
        else "mean_prediction_ms_per_track"
    )

    required = [model_col, "accuracy", "balanced_accuracy", "macro_f1", time_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")

    out = pd.DataFrame({
        "experiment": experiment,
        "model": df[model_col].astype(str),
        "tracks": df["tracks"] if "tracks" in df.columns else df["samples"],
        "videos": df["videos"] if "videos" in df.columns else 15,
        "accuracy": pd.to_numeric(df["accuracy"]),
        "balanced_accuracy": pd.to_numeric(df["balanced_accuracy"]),
        "macro_precision": pd.to_numeric(df["macro_precision"]),
        "macro_recall": pd.to_numeric(df["macro_recall"]),
        "macro_f1": pd.to_numeric(df["macro_f1"]),
        "mean_prediction_ms_per_track": pd.to_numeric(df[time_col]),
    })
    frames.append(out)

combined = pd.concat(frames, ignore_index=True)
combined_path = BASE / "final_experiment_comparison.csv"
combined.to_csv(combined_path, index=False)

# Human-readable report with percentages, retaining raw values in the CSV.
display = combined.copy()
for col in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1"]:
    display[col] = (display[col] * 100).map(lambda x: f"{x:.2f}%")
display["mean_prediction_ms_per_track"] = display[
    "mean_prediction_ms_per_track"
].map(lambda x: f"{x:.3f} ms")

report_path = BASE / "final_experiment_comparison.txt"
with report_path.open("w", encoding="utf-8") as f:
    f.write("FINAL EXPERIMENT COMPARISON\n")
    f.write("=" * 90 + "\n")
    f.write(display.to_string(index=False))
    f.write("\n\nInterpretation notes:\n")
    f.write("- Experiment 1 and Experiment 2 are 3-class experiments.\n")
    f.write("- Experiment 3 is a binary experiment: OCCUPANT labels were grouped with VEHICLE.\n")
    f.write("- Scores across different class definitions are not directly equivalent.\n")
    f.write("- All experiments use 54 manually reviewed tracks from 15 videos and Leave-One-Video-Out evaluation.\n")
    f.write("- Treat results as preliminary due to the small, manually selected reviewed sample.\n")

print("Saved:")
print(combined_path)
print(report_path)
print("\nFINAL COMPARISON")
print(display.to_string(index=False))
