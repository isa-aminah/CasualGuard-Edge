from pathlib import Path
import pandas as pd

SOURCE = Path("training/trajectories/v4_sample1_trajectories.csv")
OUTPUT = Path("training/trajectories/v4_sample1_trajectories_clean.csv")
FPS = 29.301965

df = pd.read_csv(SOURCE)
df = df.sort_values(["track_id", "frame"]).copy()

# Preserve original predictions.
df["original_class_id"] = df["class_id"]
df["corrected_class_id"] = df["class_id"]
df["class_review_flag"] = False

# Only correct isolated predictions when neighboring observations
# consistently support the same class.
for track_id, group in df.groupby("track_id"):
    indices = group.index.tolist()
    classes = group["original_class_id"].tolist()

    for pos, idx in enumerate(indices):
        start = max(0, pos - 2)
        end = min(len(indices), pos + 3)
        neighbors = [
            classes[j]
            for j in range(start, end)
            if j != pos
            and abs(
                int(group.iloc[j]["frame"])
                - int(group.iloc[pos]["frame"])
            ) <= 3
        ]

        if len(neighbors) >= 2:
            counts = pd.Series(neighbors).value_counts()
            majority_class = int(counts.index[0])

            if (
                counts.iloc[0] >= 2
                and majority_class != int(classes[pos])
            ):
                df.at[idx, "corrected_class_id"] = majority_class
                df.at[idx, "class_review_flag"] = True

df["class_id"] = df["corrected_class_id"]

df.to_csv(OUTPUT, index=False)

print("OUTPUT:", OUTPUT)
print("Original records:", len(df))
print("Corrected records:", int(df["class_review_flag"].sum()))
print("Remaining class switches:",
      int((df.groupby("track_id")["class_id"].nunique() > 1).sum()))
print("Original CSV preserved:", SOURCE.exists())
