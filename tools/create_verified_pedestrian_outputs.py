
from pathlib import Path
import pandas as pd

BASE = Path("training/two_class_dataset")

INTERACTIONS_INPUT = BASE / "two_class_interactions.csv"
EPISODES_INPUT = BASE / "two_class_interaction_episodes.csv"

INTERACTIONS_OUTPUT = BASE / "two_class_interactions_verified_pedestrians.csv"
EPISODES_OUTPUT = BASE / "two_class_interaction_episodes_verified_pedestrians.csv"

VERIFIED_STATUS = "INCLUDE_REVIEWED_PEDESTRIAN"
STATUS_COLUMN = "pedestrian_eligibility_status"


def filter_verified(input_path, output_path, dataset_name):
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)

    if STATUS_COLUMN not in df.columns:
        raise ValueError(
            f"{dataset_name}: Missing required column '{STATUS_COLUMN}'"
        )

    original_rows = len(df)

    verified = df[
        df[STATUS_COLUMN].astype(str).str.strip() == VERIFIED_STATUS
    ].copy()

    verified.to_csv(output_path, index=False)

    print(f"\n{dataset_name}")
    print("-" * 45)
    print(f"Original rows: {original_rows:,}")
    print(f"Verified rows: {len(verified):,}")
    print(f"Excluded rows: {original_rows - len(verified):,}")
    print(f"Saved to: {output_path}")

    remaining_statuses = verified[STATUS_COLUMN].unique().tolist()

    if remaining_statuses != [VERIFIED_STATUS]:
        raise RuntimeError(
            f"Unexpected eligibility values in {dataset_name}: "
            f"{remaining_statuses}"
        )

    if "video" in verified.columns:
        print(f"Unique videos: {verified['video'].nunique()}")

    if "person_track_id" in verified.columns:
        print(
            "Unique person tracks:",
            verified[["video", "person_track_id"]]
            .drop_duplicates()
            .shape[0]
        )

    if "event_type" in verified.columns:
        print("\nEvent types:")
        print(verified["event_type"].value_counts().to_string())

    return verified


def main():
    print("CREATING VERIFIED-PEDESTRIAN DATASETS")
    print("=" * 55)

    verified_interactions = filter_verified(
        INTERACTIONS_INPUT,
        INTERACTIONS_OUTPUT,
        "VERIFIED INTERACTIONS"
    )

    verified_episodes = filter_verified(
        EPISODES_INPUT,
        EPISODES_OUTPUT,
        "VERIFIED INTERACTION EPISODES"
    )

    print("\nFINAL VALIDATION")
    print("=" * 55)

    for name, df in [
        ("Interactions", verified_interactions),
        ("Episodes", verified_episodes)
    ]:
        invalid = df[
            df[STATUS_COLUMN].astype(str).str.strip() != VERIFIED_STATUS
        ]

        print(f"{name}: {len(df):,} rows")
        print(f"Unexpected eligibility rows: {len(invalid)}")

        if len(invalid) > 0:
            raise RuntimeError(f"Validation failed for {name}")

    print("\nSUCCESS: Both verified-only files were created.")
    print("Original datasets were not modified.")


if __name__ == "__main__":
    main()
