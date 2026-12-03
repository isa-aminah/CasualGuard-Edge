
from pathlib import Path
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parents[1]
PILOT = BASE / "training" / "annotation_pilot"

MANIFEST = PILOT / "pilot_annotation_manifest.csv"
ORIGINAL_DIR = PILOT / "clips"
ANNOTATED_DIR = PILOT / "annotated_clips"
RESULTS = PILOT / "pilot_annotations.csv"

st.set_page_config(
    page_title="CAUSALGUARD-EDGE | Annotation",
    page_icon="🎯",
    layout="wide"
)

st.title("CAUSALGUARD-EDGE")
st.subheader("Human Near-Miss Annotation — Pilot")

if not MANIFEST.exists():
    st.error("Pilot manifest not found.")
    st.stop()

manifest = pd.read_csv(MANIFEST, keep_default_na=False)

annotation_columns = [
    "road_user_role",
    "near_miss_label",
    "severity_label",
    "annotation_status",
    "reviewer",
    "review_notes"
]

for col in annotation_columns:
    if col not in manifest.columns:
        manifest[col] = ""

# Restore previously saved work
if RESULTS.exists():
    saved = pd.read_csv(RESULTS, keep_default_na=False)

    if "road_user_role" not in saved.columns:
        saved["road_user_role"] = ""

    saved = saved.drop_duplicates("review_id", keep="last")
    saved_index = saved.set_index("review_id")

    for col in annotation_columns:
        if col in saved_index.columns:
            manifest[col] = manifest["review_id"].map(
                saved_index[col]
            ).fillna(manifest[col])

reviewer_default = ""
reviewers = manifest.loc[
    manifest["reviewer"].astype(str).str.strip().ne(""),
    "reviewer"
]

if not reviewers.empty:
    reviewer_default = reviewers.iloc[0]

reviewer = st.sidebar.text_input(
    "Reviewer name / ID",
    value=reviewer_default
)

review_ids = manifest["review_id"].tolist()

completed = int(
    manifest["annotation_status"].eq("REVIEWED").sum()
)

st.sidebar.metric("Completed", f"{completed}/{len(manifest)}")
st.sidebar.metric("Remaining", len(manifest) - completed)

st.progress(completed / len(manifest))

if "selected_review" not in st.session_state:
    pending = manifest.loc[
        manifest["annotation_status"].ne("REVIEWED"),
        "review_id"
    ].tolist()

    st.session_state.selected_review = (
        pending[0] if pending else review_ids[0]
    )

def format_review_id(review_id):
    status = manifest.loc[
        manifest["review_id"].eq(review_id),
        "annotation_status"
    ].iloc[0]

    return f"{review_id} ✓" if status == "REVIEWED" else review_id

selected = st.sidebar.selectbox(
    "Select episode",
    review_ids,
    index=review_ids.index(st.session_state.selected_review),
    format_func=format_review_id
)

st.session_state.selected_review = selected

idx = manifest.index[
    manifest["review_id"].eq(selected)
][0]

row = manifest.loc[idx]

st.markdown(f"### {selected}")

# Extract target track IDs from episode ID
try:
    person_id = row["episode_id"].split("_P")[1].split("_")[0]
    vehicle_id = row["episode_id"].split("_V")[1].split("_")[0]
except (IndexError, AttributeError):
    person_id = "Unknown"
    vehicle_id = "Unknown"

st.caption(
    f"Source: {row['video']} | "
    f"Target person: P{person_id} | "
    f"Target vehicle: V{vehicle_id} | "
    f"Frames: {row['start_frame']}–{row['end_frame']}"
)

original_path = ORIGINAL_DIR / f"{selected}.mp4"
annotated_path = ANNOTATED_DIR / f"{selected}.mp4"

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Original video")
    if original_path.exists():
        st.video(str(original_path))
    else:
        st.error("Original clip not found.")

with col2:
    st.markdown("#### Tracking overlay")
    if annotated_path.exists():
        st.video(str(annotated_path))
    else:
        st.warning("Annotated clip not found.")

st.divider()

st.markdown("### 1. Identify the target person")

role_options = [
    "",
    "PEDESTRIAN",
    "OCCUPANT_RIDER",
    "UNCERTAIN"
]

current_role = str(row["road_user_role"])

role = st.radio(
    "What is the target Person track?",
    role_options,
    index=(
        role_options.index(current_role)
        if current_role in role_options else 0
    ),
    horizontal=True,
    format_func=lambda x: "Select..." if x == "" else x,
    key=f"role_{selected}"
)

st.caption(
    "Use the original video to decide whether this person is walking "
    "or riding/on a vehicle. A Person bounding box alone does not "
    "establish that someone is a pedestrian."
)

st.divider()

st.markdown("### 2. Near-miss decision")

near_options = [
    "",
    "NEAR_MISS",
    "NON_NEAR_MISS",
    "UNCERTAIN"
]

current_near = str(row["near_miss_label"])

if role == "PEDESTRIAN":
    near = st.radio(
        "Did a dangerous pedestrian–vehicle interaction occur?",
        near_options,
        index=(
            near_options.index(current_near)
            if current_near in near_options else 0
        ),
        horizontal=True,
        format_func=lambda x: "Select..." if x == "" else x,
        key=f"near_{selected}"
    )

elif role == "OCCUPANT_RIDER":
    near = "NOT_APPLICABLE"
    st.info(
        "This person is identified as a vehicle occupant/rider. "
        "This episode will not be labelled as a pedestrian interaction."
    )

elif role == "UNCERTAIN":
    near = "UNCERTAIN"
    st.info(
        "The person's road-user role is uncertain. "
        "The pedestrian near-miss decision will remain UNCERTAIN."
    )

else:
    near = ""
    st.info("Identify the target person's role first.")

st.divider()

st.markdown("### 3. Near-miss severity")

severity = ""

if near == "NEAR_MISS":
    severity_options = ["", "LOW", "MEDIUM", "HIGH"]
    current_severity = str(row["severity_label"])

    severity = st.radio(
        "How serious was the apparent conflict?",
        severity_options,
        index=(
            severity_options.index(current_severity)
            if current_severity in severity_options else 0
        ),
        horizontal=True,
        key=f"severity_{selected}"
    )

elif near in ["NON_NEAR_MISS", "NOT_APPLICABLE"]:
    severity = "NOT_APPLICABLE"
    st.info("Severity: NOT_APPLICABLE")

elif near == "UNCERTAIN":
    st.info("Severity remains unassigned.")

st.divider()

st.markdown("### 4. Review notes")

notes = st.text_area(
    "What did you observe?",
    value=str(row["review_notes"]),
    placeholder=(
        "Example: Person was walking across the road; "
        "vehicle passed very close. Or explain why the clip is unclear."
    ),
    key=f"notes_{selected}"
)

def save_annotation():
    if not reviewer.strip():
        st.error("Enter your reviewer name or ID in the sidebar.")
        return

    if role == "":
        st.error("Identify the target person's role first.")
        return

    if near == "":
        st.error("Select a near-miss decision.")
        return

    if near == "NEAR_MISS" and severity == "":
        st.error("Select a severity for this near-miss.")
        return

    manifest.loc[idx, "road_user_role"] = role
    manifest.loc[idx, "near_miss_label"] = near
    manifest.loc[idx, "severity_label"] = severity
    manifest.loc[idx, "annotation_status"] = "REVIEWED"
    manifest.loc[idx, "reviewer"] = reviewer.strip()
    manifest.loc[idx, "review_notes"] = notes.strip()

    manifest.to_csv(RESULTS, index=False)

    st.success(f"{selected} saved successfully.")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Save annotation", type="primary", use_container_width=True):
        save_annotation()

with col2:
    if st.button("Previous episode", use_container_width=True):
        pos = review_ids.index(selected)
        if pos > 0:
            st.session_state.selected_review = review_ids[pos - 1]
            st.rerun()

with col3:
    if st.button("Next unreviewed", use_container_width=True):
        pending = manifest.loc[
            manifest["annotation_status"].ne("REVIEWED"),
            "review_id"
        ].tolist()

        next_ids = [
            x for x in pending
            if review_ids.index(x) > review_ids.index(selected)
        ]

        if next_ids:
            st.session_state.selected_review = next_ids[0]
            st.rerun()
        elif pending:
            st.session_state.selected_review = pending[0]
            st.rerun()
        else:
            st.success("All 100 pilot episodes have been reviewed.")

st.caption(
    "Saved annotations: training/annotation_pilot/pilot_annotations.csv"
)
