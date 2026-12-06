"""Compare an observed track baseline with explicit image-plane interventions."""

from html import escape

import plotly.graph_objects as go
import streamlit as st

from active_video import get_active_video
from app.components import episode_selector, event_selector, html_table
from app.video_processing import (
    qualifies_near_miss,
    risk_level,
)
from app.video_views import render_video_pair
from navigation import page_header
from video_library import (
    get_causal_diagnostic_job_for_snapshot,
    get_causal_diagnostic_result,
    get_video,
    list_counterfactual_scenario_results,
)

SCENARIOS = {
    "Reduce vehicle speed": "Scale vehicle movement along its observed path.",
    "Earlier braking": "Apply a straight-line deceleration assumption after a selected delay.",
    "Alternative pedestrian timing": "Shift the observed pedestrian path relative to the vehicle.",
}


from app.counterfactual_engine import (
    _valid_path,
    _position_at,
    _velocity_at,
    _synchronized_paths,
    _pet,
    _path_speed,
    _simulate,
)


def _metric_value(value: float | None, unit: str = "", precision: int = 2) -> str:
    return f"{value:.{precision}f}{unit}" if value is not None else "Unavailable"


def _comparison_rows(result: dict, distance_unit: str) -> list[list[str]]:
    baseline = result["baseline"]
    scenario = result["scenario"]
    baseline_cpa = baseline["cpa"]
    scenario_cpa = scenario["cpa"]

    def metric_row(label: str, before: float | None, after: float | None, unit: str = "", precision: int = 2) -> list[str]:
        delta = after - before if before is not None and after is not None else None
        return [
            label,
            _metric_value(before, unit, precision),
            _metric_value(after, unit, precision),
            f"{delta:+.{precision}f}{unit}" if delta is not None else "Unavailable",
        ]

    rows = [
        metric_row(
            "Vehicle speed estimate",
            baseline["vehicle_speed"],
            scenario["vehicle_speed"],
            " px/s",
            1,
        ),
        metric_row(
            "Minimum predicted separation (dCPA)",
            baseline_cpa["d_cpa"] if baseline_cpa else None,
            scenario_cpa["d_cpa"] if scenario_cpa else None,
            f" {distance_unit}",
            1,
        ),
        metric_row(
            "Time to closest approach (tCPA)",
            baseline_cpa["t_cpa"] if baseline_cpa else None,
            scenario_cpa["t_cpa"] if scenario_cpa else None,
            " s",
        ),
        metric_row(
            "TTC (image-plane estimate)",
            baseline_cpa["ttc"] if baseline_cpa else None,
            scenario_cpa["ttc"] if scenario_cpa else None,
            " s",
        ),
        metric_row("PET (estimated)", baseline["pet"], scenario["pet"], " s", 3),
        metric_row(
            "Risk score",
            baseline_cpa["risk_score"] if baseline_cpa else None,
            scenario_cpa["risk_score"] if scenario_cpa else None,
            "",
            3,
        ),
        [
            "Risk category",
            risk_level(baseline_cpa["risk_score"]) if baseline_cpa else "Unavailable",
            risk_level(scenario_cpa["risk_score"]) if scenario_cpa else "Unavailable",
            "Category change",
        ],
        [
            "Candidate rule",
            "Meets" if baseline_cpa and qualifies_near_miss(baseline_cpa) else "Does not meet" if baseline_cpa else "Unavailable",
            "Meets" if scenario_cpa and qualifies_near_miss(scenario_cpa) else "Does not meet" if scenario_cpa else "Unavailable",
            "Rule-based classification",
        ],
    ]
    return rows


def _plot_paths(result: dict) -> go.Figure:
    figure = go.Figure()
    traces = (
        ("pedestrian", "Pedestrian · baseline", "#fb7185", "dash"),
        ("scenario_pedestrian", "Pedestrian · scenario", "#fbbf24", "solid"),
        ("vehicle", "Vehicle · baseline", "#38bdf8", "dash"),
        ("scenario_vehicle", "Vehicle · scenario", "#34d399", "solid"),
    )
    for key, name, color, dash in traces:
        points = result[key]
        figure.add_trace(
            go.Scatter(
                x=[point[1] for point in points],
                y=[point[2] for point in points],
                mode="lines+markers",
                name=name,
                line=dict(color=color, dash=dash, width=3),
                marker=dict(size=5),
                customdata=[point[0] for point in points],
                hovertemplate=f"{name}<br>Time: %{{customdata:.3f}} s<br>X: %{{x:.1f}} px<br>Y: %{{y:.1f}} px<extra></extra>",
            )
        )

    for key, label, color, symbol in (
        ("baseline", "Baseline CPA", "#e879f9", "diamond"),
        ("scenario", "Scenario CPA", "#facc15", "x"),
    ):
        cpa = result[key]["cpa"]
        if not cpa:
            continue
        pedestrian_cpa = cpa["pedestrian_cpa"]
        vehicle_cpa = cpa["vehicle_cpa"]
        figure.add_trace(
            go.Scatter(
                x=[pedestrian_cpa[0], vehicle_cpa[0]],
                y=[pedestrian_cpa[1], vehicle_cpa[1]],
                mode="lines+markers",
                name=f"{label} · {cpa['d_cpa']:.1f} px",
                line=dict(color=color, dash="dot", width=2),
                marker=dict(color=color, size=12, symbol=symbol),
                hovertemplate=(
                    f"{label}<br>CPA observation: {cpa['frame_time']:.3f} s"
                    f"<br>tCPA: {cpa['t_cpa']:.2f} s<br>dCPA: {cpa['d_cpa']:.1f} px<extra></extra>"
                ),
            )
        )
    figure.update_layout(
        height=430,
        margin=dict(l=24, r=20, t=88, b=42),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(9,19,33,.62)",
        font=dict(color="#f1f5f9", size=14, family="Inter, Arial, sans-serif"),
        legend=dict(
            orientation="h",
            y=1.18,
            x=0,
            font=dict(color="#f1f5f9", size=13, family="Inter, Arial, sans-serif"),
            bgcolor="rgba(11,15,25,.72)",
        ),
        xaxis=dict(
            title=dict(text="Image-plane X (px)", font=dict(color="#e2e8f0", size=14)),
            tickfont=dict(color="#dbeafe", size=13),
            gridcolor="rgba(148,163,184,.2)",
            zerolinecolor="rgba(148,163,184,.25)",
        ),
        yaxis=dict(
            title=dict(text="Image-plane Y (px)", font=dict(color="#e2e8f0", size=14)),
            tickfont=dict(color="#dbeafe", size=13),
            gridcolor="rgba(148,163,184,.2)",
            zerolinecolor="rgba(148,163,184,.25)",
            autorange="reversed",
            scaleanchor="x",
        ),
        hoverlabel=dict(bgcolor="#111827", font=dict(color="#f8fafc", size=13)),
    )
    return figure


def _scenario_interpretation(result: dict, event: dict, scenario: str, value: float | tuple[float, float]) -> str:
    baseline_cpa = result["baseline"]["cpa"]
    scenario_cpa = result["scenario"]["cpa"]
    if baseline_cpa is None or scenario_cpa is None:
        return (
            "A comparable forward-closing CPA could not be calculated for both the observed baseline "
            "and the intervention. Risk-score change and an avoidance claim are therefore unavailable."
        )

    delta_risk = scenario_cpa["risk_score"] - baseline_cpa["risk_score"]
    baseline_score = baseline_cpa["risk_score"]
    scenario_score = scenario_cpa["risk_score"]
    if scenario == "Reduce vehicle speed":
        intervention = f"vehicle speed reduced by {float(value):.0f}%"
    elif scenario == "Earlier braking":
        intervention = (
            f"braking assumed after {value[0]:.1f}s with "
            f"{value[1]:.1f} px/s² deceleration"
        )
    else:
        intervention = f"pedestrian timing shifted by {float(value):+.1f}s"

    baseline_candidate = qualifies_near_miss(baseline_cpa)
    scenario_candidate = qualifies_near_miss(scenario_cpa)
    if baseline_candidate and not scenario_candidate:
        candidate_change = "The scenario no longer meets the implemented near-miss candidate rule."
    elif not baseline_candidate and scenario_candidate:
        candidate_change = "The scenario meets the implemented near-miss candidate rule, unlike the baseline."
    elif scenario_candidate:
        candidate_change = "The baseline and scenario both meet the implemented near-miss candidate rule."
    else:
        candidate_change = "The baseline and scenario both fall outside the implemented near-miss candidate rule."

    if delta_risk < 0:
        direction = "decreased"
    elif delta_risk > 0:
        direction = "increased"
    else:
        direction = "was unchanged"
    return (
        f"For {event.get('interaction', 'the selected interaction')}, {intervention}: "
        f"the rule-based risk score {direction} from {baseline_score:.3f} to {scenario_score:.3f} "
        f"(ΔR = Rscenario − Rbaseline = {scenario_score:.3f} − {baseline_score:.3f} = "
        f"{delta_risk:+.3f}). {candidate_change} This is a result from the specified image-plane "
        "rule and does not show that a real-world collision would or would not be avoided."
    )


def _persisted_scenario_metric_rows(result_data: dict) -> list[list[str]]:
    baseline = result_data.get("baseline_measurements") or {}
    scenario = result_data.get("counterfactual_measurements") or {}
    differences = result_data.get("metric_differences") or {}
    metrics = (
        ("TTC", "ttc_seconds", " s", 2),
        ("tCPA", "t_cpa_seconds", " s", 2),
        ("dCPA", "d_cpa_px", " px", 1),
        ("PET", "pet_seconds", " s", 3),
        ("Rule-based risk score", "risk_score", "", 3),
    )

    def value(source: dict, key: str, unit: str, precision: int) -> str:
        number = source.get(key)
        return f"{number:.{precision}f}{unit}" if isinstance(number, (int, float)) else "Unavailable"

    rows = []
    for label, key, unit, precision in metrics:
        delta = differences.get(key)
        delta_text = f"{delta:+.{precision}f}{unit}" if isinstance(delta, (int, float)) else "Unavailable"
        rows.append([label, value(baseline, key, unit, precision), value(scenario, key, unit, precision), delta_text])
    return rows


def _render_persisted_episode_scenarios(episode: dict | None) -> None:
    st.markdown("## Persisted episode counterfactuals · Path B")
    st.caption(
        "These are saved results from the independent diagnostic worker. They are separate from the interactive calculator below."
    )
    if episode is None:
        return
    if episode.get("completion_state") != "COMPLETE" or episode.get("snapshot_id") is None:
        st.info("This episode has no complete immutable snapshot; persisted scenarios are unavailable.")
        return
    job = get_causal_diagnostic_job_for_snapshot(episode["snapshot_id"])
    if job is None:
        st.info("No diagnostic job is recorded for this episode yet.")
        return
    st.caption(f"Diagnostic job status: {job.get('status', 'UNKNOWN')} · attempts {job.get('attempts', 0)}")
    if job.get("status") != "COMPLETE":
        return
    if get_causal_diagnostic_result(job["job_id"]) is None:
        st.warning("The diagnostic job is complete, but its persisted result is unavailable.")
        return
    records = list_counterfactual_scenario_results(job["job_id"])
    if not records:
        st.info("The completed diagnostic did not persist any counterfactual scenarios.")
        return
    for record in records:
        scenario_data = record.get("scenario_data") or {}
        result_data = record.get("result_data") or {}
        status = str(result_data.get("status", "UNKNOWN"))
        with st.container(border=True):
            st.markdown(f"### {record.get('scenario_name', 'Scenario')} · {status}")
            st.caption(
                f"Persisted version {record.get('scenario_version', 'Unavailable')} · "
                f"model {record.get('model_version', 'Unavailable')}"
            )
            st.markdown(
                html_table(
                    ["Metric", "Baseline", "Scenario", "Difference"],
                    _persisted_scenario_metric_rows(result_data),
                ),
                unsafe_allow_html=True,
            )
            if result_data.get("explanation"):
                st.write(result_data["explanation"])
            if result_data.get("limitations"):
                for limitation in result_data["limitations"]:
                    st.caption(limitation)
            assumptions = scenario_data.get("assumptions") or []
            parameters = scenario_data.get("intervention_parameters")
            if assumptions or parameters:
                with st.expander("Persisted assumptions and intervention settings"):
                    if parameters:
                        st.json(parameters)
                    for assumption in assumptions:
                        st.write(assumption)


def render() -> None:
    page_header(
        "Counterfactual Analysis",
        "Compare the observed interaction with a clearly specified what-if scenario",
    )
    event_id, event = event_selector()
    if not event:
        st.info("Select an analyzed video and pedestrian–vehicle interaction to compare scenarios.")
        return

    episode = episode_selector(get_active_video(), event_id, event)
    _render_persisted_episode_scenarios(episode)

    video_id = get_active_video()
    selected_video = get_video(video_id) if video_id else None
    if selected_video:
        with st.expander("Selected video · original and bounding-box output"):
            render_video_pair(selected_video)

    pedestrian_path = _valid_path(event.get("pedestrian_path"))
    vehicle_path = _valid_path(event.get("vehicle_path"))
    shared_times = sorted(
        {point[0] for point in pedestrian_path}
        & {point[0] for point in vehicle_path}
    )
    if len(shared_times) < 2:
        st.warning("This interaction has fewer than two synchronized track observations; a comparison cannot be calculated.")
        return

    target_time = float(event.get("time_seconds", shared_times[0]))
    default_time_index = min(range(len(shared_times)), key=lambda i: abs(shared_times[i] - target_time))
    event_key = "".join(character if character.isalnum() else "_" for character in str(event_id))
    timestamp_key = f"cf_{event_key}_baseline_time"
    selected_time = st.selectbox(
        "Select baseline observation time",
        shared_times,
        index=default_time_index,
        format_func=lambda timestamp: f"{timestamp:.3f} s",
        key=timestamp_key,
        help="The baseline is recalculated from this observation forward. It stays fixed while you adjust the intervention.",
    )
    scenario_key = f"cf_{event_key}_scenario"
    speed_key = f"cf_{event_key}_speed_reduction"
    delay_key = f"cf_{event_key}_brake_delay"
    deceleration_key = f"cf_{event_key}_deceleration"
    shift_key = f"cf_{event_key}_pedestrian_shift"

    if st.button("Reset intervention to baseline", key=f"cf_{event_key}_reset"):
        st.session_state[scenario_key] = list(SCENARIOS)[0]
        st.session_state[speed_key] = 0
        st.session_state[delay_key] = 0.0
        st.session_state[deceleration_key] = 0.0
        st.session_state[shift_key] = 0.0
        st.rerun()

    scenario = st.radio(
        "Select intervention scenario",
        list(SCENARIOS),
        horizontal=True,
        key=scenario_key,
    )
    with st.container(border=True):
        st.caption(f"{event_id} · {event['interaction']} · {SCENARIOS[scenario]}")
        if scenario == "Reduce vehicle speed":
            value: float | tuple[float, float] = st.slider(
                "Vehicle speed reduction from selected observation (%)",
                0,
                80,
                0,
                5,
                key=speed_key,
            )
        elif scenario == "Earlier braking":
            speed_estimate = _path_speed(_synchronized_paths(event, selected_time)[1], selected_time)
            max_deceleration = max(1.0, (speed_estimate or 1.0) * 2.0)
            delay_col, deceleration_col = st.columns(2)
            brake_delay = delay_col.slider(
                "Braking delay after baseline observation (s)",
                0.0,
                2.0,
                0.0,
                0.1,
                key=delay_key,
            )
            deceleration = deceleration_col.slider(
                "Assumed deceleration (px/s²)",
                0.0,
                float(max_deceleration),
                0.0,
                float(max(0.1, max_deceleration / 20.0)),
                key=deceleration_key,
            )
            value = (brake_delay, deceleration)
        else:
            value = st.slider(
                "Pedestrian crossing-time shift (s)",
                -2.0,
                2.0,
                0.0,
                0.1,
                key=shift_key,
                help="Positive values delay the pedestrian trajectory relative to the vehicle.",
            )

    try:
        result = _simulate(event, scenario, value, selected_time)
    except ValueError as exc:
        st.warning(str(exc))
        return

    baseline = result["baseline"]
    counterfactual = result["scenario"]
    baseline_cpa = baseline["cpa"]
    scenario_cpa = counterfactual["cpa"]
    delta_risk = (
        scenario_cpa["risk_score"] - baseline_cpa["risk_score"]
        if baseline_cpa is not None and scenario_cpa is not None
        else None
    )

    summary_cols = st.columns(4)
    summary_cols[0].metric("Baseline vehicle speed", _metric_value(baseline["vehicle_speed"], " px/s", 1))
    summary_cols[1].metric(
        "Baseline minimum separation",
        _metric_value(baseline_cpa["d_cpa"] if baseline_cpa else None, " px", 1),
    )
    summary_cols[2].metric(
        "Baseline risk score",
        _metric_value(baseline_cpa["risk_score"] if baseline_cpa else None, precision=3),
    )
    summary_cols[3].metric(
        "ΔR · scenario − baseline",
        _metric_value(delta_risk, precision=3),
        help="A negative value means this simulated rule-based score decreased; it is not a collision probability.",
    )

    graph_col, result_col = st.columns([1.4, 1], gap="large")
    with graph_col:
        with st.container(border=True):
            st.markdown("<div class='cg-title'>Baseline and counterfactual trajectories</div>", unsafe_allow_html=True)
            st.caption(
                f"Image-plane top view · horizon {result['simulation_horizon']:.2f} s · "
                f"sample step {result['time_step']:.3f} s · selected baseline starts at {result['selected_time']:.3f} s"
                if result["time_step"] is not None
                else "Image-plane top view · sampling interval unavailable"
            )
            if (
                baseline_cpa is not None
                and baseline_cpa["t_cpa"] > result["simulation_horizon"]
            ):
                st.warning(
                    f"Baseline tCPA ({baseline_cpa['t_cpa']:.2f} s) extends beyond the "
                    f"{result['simulation_horizon']:.2f} s observed horizon; it is an extrapolated estimate."
                )
            st.plotly_chart(_plot_paths(result), width="stretch", config={"displayModeBar": False})
    with result_col:
        with st.container(border=True):
            st.markdown("<div class='cg-title'>Numerical comparison</div>", unsafe_allow_html=True)
            st.markdown(
                html_table(
                    ["Metric", "Baseline", "Counterfactual", "Change"],
                    _comparison_rows(result, event.get("distance_unit", "px")),
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div class='cg-callout'><b>Risk-score change:</b> "
                + escape(_scenario_interpretation(result, event, scenario, value))
                + "</div>",
                unsafe_allow_html=True,
            )

    assumptions = [
        f"Intervention: {scenario}.",
        f"Baseline observation: {result['selected_time']:.3f} s; the baseline uses the original synchronized tracks from this time forward.",
        "Vehicle speed reduction scales displacement along the observed image-plane path from the selected observation.",
        "Earlier braking assumes straight-line motion with constant deceleration after the selected delay; it does not model steering, braking response, road friction, grade, or vehicle dynamics.",
        "Alternative pedestrian timing shifts the observed pedestrian trajectory relative to the vehicle; shifted points outside the recorded pedestrian track are excluded, not extrapolated.",
        "CPA, TTC, PET, and risk are recalculated with the existing rules for the baseline and scenario. PET is available only when the same estimated conflict zone can be evaluated.",
        "Coordinates are image-plane pixels and speed/deceleration units are pixels per second and pixels per second squared. Without camera/ground-plane calibration, physical plausibility cannot be assessed.",
        "A lower ΔR is a lower output from the current rule-based score, not a collision-probability estimate or proof that an event would be avoided.",
    ]
    with st.expander("Scenario assumptions and plausibility"):
        st.markdown("\n".join(f"- {item}" for item in assumptions))
        st.info("Physical plausibility: not assessable from the uncalibrated video tracks and available vehicle/road data.")


if __name__ == "__main__":
    render()
