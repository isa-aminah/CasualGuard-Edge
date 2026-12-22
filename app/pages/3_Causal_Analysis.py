"""Video-grounded event evidence and proposed structural causal graph"""

from html import escape
from app.path_b_presentation import causal_reason_statement
import hashlib
import math

import plotly.graph_objects as go
import streamlit as st

from active_video import (
    get_active_episode,
    get_active_video,
    set_active_episode,
)
from app.components import event_selector, html_table
from app.episode_assessments import matching_episodes_for_event
from app.interaction_identity import interaction_id as make_interaction_id
from app.performance import measure_page
from app.path_b_presentation import causal_reason_statement
from app.path_b_presentation import safe_job_error as _safe_job_error
from app.video_processing import (
    CPA_MAX_DISTANCE_PX,
    TTC_MAX_SECONDS,
    qualifies_near_miss,
)
from app.video_views import render_video_pair
from app.request_cache import begin_page_request, get_video_for_request
from navigation import page_header
from app.versions import MODEL_VERSION
from app.versions import (
    DEFAULT_DIAGNOSTIC_VERSION,
    SUPPORTED_SOURCE_ANALYSIS_VERSION,
)

from video_library import (
    get_episode_diagnostic_bundle,
    list_episodes_for_interaction,
)


def _render_causal_page_style() -> None:
    st.markdown(
        """
        <style>
        .cg-section-kicker {color:#55d6c2;font-size:.72rem;font-weight:800;letter-spacing:.13em;text-transform:uppercase;margin-bottom:.35rem}
        .cg-panel {background:linear-gradient(135deg,#0b2b32 0%,#0a2630 100%);border:1px solid rgba(53,190,174,.62);border-radius:15px;padding:18px 20px;margin:8px 0 16px;box-shadow:inset 0 1px 0 rgba(255,255,255,.025)}
        .cg-panel h3 {margin:0 0 9px;color:#55d6c2;font-size:.72rem;font-weight:850;letter-spacing:.13em;text-transform:uppercase}
        .cg-panel p {color:#f1f6fb;font-size:1rem;font-weight:700;margin:0;line-height:1.55}
        .cg-flow {display:grid;grid-template-columns:1fr 30px 1fr 30px 1fr 30px 1fr;align-items:stretch;gap:7px;margin:14px 0 8px}
        .cg-flow-card {min-height:142px;padding:15px 13px;border-radius:12px;background:#101f32;border:1px solid #29435d}
        .cg-flow-step {color:#55d6c2;font-size:.68rem;font-weight:800;letter-spacing:.1em;margin-bottom:10px}
        .cg-flow-title {color:#f1f6fb;font-weight:750;margin-bottom:7px}
        .cg-flow-copy {color:#aebfd0;font-size:.82rem;line-height:1.45}
        .cg-flow-arrow {display:flex;align-items:center;justify-content:center;color:#6f91b2;font-size:1.45rem;font-weight:700}
        .cg-note {color:#9fb1c4;font-size:.78rem;line-height:1.5;border-left:3px solid #38bdf8;padding:7px 11px;margin-top:12px}
        @media(max-width:850px){.cg-flow{grid-template-columns:1fr}.cg-flow-arrow{transform:rotate(90deg);min-height:18px}.cg-flow-card{min-height:auto}}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_causal_flow(event: dict) -> None:
    def metric(field: str, precision: int, unit: str) -> str:
        value = _finite_number(event.get(field))
        return f"{value:.{precision}f} {unit}".strip() if value is not None else "Not available"

    ped = escape(str(event.get("pedestrian_track_id", "?")))
    veh = escape(str(event.get("vehicle_track_id", "?")))
    flow_html = f"""
    <div class="cg-flow">
      <div class="cg-flow-card"><div class="cg-flow-step">01 · OBSERVED</div><div class="cg-flow-title">Track movement</div><div class="cg-flow-copy">Pedestrian P{ped} and vehicle V{veh} are tracked across video frames.</div></div>
      <div class="cg-flow-arrow">›</div>
      <div class="cg-flow-card"><div class="cg-flow-step">02 · DERIVED</div><div class="cg-flow-title">Relative motion</div><div class="cg-flow-copy">Their positions and movement are compared to identify whether they are approaching.</div></div>
      <div class="cg-flow-arrow">›</div>
      <div class="cg-flow-card"><div class="cg-flow-step">03 · ESTIMATED</div><div class="cg-flow-title">Closest approach</div><div class="cg-flow-copy">Projected separation: <b>{escape(metric("d_cpa", 1, "px"))}</b><br>Time: <b>{escape(metric("t_cpa", 2, "s"))}</b></div></div>
      <div class="cg-flow-arrow">›</div>
      <div class="cg-flow-card"><div class="cg-flow-step">04 · CLASSIFIED</div><div class="cg-flow-title">Risk rule</div><div class="cg-flow-copy">The measured tCPA and dCPA are used in the system's rule-based risk calculation.</div></div>
    </div>
    <div class="cg-note">This shows the system's calculation flow. It does not prove that one factor caused a real-world event.</div>
    """
    st.markdown(flow_html, unsafe_allow_html=True)



def _valid_path(path: object) -> list[list[float]]:
    if not isinstance(path, list):
        return []
    valid_points = []
    for point in path:
        if (
            isinstance(point, list)
            and len(point) >= 3
            and all(isinstance(value, (int, float)) and math.isfinite(value) for value in point[:3])
        ):
            valid_points.append(point)
    return valid_points


def _proposed_scm_figure(
    event: dict,
    video_name: str = "Selected video",
    video_id: str = "Unavailable",
) -> go.Figure:
    """Render an event-populated proposed SCM without implying causal validation."""
    unavailable = "Unavailable"
    distance_unit = str(event.get("distance_unit") or "px")
    speed_unit = str(event.get("speed_unit") or "px/s")

    def metric(field: str, precision: int, unit: str) -> str:
        value = event.get(field)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            return unavailable
        return f"{value:.{precision}f} {unit}".strip()

    def detail(label: str, value: str) -> str:
        if value == "Not annotated":
            return (
                f"<b>{escape(label)}:</b> "
                "<span style='color:#cbd5e1;font-weight:600'>"
                "Not annotated</span>"
            )
        return f"<b>{escape(label)}:</b> {escape(value)}"

    motion = [
        detail("Pedestrian", f"P{event.get('pedestrian_track_id', '?')} · {metric('pedestrian_speed', 1, speed_unit)}"),
        detail("Vehicle", f"V{event.get('vehicle_track_id', '?')} · {metric('vehicle_speed', 1, speed_unit)}"),
        detail("Relative motion", str(event.get("relative_motion") or unavailable)),
    ]
    geometry = [
        detail("Closest separation", metric("d_cpa", 1, distance_unit)),
        detail("Time to closest approach", metric("t_cpa", 2, "s")),
        detail("Closing speed", metric("closing_rate", 1, speed_unit)),
        detail("Rule limit", f"{CPA_MAX_DISTANCE_PX:.0f} px"),
    ]
    indicators = [
        detail("TTC", metric("ttc", 2, "s")),
        detail("Estimated PET", metric("pet", 3, "s")),
        detail("Role", "Supporting only; not a risk input"),
    ]
    candidate_status = _candidate_rule_status(event)
    outcome = [
        detail("Risk category", str(event.get("risk_level") or unavailable)),
        detail("Risk score", metric("risk_score", 3, "")),
        detail("Candidate rule", candidate_status),
        detail("Risk inputs", "tCPA and dCPA"),
    ]

    node_colors = ["#f59e0b", "#14b8a6", "#38bdf8", "#a78bfa", "#fb7185"]
    nodes = [
        ("TRACK MOTION", motion, node_colors[1], 0.125, 0.72, 0.43, 0.91),
        ("CONFLICT GEOMETRY", geometry, node_colors[2], 0.375, 0.72, 0.43, 0.91),
        ("SUPPORTING INDICATORS", indicators, node_colors[3], 0.625, 0.72, 0.43, 0.91),
        ("RULE-BASED OUTCOME", outcome, node_colors[4], 0.875, 0.72, 0.43, 0.91),
    ]
    figure = go.Figure()

    for title, details, color, center, center_y, bottom, top in nodes:
        left, right = center - 0.105, center + 0.105
        figure.add_shape(
            type="rect",
            x0=left,
            x1=right,
            y0=bottom,
            y1=top,
            line=dict(color=color, width=1.8),
            fillcolor="rgba(13,23,38,.98)",
            layer="below",
        )
        figure.add_shape(
            type="rect",
            x0=left,
            x1=right,
            y0=top - 0.03,
            y1=top,
            line=dict(width=0),
            fillcolor=color,
            layer="below",
        )
        figure.add_annotation(
            x=center,
            y=top - 0.075,
            text=f"<b>{title}</b>",
            showarrow=False,
            xanchor="center",
            yanchor="middle",
            align="center",
            font=dict(size=17, color="#ffffff", family="Inter, Arial, sans-serif"),
        )
        figure.add_annotation(
            x=center,
            y=center_y,
            text="<br>".join(details),
            showarrow=False,
            xanchor="center",
            yanchor="top",
            align="center",
            font=dict(size=12, color="#f1f5f9", family="Inter, Arial, sans-serif"),
        )
        figure.add_trace(
            go.Scatter(
                x=[center],
                y=[center_y],
                mode="markers",
                marker=dict(size=1, color="rgba(0,0,0,0)"),
                hovertemplate=(
                    f"<b>{title}</b><br>"
                    + "<br>".join(details)
                    + "<extra></extra>"
                ),
                showlegend=False,
            )
        )

    directed_edges = [
        (0.23, 0.67, 0.27, 0.67),
        (0.48, 0.67, 0.52, 0.67),
        (0.73, 0.67, 0.77, 0.67),
    ]
    for start_x, start_y, end_x, end_y in directed_edges:
        figure.add_annotation(
            x=end_x,
            y=end_y,
            ax=start_x,
            ay=start_y,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            text="",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.1,
            arrowwidth=2,
            arrowcolor="#9bb0c9",
        )
    for x, label in (
        (0.495, "Kinematic derivation"),
        (0.745, "tCPA + dCPA risk inputs"),
    ):
        figure.add_annotation(
            x=x,
            y=0.46,
            text=label,
            showarrow=False,
            align="center",
            font=dict(size=10, color="#dbe7f3"),
        )
    figure.add_annotation(
        x=0.5,
        y=0.025,
        text="Selected event-level evidence; episode diagnostic evidence may differ.",
        showarrow=False,
        align="center",
        font=dict(size=11, color="#dbe7f3"),
    )

    safe_video_name = escape(str(video_name))
    figure.update_layout(
        title=dict(
            text=(
                f"<b>{safe_video_name}</b> · Video {escape(str(video_id)[:12])} · "
                f"Event {escape(str(event.get('event_id', 'Unavailable')))} · "
                f"{escape(str(event.get('interaction', 'Unavailable')))}"
            ),
            x=0.02,
            xanchor="left",
            y=0.98,
            yanchor="top",
            font=dict(size=17, color="#ffffff", family="Inter, Arial, sans-serif"),
        ),
        height=390,
        margin=dict(l=15, r=15, t=65, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(9,19,33,.35)",
        font=dict(color="#f1f5f9", size=13),
        xaxis=dict(range=[0, 1], visible=False, fixedrange=True),
        yaxis=dict(range=[0, 1], visible=False, fixedrange=True),
        hoverlabel=dict(
            bgcolor="#111827",
            bordercolor="#475569",
            font=dict(color="#f8fafc", size=14, family="Inter, Arial, sans-serif"),
        ),
        hovermode="closest",
    )
    return figure


def _risk_component_figure(event: dict) -> go.Figure:
    time_component = event.get("risk_time_component")
    distance_component = event.get("risk_distance_component")
    time_contribution = 0.5 * time_component if time_component is not None else None
    distance_contribution = 0.5 * distance_component if distance_component is not None else None

    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            y=["Time-related contribution", "Separation-related contribution"],
            x=[time_contribution, distance_contribution],
            orientation="h",
            marker=dict(
                color=["#a78bfa", "#22d3ee"],
                line=dict(color="rgba(255,255,255,.45)", width=1),
            ),
            text=[
                f"Time score {time_component:.2f} · contribution {time_contribution:.2f}"
                if time_component is not None
                else "Unavailable",
                f"Separation score {distance_component:.2f} · contribution {distance_contribution:.2f}"
                if distance_component is not None
                else "Unavailable",
            ],
            textposition="outside",
            textfont=dict(color="#f8fafc", size=13, family="Inter, Arial, sans-serif"),
            cliponaxis=False,
            hovertemplate="%{y}<br>Weighted contribution: %{x:.3f}<extra></extra>",
        )
    )
    figure.update_layout(
        title=dict(text="Measured inputs to the rule-based risk score", font=dict(color="#f8fafc", size=17)),
        height=250,
        margin=dict(l=12, r=68, t=58, b=42),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(9,19,33,.55)",
        font=dict(color="#f1f5f9", size=13),
        xaxis=dict(
            range=[0, 0.62],
            title=dict(text="Contribution to R", font=dict(color="#e2e8f0", size=13)),
            tickfont=dict(color="#e2e8f0", size=13),
            gridcolor="rgba(148,163,184,.22)",
        ),
        yaxis=dict(autorange="reversed", tickfont=dict(color="#f8fafc", size=13)),
        showlegend=False,
        hoverlabel=dict(bgcolor="#111827", font=dict(color="#f8fafc", size=13)),
    )
    return figure


def _event_evidence_table(event: dict) -> str:
    speed_unit = escape(str(event.get("speed_unit") or "Unavailable"))

    def value(field: str, precision: int = 2, unit: str = "") -> str:
        metric = event.get(field)
        if metric is None:
            return "Unavailable"
        return escape(f"{metric:.{precision}f}{unit}")

    candidate = _candidate_rule_status(event)
    rows = [
        ["Video timestamp", escape(f"{event.get('time', 'Unavailable')} s")],
        ["Pedestrian track ID", escape(str(event.get("pedestrian_track_id", "Unavailable")))],
        ["Vehicle track ID", escape(str(event.get("vehicle_track_id", "Unavailable")))],
        ["Pedestrian estimated speed", value("pedestrian_speed", 1, f" {speed_unit}")],
        ["Vehicle estimated speed", value("vehicle_speed", 1, f" {speed_unit}")],
        ["Relative motion", escape(str(event.get("relative_motion") or "Unavailable"))],
        ["Relative closing speed", value("closing_rate", 1, f" {speed_unit}")],
        ["Closest separation (dCPA)", value("d_cpa", 1, f" {event.get('distance_unit', 'px')}")],
        ["Time to closest approach (tCPA)", value("t_cpa", 2, " s")],
        ["Time to collision (TTC)", value("ttc", 2, " s")],
        ["Post-encroachment time (PET)", value("pet", 3, " s")],
        ["Risk score", value("risk_score", 2)],
        ["Risk category", escape(str(event.get("risk_level") or "Unavailable"))],
        ["Meets near-miss candidate rule", candidate],
    ]
    return html_table(["Selected interaction evidence", "Video-derived value"], rows)


def _candidate_rule_status(event: dict) -> str:
    if any(event.get(field) is None for field in ("t_cpa", "d_cpa", "closing_rate")):
        return "Unavailable · required CPA metrics are missing"
    return "Yes" if qualifies_near_miss(event) else "No"


def _episode_label(ordinal: int, episode: dict) -> str:
    start_frame = episode.get("start_frame")
    end_frame = episode.get("end_frame")
    if start_frame is not None and end_frame is not None:
        bounds = f"Frames {start_frame}–{end_frame}"
    elif start_frame is not None:
        bounds = f"From frame {start_frame}"
    else:
        bounds = "Frame range unavailable"
    lifecycle = str(episode.get("completion_state") or "Unknown").replace("_", " ").title()
    return f"Episode {ordinal} · {bounds} · {lifecycle}"


def _select_episode(
    video_id: str | None,
    event_id: str | None,
    event: dict | None,
) -> dict | None:
    """Select an episode with a readable label while retaining its persisted ID."""
    if not video_id or not event_id or not isinstance(event, dict):
        set_active_episode(None)
        return None
    try:
        pedestrian_id = int(event["pedestrian_track_id"])
        vehicle_id = int(event["vehicle_track_id"])
        pair_id = event.get("interaction_id") or make_interaction_id(
            video_id, pedestrian_id, vehicle_id
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        set_active_episode(None)
        st.info("This legacy interaction has no track-pair identity for episode lookup.")
        return None

    selection_hash = hashlib.sha1(f"{video_id}|{pair_id}".encode("utf-8")).hexdigest()[:12]
    widget_key = f"selected_episode_{selection_hash}"
    persisted_episodes = list_episodes_for_interaction(video_id, str(pair_id))
    if not persisted_episodes:
        set_active_episode(None)
        st.session_state.pop(widget_key, None)
        st.info(
            "No saved episode is linked to this interaction. Event-level measurements "
            "are still available, but episode-based causal diagnostics cannot be displayed."
        )
        return None

    episodes = matching_episodes_for_event(
        event,
        persisted_episodes,
        interaction_id=str(pair_id),
    )
    if not episodes:
        set_active_episode(None)
        st.session_state.pop(widget_key, None)
        st.info(
            "No persisted episode covers this event's closest-approach frame. "
            "Event-level evidence remains selected; episode diagnostics are unavailable."
        )
        return None

    ordinals = {
        str(row["episode_id"]): ordinal
        for ordinal, row in enumerate(persisted_episodes, start=1)
    }
    options = {
        _episode_label(ordinals[str(row["episode_id"])], row): str(row["episode_id"])
        for row in episodes
    }
    episodes_by_id = {str(row["episode_id"]): row for row in episodes}
    active_episode_id = get_active_episode()
    if active_episode_id not in episodes_by_id:
        active_episode_id = (
            str(episodes[0]["episode_id"]) if len(episodes) == 1 else None
        )
        set_active_episode(active_episode_id)
    placeholder = "Choose matching episode"
    active_label = (
        next(
            label for label, episode_id in options.items()
            if episode_id == active_episode_id
        )
        if active_episode_id is not None
        else placeholder
    )
    option_labels = list(options)
    if len(episodes) > 1:
        option_labels.insert(0, placeholder)
    if st.session_state.get(widget_key) != active_label:
        st.session_state[widget_key] = active_label

    def update_active_episode():
        selected = st.session_state.get(widget_key)
        set_active_episode(options.get(selected))

    selected_label = st.selectbox(
        "Select episode",
        option_labels,
        key=widget_key,
        on_change=update_active_episode,
        help="The same episode selection is used on Causal Analysis and Counterfactual Analysis.",
    )
    selected_id = options.get(selected_label)
    set_active_episode(selected_id)
    if selected_id is None:
        st.info("More than one episode covers this event frame. Select the matching episode to view its diagnostics.")
        return None
    return episodes_by_id[selected_id]


def _load_episode_diagnostic(episode: dict | None) -> dict:
    if episode is None:
        return {
            "status": "UNAVAILABLE",
            "message": "Select a persisted episode to view its causal diagnostic.",
            "job": None,
            "result": None,
        }
    if episode.get("snapshot_id") is None:
        return {
            "status": "UNAVAILABLE",
            "message": "No diagnostic snapshot is available for this episode.",
            "job": None,
            "result": None,
        }
    if episode.get("completion_state") != "COMPLETE":
        return {
            "status": "UNAVAILABLE",
            "message": "This episode is not complete; a diagnostic result is not available.",
            "job": None,
            "result": None,
        }

    if episode.get("source_analysis_version") != SUPPORTED_SOURCE_ANALYSIS_VERSION:
        return {
            "status": "UNAVAILABLE",
            "message": "This episode uses an older or incompatible analysis version. Reanalyse the video to generate current diagnostics.",
            "job": None,
            "result": None,
        }

    bundle = get_episode_diagnostic_bundle(
        episode["snapshot_id"],
        diagnostic_version=DEFAULT_DIAGNOSTIC_VERSION,
        model_version=MODEL_VERSION,
    )
    job = bundle["job"]
    if job is None:
        return {
            "status": "PENDING",
            "message": "No diagnostic job is recorded yet. The independent worker discovers eligible episodes.",
            "job": None,
            "result": None,
        }

    status = str(job.get("status") or "UNKNOWN").upper()
    if status in {"PENDING", "QUEUED", "AWAITING"}:
        return {
            "status": "PENDING",
            "message": "The episode diagnostic is queued and waiting for the worker.",
            "job": job,
            "result": None,
        }
    if status == "RUNNING":
        return {
            "status": "RUNNING",
            "message": "The episode diagnostic is currently being calculated.",
            "job": job,
            "result": None,
        }
    if status == "FAILED":
        return {
            "status": "FAILED",
            "message": _safe_job_error(job.get("error_message")),
            "job": job,
            "result": None,
        }
    if status != "COMPLETE":
        return {
            "status": status,
            "message": "The diagnostic status is not recognized; no result is displayed.",
            "job": job,
            "result": None,
        }
    if job.get("job_id") is None:
        return {
            "status": "UNAVAILABLE",
            "message": "The completed diagnostic job has no result identifier.",
            "job": job,
            "result": None,
        }

    persisted = bundle["result"]
    result = persisted.get("result_data") if isinstance(persisted, dict) else None
    if not isinstance(result, dict) or not result:
        return {
            "status": "UNAVAILABLE",
            "message": "The job is marked complete, but no persisted diagnostic result was found.",
            "job": job,
            "result": None,
        }
    if result.get("model_version") != MODEL_VERSION:
        return {
            "status": "UNAVAILABLE",
            "message": "The saved diagnostic model version is incompatible.",
            "job": job,
            "result": None,
        }

    return {
        "status": "COMPLETE",
        "message": causal_reason_statement(result),
        "job": job,
        "result": result,
    }


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _baseline_metrics(result: dict | None) -> dict:
    """Return persisted baseline measurements from an episode diagnostic."""

    if not isinstance(result, dict):
        return {}

    derived = result.get("derived_factors")
    if not isinstance(derived, dict):
        return {}

    baseline = derived.get("baseline_metrics")
    if not isinstance(baseline, dict):
        return {}

    return baseline

def _metric_text(value: object, precision: int, unit: str) -> str:
    number = _finite_number(value)
    return f"{number:.{precision}f}{unit}" if number is not None else "Unavailable"








def _render_selected_interaction(
    event: dict,
    diagnostic: dict,
) -> None:
    diagnostic_result = diagnostic.get("result")
    baseline = _baseline_metrics(diagnostic_result)
    event_risk_score = _metric_text(event.get("risk_score"), 3, "")
    episode_risk_score = _metric_text(baseline.get("risk_score"), 3, "")
    event_risk_level = str(event.get("risk_level") or "Unavailable")
    episode_risk_level = str(baseline.get("risk_level") or "Unavailable")
    timestamp = event.get("time", "Unavailable")

    st.caption(
        "These are separately persisted rule-based scores; each classification belongs only to its own score."
    )



def _render_causal_reasoning(
    diagnostic: dict,
    episode: dict | None,
    event: dict,
) -> None:
    result = diagnostic.get("result")
    status = str(diagnostic.get("status") or "UNAVAILABLE").upper()
    baseline = _baseline_metrics(result) if isinstance(result, dict) else {}

    dcpa = _finite_number(baseline.get("d_cpa_px")) if baseline else _finite_number(event.get("d_cpa"))
    tcpa = _finite_number(baseline.get("t_cpa_seconds")) if baseline else _finite_number(event.get("t_cpa"))
    ttc = _finite_number(baseline.get("ttc_seconds")) if baseline else _finite_number(event.get("ttc"))
    closing = _finite_number(event.get("closing_rate"))
    factors = result.get("contributing_factors", []) if isinstance(result, dict) else []
    factor_names = {item.get("factor") for item in factors if isinstance(item, dict)}

    st.markdown('<div class="cg-section-kicker">Selected interaction</div>', unsafe_allow_html=True)
    st.markdown("## What does this event tell us?")

    if dcpa is not None and tcpa is not None:
        summary = (
            f"The pedestrian and vehicle are projected to pass within "
            f"<b>{dcpa:.1f} pixels</b> of each other in <b>{tcpa:.2f} seconds</b>."
        )
    else:
        summary = "The available tracks do not provide enough information to estimate the closest approach."
    if closing is not None and closing > 0:
        summary += " Their measured movement indicates that the gap is closing."

    st.markdown(
        f'<div class="cg-panel"><h3>Interaction summary</h3><p>{summary}</p></div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Key measurements")
    cols = st.columns(3, gap="medium")
    cols[0].metric("Time to collision · TTC", _metric_text(ttc, 2, " s"))
    cols[1].metric("Time to closest approach", _metric_text(tcpa, 2, " s"))
    cols[2].metric("Closest projected separation", _metric_text(dcpa, 1, " px"))

    st.markdown("### Why was it flagged?")
    if not isinstance(result, dict):
        st.caption("Event-level indicators from the selected interaction")

    # Build the explanation from the currently selected event's measurements.
    # When a persisted episode diagnostic exists, its baseline measurements are
    # used above; otherwise the selected event's own values are used.
    explanations = []

    if dcpa is not None:
        if dcpa <= CPA_MAX_DISTANCE_PX:
            explanations.append(
                f"The projected closest separation is {dcpa:.1f} px, "
                f"within the system's {CPA_MAX_DISTANCE_PX:.0f} px near-miss distance threshold."
            )
        else:
            explanations.append(
                f"The projected closest separation is {dcpa:.1f} px, "
                f"above the system's {CPA_MAX_DISTANCE_PX:.0f} px distance threshold."
            )

    if ttc is not None:
        if ttc <= TTC_MAX_SECONDS:
            explanations.append(
                f"The estimated time to collision is {ttc:.2f} s, "
                f"within the system's {TTC_MAX_SECONDS:.1f} s time threshold."
            )
        else:
            explanations.append(
                f"The estimated time to collision is {ttc:.2f} s, "
                f"above the system's {TTC_MAX_SECONDS:.1f} s short-time threshold."
            )

    if closing is not None:
        if closing > 0:
            explanations.append(
                f"The positive closing rate ({closing:.1f} px/s) indicates that "
                "the distance between the pedestrian and vehicle is decreasing."
            )
        elif closing < 0:
            explanations.append(
                f"The negative closing rate ({closing:.1f} px/s) indicates that "
                "the pedestrian and vehicle are moving apart."
            )
        else:
            explanations.append(
                "The measured closing rate is approximately zero, indicating no "
                "meaningful change in their separation at that measurement."
            )

    if explanations:
        for explanation in explanations:
            st.markdown(f"- {explanation}")
    else:
        st.write(
            "The selected event does not contain enough valid measurements "
            "to explain why it was flagged."
        )


def _render_key_evidence(
    event: dict,
    result: dict | None,
) -> None:
    baseline = _baseline_metrics(result)
    derived = result.get("derived_factors", {}) if isinstance(result, dict) else {}

    def event_or_episode(event_key: str, episode_key: str):
        value = _finite_number(event.get(event_key))
        if value is not None:
            return value

        value = _finite_number(baseline.get(episode_key))
        if value is not None:
            return value

        return None

    closing_rate = event_or_episode(
        "closing_rate", "closing_rate_px_per_second"
    )

    if closing_rate is None and isinstance(derived, dict):
        closing_rate = _finite_number(
            derived.get("closing_rate_px_per_second")
        )

    metric_specs = (
        ("Estimated time to collision (TTC)",
         event_or_episode("ttc", "ttc_seconds"), 2, " s"),

        ("Estimated time to closest approach (tCPA)",
         event_or_episode("t_cpa", "t_cpa_seconds"), 2, " s"),

        ("Projected closest separation (dCPA)",
         event_or_episode("d_cpa", "d_cpa_px"), 1, " px"),

        ("Relative closing rate", closing_rate, 1, " px/s"),
    )

    st.markdown("## Key supporting evidence")

    for row_start in (0, 2):
        columns = st.columns(2, gap="medium")
        for column, (label, value, precision, unit) in zip(
            columns, metric_specs[row_start:row_start + 2]
        ):
            with column:
                st.metric(label, _metric_text(value, precision, unit))

    st.caption(
        "Event-level values are preferred; episode diagnostic values "
        "are used only when event-level values are unavailable. "
        "Image-plane estimates; risk score is not a collision probability."
    )


@measure_page("page.causal_analysis")
def render() -> None:
    begin_page_request()
    _render_causal_page_style()
    page_header(
        "Causal Analysis",
        "See what happened, why it was flagged, and how the system reached its assessment.",
    )
    video_id = get_active_video()
    selected_video = get_video_for_request(video_id)

    event_column, episode_column = st.columns([1.35, 1], gap="medium")
    with event_column:
        event_id, event = event_selector("causal_analysis")
    with episode_column:
        episode = _select_episode(video_id, event_id, event)

    if not event:
        return

    diagnostic = _load_episode_diagnostic(episode)
    _render_causal_reasoning(diagnostic, episode, event)

    st.markdown("---")
    st.markdown("## Proposed causal structure")
    with st.container(border=True):
        st.plotly_chart(
            _proposed_scm_figure(
                event,
                selected_video.get("original_name", "Selected video") if selected_video else "Selected video",
                video_id or "Unavailable",
            ),
            width="stretch",
            config={"displayModeBar": False},
        )
        st.caption(
            "This is a proposed causal structure based on observed movements and stated assumptions; "
            "the diagram does not prove causal effects."
        )
        st.markdown(
            """
            <div class="cg-causal-legend">
              <span><i style="background:#14b8a6"></i>Observed track motion</span>
              <span><i style="background:#38bdf8"></i>Derived geometry</span>
              <span><i style="background:#a78bfa"></i>Calculated indicators</span>
              <span><i style="background:#fb7185"></i>Rule-based outcome</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

if __name__ == "__main__":
    render()
