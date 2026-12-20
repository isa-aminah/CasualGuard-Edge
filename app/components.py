"""Reusable video-event, media, and presentation helpers."""

from __future__ import annotations

import hashlib
import math
from html import escape

import plotly.graph_objects as go
import streamlit as st

from app.interaction_identity import interaction_id as make_interaction_id
from app.request_cache import get_video_for_request


def event_label(event_id: str, event: dict) -> str:
    return f"{event_id} — {event['interaction']} ({event['time']}s)"


def _event_interaction_id(video_id: str | None, event: dict) -> str | None:
    value = event.get("interaction_id")
    if value:
        return str(value)
    if not video_id:
        return None
    try:
        return make_interaction_id(
            video_id,
            int(event["pedestrian_track_id"]),
            int(event["vehicle_track_id"]),
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def event_selector(page_id: str = "shared") -> tuple[str | None, dict | None]:
    """Display events from the selected video's saved analysis."""
    from active_video import (
        event_selector_widget_key,
        get_active_event,
        get_active_video,
        set_active_event,
    )
    from app.video_processing import ANALYSIS_VERSION, MODEL_WEIGHTS
    from video_library import analysis_is_current

    video_id = get_active_video()
    video = get_video_for_request(video_id)
    analysis = video.get("analysis") if video else None
    if (
        analysis
        and analysis.get("analysis_version") != ANALYSIS_VERSION
        and analysis.get("model_name") == MODEL_WEIGHTS
    ):
        st.warning("Reanalyze this video to update its CPA metrics and estimated PET.")
    analysis = (
        video.get("analysis")
        if video and analysis_is_current(video, MODEL_WEIGHTS)
        else None
    )
    events = (
        {event["event_id"]: event for event in analysis["events"]}
        if analysis
        else {}
    )
    if not events:
        set_active_event(None)
        if video and video.get("analysis"):
            st.warning("This video has outdated analysis. Rerun YOLO + ByteTrack to refresh its events.")
        elif video:
            st.info("This saved video has no analyzed pedestrian-vehicle interactions yet. Run video analysis first.")
        else:
            st.info("Upload and analyze a video to generate interaction events.")
        return None, None

    options = list(events)
    current = get_active_event()
    widget_key = event_selector_widget_key(video_id, page_id)
    widget_event = st.session_state.get(widget_key)
    if current in events:
        selected_default = current
    elif widget_event in events:
        selected_default = widget_event
    else:
        selected_default = max(
            events,
            key=lambda event_id: (
                isinstance(events[event_id].get("risk_score"), (int, float)),
                events[event_id].get("risk_score")
                if isinstance(events[event_id].get("risk_score"), (int, float))
                else float("-inf"),
            ),
        )
    if widget_event != selected_default:
        st.session_state[widget_key] = selected_default

    def update_active_event() -> None:
        selected = st.session_state.get(widget_key)
        if selected in events:
            set_active_event(
                selected,
                _event_interaction_id(video_id, events[selected]),
            )

    selected_id = st.selectbox(
        "Select Event",
        options,
        format_func=lambda value: event_label(value, events[value]),
        key=widget_key,
        on_change=update_active_event,
    )
    set_active_event(
        selected_id,
        _event_interaction_id(video_id, events[selected_id]),
    )
    return selected_id, events[selected_id]


def episode_selector(
    video_id: str | None,
    event_id: str | None,
    event: dict | None,
) -> dict | None:
    """Select a persisted episode while sharing its ID across analysis pages."""
    from active_video import get_active_episode, set_active_episode
    from app.episode_assessments import matching_episodes_for_event
    from app.interaction_identity import interaction_id as make_interaction_id
    from video_library import list_episodes_for_interaction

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

    selection_hash = hashlib.sha1(
        f"{video_id}|{pair_id}".encode("utf-8")
    ).hexdigest()[:12]
    widget_key = f"selected_episode_{selection_hash}"
    persisted_episodes = list_episodes_for_interaction(video_id, str(pair_id))
    if not persisted_episodes:
        set_active_episode(None)
        st.session_state.pop(widget_key, None)
        st.info(
            "No persisted episode is associated with this interaction. Legacy pair-level "
            "events remain available above; episode diagnostics require a saved episode."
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
            "Episode diagnostics are unavailable for this event."
        )
        return None

    episode_map = {str(row["episode_id"]): row for row in episodes}
    ordinals = {
        str(row["episode_id"]): ordinal
        for ordinal, row in enumerate(persisted_episodes, start=1)
    }
    active_episode_id = get_active_episode()
    if active_episode_id not in episode_map:
        active_episode_id = (
            str(episodes[0]["episode_id"]) if len(episodes) == 1 else None
        )
        set_active_episode(active_episode_id)
    labels = {}
    for episode_id, row in episode_map.items():
        lifecycle = row.get("completion_state") or "UNKNOWN"
        start_frame = row.get("start_frame", "?")
        end_frame = row.get("end_frame")
        bounds = f"frames {start_frame}–{end_frame}" if end_frame is not None else f"from frame {start_frame}"
        labels[
            f"Episode {ordinals[episode_id]} · {bounds} · {lifecycle}"
        ] = episode_id
    placeholder = "Choose matching episode"
    option_labels = list(labels)
    if len(episodes) > 1:
        option_labels.insert(0, placeholder)
    active_label = next(
        (
            label for label, identifier in labels.items()
            if identifier == active_episode_id
        ),
        placeholder,
    )
    if st.session_state.get(widget_key) != active_label:
        st.session_state[widget_key] = active_label

    def update_active_episode() -> None:
        set_active_episode(labels.get(st.session_state.get(widget_key)))

    selected_label = st.selectbox(
        "Select near-miss episode",
        option_labels,
        key=widget_key,
        on_change=update_active_episode,
        help="The same episode selection is used on Causal Analysis and Counterfactual Analysis.",
    )
    selected_id = labels.get(selected_label)
    set_active_episode(selected_id)
    if selected_id is None:
        st.info(
            "More than one episode covers this event frame. Select the matching "
            "episode to view its diagnostics."
        )
        return None
    return episode_map[selected_id]


def episode_assessment_explorer(video_id: str | None) -> None:
    """Render persisted episode assessments separately from pair-level events."""
    from active_video import get_active_episode, set_active_episode
    from video_library import list_episode_assessment_explorer

    st.markdown("### Episode Final Assessments")
    st.caption(
        "Live Path A warnings are provisional observations shown during processing. "
        "This section shows final assessments persisted after trajectory analysis."
    )
    if not video_id:
        st.info("Select a saved video to browse its episode assessments.")
        return

    episodes = list_episode_assessment_explorer(video_id)
    if not episodes:
        set_active_episode(None)
        st.info(
            "No persisted episodes are available for this video. Pair-level events "
            "remain available in the Interaction Event Explorer above."
        )
        return

    episode_map = {str(row["episode_id"]): row for row in episodes}
    active_episode_id = get_active_episode()
    if active_episode_id not in episode_map:
        if active_episode_id is not None:
            set_active_episode(None)
        active_episode_id = None

    widget_key = f"event_explorer_episode_assessment_{video_id}"
    if active_episode_id is None and widget_key in st.session_state:
        del st.session_state[widget_key]
    labels = {None: "Choose an episode"}
    for episode_id, row in episode_map.items():
        end_frame = row.get("end_frame")
        frame_range = (
            f"frames {row.get('start_frame', '?')}–{end_frame}"
            if end_frame is not None
            else f"from frame {row.get('start_frame', '?')}"
        )
        status = row.get("assessment_status") or "NO ASSESSMENT"
        labels[episode_id] = f"{episode_id} · {frame_range} · {status}"
    options = [None, *episode_map]
    selected_episode_id = st.selectbox(
        "Select an episode assessment",
        options=options,
        index=(options.index(active_episode_id) if active_episode_id in options else 0),
        format_func=lambda episode_id: labels[episode_id],
        key=widget_key,
        help="Episode selection is shared with Causal Analysis and Counterfactual Analysis.",
    )
    set_active_episode(selected_episode_id)
    if selected_episode_id is None:
        return

    selected = episode_map[selected_episode_id]
    status = selected.get("assessment_status")
    with st.container(border=True):
        if not status:
            st.markdown("**No final assessment saved for this episode**")
            st.caption(
                "The episode lifecycle is persisted, but no final assessment is available. "
                "This can occur for legacy or previously unassessed analyses."
            )
        else:
            st.markdown(f"**Final episode assessment · {status}**")

        st.caption(f"Interaction ID: {selected.get('interaction_id', 'Unavailable')}")
        st.caption(f"Episode ID: {selected.get('episode_id', 'Unavailable')}")
        start = selected.get("start_frame", "?")
        end = selected.get("end_frame")
        st.write(f"Episode frames: {start}–{end if end is not None else 'open'}")

        metrics = selected.get("metrics") or {}
        metric_specs = (
            ("t_cpa", "tCPA", "s"),
            ("ttc", "TTC", "s"),
            ("d_cpa", "dCPA", "px"),
            ("closing_rate", "Closing rate", "px/s"),
            ("risk_score", "Risk score", ""),
        )
        visible_metrics = []
        for key, label, unit in metric_specs:
            value = metrics.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                visible_metrics.append((label, f"{value:.3f}{' ' + unit if unit else ''}"))
        if visible_metrics:
            metric_columns = st.columns(min(4, len(visible_metrics)))
            for index, (label, value) in enumerate(visible_metrics):
                metric_columns[index % len(metric_columns)].metric(label, value)
        elif status:
            st.caption("No risk metrics are available for this assessment.")

        role_evidence = selected.get("role_provenance") or {}
        if role_evidence:
            st.markdown("**Role provenance**")
            for role_name, evidence in role_evidence.items():
                if not isinstance(evidence, dict):
                    continue
                role_label = role_name.replace("_track", "").replace("_", " ").title()
                provenance = evidence.get("provenance") or []
                conflicts = evidence.get("conflict_reasons") or []
                st.write(
                    f"{role_label}: {evidence.get('role', 'uncertain')} "
                    f"(detector: {evidence.get('detector_role', 'unknown')}; "
                    f"classifier: {evidence.get('classifier_role') or 'unavailable'})"
                )
                if provenance:
                    st.caption("Evidence: " + ", ".join(map(str, provenance)))
                if conflicts:
                    st.caption("Role conflict: " + ", ".join(map(str, conflicts)))

        explanation = selected.get("explanation") or {}
        if explanation:
            st.markdown("**Assessment explanation**")
            if explanation.get("reason"):
                st.write(str(explanation["reason"]).replace("_", " ").capitalize())
            if explanation.get("qualification_policy"):
                st.caption(f"Policy: {explanation['qualification_policy']}")
            if explanation.get("episode_observation_count") is not None:
                st.caption(
                    "Synchronized in-episode observations: "
                    f"{explanation['episode_observation_count']}"
                )


def status_badge(level: str) -> str:
    level_class = {
        "high": "high",
        "medium": "medium",
        "low": "low",
        "online": "online",
        "connected": "online",
        "sent": "online",
        "not sent": "high",
        "not configured": "medium",
        "no projected cpa": "medium",
    }.get(level.lower(), "low")
    return f"<span class='cg-status {level_class}'>{escape(level)}</span>"


def html_table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{escape(header)}</th>" for header in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<div class='cg-table-wrap'><table class='cg-table'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def metric_table(event: dict, include_location: bool = False) -> str:
    if not event.get("calibrated", True):
        distance_label = "dCPA (px)"
        pedestrian_speed_label = "Pedestrian speed (px/s)"
        vehicle_speed_label = "Vehicle speed (px/s)"
        distance = f"{event['distance']:.1f}"
        pedestrian_speed = f"{event['pedestrian_speed']:.1f}"
        vehicle_speed = f"{event['vehicle_speed']:.1f}"
        ttc = f"{event['ttc']:.2f} s" if event["ttc"] is not None else "N/A"
        pet = (
            f"{event['pet']:.3f} s"
            if event.get("pet") is not None
            else "N/A — vehicle did not enter estimated conflict zone"
        )
        coverage_warning = (
            "<br><b>Warning:</b> Limited observation window; "
            "interpret predicted risk with caution."
            if event.get("trajectory_coverage_warning", False)
            else ""
        )
    else:
        distance_label = "Distance (m)"
        pedestrian_speed_label = "Pedestrian Speed (m/s)"
        vehicle_speed_label = "Vehicle Speed (km/h)"
        distance = f"{event['distance']:.1f}"
        pedestrian_speed = f"{event['pedestrian_speed']:.1f}"
        vehicle_speed = f"{event['vehicle_speed']:.0f}"
        ttc = f"{event['ttc']:.1f}"
        pet = f"{event['pet']:.3f} s" if event.get("pet") is not None else "N/A (zone crossing unavailable)"
    rows = [
        ("Time", event["time"]),
        (distance_label, distance),
        ("Relative Motion", event["relative_motion"]),
        ("tCPA (s)", f"{event['t_cpa']:.2f}"),
        ("Image-plane TTC" if not event.get("calibrated", True) else "TTC", ttc),
        ("PET", pet + coverage_warning),
        (pedestrian_speed_label, pedestrian_speed),
        (vehicle_speed_label, vehicle_speed),
        (
            "Closing speed (px/s)" if not event.get("calibrated", True) else "Closing speed (m/s)",
            f"{event['closing_rate']:.1f}",
        ),
        ("Risk Score", f"{event['risk_score']:.2f}"),
        ("RT (time risk)", f"{event['risk_time_component']:.2f}"),
        ("RD (distance risk)", f"{event['risk_distance_component']:.2f}"),
        ("Risk Level", status_badge(event["risk_level"])),
    ]
    if include_location:
        rows.insert(1, ("Location", event["location"]))
    table = html_table(["Parameter", "Value"], [[escape(key), value] for key, value in rows])
    if not event.get("calibrated", True):
        table += (
            "<p class='cg-foot'>PET uses the signed time gap between the two track centers' "
            "occupancy of an estimated CPA-centered zone. It is an image-plane estimate; "
            "N/A means both tracks did not provide one unambiguous crossing.</p>"
        )
    return table


def traffic_scene_svg(timestamp: float = 12.4, show_red: bool = True, show_vehicle: bool = True) -> str:
    """Return a self-contained illustrative frame until a real video is connected."""
    red = "#ef4444" if show_red else "transparent"
    vehicle = "#10b981" if show_vehicle else "transparent"
    phase = max(0.0, min(timestamp / 24.0, 1.0))
    px = 280 + phase * 135
    return f"""
    <svg viewBox="0 0 1000 520" role="img" aria-label="Illustrative monitored crosswalk frame" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="sky" x2="0" y2="1"><stop stop-color="#18374c"/><stop offset="1" stop-color="#45624e"/></linearGradient>
        <linearGradient id="road" x2="0" y2="1"><stop stop-color="#283644"/><stop offset="1" stop-color="#151c25"/></linearGradient>
      </defs>
      <rect width="1000" height="520" fill="url(#sky)"/>
      <path d="M0 0h160v270H0M840 0h160v270H840" fill="#162b35"/>
      <g fill="#263b46"><path d="M22 35h30v65H22zm65-10h44v76H87zm766 7h45v80h-45zm65-13h34v92h-34z"/></g>
      <g fill="#48604c"><circle cx="205" cy="80" r="65"/><circle cx="310" cy="55" r="52"/><circle cx="735" cy="68" r="68"/><circle cx="825" cy="52" r="55"/></g>
      <path d="M0 258h1000v262H0z" fill="url(#road)"/>
      <path d="M0 305h1000M0 445h1000" stroke="#aab5b7" stroke-width="4" opacity=".3"/>
      <g fill="#d9e1df" opacity=".88">
        <path d="M90 360h86v26H90zm105 0h86v26h-86zm105 0h86v26h-86zm105 0h86v26h-86zm105 0h86v26h-86zm105 0h86v26h-86zm105 0h86v26h-86z"/>
        <path d="M90 405h86v20H90zm105 0h86v20h-86zm105 0h86v20h-86zm105 0h86v20h-86zm105 0h86v20h-86zm105 0h86v20h-86zm105 0h86v20h-86z"/>
      </g>
      <path d="M{px:.0f} 360 Q560 315 710 280" fill="none" stroke="{red}" stroke-width="7" stroke-dasharray="14 10"/>
      <path d="M700 295 Q780 252 865 270" fill="none" stroke="{vehicle}" stroke-width="7" stroke-dasharray="14 10"/>
      <g fill="{red}"><circle cx="{px:.0f}" cy="360" r="9"/><circle cx="475" cy="335" r="8"/><circle cx="585" cy="310" r="8"/></g>
      <g>
        <circle cx="{px:.0f}" cy="280" r="19" fill="#1f2937"/><path d="M{px:.0f} 300l-17 50h34z" fill="#2563eb"/><path d="M{px-7:.0f} 346l-14 32m27-32 14 32" stroke="#d4b99c" stroke-width="10" stroke-linecap="round"/>
        <rect x="{px-38:.0f}" y="251" width="76" height="142" rx="4" fill="none" stroke="{red}" stroke-width="5"/>
        <rect x="{px-38:.0f}" y="225" width="76" height="28" rx="4" fill="{red}"/><text x="{px:.0f}" y="245" text-anchor="middle" fill="white" font-size="18" font-weight="700">P01</text>
      </g>
      <g transform="translate(735 235)">
        <rect x="0" y="25" width="165" height="74" rx="22" fill="#18232b" stroke="{vehicle}" stroke-width="5"/>
        <path d="M25 25l20-34h67l28 34" fill="#294354" stroke="{vehicle}" stroke-width="4"/>
        <circle cx="38" cy="101" r="15" fill="#080d12" stroke="#91a4b8" stroke-width="5"/><circle cx="130" cy="101" r="15" fill="#080d12" stroke="#91a4b8" stroke-width="5"/>
        <rect x="0" y="-5" width="165" height="134" fill="none" stroke="{vehicle}" stroke-width="5"/>
        <rect x="0" y="-31" width="68" height="28" rx="4" fill="{vehicle}"/><text x="34" y="-11" text-anchor="middle" fill="white" font-size="18" font-weight="700">V02</text>
      </g>
      <rect x="18" y="18" width="186" height="34" rx="8" fill="#07111c" opacity=".78"/>
      <circle cx="37" cy="35" r="6" fill="#34d399"/><text x="52" y="41" fill="#e5edf5" font-size="16" font-family="sans-serif">LIVE · CROSSWALK 1</text>
    </svg>
    """


def scene(timestamp: float = 12.4, show_red: bool = True, show_vehicle: bool = True) -> None:
    st.markdown(
        f"<div style='border:1px solid rgba(148,163,184,.2);border-radius:11px;overflow:hidden;background:#101923'>{traffic_scene_svg(timestamp, show_red, show_vehicle)}</div>",
        unsafe_allow_html=True,
    )


def show_actual_video(video: dict) -> None:
    """Display the uploaded video and only show a current playable detection output."""
    from app.video_processing import MODEL_WEIGHTS
    from video_library import analysis_is_current, processed_path, source_path
    from app.performance import file_size_bytes, measure_call

    original_path = source_path(video)
    annotated_path = processed_path(video)
    current_analysis = analysis_is_current(video, MODEL_WEIGHTS)
    original_col, tracked_col = st.columns(2, gap="medium")
    with original_col:
        st.markdown("<div class='cg-title'>Original video</div>", unsafe_allow_html=True)
        if original_path.is_file():
            playback_path = (
                original_path.parent.parent
                / "playback"
                / f"{original_path.stem}_h264.mp4"
            )
            if playback_path.is_file():
                measure_call(
                    "media.original_video",
                    lambda: st.video(str(playback_path)),
                    payload_size_bytes=file_size_bytes(playback_path),
                )
            else:
                measure_call(
                    "media.original_video",
                    lambda: st.video(str(original_path)),
                    payload_size_bytes=file_size_bytes(original_path),
                )
        else:
            st.error("The uploaded video is missing from server storage.")
    with tracked_col:
        st.markdown(
            f"<div class='cg-title'>{MODEL_WEIGHTS} + ByteTrack bounding boxes</div>",
            unsafe_allow_html=True,
        )
        if current_analysis and annotated_path:
            measure_call(
                "media.tracked_video",
                lambda: st.video(str(annotated_path)),
                payload_size_bytes=file_size_bytes(annotated_path),
            )
        elif video.get("analysis"):
            st.warning("The saved output is outdated or not browser-compatible. Rerun YOLO + ByteTrack.")
        else:
            st.info("Run YOLO + ByteTrack to generate and save the bounding-box video.")


def trajectory_figure(speed: float = 30.0, brake_delay: float = 0.0, crossing_shift: float = 0.0) -> go.Figure:
    """Create the two-dimensional pedestrian/vehicle paths for a scenario."""
    fig = go.Figure()
    pedestrian_y = [0, 5, 10, 15, 20, 25]
    pedestrian_x = [11 + crossing_shift] * len(pedestrian_y)
    vehicle_x = [0, 8, 16, 24, 32, 40, 48]
    vehicle_y = [3 + brake_delay * .4, 5 + brake_delay * .3, 7 + brake_delay * .1, 9, 10, 10.4, 10.6]
    scenario_x = [x * max(.45, min(speed / 30, 1.5)) for x in vehicle_x]
    fig.add_trace(go.Scatter(x=pedestrian_x, y=pedestrian_y, mode="lines+markers", name="Pedestrian", line=dict(color="#ef4444", dash="dash", width=3)))
    fig.add_trace(go.Scatter(x=vehicle_x, y=vehicle_y, mode="lines+markers", name="Vehicle · baseline", line=dict(color="#38bdf8", dash="dash", width=3)))
    fig.add_trace(go.Scatter(x=scenario_x, y=vehicle_y, mode="lines+markers", name="Vehicle · scenario", line=dict(color="#10b981", dash="dash", width=3)))
    fig.add_trace(go.Scatter(x=[11 + crossing_shift], y=[8], mode="markers", name="Conflict point", marker=dict(color="#f59e0b", size=12, symbol="diamond")))
    fig.update_layout(
        height=300, margin=dict(l=12, r=12, t=12, b=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(9,19,33,.62)",
        font=dict(color="#cbd5e1", size=12), legend=dict(orientation="h", y=1.15, x=0),
        xaxis=dict(title="X position (m)", gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.25)"),
        yaxis=dict(title="Y position (m)", gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.25)"),
    )
    return fig
