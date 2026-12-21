"""Compare an observed track baseline with explicit image-plane interventions."""

from html import escape
import hashlib
import math

import streamlit as st

from active_video import (
    get_active_episode,
    get_active_video,
    set_active_episode,
)
from app.components import event_selector, html_table
from app.episode_assessments import matching_episodes_for_event
from app.interaction_identity import interaction_id as make_interaction_id
from app.path_b_presentation import (
    _change_direction,
    counterfactual_statement,
    interactive_counterfactual_statement,
)
from app.video_views import render_video_pair
from app.performance import measure_page
from app.request_cache import begin_page_request, get_video_for_request
from navigation import page_header
import logging
from app.counterfactual_engine import SimulationUnavailableError
from app.versions import MODEL_VERSION, SCENARIO_VERSION
from app.versions import (
    DEFAULT_DIAGNOSTIC_VERSION,
    SUPPORTED_SOURCE_ANALYSIS_VERSION,
)

from video_library import (
    get_episode_diagnostic_bundle,
    list_episodes_for_interaction,
)

SCENARIOS = (
    "Reduce vehicle speed",
    "Earlier braking",
    "Alternative pedestrian timing",
)

INTERVENTION_STEP_SECONDS = 0.1
MAX_INTERVENTION_DELAY_SECONDS = 2.0

from app.counterfactual_engine import (
    _valid_path,
    _position_at,
    _velocity_at,
    _synchronized_paths,
    _pet,
    _path_speed,
    _simulate,
)


def _supported_braking_delays(
    selected_time: float,
    vehicle_path: list[list[float]],
) -> list[float]:
    if len(vehicle_path) < 2:
        return []
    final_time = vehicle_path[-1][0]
    return [
        tick * INTERVENTION_STEP_SECONDS
        for tick in range(
            int(MAX_INTERVENTION_DELAY_SECONDS / INTERVENTION_STEP_SECONDS) + 1
        )
        if selected_time + tick * INTERVENTION_STEP_SECONDS < final_time
    ]


def _supported_pedestrian_shifts(
    pedestrian_path: list[list[float]],
    baseline_times: list[float],
) -> list[float]:
    if len(pedestrian_path) < 2 or len(baseline_times) < 2:
        return []
    ticks = int(MAX_INTERVENTION_DELAY_SECONDS / INTERVENTION_STEP_SECONDS)
    return [
        tick * INTERVENTION_STEP_SECONDS
        for tick in range(-ticks, ticks + 1)
        if all(
            _position_at(
                pedestrian_path,
                timestamp - tick * INTERVENTION_STEP_SECONDS,
            ) is not None
            for timestamp in baseline_times
        )
    ]


def _has_vehicle_motion(path: list[list[float]]) -> bool:
    return any(
        (speed := _path_speed(path, (before[0] + after[0]) / 2)) is not None
        and speed > 0
        for before, after in zip(path, path[1:])
    )


def _select_widget_value(key: str, options: list[float]) -> float:
    current = _finite_number(st.session_state.get(key))
    if current is None:
        current = 0.0 if 0.0 in options else options[0]
        if key in st.session_state:
            st.session_state[key] = current
        return current
    if current not in options:
        current = min(options, key=lambda option: abs(option - current))
        st.session_state[key] = current
    return current


def _reset_widget_value(key: str, value: float = 0.0) -> None:
    current = _finite_number(st.session_state.get(key))
    if key in st.session_state and current != value:
        st.session_state[key] = value


def _metric_value(value: float | None, unit: str = "", precision: int = 2) -> str:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        return "Unavailable"
    return f"{value:.{precision}f}{unit}"


def _finite_number(value: object) -> float | None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        return None
    return float(value)


def _nonnegative_number(value: object) -> float | None:
    number = _finite_number(value)
    return number if number is not None and number >= 0.0 else None


def _comparison_rows(
    result: dict,
    distance_unit: str,
    scenario_name: str,
) -> list[list[str]]:
    baseline = result.get("baseline")
    scenario_metrics = result.get("scenario")
    baseline = baseline if isinstance(baseline, dict) else {}
    scenario_metrics = scenario_metrics if isinstance(scenario_metrics, dict) else {}
    baseline_cpa = baseline.get("cpa")
    scenario_cpa = scenario_metrics.get("cpa")
    baseline_cpa = baseline_cpa if isinstance(baseline_cpa, dict) else {}
    scenario_cpa = scenario_cpa if isinstance(scenario_cpa, dict) else {}

    def metric_row(label: str, before: float | None, after: float | None, unit: str = "", precision: int = 2) -> list[str]:
        before = _finite_number(before)
        after = _finite_number(after)
        delta = after - before if before is not None and after is not None else None
        return [
            label,
            _metric_value(before, unit, precision),
            _metric_value(after, unit, precision),
            f"{delta:+.{precision}f}{unit}" if delta is not None else "Unavailable",
        ]

    rows = []
    if scenario_name != "Alternative pedestrian timing":
        rows.append(metric_row(
            "Vehicle movement speed estimate",
            _nonnegative_number(baseline.get("vehicle_speed")),
            _nonnegative_number(scenario_metrics.get("vehicle_speed")),
            " px/s",
            1,
        ))
    rows.extend([
        metric_row(
            "Estimated time to collision (TTC)",
            _nonnegative_number(baseline_cpa.get("ttc")),
            _nonnegative_number(scenario_cpa.get("ttc")),
            " s",
        ),
        metric_row(
            "Time to closest approach (tCPA)",
            _nonnegative_number(baseline_cpa.get("t_cpa")),
            _nonnegative_number(scenario_cpa.get("t_cpa")),
            " s",
        ),
        metric_row(
            "Minimum projected separation (dCPA)",
            _nonnegative_number(baseline_cpa.get("d_cpa")),
            _nonnegative_number(scenario_cpa.get("d_cpa")),
            f" {distance_unit}",
            1,
        ),
    ])
    baseline_pet = _finite_number(baseline.get("pet"))
    scenario_pet = _finite_number(scenario_metrics.get("pet"))
    if baseline_pet is not None or scenario_pet is not None:
        rows.append(
            metric_row("Post-encroachment time (PET)", baseline_pet, scenario_pet, " s", 2)
        )
    return rows


def _scenario_interpretation(
    result: dict | None,
    scenario: str,
    value: float | tuple[float, float],
    simulation_error: str | None = None,
) -> str:
    return interactive_counterfactual_statement(
        result, scenario, value, simulation_error
    )


_SAVED_SCENARIOS = (
    ("reduced_vehicle_speed", "Reduced vehicle speed"),
    ("earlier_braking", "Earlier braking"),
    ("alternative_pedestrian_crossing_time", "Alternative pedestrian crossing time"),
)


def _saved_intervention_parameters(record: dict) -> str:
    scenario_data = record.get("scenario_data")
    scenario_data = scenario_data if isinstance(scenario_data, dict) else {}
    parameters = scenario_data.get("intervention_parameters")
    parameters = parameters if isinstance(parameters, dict) else {}
    name = record.get("scenario_name")
    if name == "reduced_vehicle_speed":
        reduction = _finite_number(
            parameters.get("vehicle_displacement_reduction_percent")
        )
        return (
            f"Vehicle movement reduction: {reduction:.0f}%"
            if reduction is not None and 0.0 <= reduction <= 100.0
            else "Vehicle movement reduction: Unavailable"
        )
    if name == "earlier_braking":
        delay = _finite_number(parameters.get("braking_delay_seconds"))
        deceleration = _finite_number(
            parameters.get("assumed_deceleration_px_per_second_squared")
        )
        delay_text = (
            f"{delay:.1f} s"
            if delay is not None and delay >= 0.0 else "Unavailable"
        )
        deceleration_text = (
            f"{deceleration:.1f} image-plane px/s²"
            if deceleration is not None and deceleration >= 0.0 else "Unavailable"
        )
        return f"Braking delay: {delay_text} · Assumed deceleration: {deceleration_text}"
    if name == "alternative_pedestrian_crossing_time":
        shift = _finite_number(parameters.get("pedestrian_time_shift_seconds"))
        if shift is None or not -2.0 <= shift <= 2.0:
            return "Pedestrian timing shift: Unavailable"
        if shift > 0.0:
            direction = "later"
        elif shift < 0.0:
            direction = "earlier"
        else:
            direction = "no shift"
        return f"Pedestrian crossing-time shift: {abs(shift):.1f} s {direction}"
    return "Intervention parameters: Unavailable"


def _render_saved_scenario_card(
    label: str,
    record: dict | None,
) -> None:
    with st.container(border=True):
        st.markdown(f"### {escape(label)}")
        if record is None:
            st.caption("No saved result is available.")
            return

        result_data = record.get("result_data")
        result_data = result_data if isinstance(result_data, dict) else {}
        status = str(result_data.get("status", record.get("status", "UNKNOWN")))
        available = status == "AVAILABLE"
        if not available:
            reason = result_data.get("explanation")
            if isinstance(reason, str) and reason.strip():
                scenario_name = str(record.get("scenario_name") or "")
                st.caption(reason.replace(scenario_name, label))
            else:
                st.caption("The saved scenario could not be evaluated.")
            return
        st.caption(_saved_intervention_parameters(record))
        st.write(counterfactual_statement(record))


def _render_persisted_episode_scenarios(episode: dict | None) -> None:
    if episode is None:
        st.info("No saved scenarios are available for this interaction.")
        return
    if episode.get("completion_state") != "COMPLETE" or episode.get("snapshot_id") is None:
        st.info("Saved scenarios are unavailable for this episode.")
        return
    if episode.get("source_analysis_version") != SUPPORTED_SOURCE_ANALYSIS_VERSION:
        st.info("This episode uses an older or incompatible analysis version. Reanalyse the video to generate current saved scenarios.")
        return

    with st.expander(
        "Saved episode scenarios",
        expanded=False,
        key="counterfactual_saved_scenarios_expander",
        on_change="rerun",
    ) as saved_scenarios_section:
        if not saved_scenarios_section.open:
            return
        st.markdown("## Saved episode scenario summaries")
        records_by_name = {}
        bundle = get_episode_diagnostic_bundle(
            episode["snapshot_id"],
            diagnostic_version=DEFAULT_DIAGNOSTIC_VERSION,
            model_version=MODEL_VERSION,
            scenario_version=SCENARIO_VERSION,
            scenario_names=tuple(name for name, _ in _SAVED_SCENARIOS),
        )
        job = bundle["job"]
        if job and job.get("status") == "COMPLETE":
            persisted = bundle["result"]
            result_data = (
                persisted.get("result_data")
                if isinstance(persisted, dict) else None
            )
            if (
                isinstance(result_data, dict)
                and result_data.get("model_version") == MODEL_VERSION
            ):
                records = bundle["scenarios"]
                for record in records:
                    if (
                        isinstance(record, dict)
                        and record.get("scenario_version") == SCENARIO_VERSION
                        and record.get("model_version") == MODEL_VERSION
                        and record.get("scenario_name") in dict(_SAVED_SCENARIOS)
                    ):
                        records_by_name[record["scenario_name"]] = record

        for scenario_name, label in _SAVED_SCENARIOS:
            _render_saved_scenario_card(
                label,
                records_by_name.get(scenario_name),
            )


def _select_episode(
    video_id: str | None,
    event_id: str | None,
    event: dict | None,
) -> dict | None:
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
        st.info("This interaction has no track-pair identity for episode lookup.")
        return None

    selection_hash = hashlib.sha1(
        f"{video_id}|{pair_id}".encode("utf-8")
    ).hexdigest()[:12]
    widget_key = f"selected_episode_{selection_hash}"
    persisted_episodes = list_episodes_for_interaction(video_id, str(pair_id))
    if not persisted_episodes:
        set_active_episode(None)
        st.session_state.pop(widget_key, None)
        st.info("No persisted episode is associated with this interaction.")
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
            "Episode diagnostics and saved scenarios are unavailable for this event."
        )
        return None

    episode_map = {str(row["episode_id"]): row for row in episodes}
    active_episode_id = get_active_episode()
    if active_episode_id not in episode_map:
        active_episode_id = (
            next(iter(episode_map)) if len(episodes) == 1 else None
        )
        set_active_episode(active_episode_id)
    labels = {}
    ordinals = {
        str(row["episode_id"]): ordinal
        for ordinal, row in enumerate(persisted_episodes, start=1)
    }
    for episode_id, row in episode_map.items():
        start_frame = row.get("start_frame", "?")
        end_frame = row.get("end_frame")
        bounds = (
            f"Frames {start_frame}–{end_frame}"
            if end_frame is not None else f"From frame {start_frame}"
        )
        state = str(row.get("completion_state") or "UNKNOWN").replace("_", " ").title()
        labels[f"Episode {ordinals[episode_id]} · {bounds} · {state}"] = episode_id

    placeholder = "Choose matching episode"
    active_label = next(
        (
            label for label, identifier in labels.items()
            if identifier == active_episode_id
        ),
        placeholder,
    )
    option_labels = list(labels)
    if len(episodes) > 1:
        option_labels.insert(0, placeholder)
    if st.session_state.get(widget_key) != active_label:
        st.session_state[widget_key] = active_label

    def update_active_episode():
        selected = st.session_state.get(widget_key)
        set_active_episode(labels.get(selected))

    selected_label = st.selectbox(
        "Select episode",
        option_labels,
        key=widget_key,
        on_change=update_active_episode,
        help="The same episode selection is shared with Causal Analysis.",
    )
    selected_id = labels.get(selected_label)
    set_active_episode(selected_id)
    if selected_id is None:
        st.info("More than one episode covers this event frame. Select the matching episode to view episode-level results.")
        return None
    return episode_map[selected_id]


def _render_reasoning_card(
    result: dict | None,
    scenario: str,
    value: float | tuple[float, float],
    simulation_error: str | None = None,
) -> None:
    message = _scenario_interpretation(result, scenario, value, simulation_error)
    st.markdown("## Counterfactual Reasoning")
    st.markdown(
        f"""
        <div style="
            background:linear-gradient(135deg,rgba(8,45,51,.98),rgba(12,35,49,.98));
            border:1px solid rgba(45,212,191,.48);
            border-radius:16px;
            padding:1.15rem 1.35rem;
            box-shadow:0 12px 30px rgba(0,0,0,.2);
        ">
          <div style="color:#5eead4;font-size:.8rem;font-weight:750;letter-spacing:.08em;text-transform:uppercase">
            WHAT COULD HAVE HAPPENED?
          </div>
          <div style="color:#f8fafc;font-size:1.12rem;font-weight:600;line-height:1.6;margin-top:.45rem">
            {escape(message)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _interactive_risk_score(cpa: object) -> float | None:
    if not isinstance(cpa, dict):
        return None
    score = _finite_number(cpa.get("risk_score"))
    return score if score is not None and 0.0 <= score <= 1.0 else None


def _render_risk_cards(result: dict | None) -> None:
    baseline_cpa = None
    scenario_cpa = None
    if isinstance(result, dict):
        baseline = result.get("baseline")
        simulated = result.get("scenario")
        baseline = baseline if isinstance(baseline, dict) else {}
        simulated = simulated if isinstance(simulated, dict) else {}
        baseline_cpa = baseline.get("cpa")
        scenario_cpa = simulated.get("cpa")
    before = _interactive_risk_score(baseline_cpa)
    after = _interactive_risk_score(scenario_cpa)
    delta = after - before if before is not None and after is not None else None

    direction = None
    delta_display = None
    if delta is not None:
        change = _change_direction(delta)
        direction = {
            "decreased": ("↓ Lower", "inverse"),
            "increased": ("↑ Higher", "normal"),
            "unchanged": ("Unchanged", "off"),
        }[change]
        delta_display = "0.000" if change == "unchanged" else f"{delta:+.3f}"

    columns = st.columns(3, gap="medium")
    columns[0].metric(
        "Interactive baseline risk",
        _metric_value(before, precision=3),
    )
    columns[1].metric(
        "Interactive simulated risk",
        _metric_value(after, precision=3),
    )
    columns[2].metric(
        "Risk score change",
        delta_display if delta_display is not None else "Unavailable",
        delta=direction[0] if direction else None,
        delta_color=direction[1] if direction else "normal",
    )


    st.caption("ΔR = Rscenario − Rbaseline. Negative values indicate lower rule-based risk; positive values indicate higher risk.")


def _render_video_section(selected_video: dict | None) -> None:
    with st.expander(
        "Original and tracked video",
        expanded=False,
        key="counterfactual_video_expander",
        on_change="rerun",
    ) as video_section:
        if video_section.open:
            if selected_video:
                render_video_pair(selected_video)
            else:
                st.info("No video is selected.")


@measure_page("page.counterfactual_analysis")
def render() -> None:
    begin_page_request()
    page_header("Counterfactual Analysis", "")
    event_id, event = event_selector("counterfactual_analysis")
    if not event:
        st.info("Select an analyzed video and pedestrian–vehicle interaction to compare scenarios.")
        return

    video_id = get_active_video()
    episode = _select_episode(video_id, event_id, event)

    selected_video = get_video_for_request(video_id)
    pedestrian_path = _valid_path(event.get("pedestrian_path"))
    vehicle_path = _valid_path(event.get("vehicle_path"))
    shared_times = sorted(
        {point[0] for point in pedestrian_path}
        & {point[0] for point in vehicle_path}
    )
    st.markdown("## Interactive alternative scenario")
    st.caption(
        "Interactive simulations use the selected interaction's "
        "recorded trajectories from the chosen baseline observation. "
        "Saved episode scenarios use the selected episode's observation "
        "window and stored intervention parameters. Their risk scores "
        "may therefore differ."
    )
    if len(shared_times) < 2:
        st.warning(
            "This interaction has fewer than two synchronized track observations; "
            "an interactive comparison cannot be calculated."
        )
        _render_persisted_episode_scenarios(episode)
        _render_video_section(selected_video)
        return

    # The final observation has no subsequent sample to simulate.
    shared_times = shared_times[:-1]

    target_time_value = _finite_number(event.get("time_seconds"))
    target_time = target_time_value if target_time_value is not None else shared_times[0]
    default_time_index = min(range(len(shared_times)), key=lambda i: abs(shared_times[i] - target_time))
    event_key = hashlib.sha1(
        f"{video_id}|{event_id}".encode("utf-8")
    ).hexdigest()[:16]
    timestamp_key = f"cf_{event_key}_baseline_time"
    scenario_key = f"cf_{event_key}_scenario"
    speed_key = f"cf_{event_key}_speed_reduction"
    delay_key = f"cf_{event_key}_brake_delay"
    deceleration_key = f"cf_{event_key}_deceleration"
    shift_key = f"cf_{event_key}_pedestrian_shift"

    with st.container(border=True):
        time_col, reset_col = st.columns([3, 1], vertical_alignment="bottom")
        selected_time = time_col.selectbox(
            "Select baseline observation time",
            shared_times,
            index=default_time_index,
            format_func=lambda timestamp: f"{timestamp:.3f} s",
            key=timestamp_key,
        )
        baseline_pedestrian, baseline_vehicle = _synchronized_paths(
            event, selected_time
        )
        if len(baseline_pedestrian) < 2:
            st.warning(
                "The selected baseline has fewer than two synchronized future "
                "observations; interactive scenarios are unavailable."
            )
            _render_persisted_episode_scenarios(episode)
            _render_video_section(selected_video)
            return
        baseline_times = [point[0] for point in baseline_pedestrian]
        if reset_col.button(
            "Reset intervention to baseline",
            key=f"cf_{event_key}_reset",
        ):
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
            format_func=lambda value: (
                "Alternative pedestrian crossing time"
                if value == "Alternative pedestrian timing"
                else value
            ),
        )
        if scenario == "Reduce vehicle speed":
            value: float | tuple[float, float] = st.slider(
                "Vehicle movement reduction (%)",
                0,
                80,
                0,
                5,
                key=speed_key,
            )
        elif scenario == "Earlier braking":
            speed_estimate = max(
                (
                    speed
                    for timestamp in shared_times
                    if (speed := _path_speed(vehicle_path, timestamp)) is not None
                ),
                default=1.0,
            )
            max_deceleration = max(
                1.0,
                math.ceil(speed_estimate * 20.0) / 10.0,
            )
            delay_col, deceleration_col = st.columns(2)
            delay_options = _supported_braking_delays(
                selected_time, baseline_vehicle
            )
            has_motion = _has_vehicle_motion(baseline_vehicle)
            if not has_motion:
                _reset_widget_value(delay_key)
                _reset_widget_value(deceleration_key)
                brake_delay = 0.0
                deceleration = 0.0
                delay_col.caption(
                    "Braking is unavailable: recorded synchronized observations "
                    "do not establish positive vehicle motion."
                )
            else:
                if len(delay_options) > 1:
                    brake_delay = _select_widget_value(
                        delay_key, delay_options
                    )
                    brake_delay = delay_col.slider(
                        "Braking delay after observation (s)",
                        min_value=delay_options[0],
                        max_value=delay_options[-1],
                        value=brake_delay,
                        step=INTERVENTION_STEP_SECONDS,
                        key=delay_key,
                        format="%.1f",
                        help=(
                            "The range ends before the last synchronized sample. "
                            "Some delays within it may still lack local motion evidence."
                        ),
                    )
                else:
                    _reset_widget_value(delay_key)
                    brake_delay = 0.0
                    delay_col.caption(
                        "No positive braking delay fits before the final "
                        "synchronized observation; immediate braking remains available."
                    )

                deceleration_options = [
                    tick * INTERVENTION_STEP_SECONDS
                    for tick in range(
                        int(max_deceleration / INTERVENTION_STEP_SECONDS) + 1
                    )
                ]
                deceleration = _select_widget_value(
                    deceleration_key, deceleration_options
                )
                deceleration = deceleration_col.slider(
                    "Assumed deceleration (image-plane px/s²)",
                    min_value=0.0,
                    max_value=float(max_deceleration),
                    value=deceleration,
                    step=INTERVENTION_STEP_SECONDS,
                    key=deceleration_key,
                    format="%.1f",
                )
            value = (brake_delay, deceleration)
        else:
            shift_options = _supported_pedestrian_shifts(
                pedestrian_path, baseline_times
            )
            if len(shift_options) > 1:
                shift_value = _select_widget_value(shift_key, shift_options)
                value = st.slider(
                    "Pedestrian crossing-time shift (s)",
                    min_value=shift_options[0],
                    max_value=shift_options[-1],
                    value=shift_value,
                    step=INTERVENTION_STEP_SECONDS,
                    key=shift_key,
                    help=(
                        "Bounds reflect recorded trajectory coverage only; a setting "
                        "can still lack valid CPA/risk measurements. No points are extrapolated."
                    ),
                    format="%.1f",
                )
            else:
                _reset_widget_value(shift_key)
                value = 0.0
                st.caption(
                    "Recorded pedestrian coverage supports only the unchanged "
                    "baseline timing for this observation window."
                )

    result = None
    simulation_error = None
    failure_message = None
    logger = logging.getLogger(__name__)

    try:
        result = _simulate(event, scenario, value, selected_time)
    except SimulationUnavailableError as exc:
        simulation_error = str(exc)
    except ValueError:
        failure_message = "Invalid simulation input or trajectory data."
        st.warning(failure_message)
    except Exception:
        logger.exception("Counterfactual simulation failed")
        failure_message = "The simulation could not be calculated because of an internal error."
        st.error(failure_message)

    if simulation_error is not None or failure_message is not None:
        try:
            baseline_result = _simulate(
                event, "Reduce vehicle speed", 0.0, selected_time
            )
            result = {
                "baseline": baseline_result["baseline"],
                "scenario": {},
                "simulation_available": False,
            }
        except ValueError:
            result = None
        except Exception:
            logger.exception("Baseline recovery failed")
            result = None

    if failure_message is None:
        _render_reasoning_card(result, scenario, value, simulation_error)
    else:
        st.markdown("## Counterfactual Reasoning")
        st.info("No counterfactual conclusion can be drawn because the simulation failed.")
    _render_risk_cards(result)

    st.markdown("## Measurement comparison")
    current_result = result or {"baseline": {}, "scenario": {}}
    st.markdown(
        html_table(
            ["Measurement", "Baseline", "Simulated", "Difference"],
            _comparison_rows(
                current_result,
                event.get("distance_unit", "px"),
                scenario,
            ),
        ),
        unsafe_allow_html=True,
    )
    st.caption("Image-plane estimates; risk score is not a collision probability.")

    with st.expander("Simulation assumptions and limitations"):
        st.markdown(
            "- Alternative pedestrian timing requires complete baseline observation window coverage. "
            "Missing trajectory coverage makes the scenario unavailable; points are not extrapolated.\n"
            "- Trajectories and motion measurements use uncalibrated image-plane coordinates.\n"
            "- Braking assumes straight-line motion and constant deceleration.\n"
            "- Risk-score changes are not collision probabilities or proof of collision avoidance."
        )

    _render_persisted_episode_scenarios(episode)
    _render_video_section(selected_video)


if __name__ == "__main__":
    render()
