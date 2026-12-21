
"""Safe presentation helpers for persisted Path B diagnostic results."""

from __future__ import annotations

import math


UNKNOWN_JOB_ERROR = "The diagnostic job failed. Please try again or contact the administrator."

# These are stable codes only. Arbitrary worker exception text is never shown.
SAFE_JOB_ERRORS = {
    "INSUFFICIENT_DATA": "There is not enough trajectory data to evaluate this episode.",
    "SNAPSHOT_INVALID": "The saved episode data could not be validated. Please reanalyze the episode.",
    "MAX_ATTEMPTS_EXCEEDED": "The diagnostic could not be completed after several attempts. Please contact the administrator.",
    "WORKER_TIMEOUT": "The diagnostic took too long to complete. Please try again later.",
}

_KNOWN_SCENARIOS_REQUIRING_SEPARATION_GAIN = {
    "earlier_braking",
    "alternative_pedestrian_crossing_time",
}

_SUPPORTED_SCENARIOS = {
    "reduced_vehicle_speed",
    *_KNOWN_SCENARIOS_REQUIRING_SEPARATION_GAIN,
}

_IMPROVEMENT_TOLERANCE = 1e-9


def safe_job_error(value: object) -> str:
    """Map known public error codes to safe text; hide every other value."""
    if isinstance(value, str):
        return SAFE_JOB_ERRORS.get(value.strip(), UNKNOWN_JOB_ERROR)
    return UNKNOWN_JOB_ERROR


def validated_counterfactual_recommendations(
    recommendations: object,
    persisted_scenarios: object,
) -> list[dict]:
    """Keep only recommendations proven by matching persisted scenario metrics."""
    if not isinstance(recommendations, list) or not isinstance(persisted_scenarios, list):
        return []

    scenarios_by_name: dict[str, list[dict]] = {}

    for scenario in persisted_scenarios:
        if isinstance(scenario, dict) and isinstance(scenario.get("scenario_name"), str):
            scenarios_by_name.setdefault(scenario["scenario_name"], []).append(scenario)

    accepted = []

    for recommendation in recommendations:
        if not isinstance(recommendation, dict):
            continue

        if recommendation.get("category") != "counterfactual_suggestion":
            continue

        name = recommendation.get("scenario")

        if name not in _SUPPORTED_SCENARIOS:
            continue

        evidence = recommendation.get("evidence")

        if not isinstance(evidence, str) or not evidence.strip():
            continue

        if not isinstance(recommendation.get("recommendation"), str):
            continue

        for scenario in scenarios_by_name.get(name, []):
            result = scenario.get("result_data")

            if not isinstance(result, dict) or result.get("status") != "AVAILABLE":
                continue

            if not isinstance(result.get("explanation"), str) or result["explanation"] != evidence:
                continue

            baseline = result.get("baseline_measurements")
            counterfactual = result.get("counterfactual_measurements")
            differences = result.get("metric_differences")

            if not all(
                isinstance(value, dict)
                for value in (baseline, counterfactual, differences)
            ):
                continue

            before_risk = _finite_number(baseline.get("risk_score"))
            after_risk = _finite_number(counterfactual.get("risk_score"))
            risk_delta = _finite_number(differences.get("risk_score"))
            top_level_delta = _finite_number(result.get("risk_score_difference"))

            if None in (before_risk, after_risk, risk_delta, top_level_delta):
                continue

            actual_risk_delta = after_risk - before_risk

            if not (
                _close(risk_delta, actual_risk_delta)
                and _close(top_level_delta, actual_risk_delta)
                and actual_risk_delta < -_IMPROVEMENT_TOLERANCE
                and 0.0 <= before_risk <= 1.0
                and 0.0 <= after_risk <= 1.0
            ):
                continue

            if name in _KNOWN_SCENARIOS_REQUIRING_SEPARATION_GAIN:
                before_distance = _finite_number(baseline.get("d_cpa_px"))
                after_distance = _finite_number(counterfactual.get("d_cpa_px"))
                distance_delta = _finite_number(differences.get("d_cpa_px"))

                if None in (before_distance, after_distance, distance_delta):
                    continue

                actual_distance_delta = after_distance - before_distance

                if not (
                    before_distance >= 0.0
                    and after_distance >= 0.0
                    and _close(distance_delta, actual_distance_delta)
                    and actual_distance_delta > _IMPROVEMENT_TOLERANCE
                ):
                    continue

            accepted.append(recommendation)
            break

    return accepted


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None

    number = float(value)

    return number if math.isfinite(number) else None


def _close(left: float, right: float) -> bool:
    return math.isclose(
        left,
        right,
        rel_tol=0.0,
        abs_tol=_IMPROVEMENT_TOLERANCE,
    )


# ============================================================
# DYNAMIC SIMPLE-ENGLISH EXPLANATION HELPERS
# ============================================================


def _as_dict(value: object) -> dict:
    """Return a dictionary or an empty dictionary."""
    return value if isinstance(value, dict) else {}


def _change_direction(value: float) -> str:
    """Classify a numerical change using the existing tolerance."""

    if value < -_IMPROVEMENT_TOLERANCE:
        return "decreased"

    if value > _IMPROVEMENT_TOLERANCE:
        return "increased"

    return "unchanged"


def _path_changed(
    result: dict,
    baseline_key: str,
    scenario_key: str,
) -> bool | None:
    baseline = result.get(baseline_key)
    simulated = result.get(scenario_key)
    if not isinstance(baseline, list) or not isinstance(simulated, list):
        return None
    if not baseline or not simulated:
        return None
    if len(baseline) != len(simulated):
        return True

    for before, after in zip(baseline, simulated):
        if not isinstance(before, (list, tuple)) or not isinstance(after, (list, tuple)):
            return None
        if len(before) < 3 or len(after) < 3:
            return None
        before_coordinates = (_finite_number(before[1]), _finite_number(before[2]))
        after_coordinates = (_finite_number(after[1]), _finite_number(after[2]))
        if None in (*before_coordinates, *after_coordinates):
            return None
        if any(
            abs(after_value - before_value) > _IMPROVEMENT_TOLERANCE
            for before_value, after_value in zip(before_coordinates, after_coordinates)
        ):
            return True
    return False


def _encounter_movement_changed(result: dict) -> bool | None:
    vehicle_changed = _path_changed(result, "vehicle", "scenario_vehicle")
    pedestrian_changed = _path_changed(
        result, "pedestrian", "scenario_pedestrian"
    )
    if vehicle_changed is True or pedestrian_changed is True:
        return True
    if vehicle_changed is False and pedestrian_changed is False:
        return False
    return None


def interactive_counterfactual_statement(
    result: object,
    scenario: object,
    value: object,
    simulation_error: object = None,
) -> str:
    """Explain live scenario outcomes using only current simulation evidence."""
    if scenario == "Reduce vehicle speed":
        reduction = _finite_number(value)
        if reduction is None or not 0.0 <= reduction <= 80.0:
            return "The selected vehicle movement reduction is unavailable or invalid."
        parameter = f"{reduction:.0f}%"
        intervention = f"a {parameter} reduction in vehicle movement"
        scenario_kind = "speed"
    elif scenario == "Earlier braking":
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            return "The selected braking intervention is unavailable or invalid."
        delay = _finite_number(value[0])
        deceleration = _finite_number(value[1])
        if (
            delay is None
            or deceleration is None
            or not 0.0 <= delay <= 2.0
            or deceleration < 0.0
        ):
            return "The selected braking intervention is unavailable or invalid."
        parameter = (
            f"a {delay:.1f} s delay and {deceleration:.1f} px/s² "
            "assumed image-plane deceleration"
        )
        intervention = f"braking modeled with {parameter}"
        scenario_kind = "braking"
    elif scenario == "Alternative pedestrian timing":
        shift = _finite_number(value)
        if shift is None or not -2.0 <= shift <= 2.0:
            return "The selected pedestrian crossing-time shift is unavailable or invalid."
        timing = (
            "earlier" if shift < -_IMPROVEMENT_TOLERANCE
            else "later" if shift > _IMPROVEMENT_TOLERANCE
            else "unchanged"
        )
        parameter = (
            f"a {abs(shift):.1f} s shift {timing}"
            if timing != "unchanged" else "no crossing-time shift"
        )
        intervention = (
            f"the pedestrian crossing time shifted {abs(shift):.1f} s {timing}"
            if timing != "unchanged"
            else "the pedestrian crossing time was not shifted (0.0 s)"
        )
        scenario_kind = "pedestrian"
    else:
        return "This interactive scenario is unavailable."

    error = simulation_error.strip() if isinstance(simulation_error, str) else ""
    if error:
        if scenario_kind == "pedestrian" and (
            "pedestrian time shift cannot be evaluated" in error
            or "leaves fewer than two overlapping track samples" in error
        ):
            return (
                f"The pedestrian shift of {abs(shift):.1f} s {timing} cannot be "
                "evaluated because the available movement data does not cover "
                "that crossing time."
            )
        if scenario_kind == "pedestrian":
            return (
                f"The pedestrian crossing shift of {abs(shift):.1f} s {timing} "
                f"could not be evaluated: {error}"
            )
        if scenario_kind == "braking":
            return (
                f"The braking simulation with a {delay:.1f} s delay and "
                f"{deceleration:.1f} px/s² assumed deceleration is unavailable: "
                f"{error}"
            )
        return f"The simulation for {intervention} is unavailable: {error}"

    if not isinstance(result, dict):
        if scenario_kind == "pedestrian":
            return (
                f"The simulation for a {abs(shift):.1f} s {timing} pedestrian "
                "crossing shift is unavailable."
            )
        return f"The simulation for {intervention} is unavailable."

    baseline = _as_dict(result.get("baseline"))
    simulated = _as_dict(result.get("scenario"))
    baseline_cpa = baseline.get("cpa")
    scenario_cpa = simulated.get("cpa")
    baseline_cpa = baseline_cpa if isinstance(baseline_cpa, dict) else {}
    scenario_cpa = scenario_cpa if isinstance(scenario_cpa, dict) else {}

    baseline_risk = _finite_number(baseline_cpa.get("risk_score"))
    scenario_risk = _finite_number(scenario_cpa.get("risk_score"))
    if baseline_risk is not None and not 0.0 <= baseline_risk <= 1.0:
        baseline_risk = None
    if scenario_risk is not None and not 0.0 <= scenario_risk <= 1.0:
        scenario_risk = None
    risk_direction = (
        _change_direction(scenario_risk - baseline_risk)
        if baseline_risk is not None and scenario_risk is not None
        else None
    )

    baseline_distance = _finite_number(baseline_cpa.get("d_cpa"))
    scenario_distance = _finite_number(scenario_cpa.get("d_cpa"))
    if (
        baseline_distance is not None
        and scenario_distance is not None
        and baseline_distance >= 0.0
        and scenario_distance >= 0.0
    ):
        distance_direction = _change_direction(scenario_distance - baseline_distance)
    else:
        distance_direction = None

    def direction_text(direction: str | None, *, risk: bool = False) -> str:
        if direction is None:
            return "could not be compared"
        if risk:
            return {
                "decreased": "decreased",
                "increased": "increased",
                "unchanged": "was unchanged",
            }[direction]
        return {
            "decreased": "narrowed",
            "increased": "widened",
            "unchanged": "was unchanged",
        }[direction]

    risk_text = direction_text(risk_direction, risk=True)
    separation_text = direction_text(distance_direction)
    simulation_available = result.get("simulation_available") is not False
    movement_changed = _encounter_movement_changed(result)
    vehicle_path_changed = _path_changed(
        result, "vehicle", "scenario_vehicle"
    )
    pedestrian_path_changed = _path_changed(
        result, "pedestrian", "scenario_pedestrian"
    )

    if not simulation_available:
        return (
            f"The simulation for {intervention} is unavailable; "
            f"estimated risk {risk_text} from the available baseline, while "
            f"projected separation {separation_text}."
        )

    if (
        scenario_kind == "speed"
        and reduction <= _IMPROVEMENT_TOLERANCE
        and movement_changed is False
        and risk_direction == "unchanged"
        and distance_direction == "unchanged"
    ):
        lead = (
            "No speed reduction was applied (0% selected); the recorded "
            "trajectories, estimated risk and projected separation were unchanged."
        )
    elif scenario_kind == "speed" and reduction <= _IMPROVEMENT_TOLERANCE:
        lead = (
            f"No {reduction:.0f}% reduction in vehicle movement was applied; "
            "the estimated risk "
            f"{risk_text} and projected separation {separation_text}."
        )
    elif scenario_kind == "braking" and deceleration <= _IMPROVEMENT_TOLERANCE:
        lead = (
            f"With a {delay:.1f} s delay and {deceleration:.1f} px/s² assumed "
            "deceleration, the braking intervention did not alter the modeled "
            "vehicle path; "
            f"estimated risk {risk_text} and projected separation {separation_text}."
        )
    elif scenario_kind == "braking":
        horizon = _finite_number(result.get("simulation_horizon"))
        if horizon is not None and delay > horizon + _IMPROVEMENT_TOLERANCE:
            return (
                f"At a {delay:.1f} s delay with {deceleration:.1f} px/s² assumed "
                f"deceleration, the selected braking point falls beyond the "
                f"{horizon:.1f} s available simulation window, so braking has "
                "no modeled effect on this recorded segment."
            )
        if vehicle_path_changed is False:
            lead = (
                f"At a {delay:.1f} s delay with {deceleration:.1f} px/s² assumed "
                "deceleration, the simulated vehicle path was unchanged; "
                f"estimated risk {risk_text} and projected separation "
                f"{separation_text}."
            )
        elif (
            risk_direction == "unchanged"
            and distance_direction == "unchanged"
            and vehicle_path_changed is True
        ):
            lead = (
                f"Braking after a {delay:.1f} s delay with "
                f"{deceleration:.1f} px/s² deceleration changed vehicle "
                "movement, but estimated risk and projected separation were unchanged."
            )
        elif risk_direction == "decreased" and distance_direction == "decreased":
            lead = (
                f"Modeling {deceleration:.1f} px/s² deceleration after a "
                f"{delay:.1f} s delay lowered estimated risk, although the "
                "pedestrian and vehicle were projected to pass closer together."
            )
        elif risk_direction == "increased" and distance_direction == "increased":
            lead = (
                f"With {deceleration:.1f} px/s² deceleration after a "
                f"{delay:.1f} s delay, projected separation widened even as "
                "estimated risk increased."
            )
        elif risk_direction == "unchanged" and distance_direction not in (None, "unchanged"):
            lead = (
                f"Braking modeled after a {delay:.1f} s delay at "
                f"{deceleration:.1f} px/s² left estimated risk unchanged, "
                f"while projected separation {separation_text}."
            )
        elif risk_direction is not None and distance_direction is not None:
            braking_action = (
                f"Braking modeled after a {delay:.1f} s delay at "
                f"{deceleration:.1f} px/s²"
            )
            lead = (
                f"{braking_action} left estimated risk unchanged while "
                f"projected separation {separation_text}."
                if risk_direction == "unchanged"
                else f"{braking_action} {risk_direction} estimated risk while "
                f"projected separation {separation_text}."
            )
        elif risk_direction is not None:
            risk_outcome = (
                "left estimated risk unchanged"
                if risk_direction == "unchanged"
                else f"{risk_direction} estimated risk"
            )
            lead = (
                f"Braking modeled after a {delay:.1f} s delay at "
                f"{deceleration:.1f} px/s² {risk_outcome}; "
                "projected separation could not be compared."
            )
        elif distance_direction is not None:
            lead = (
                f"Braking modeled after a {delay:.1f} s delay at "
                f"{deceleration:.1f} px/s² {separation_text} projected "
                "separation; estimated risk could not be compared."
            )
        else:
            lead = (
                f"Braking modeled after a {delay:.1f} s delay at "
                f"{deceleration:.1f} px/s², but the available risk and "
                "separation measurements could not be compared."
            )
    elif scenario_kind == "pedestrian":
        if (
            abs(shift) <= _IMPROVEMENT_TOLERANCE
            and movement_changed is False
            and risk_direction == "unchanged"
            and distance_direction == "unchanged"
        ):
            lead = (
                "No crossing-time adjustment was applied (0.0 s); the recorded "
                "trajectories, estimated risk and projected separation were unchanged."
            )
        elif (
            abs(shift) > _IMPROVEMENT_TOLERANCE
            and pedestrian_path_changed is False
            and risk_direction == "unchanged"
            and distance_direction == "unchanged"
        ):
            timing_text = (
                f"{abs(shift):.1f} s later"
                if shift > 0.0 else f"{abs(shift):.1f} s earlier"
            )
            lead = (
                f"The {timing_text} crossing shift did not change recorded "
                "pedestrian movement; estimated risk and projected separation "
                "were unchanged."
            )
        elif (
            abs(shift) > _IMPROVEMENT_TOLERANCE
            and pedestrian_path_changed is True
            and risk_direction == "unchanged"
            and distance_direction == "unchanged"
        ):
            timing_text = (
                f"{shift:.1f} s later"
                if shift > 0.0 else f"{abs(shift):.1f} s earlier"
            )
            lead = (
                f"Shifting the pedestrian crossing {timing_text} changed the "
                "recorded pedestrian movement, but estimated risk and "
                "projected separation were unchanged."
            )
        else:
            if shift > _IMPROVEMENT_TOLERANCE:
                timing_lead = (
                    f"When the pedestrian crossing was shifted {shift:.1f} s later"
                )
            elif shift < -_IMPROVEMENT_TOLERANCE:
                timing_lead = (
                    "When the pedestrian crossing was shifted "
                    f"{abs(shift):.1f} s earlier"
                )
            else:
                timing_lead = "With no change to pedestrian crossing time (0.0 s shift)"
            if risk_direction is not None and distance_direction is not None:
                lead = (
                    f"{timing_lead}, estimated risk {risk_text} and projected "
                    f"separation {separation_text}."
                )
            elif risk_direction is not None:
                lead = (
                    f"{timing_lead}, estimated risk {risk_text}; projected "
                    "separation could not be compared."
                )
            elif distance_direction is not None:
                lead = (
                    f"{timing_lead}, projected separation {separation_text}; "
                    "estimated risk could not be compared."
                )
            else:
                lead = (
                    f"{timing_lead}, but estimated risk and projected separation "
                    "could not be compared."
                )
    elif risk_direction == "decreased" and distance_direction == "decreased":
        lead = (
            f"Although a {parameter} reduction in vehicle movement lowered the "
            "estimated risk, the pedestrian and vehicle were projected to pass "
            "closer together."
        )
    elif risk_direction == "decreased" and distance_direction == "increased":
        lead = (
            f"With a {parameter} reduction in vehicle movement, projected separation "
            "widened and estimated risk decreased."
        )
    elif risk_direction == "increased" and distance_direction == "increased":
        lead = (
            f"A {parameter} reduction in vehicle movement widened projected "
            "separation, yet estimated risk increased."
        )
    elif risk_direction == "increased" and distance_direction == "decreased":
        lead = (
            f"A {parameter} reduction in vehicle movement narrowed projected "
            "separation and increased "
            "estimated risk."
        )
    elif (
        scenario_kind == "speed"
        and reduction > _IMPROVEMENT_TOLERANCE
        and vehicle_path_changed is False
    ):
        lead = (
            f"The {parameter} reduction did not change recorded vehicle "
            f"movement; estimated risk {risk_text} and projected separation "
            f"{separation_text}."
        )
    elif (
        scenario_kind == "speed"
        and risk_direction == "unchanged"
        and distance_direction == "unchanged"
        and vehicle_path_changed is True
    ):
        lead = (
            f"The {parameter} reduction changed simulated vehicle movement, "
            "but estimated risk and projected separation were unchanged."
        )
    elif risk_direction == "unchanged" and distance_direction not in (None, "unchanged"):
        lead = (
            f"A {parameter} reduction in vehicle movement left estimated risk "
            "unchanged even as projected "
            f"separation {separation_text}."
        )
    elif risk_direction is not None and distance_direction is not None:
        lead = (
            f"A {parameter} reduction in vehicle movement left estimated risk "
            "unchanged while projected "
            f"separation {separation_text}."
            if risk_direction == "unchanged"
            else f"A {parameter} reduction in vehicle movement {risk_direction} "
            f"estimated risk while projected separation {separation_text}."
        )
    elif risk_direction is not None:
        risk_outcome = (
            "left estimated risk unchanged"
            if risk_direction == "unchanged"
            else f"{risk_direction} estimated risk"
        )
        lead = (
            f"A {parameter} reduction in vehicle movement {risk_outcome}; projected "
            "separation could not be compared."
        )
    elif distance_direction is not None:
        lead = (
            f"A {parameter} reduction in vehicle movement changed projected separation so that it "
            f"{separation_text}; estimated risk could not be compared."
        )
    else:
        return (
            f"The simulation applied {intervention}, but valid risk and "
            "projected separation measurements were unavailable."
        )

    timing_details = []
    for before, after, label, later_word, earlier_word in (
        (
            _finite_number(baseline_cpa.get("ttc")),
            _finite_number(scenario_cpa.get("ttc")),
            "estimated TTC",
            "lengthened",
            "shortened",
        ),
        (
            _finite_number(baseline_cpa.get("t_cpa")),
            _finite_number(scenario_cpa.get("t_cpa")),
            "time to closest approach",
            "shifted later",
            "shifted earlier",
        ),
    ):
        if before is None or after is None or before < 0.0 or after < 0.0:
            continue
        delta = after - before
        direction = _change_direction(delta)
        if direction == "unchanged":
            continue
        movement = later_word if direction == "increased" else earlier_word
        timing_details.append(f"{label} {movement} by {abs(delta):.2f} s")

    baseline_pet = _finite_number(baseline.get("pet"))
    scenario_pet = _finite_number(simulated.get("pet"))
    if (
        baseline_pet is not None
        and scenario_pet is not None
    ):
        pet_delta = scenario_pet - baseline_pet
        pet_direction = _change_direction(pet_delta)
        timing_details.append(
            "PET was unchanged"
            if pet_direction == "unchanged"
            else f"PET {pet_direction} by {abs(pet_delta):.2f} s"
        )

    if timing_details:
        details = "; ".join(timing_details)
        details = details[0].upper() + details[1:]
        return f"{lead} {details}."
    return lead


def _validated_metric_change(
    result: dict,
    metric: str,
) -> float | None:
    """Validate a saved metric difference against its measurements."""

    baseline = _as_dict(
        result.get("baseline_measurements")
    )

    scenario = _as_dict(
        result.get("counterfactual_measurements")
    )

    differences = _as_dict(
        result.get("metric_differences")
    )

    before = _finite_number(baseline.get(metric))
    after = _finite_number(scenario.get(metric))
    saved_delta = _finite_number(differences.get(metric))

    if None in (before, after, saved_delta):
        return None

    if metric == "risk_score":

        if not (0 <= before <= 1 and 0 <= after <= 1):
            return None

        top_level_delta = _finite_number(
            result.get("risk_score_difference")
        )

        if top_level_delta is None:
            return None

        if not _close(top_level_delta, after - before):
            return None

    elif metric != "pet_seconds":

        if before < 0 or after < 0:
            return None

    actual_delta = after - before

    if not math.isfinite(actual_delta):
        return None

    if not _close(saved_delta, actual_delta):
        return None

    return actual_delta


# ============================================================
# CAUSAL ANALYSIS SENTENCE GENERATION
# ============================================================


def causal_reason_statement(result: dict) -> str:
    """Generate a simple, evidence-based causal explanation."""

    result = _as_dict(result)

    status = result.get("calculation_status")

    if status == "INSUFFICIENT_DATA":
        return (
            "There is not enough recorded movement "
            "to explain this interaction."
        )

    if status == "CPA_UNAVAILABLE":
        return (
            "The recorded movements did not provide "
            "a usable prediction of a close encounter."
        )

    derived = _as_dict(
        result.get("derived_factors")
    )

    baseline = _as_dict(
        derived.get("baseline_metrics")
    )

    score = _finite_number(
        baseline.get("risk_score")
    )

    level = baseline.get("risk_level")

    if score is None or not 0 <= score <= 1:
        return (
            "There is not enough information "
            "to assess the risk of this interaction."
        )

    closing = _finite_number(
        baseline.get("closing_rate_px_per_second")
    )

    # Compatibility with older saved results and test fixtures.
    if closing is None:
        closing = _finite_number(
            derived.get("closing_rate_px_per_second")
        )

    distance = _finite_number(
        baseline.get("d_cpa_px")
    )

    approach_time = _finite_number(
        baseline.get("t_cpa_seconds")
    )

    ttc = _finite_number(
        baseline.get("ttc_seconds")
    )

    pet = _finite_number(
        baseline.get("pet_seconds")
    )

    factors = result.get("contributing_factors")

    if not isinstance(factors, list):
        factors = []

    factor_names = {
        item.get("factor")
        for item in factors
        if isinstance(item, dict)
        and isinstance(item.get("factor"), str)
    }

    # Reuse the backend's existing contributing factors
    # instead of inventing new distance or time thresholds.

    close_approach = (
        "estimated_closest_approach" in factor_names
        and distance is not None
        and distance >= 0
        and approach_time is not None
        and approach_time >= 0
    )

    short_ttc = (
        "short_rule_based_ttc" in factor_names
        and ttc is not None
        and ttc >= 0
    )

    approaching = (
        closing is not None
        and closing > _IMPROVEMENT_TOLERANCE
    )

    moving_apart = (
        closing is not None
        and closing < -_IMPROVEMENT_TOLERANCE
    )

    steady_separation = (
        closing is not None
        and abs(closing) <= _IMPROVEMENT_TOLERANCE
    )

    # Case 1: Approaching, close separation and short TTC.
    if approaching and close_approach and short_ttc:
        return (
            "The vehicle and pedestrian were getting closer "
            "and were expected to come very close within "
            "a short time."
        )

    # Case 2: Approaching with a predicted close encounter.
    if approaching and close_approach:
        return (
            "Their movements suggested that the vehicle "
            "would pass close to the pedestrian."
        )

    # Case 3: Approaching with a short TTC estimate.
    if short_ttc and approaching:
        return (
            "The vehicle and pedestrian were approaching "
            "each other with little estimated time before "
            "a possible collision."
        )

    # Case 4: Predicted close encounter.
    if close_approach:
        return (
            "The recorded paths indicated a possible "
            "close encounter between the vehicle "
            "and pedestrian."
        )

    # Case 5: Overlapping occupancy in the conflict area.
    if pet is not None and pet < -_IMPROVEMENT_TOLERANCE:
        return (
            "The vehicle and pedestrian occupied "
            "the estimated conflict area at overlapping times."
        )

    # Case 6: Almost no occupancy time gap.
    if pet is not None and abs(pet) <= _IMPROVEMENT_TOLERANCE:
        return (
            "The vehicle and pedestrian used the estimated "
            "conflict area with almost no time gap."
        )

    # Case 7: Relative closing motion.
    if approaching:
        return (
            "The vehicle and pedestrian were "
            "getting closer to each other."
        )

    # Case 8: Increasing separation.
    if moving_apart:
        return (
            "The distance between the vehicle and "
            "pedestrian was increasing at the assessed moment."
        )

    # Case 9: Approximately steady separation.
    if steady_separation:
        return (
            "The distance between the vehicle and "
            "pedestrian was not changing noticeably "
            "at the assessed moment."
        )

    # Case 10: Risk classification without specific evidence.
    if isinstance(level, str):

        level = level.strip().lower()

        if level in {"high", "medium", "low"}:
            return (
                f"The system identified a {level}-risk "
                "interaction, but the specific contributing "
                "movement could not be determined."
            )

    # Final fallback.
    return (
        "The system estimated the risk, but there is "
        "not enough supporting information to explain it."
    )


# ============================================================
# COUNTERFACTUAL ANALYSIS SENTENCE GENERATION
# ============================================================


def counterfactual_statement(record: dict) -> str:
    """Generate one simple explanation for a saved scenario."""

    record = _as_dict(record)

    name = record.get("scenario_name")

    result = _as_dict(
        record.get("result_data")
    )

    scenario_data = _as_dict(
        record.get("scenario_data")
    )

    parameters = _as_dict(
        scenario_data.get("intervention_parameters")
    )

    shift = None

    # Identify the intervention and its unavailable message.

    if name == "reduced_vehicle_speed":

        action = "Moving more slowly"

        unavailable = (
            "There is not enough information to determine "
            "whether moving more slowly would have helped."
        )

    elif name == "earlier_braking":

        action = "Applying the brakes at the tested moment"

        unavailable = (
            "The recorded movements were insufficient "
            "to evaluate the proposed braking action."
        )

    elif name == "alternative_pedestrian_crossing_time":

        shift = _finite_number(
            parameters.get("pedestrian_time_shift_seconds")
        )

        if shift is None:
            action = "Changing the crossing time"

        elif shift > _IMPROVEMENT_TOLERANCE:
            action = "Crossing later"

        elif shift < -_IMPROVEMENT_TOLERANCE:
            action = "Crossing earlier"

        else:
            action = "Keeping the original crossing time"

        unavailable = (
            "The recorded pedestrian movements do not "
            "provide enough information to evaluate "
            "the proposed crossing time."
        )

    else:
        return (
            "This scenario does not have "
            "a supported explanation."
        )

    # Do not interpret unsuccessful simulations.

    if result.get("status") != "AVAILABLE":
        return unavailable

    # Validate the saved risk comparison.

    risk_delta = _validated_metric_change(
        result,
        "risk_score",
    )

    if risk_delta is None:
        return unavailable

    # Validate additional supporting measurements.

    distance_delta = _validated_metric_change(
        result,
        "d_cpa_px",
    )

    time_delta = _validated_metric_change(
        result,
        "t_cpa_seconds",
    )

    pet_delta = _validated_metric_change(
        result,
        "pet_seconds",
    )

    risk_direction = _change_direction(risk_delta)

    distance_direction = (
        _change_direction(distance_delta)
        if distance_delta is not None
        else None
    )

    # ========================================================
    # SCENARIO 1: REDUCED VEHICLE SPEED
    # ========================================================

    if name == "reduced_vehicle_speed":

        reduction = _finite_number(
            parameters.get(
                "vehicle_displacement_reduction_percent"
            )
        )

        if reduction is None or not 0 <= reduction <= 100:
            return unavailable

        # No intervention was applied.
        if reduction == 0:

            if risk_direction != "unchanged":
                return unavailable

            return (
                "No speed reduction was applied, and "
                "the estimated risk remained unchanged."
            )

        # Reduced risk and increased passing distance.
        if (
            risk_direction == "decreased"
            and distance_direction == "increased"
        ):
            return (
                "A slower-moving vehicle could have left "
                "more space between itself and the pedestrian, "
                "reducing the estimated risk."
            )

        # Reduced risk and longer time to closest approach.
        if (
            risk_direction == "decreased"
            and distance_direction != "decreased"
            and time_delta is not None
            and time_delta > _IMPROVEMENT_TOLERANCE
        ):
            return (
                "Reducing vehicle speed could have increased "
                "the time before the closest approach "
                "and lowered the estimated risk."
            )

    # ========================================================
    # SCENARIO 2: BRAKING
    # ========================================================

    elif name == "earlier_braking":

        delay = _finite_number(
            parameters.get("braking_delay_seconds")
        )

        deceleration = _finite_number(
            parameters.get(
                "assumed_deceleration_px_per_second_squared"
            )
        )

        if (
            delay is None
            or deceleration is None
            or delay < 0
            or deceleration < 0
        ):
            return unavailable

        # No braking intervention.
        if deceleration == 0:

            if risk_direction != "unchanged":
                return unavailable

            return (
                "No braking force was applied in the "
                "simulation, and the estimated risk "
                "remained unchanged."
            )

        # Reduced risk and increased passing distance.
        if (
            risk_direction == "decreased"
            and distance_direction == "increased"
        ):
            return (
                "Applying the brakes at the tested moment "
                "could have helped the vehicle maintain "
                "more space from the pedestrian and "
                "reduced the estimated risk."
            )

    # ========================================================
    # SCENARIO 3: ALTERNATIVE PEDESTRIAN CROSSING TIME
    # ========================================================

    elif name == "alternative_pedestrian_crossing_time":

        if shift is None:
            return unavailable

        # No pedestrian timing intervention.
        if shift == 0:

            if risk_direction != "unchanged":
                return unavailable

            return (
                "The pedestrian's crossing time was not "
                "changed, and the estimated risk "
                "remained unchanged."
            )

        # Reduced risk and improved conflict-area timing.
        if (
            risk_direction == "decreased"
            and distance_direction != "decreased"
            and pet_delta is not None
            and pet_delta > _IMPROVEMENT_TOLERANCE
        ):
            return (
                f"{action} could have improved the timing "
                "between the pedestrian and vehicle "
                "in the estimated conflict area, "
                "reducing the estimated risk."
            )

        # Reduced risk and increased passing distance.
        if (
            risk_direction == "decreased"
            and distance_direction == "increased"
        ):
            return (
                f"{action} could have allowed the pedestrian "
                "to remain farther from the vehicle, "
                "reducing the estimated risk."
            )

    # ========================================================
    # SHARED OUTCOME-BASED SENTENCE GENERATION
    # ========================================================
    #
    # These rules handle remaining combinations without
    # maintaining repetitive sentences for every scenario.
    #
    # Risk: decreased, increased or unchanged.
    # Distance: increased, decreased, unchanged or unavailable.
    # ========================================================

    risk_phrases = {
        "decreased": "lowered the estimated risk",
        "increased": "increased the estimated risk",
        "unchanged": "left the estimated risk unchanged",
    }

    distance_phrases = {
        "increased": "increased the closest passing distance",
        "decreased": "reduced the closest passing distance",
        "unchanged": "left the closest passing distance unchanged",
    }

    risk_phrase = risk_phrases[risk_direction]

    # Distance comparison unavailable.
    if distance_direction is None:
        return f"{action} could have {risk_phrase}."

    distance_phrase = distance_phrases[distance_direction]

    # Detect mixed or conflicting outcomes.
    conflicting = (
        (
            risk_direction == "decreased"
            and distance_direction == "decreased"
        )
        or (
            risk_direction == "increased"
            and distance_direction == "increased"
        )
        or (
            risk_direction == "unchanged"
            and distance_direction != "unchanged"
        )
    )

    connector = "but" if conflicting else "and"

    return (
        f"{action} could have {distance_phrase}, "
        f"{connector} {risk_phrase}."
    )
