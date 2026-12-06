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
            if not all(isinstance(value, dict) for value in (baseline, counterfactual, differences)):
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
    return math.isclose(left, right, rel_tol=0.0, abs_tol=_IMPROVEMENT_TOLERANCE)
