"""Deterministic, episode-scoped kinematic diagnostics and counterfactuals.

This is an explanatory image-plane model, not a validated causal-effect model.
Its rule-based risk score is not a collision probability.
"""

from __future__ import annotations

import math
from typing import Any

from app.braking import braking_displacement
from app.counterfactual_engine import _simulate
from app.episode_inputs import verify_episode_input_fingerprint
from app.interaction_identity import (
    episode_identity as make_episode_identity,
    interaction_id as make_interaction_id,
)
from app.video_processing import (
    CPA_MAX_DISTANCE_PX,
    RISK_DISTANCE_SCALE_PX,
    TTC_MAX_SECONDS,
    _velocity_at,
    calculate_cpa_metrics,
    calculate_pet,
    qualifies_near_miss,
    risk_level,
)


MODEL_VERSION = "deterministic-image-plane-kinematic-scm-v1"
SCENARIO_VERSION = "episode-counterfactual-v1"
ZERO_INTERVENTION_TOLERANCE = 1e-9
_SNAPSHOT_FINGERPRINT_FIELDS = (
    "video_id", "interaction_id", "episode_id", "source_analysis_version",
    "source_model", "context_start_frame", "context_start_time_seconds",
    "start_frame", "start_time_seconds", "end_frame", "end_time_seconds",
    "close_reason", "units", "track_data",
)
_UNAVAILABLE_CONTEXT = (
    ("visibility", "No visibility annotation is present in the immutable snapshot."),
    ("road_conditions", "No road-condition annotation is present in the immutable snapshot."),
    ("traffic_signals", "No traffic-signal annotation is present in the immutable snapshot."),
    ("right_of_way", "No right-of-way annotation is present in the immutable snapshot."),
    ("driver_intent", "Driver intent cannot be inferred from these trajectories."),
    ("real_world_scale", "Camera calibration is unavailable; positions remain in pixels."),
    ("other_environmental_context", "Other environmental variables require annotations that are not in this snapshot."),
)


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number.")
    return result


def _read_snapshot(snapshot: dict) -> tuple[dict, list[list[float]], list[list[float]], list[dict], list[dict]]:
    if not isinstance(snapshot, dict):
        raise ValueError("An immutable episode snapshot object is required.")
    try:
        payload = {key: snapshot[key] for key in _SNAPSHOT_FINGERPRINT_FIELDS}
        fingerprint = str(snapshot["input_fingerprint"])
        start_frame = int(snapshot["start_frame"])
        start_time = _finite_number(snapshot["start_time_seconds"], "Episode start time")
        end_frame = int(snapshot["end_frame"])
        end_time = _finite_number(snapshot["end_time_seconds"], "Episode end time")
        track_data = snapshot["track_data"]
        pedestrian_data = track_data["pedestrian"]
        vehicle_data = track_data["vehicle"]
        pedestrian_observations = pedestrian_data["observations"]
        vehicle_observations = vehicle_data["observations"]
        pedestrian_id = int(pedestrian_data["track_id"])
        vehicle_id = int(vehicle_data["track_id"])
        video_id = str(snapshot["video_id"])
        interaction = str(snapshot["interaction_id"])
        episode = str(snapshot["episode_id"])
        units = snapshot["units"]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Episode snapshot is missing required identity, bounds, units, or tracks.") from exc

    if snapshot.get("completion_state", "COMPLETE") != "COMPLETE":
        raise ValueError("Only a complete episode snapshot can be diagnosed.")
    if not verify_episode_input_fingerprint({**payload, "input_fingerprint": fingerprint}):
        raise ValueError("Episode snapshot fingerprint validation failed.")
    if interaction != make_interaction_id(video_id, pedestrian_id, vehicle_id):
        raise ValueError("Snapshot pair identity does not match its video and tracks.")
    if episode != make_episode_identity(interaction, start_frame):
        raise ValueError("Snapshot episode identity does not match its pair and start frame.")
    if start_frame < 0 or end_frame < start_frame or start_time < 0 or end_time < start_time:
        raise ValueError("Episode snapshot bounds are invalid.")
    if not isinstance(units, dict) or units.get("time") != "s" or units.get("position") != "px":
        raise ValueError("Snapshot units must identify seconds and image-plane pixels.")

    def parse_track(observations: object, label: str) -> tuple[list[list[float]], list[dict]]:
        if not isinstance(observations, list):
            raise ValueError(f"{label} observations must be a list.")
        path: list[list[float]] = []
        measured: list[dict] = []
        for item in observations:
            if not isinstance(item, dict):
                continue
            try:
                frame = int(item["frame"])
                timestamp = _finite_number(item["time_seconds"], f"{label} timestamp")
                x = _finite_number(item["x_px"], f"{label} x position")
                y = _finite_number(item["y_px"], f"{label} y position")
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if frame < 0 or timestamp < 0:
                continue
            point = [timestamp, x, y]
            path.append(point)
            record = {"frame": frame, "time_seconds": timestamp, "position_px": [x, y]}
            box = item.get("box_px")
            if isinstance(box, list) and len(box) == 4:
                values = [_finite_number(value, f"{label} box coordinate") for value in box]
                record["bounding_box_px"] = values
            confidence = item.get("confidence")
            if confidence is not None:
                record["detection_confidence"] = _finite_number(confidence, f"{label} confidence")
            measured.append(record)

        path.sort(key=lambda point: point[0])
        measured.sort(key=lambda item: (item["frame"], item["time_seconds"]))
        if any(right[0] <= left[0] for left, right in zip(path, path[1:])):
            raise ValueError(f"{label} timestamps must be unique and increasing.")
        return path, measured

    pedestrian_path, pedestrian_measured = parse_track(pedestrian_observations, "Pedestrian")
    vehicle_path, vehicle_measured = parse_track(vehicle_observations, "Vehicle")
    clean = {
        **payload,
        "input_fingerprint": fingerprint,
        "completion_state": "COMPLETE",
    }
    clean["pedestrian_track_id"] = pedestrian_id
    clean["vehicle_track_id"] = vehicle_id
    clean["units"] = dict(units)
    return clean, pedestrian_path, vehicle_path, pedestrian_measured, vehicle_measured


def _synchronized_paths(
    pedestrian_path: list[list[float]],
    vehicle_path: list[list[float]],
    start_time: float,
) -> tuple[list[list[float]], list[list[float]]]:
    vehicle_by_time = {point[0]: point for point in vehicle_path}
    pairs = [
        (pedestrian, vehicle_by_time[pedestrian[0]])
        for pedestrian in pedestrian_path
        if pedestrian[0] >= start_time and pedestrian[0] in vehicle_by_time
    ]
    return [pair[0] for pair in pairs], [pair[1] for pair in pairs]


def _median_detection_radius(measured: list[dict]) -> float | None:
    radii = []
    for item in measured:
        box = item.get("bounding_box_px")
        if box is not None:
            radii.append(math.hypot(box[2] - box[0], box[3] - box[1]) / 2.0)
    if not radii:
        return None
    radii.sort()
    return radii[len(radii) // 2]


def _estimated_conflict_zone(
    cpa: dict | None,
    pedestrian_measured: list[dict],
    vehicle_measured: list[dict],
) -> tuple[tuple[float, float], float] | None:
    if cpa is None:
        return None
    pedestrian_radius = _median_detection_radius(pedestrian_measured)
    vehicle_radius = _median_detection_radius(vehicle_measured)
    if pedestrian_radius is None or vehicle_radius is None:
        return None
    center = (
        (cpa["pedestrian_cpa"][0] + cpa["vehicle_cpa"][0]) / 2.0,
        (cpa["pedestrian_cpa"][1] + cpa["vehicle_cpa"][1]) / 2.0,
    )
    radius = max((pedestrian_radius + vehicle_radius) / 2.0, cpa["d_cpa"] / 2.0, 1.0)
    return center, radius


def _measurement_pack(
    cpa: dict | None,
    pedestrian_path: list[list[float]],
    vehicle_path: list[list[float]],
    conflict_zone: tuple[tuple[float, float], float] | None,
) -> dict:
    if cpa is None:
        return {
            "t_cpa_seconds": None,
            "d_cpa_px": None,
            "ttc_seconds": None,
            "closing_rate_px_per_second": None,
            "risk_score": None,
            "risk_time_component": None,
            "risk_distance_component": None,
            "pet_seconds": None,
            "vehicle_speed_px_per_second": None,
        }
    index = next(
        (i for i, point in enumerate(pedestrian_path) if point[0] == cpa["frame_time"]),
        None,
    )
    speed = None
    if index is not None:
        velocity = _velocity_at(vehicle_path, index)
        if velocity is not None:
            speed = math.hypot(*velocity)
    pet = None
    if conflict_zone is not None:
        pet = calculate_pet(
            pedestrian_path, vehicle_path, conflict_zone[0], conflict_zone[1]
        )
    return {
        "frame_time_seconds": cpa["frame_time"],
        "t_cpa_seconds": cpa["t_cpa"],
        "d_cpa_px": cpa["d_cpa"],
        "ttc_seconds": cpa["ttc"],
        "closing_rate_px_per_second": cpa["closing_rate"],
        "risk_score": cpa["risk_score"],
        "risk_time_component": cpa["time_risk"],
        "risk_distance_component": cpa["distance_risk"],
        "risk_level": risk_level(cpa["risk_score"]),
        "pet_seconds": pet,
        "vehicle_speed_px_per_second": speed,
    }


def _differences(baseline: dict, scenario: dict) -> dict:
    output = {}
    for key, baseline_value in baseline.items():
        scenario_value = scenario.get(key)
        if (
            isinstance(baseline_value, (int, float))
            and not isinstance(baseline_value, bool)
            and isinstance(scenario_value, (int, float))
            and not isinstance(scenario_value, bool)
        ):
            output[key] = float(scenario_value) - float(baseline_value)
        else:
            output[key] = None
    return output


def _scenario_record(
    name: str,
    parameters: dict,
    baseline: dict,
    counterfactual: dict | None,
    assumptions: list[str],
    limitations: list[str],
    explanation: str,
    input_fingerprint: str,
    status: str = "AVAILABLE",
) -> dict:
    differences = _differences(baseline, counterfactual or {}) if counterfactual is not None else {
        key: None for key in baseline
    }
    scenario_data = {
        "model_version": MODEL_VERSION,
        "input_fingerprint": input_fingerprint,
        "intervention_parameters": parameters,
        "assumptions": assumptions,
    }
    result_data = {
        "status": status,
        "baseline_measurements": baseline,
        "counterfactual_measurements": counterfactual,
        "metric_differences": differences,
        "risk_score_difference": differences.get("risk_score"),
        "explanation": explanation,
        "limitations": limitations,
    }
    return {
        "scenario_name": name,
        "scenario_version": SCENARIO_VERSION,
        "status": status,
        "baseline_measurements": baseline,
        "intervention_parameters": parameters,
        "counterfactual_measurements": counterfactual,
        "metric_differences": differences,
        "risk_score_difference": differences.get("risk_score"),
        "explanation": explanation,
        "assumptions": assumptions,
        "limitations": limitations,
        # These two values can be passed directly to the Stage B repository API.
        "scenario_data": scenario_data,
        "result_data": result_data,
    }


def _scenario_explanation(name: str, baseline: dict, counterfactual: dict | None) -> str:
    if counterfactual is None or baseline.get("risk_score") is None or counterfactual.get("risk_score") is None:
        return f"{name} could not be compared because the required trajectory metrics were unavailable."
    before = baseline["risk_score"]
    after = counterfactual["risk_score"]
    delta = after - before
    direction = "decreased" if delta < -ZERO_INTERVENTION_TOLERANCE else (
        "increased" if delta > ZERO_INTERVENTION_TOLERANCE else "was unchanged"
    )
    return (
        f"Under this specified image-plane scenario, the rule-based risk score {direction} "
        f"from {before:.3f} to {after:.3f} (scenario minus baseline: {delta:+.3f}). "
        "This deterministic calculation is not a collision probability or a validated causal effect."
    )


def _braking_paths(
    pedestrian_path: list[list[float]],
    vehicle_path: list[list[float]],
    delay_seconds: float,
    deceleration_px_s2: float,
) -> tuple[list[list[float]], list[list[float]]] | None:
    """Apply constant image-plane deceleration using the capped braking helper."""
    if deceleration_px_s2 == 0.0:
        return [point[:] for point in pedestrian_path], [point[:] for point in vehicle_path]

    if not vehicle_path:
        return None
    braking_time = vehicle_path[0][0] + delay_seconds
    position = _position_on_path(vehicle_path, braking_time)
    velocity = _velocity_on_path(vehicle_path, braking_time)
    if position is None or velocity is None:
        return None
    speed = math.hypot(*velocity)
    if speed <= 0:
        return None
    direction = (velocity[0] / speed, velocity[1] / speed)
    simulated_vehicle = []
    for timestamp, x, y in vehicle_path:
        if timestamp < braking_time:
            simulated_vehicle.append([timestamp, x, y])
            continue
        elapsed = timestamp - braking_time
        distance = braking_displacement(speed, deceleration_px_s2, elapsed)
        simulated_vehicle.append([
            timestamp,
            position[0] + direction[0] * distance,
            position[1] + direction[1] * distance,
        ])
    return [point[:] for point in pedestrian_path], simulated_vehicle


def _position_on_path(path: list[list[float]], timestamp: float) -> tuple[float, float] | None:
    if timestamp < path[0][0] or timestamp > path[-1][0]:
        return None
    for before, after in zip(path, path[1:]):
        if before[0] <= timestamp <= after[0]:
            duration = after[0] - before[0]
            if duration <= 0:
                return None
            fraction = (timestamp - before[0]) / duration
            return (
                before[1] + (after[1] - before[1]) * fraction,
                before[2] + (after[2] - before[2]) * fraction,
            )
    return None


def _velocity_on_path(path: list[list[float]], timestamp: float) -> tuple[float, float] | None:
    for before, after in zip(path, path[1:]):
        if before[0] <= timestamp <= after[0] and after[0] > before[0]:
            duration = after[0] - before[0]
            return (
                (after[1] - before[1]) / duration,
                (after[2] - before[2]) / duration,
            )
    return None


def _recommendations(scenarios: list[dict], baseline: dict) -> list[dict]:
    recommendations = []
    if baseline.get("ttc_seconds") is not None and baseline["ttc_seconds"] <= TTC_MAX_SECONDS:
        recommendations.append({
            "category": "general_preventive_guidance",
            "evidence": f"The rule-based TTC estimate was {baseline['ttc_seconds']:.2f} s.",
            "recommendation": "Consider reducing vehicle speed near pedestrian conflict areas when short separation times are observed.",
            "qualification": "General guidance; this image-plane estimate does not guarantee collision prevention.",
        })

    suggestions = {
        "reduced_vehicle_speed": "In this reduced-displacement scenario, consider evaluating a lower approach speed near comparable pedestrian conflicts.",
        "earlier_braking": "In this assumed braking scenario, consider evaluating earlier braking when a pedestrian conflict is detected.",
        "alternative_pedestrian_crossing_time": "In this timing scenario, adjusted crossing timing may reduce the estimated trajectory conflict.",
    }
    for scenario in scenarios:
        delta = scenario.get("risk_score_difference")
        separation_change = scenario.get("metric_differences", {}).get("d_cpa_px")
        improved = isinstance(delta, (int, float)) and delta < -ZERO_INTERVENTION_TOLERANCE
        if scenario.get("scenario_name") in {
            "earlier_braking", "alternative_pedestrian_crossing_time"
        }:
            improved = improved and isinstance(separation_change, (int, float)) and (
                separation_change > ZERO_INTERVENTION_TOLERANCE
            )
        if (
            scenario.get("status") == "AVAILABLE"
            and improved
        ):
            recommendations.append({
                "category": "counterfactual_suggestion",
                "scenario": scenario["scenario_name"],
                "evidence": scenario["explanation"],
                "recommendation": suggestions[scenario["scenario_name"]],
                "qualification": "Simulated on recorded image-plane trajectories; not a proven real-world collision-prevention guarantee.",
            })
    return recommendations


def calculate_episode_diagnostics(
    snapshot: dict,
    *,
    speed_reduction_percent: float = 20.0,
    braking_delay_seconds: float = 0.2,
    deceleration_px_s2: float = 20.0,
    pedestrian_time_shift_seconds: float = 0.2,
) -> dict:
    """Calculate deterministic factors, explanations, and three scenarios.

    The snapshot must be complete and fingerprint-valid. Scenario parameters
    are explicit assumptions; they are not inferred from the video.
    """
    reduction = _finite_number(speed_reduction_percent, "Speed reduction percent")
    brake_delay = _finite_number(braking_delay_seconds, "Braking delay")
    deceleration = _finite_number(deceleration_px_s2, "Braking deceleration")
    time_shift = _finite_number(pedestrian_time_shift_seconds, "Pedestrian time shift")
    if not 0.0 <= reduction <= 100.0:
        raise ValueError("Speed reduction must be between 0 and 100 percent.")
    if brake_delay < 0 or deceleration < 0:
        raise ValueError("Braking delay and deceleration must be non-negative.")

    data, full_pedestrian, full_vehicle, measured_pedestrian, measured_vehicle = _read_snapshot(snapshot)
    pedestrian_path, vehicle_path = _synchronized_paths(
        full_pedestrian, full_vehicle, data["start_time_seconds"]
    )
    shared_observation_count = len(pedestrian_path)
    base_output = {
        "interaction_id": data["interaction_id"],
        "episode_id": data["episode_id"],
        "input_fingerprint": data["input_fingerprint"],
        "model_version": MODEL_VERSION,
        "measured_factors": {
            "pedestrian": {"track_id": data["pedestrian_track_id"], "observations": measured_pedestrian},
            "vehicle": {"track_id": data["vehicle_track_id"], "observations": measured_vehicle},
            "episode_bounds": {
                "start_frame": data["start_frame"], "start_time_seconds": data["start_time_seconds"],
                "end_frame": data["end_frame"], "end_time_seconds": data["end_time_seconds"],
                "close_reason": data["close_reason"],
            },
        },
        "assumed_factors": [
            {"name": "constant_velocity_projection", "value": True,
             "description": "CPA/TTC projection holds measured local velocity constant."},
            {"name": "straight_line_motion", "value": True,
             "description": "Kinematic projections use straight image-plane paths."},
        ],
        "unavailable_factors": [
            {"name": name, "reason": reason} for name, reason in _UNAVAILABLE_CONTEXT
        ],
        "units": {
            "position": "image-plane px", "time": "s", "velocity": "image-plane px/s",
            "deceleration": "image-plane px/s^2", "risk_score": "unitless rule-based score",
        },
        "limitations": [
            "This deterministic kinematic SCM is not a scientifically validated causal-effect model.",
            "The rule-based risk score is not a collision probability.",
            "Image-plane pixels cannot be interpreted as metres or real-world vehicle speeds without camera calibration.",
            "Unannotated visibility, road conditions, signals, right of way, and intent are unavailable.",
        ],
        "zero_intervention_tolerance": ZERO_INTERVENTION_TOLERANCE,
    }

    if shared_observation_count < 2:
        return {
            **base_output,
            "analysis_summary": "Insufficient synchronized episode trajectory observations for kinematic diagnostics.",
            "derived_factors": {"synchronized_observation_count": shared_observation_count},
            "causal_relationships": [],
            "contributing_factors": [],
            "counterfactual_scenarios": [],
            "recommendations": [],
            "calculation_status": "INSUFFICIENT_DATA",
        }

    baseline_cpa = calculate_cpa_metrics(pedestrian_path, vehicle_path)
    conflict_zone = _estimated_conflict_zone(
        baseline_cpa, measured_pedestrian, measured_vehicle
    )
    baseline_measurements = _measurement_pack(
        baseline_cpa, pedestrian_path, vehicle_path, conflict_zone
    )
    derived_factors: dict[str, Any] = {
        "synchronized_observation_count": shared_observation_count,
        "baseline_metrics": baseline_measurements,
        "rule_score_parameters": {
            "time_scale_seconds": TTC_MAX_SECONDS,
            "distance_scale_px": RISK_DISTANCE_SCALE_PX,
            "time_weight": 0.5,
            "distance_weight": 0.5,
        },
        "velocity_estimation_method": (
            "Existing local least-squares image-plane velocity fit with a 0.5 s window; "
            "pre-episode context is used when it falls within that fit window."
        ),
    }

    first_episode_time = pedestrian_path[0][0]
    first_pedestrian_index = next(
        (i for i, point in enumerate(full_pedestrian) if point[0] == first_episode_time),
        None,
    )
    first_vehicle_index = next(
        (i for i, point in enumerate(full_vehicle) if point[0] == first_episode_time),
        None,
    )
    pedestrian_start_velocity = (
        _velocity_at(full_pedestrian, first_pedestrian_index)
        if first_pedestrian_index is not None else None
    )
    vehicle_start_velocity = (
        _velocity_at(full_vehicle, first_vehicle_index)
        if first_vehicle_index is not None else None
    )
    derived_factors["pedestrian_velocity_at_episode_start_px_per_second"] = (
        list(pedestrian_start_velocity) if pedestrian_start_velocity is not None else None
    )
    derived_factors["vehicle_velocity_at_episode_start_px_per_second"] = (
        list(vehicle_start_velocity) if vehicle_start_velocity is not None else None
    )
    derived_factors["episode_start_velocity_uses_pre_episode_context"] = any(
        point[0] < first_episode_time and first_episode_time - point[0] <= 0.25
        for point in (*full_pedestrian, *full_vehicle)
    )

    relative = None
    if baseline_cpa is not None:
        cpa_time = baseline_cpa["frame_time"]
        ped_index = next((i for i, point in enumerate(full_pedestrian) if point[0] == cpa_time), None)
        veh_index = next((i for i, point in enumerate(full_vehicle) if point[0] == cpa_time), None)
        if ped_index is not None and veh_index is not None:
            ped_velocity = _velocity_at(full_pedestrian, ped_index)
            veh_velocity = _velocity_at(full_vehicle, veh_index)
            ped_position = next(point[1:] for point in full_pedestrian if point[0] == cpa_time)
            veh_position = next(point[1:] for point in full_vehicle if point[0] == cpa_time)
            if ped_velocity is not None and veh_velocity is not None:
                relative = {
                    "frame_time_seconds": cpa_time,
                    "pedestrian_velocity_px_per_second": list(ped_velocity),
                    "vehicle_velocity_px_per_second": list(veh_velocity),
                    "relative_position_px": [ped_position[0] - veh_position[0], ped_position[1] - veh_position[1]],
                    "relative_velocity_px_per_second": [ped_velocity[0] - veh_velocity[0], ped_velocity[1] - veh_velocity[1]],
                }
    derived_factors["relative_motion_at_cpa"] = relative
    if conflict_zone is not None:
        base_output["assumed_factors"].append({
            "name": "estimated_conflict_zone_for_pet",
            "value": {
                "center_px": list(conflict_zone[0]),
                "radius_px": conflict_zone[1],
            },
            "description": (
                "Uses the existing deterministic method: CPA midpoint and median "
                "detection-box radii. The zone remains fixed for each what-if scenario."
            ),
        })
    if baseline_measurements["pet_seconds"] is None:
        reason = (
            "Bounding-box measurements were unavailable, so the estimated conflict-zone method could not be applied."
            if conflict_zone is None else
            "The recorded paths did not provide one usable occupancy interval per participant in the estimated conflict zone."
        )
        derived_factors["pet_availability"] = {"status": "UNAVAILABLE", "reason": reason}
        base_output["unavailable_factors"].append({"name": "post_encroachment_time", "reason": reason})
    else:
        derived_factors["pet_availability"] = {
            "status": "AVAILABLE",
            "method": "Existing signed occupancy-gap calculation in an estimated CPA/bounding-box conflict zone.",
        }

    event = {
        "pedestrian_path": full_pedestrian,
        "vehicle_path": full_vehicle,
        "time_seconds": data["start_time_seconds"],
        "conflict_zone": (
            {"center": list(conflict_zone[0]), "radius": conflict_zone[1]}
            if conflict_zone is not None else None
        ),
    }
    scenario_records: list[dict] = []
    scenario_configs = [
        ("reduced_vehicle_speed", "Reduce vehicle speed", reduction, "A percentage reduction in vehicle image-plane displacement from the episode window start."),
        ("earlier_braking", "Earlier braking", (brake_delay, deceleration), "Braking begins after the configured delay and follows constant deceleration in a straight image-plane direction."),
        ("alternative_pedestrian_crossing_time", "Alternative pedestrian timing", time_shift, "Pedestrian positions are interpolated only within recorded samples; out-of-range times are omitted."),
    ]

    # Existing engine calculations are reused for displacement scaling and
    # observed-sample pedestrian timing. Interactive page behavior is untouched.
    for scenario_name, engine_name, intervention, assumption in scenario_configs:
        params: dict
        if scenario_name == "reduced_vehicle_speed":
            params = {"vehicle_displacement_reduction_percent": reduction}
            try:
                simulated = _simulate(event, engine_name, reduction, data["start_time_seconds"])
                counterfactual = _measurement_pack(
                    simulated["scenario"]["cpa"], simulated["scenario_pedestrian"],
                    simulated["scenario_vehicle"], conflict_zone,
                )
            except ValueError:
                counterfactual = None
        elif scenario_name == "alternative_pedestrian_crossing_time":
            params = {"pedestrian_time_shift_seconds": time_shift}
            try:
                simulated = _simulate(event, engine_name, time_shift, data["start_time_seconds"])
                counterfactual = _measurement_pack(
                    simulated["scenario"]["cpa"], simulated["scenario_pedestrian"],
                    simulated["scenario_vehicle"], conflict_zone,
                )
            except ValueError:
                counterfactual = None
        else:
            params = {
                "braking_delay_seconds": brake_delay,
                "assumed_deceleration_px_per_second_squared": deceleration,
                "deceleration_units": "image-plane px/s^2",
            }
            simulated_paths = _braking_paths(
                pedestrian_path, vehicle_path, brake_delay, deceleration
            )
            if simulated_paths is None:
                counterfactual = None
            else:
                simulated_pedestrian, simulated_vehicle = simulated_paths
                cpa = calculate_cpa_metrics(simulated_pedestrian, simulated_vehicle)
                counterfactual = _measurement_pack(
                    cpa, simulated_pedestrian, simulated_vehicle, conflict_zone
                )

        if (
            counterfactual is None
            or baseline_measurements.get("risk_score") is None
            or counterfactual.get("risk_score") is None
        ):
            status = "NOT_EVALUATED"
        else:
            status = "AVAILABLE"

        limitations = []

        if status == "NOT_EVALUATED":
            limitations.append(
                "A comparable baseline and counterfactual risk "
                "score could not be established from the "
                "recorded synchronized trajectories."
            )

        if scenario_name == "earlier_braking":
            limitations.append("Deceleration is an explicit image-plane assumption, not a measured vehicle braking capability.")
        explanation = _scenario_explanation(
            engine_name, baseline_measurements, counterfactual
        )
        scenario_records.append(_scenario_record(
            scenario_name, params, baseline_measurements, counterfactual,
            [assumption], limitations, explanation,
            data["input_fingerprint"], status,
        ))

    contributing_factors = []
    if baseline_cpa is not None:
        if qualifies_near_miss(baseline_cpa):
            contributing_factors.append({
                "factor": "estimated_closest_approach",
                "evidence": {
                    "d_cpa_px": baseline_cpa["d_cpa"],
                    "t_cpa_seconds": baseline_cpa["t_cpa"],
                    "rule_distance_limit_px": CPA_MAX_DISTANCE_PX,
                    "rule_time_limit_seconds": TTC_MAX_SECONDS,
                },
                "explanation": (
                    f"The recorded synchronized paths project a closest separation of "
                    f"{baseline_cpa['d_cpa']:.1f} px in {baseline_cpa['t_cpa']:.2f} s "
                    "under the existing constant-velocity rule."
                ),
            })
        if baseline_cpa["ttc"] <= TTC_MAX_SECONDS:
            contributing_factors.append({
                "factor": "short_rule_based_ttc",
                "evidence": {"ttc_seconds": baseline_cpa["ttc"]},
                "explanation": f"The rule-based TTC estimate is {baseline_cpa['ttc']:.2f} s.",
            })
        if baseline_cpa["closing_rate"] > 0:
            contributing_factors.append({
                "factor": "relative_closing_motion",
                "evidence": {
                    "closing_rate_px_per_second": baseline_cpa["closing_rate"],
                    "risk_time_component": baseline_cpa["time_risk"],
                },
                "explanation": (
                    f"At the selected candidate frame, the observed relative motion has a derived closing rate of "
                    f"{baseline_cpa['closing_rate']:.2f} px/s; this feeds the rule's "
                    f"time-related component ({baseline_cpa['time_risk']:.3f})."
                ),
            })
        if baseline_measurements["pet_seconds"] is not None:
            contributing_factors.append({
                "factor": "estimated_zone_occupancy_gap",
                "evidence": {"pet_seconds": baseline_measurements["pet_seconds"]},
                "explanation": f"The measured paths produce a signed PET estimate of {baseline_measurements['pet_seconds']:.3f} s in the estimated conflict zone.",
            })
    if _UNAVAILABLE_CONTEXT:
        contributing_factors.append({
            "factor": "unavailable_context",
            "evidence": {"unavailable_factor_count": len(_UNAVAILABLE_CONTEXT)},
            "explanation": "Some contextual factors could not be evaluated because annotations were unavailable.",
        })

    relationships = [
        {
            "from": ["relative_position_px", "relative_velocity_px_per_second"],
            "to": "t_cpa_seconds",
            "equation": "t_cpa = -dot(relative_position, relative_velocity) / squared_norm(relative_velocity)",
            "interpretation": "Constant-velocity projection within the recorded image plane.",
        },
        {
            "from": ["t_cpa_seconds", "d_cpa_px"],
            "to": "risk_score",
            "equation": "0.5 * time_risk + 0.5 * distance_risk",
            "interpretation": "Existing deterministic rule score; not a causal effect or collision probability.",
        },
    ]
    summary = (
        "Deterministic image-plane kinematic summary: "
        + (
            f"estimated TTC {baseline_cpa['ttc']:.2f} s, tCPA {baseline_cpa['t_cpa']:.2f} s, "
            f"dCPA {baseline_cpa['d_cpa']:.1f} px, and rule-based score {baseline_cpa['risk_score']:.3f}."
            if baseline_cpa is not None else
            "no forward-closing CPA/TTC candidate was available from the synchronized paths."
        )
    )
    return {
        **base_output,
        "analysis_summary": summary,
        "derived_factors": derived_factors,
        "causal_relationships": relationships,
        "contributing_factors": contributing_factors,
        "counterfactual_scenarios": scenario_records,
        "recommendations": _recommendations(scenario_records, baseline_measurements),
        "calculation_status": "COMPLETE" if baseline_cpa is not None else "CPA_UNAVAILABLE",
    }
