"""Deterministic, episode-scoped kinematic diagnostics and counterfactuals.

This is an explanatory image-plane model, not a validated causal-effect model.
Its rule-based risk score is not a collision probability.
"""

from __future__ import annotations

import math
from typing import Any

from app.counterfactual_engine import (
    _simulate,
    SimulationUnavailableError,
)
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
    _velocity_samples,
    calculate_cpa_metrics,
    calculate_pet,
    qualifies_near_miss,
    risk_level,
)


from app.versions import MODEL_VERSION, SCENARIO_VERSION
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
        context_start_frame = int(snapshot["context_start_frame"])
        context_start_time = _finite_number(
            snapshot["context_start_time_seconds"],
            "Context start time",
        )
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
    if (
        context_start_frame < 0
        or context_start_frame > start_frame
        or context_start_time < 0
        or context_start_time > start_time
    ):
        raise ValueError("Episode snapshot context bounds are invalid.")
    if not isinstance(units, dict) or units.get("time") != "s" or units.get("position") != "px":
        raise ValueError("Snapshot units must identify seconds and image-plane pixels.")

    def parse_track(observations: object, label: str) -> tuple[list[list[float]], list[dict]]:
        if not isinstance(observations, list):
            raise ValueError(f"{label} observations must be a list.")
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
            if not (
                context_start_frame <= frame <= end_frame
                and context_start_time <= timestamp <= end_time
            ):
                continue

            if timestamp < start_time:
                if frame >= start_frame:
                    continue
            elif frame < start_frame:
                continue
            record = {"frame": frame, "time_seconds": timestamp, "position_px": [x, y]}
            box = item.get("box_px")
            if isinstance(box, list) and len(box) == 4:
                values = [_finite_number(value, f"{label} box coordinate") for value in box]
                record["bounding_box_px"] = values
            confidence = item.get("confidence")
            if confidence is not None:
                record["detection_confidence"] = _finite_number(confidence, f"{label} confidence")
            measured.append(record)

        by_frame = {}
        by_time = {}

        for record in measured:
            frame = record["frame"]
            timestamp = record["time_seconds"]

            if frame in by_frame:
                if by_frame[frame] != record:
                    raise ValueError(
                        f"{label} has conflicting observations "
                        "for the same frame."
                    )
                continue

            if timestamp in by_time:
                raise ValueError(
                    f"{label} has multiple frames "
                    "with the same timestamp."
                )

            by_frame[frame] = record
            by_time[timestamp] = record

        measured = sorted(
            by_frame.values(),
            key=lambda item: item["frame"],
        )

        if any(
            right["time_seconds"] <= left["time_seconds"]
            for left, right in zip(measured, measured[1:])
        ):
            raise ValueError(
                f"{label} timestamps must increase "
                "with recorded frame numbers."
            )

        path = [
            [
                record["time_seconds"],
                *record["position_px"],
            ]
            for record in measured
        ]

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
    pedestrian_measured: list[dict],
    vehicle_measured: list[dict],
    start_frame: int,
    end_frame: int,
    start_time: float,
    end_time: float,
) -> tuple[list[list[float]], list[list[float]]]:

    vehicle_by_sample = {
        (item["frame"], item["time_seconds"]): item
        for item in vehicle_measured
    }

    pedestrian_path = []
    vehicle_path = []

    for pedestrian in pedestrian_measured:
        frame = pedestrian["frame"]
        timestamp = pedestrian["time_seconds"]

        if not (
            start_frame <= frame <= end_frame
            and start_time <= timestamp <= end_time
        ):
            continue

        vehicle = vehicle_by_sample.get(
            (frame, timestamp)
        )

        if vehicle is None:
            continue

        pedestrian_path.append([
            timestamp,
            *pedestrian["position_px"],
        ])

        vehicle_path.append([
            timestamp,
            *vehicle["position_px"],
        ])

    return pedestrian_path, vehicle_path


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
            "frame_time_seconds": None,
            "risk_level": None,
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

def _validate_measurements(measurements: dict) -> None:
    for key, value in measurements.items():
        if key == "risk_level" or value is None:
            continue

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"Invalid scenario measurement: {key}"
            )

    for key in (
        "risk_score",
        "risk_time_component",
        "risk_distance_component",
    ):
        value = measurements.get(key)

        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError(
                f"Risk measurement outside [0, 1]: {key}"
            )

    score = measurements.get("risk_score")
    category = measurements.get("risk_level")

    if score is None:
        if category is not None:
            raise ValueError(
                "Unavailable risk cannot have a risk category."
            )
    elif category != risk_level(score):
        raise ValueError(
            "Risk category does not match risk score."
        )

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
    if name not in {
        "reduced_vehicle_speed",
        "earlier_braking",
        "alternative_pedestrian_crossing_time",
    }:
        raise ValueError("Unknown diagnostic scenario.")

    if status not in {"AVAILABLE", "NOT_EVALUATED"}:
        raise ValueError("Invalid scenario availability status.")

    _validate_measurements(baseline)

    if counterfactual is not None:
        _validate_measurements(counterfactual)

        if set(baseline) != set(counterfactual):
            raise ValueError(
                "Baseline and counterfactual measurement fields differ."
            )

    comparable = (
        counterfactual is not None
        and baseline.get("risk_score") is not None
        and counterfactual.get("risk_score") is not None
    )

    if (status == "AVAILABLE") != comparable:
        raise ValueError(
            "Scenario status does not match measurement availability."
        )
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
        improved = (
            isinstance(delta, (int, float))
            and not isinstance(delta, bool)
            and math.isfinite(delta)
            and -1.0 <= delta < -ZERO_INTERVENTION_TOLERANCE
        )
        if scenario.get("scenario_name") in {
            "earlier_braking", "alternative_pedestrian_crossing_time"
        }:
            improved = (
                improved
                and isinstance(separation_change, (int, float))
                and not isinstance(separation_change, bool)
                and math.isfinite(separation_change)
                and separation_change > ZERO_INTERVENTION_TOLERANCE
            )
        if (
            scenario.get("status") == "AVAILABLE"
            and scenario.get("scenario_name") in suggestions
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
        measured_pedestrian,
        measured_vehicle,
        data["start_frame"],
        data["end_frame"],
        data["start_time_seconds"],
        data["end_time_seconds"],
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

    synchronized_times = {
        point[0] for point in pedestrian_path
    }

    synchronized_pedestrian_measured = [
        item
        for item in measured_pedestrian
        if item["time_seconds"] in synchronized_times
    ]

    synchronized_vehicle_measured = [
        item
        for item in measured_vehicle
        if item["time_seconds"] in synchronized_times
    ]

    baseline_cpa = calculate_cpa_metrics(
        pedestrian_path, vehicle_path
    )

    conflict_zone = _estimated_conflict_zone(
        baseline_cpa,
        synchronized_pedestrian_measured,
        synchronized_vehicle_measured,
    )
    baseline_measurements = _measurement_pack(
        baseline_cpa, pedestrian_path, vehicle_path, conflict_zone
    )
    derived_factors: dict[str, Any] = {
        "synchronized_observation_count": shared_observation_count,
        "baseline_metrics": baseline_measurements,
        "measurement_difference_definition": (
            "Counterfactual measurement minus baseline measurement. "
            "Baseline and counterfactual CPA candidates may occur "
            "at different timestamps. Vehicle speed differences "
            "therefore compare the respective CPA-reference speeds "
            "and do not necessarily represent a same-time speed change."
        ),
        "rule_score_parameters": {
            "time_scale_seconds": TTC_MAX_SECONDS,
            "distance_scale_px": RISK_DISTANCE_SCALE_PX,
            "time_weight": 0.5,
            "distance_weight": 0.5,
        },
        "velocity_estimation_method": (
            "Local least-squares image-plane velocity fit "
            "using a centered 0.5 s window, with adjacent "
            "observations as a fallback when fewer than "
            "two samples are available within the window."
        ),
        "velocity_reference_definitions": {
            "episode_start_velocity": (
                "Estimated at the first synchronized episode "
                "observation using available participant "
                "trajectory context."
            ),
            "cpa_reference_velocity": (
                "Estimated at the selected CPA candidate "
                "timestamp using synchronized episode "
                "observations only."
            ),
            "vehicle_speed_px_per_second": (
                "Magnitude of vehicle velocity at the "
                "respective baseline or counterfactual "
                "CPA candidate timestamp."
            ),
        },
    }

    first_episode_time = pedestrian_path[0][0]
    derived_factors[
        "episode_start_velocity_reference_time_seconds"
    ] = first_episode_time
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
        point[0] < data["start_time_seconds"]
        for path, index, velocity in (
            (
                full_pedestrian,
                first_pedestrian_index,
                pedestrian_start_velocity,
            ),
            (
                full_vehicle,
                first_vehicle_index,
                vehicle_start_velocity,
            ),
        )
        if index is not None and velocity is not None
        for point in _velocity_samples(path, index)
    )

    relative = None
    if baseline_cpa is not None:
        cpa_time = baseline_cpa["frame_time"]
        ped_index = next((i for i, point in enumerate(pedestrian_path) if point[0] == cpa_time), None)
        veh_index = next((i for i, point in enumerate(vehicle_path) if point[0] == cpa_time), None)
        if ped_index is not None and veh_index is not None:
            ped_velocity = _velocity_at(pedestrian_path, ped_index)
            veh_velocity = _velocity_at(vehicle_path, veh_index)
            ped_position = next(point[1:] for point in pedestrian_path if point[0] == cpa_time)
            veh_position = next(point[1:] for point in vehicle_path if point[0] == cpa_time)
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
                "Uses the baseline CPA midpoint and median detection-box "
                "radii from synchronized episode observations only. "
                "The zone remains fixed for each what-if scenario."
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

    pedestrian_pre_context = [
        point
        for point in full_pedestrian
        if point[0] < data["start_time_seconds"]
    ]

    event = {
        "pedestrian_path": pedestrian_pre_context + pedestrian_path,
        "vehicle_path": vehicle_path,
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
        ("alternative_pedestrian_crossing_time", "Alternative pedestrian timing", time_shift, "Pedestrian positions are interpolated only within recorded samples; the scenario is not evaluated if the complete baseline observation window cannot be preserved."),
    ]

    # Reuse the common counterfactual engine for all three interventions.
    for scenario_name, engine_name, intervention, assumption in scenario_configs:
        unavailable_reason = None
        params: dict
        if scenario_name == "reduced_vehicle_speed":
            params = {"vehicle_displacement_reduction_percent": reduction}
            try:
                simulated = _simulate(event, engine_name, reduction, data["start_time_seconds"])
                counterfactual = _measurement_pack(
                    simulated["scenario"]["cpa"], simulated["scenario_pedestrian"],
                    simulated["scenario_vehicle"], conflict_zone,
                )
            except SimulationUnavailableError as exc:
                counterfactual = None
                unavailable_reason = str(exc)
        elif scenario_name == "alternative_pedestrian_crossing_time":
            params = {"pedestrian_time_shift_seconds": time_shift}
            try:
                simulated = _simulate(event, engine_name, time_shift, data["start_time_seconds"])
                counterfactual = _measurement_pack(
                    simulated["scenario"]["cpa"], simulated["scenario_pedestrian"],
                    simulated["scenario_vehicle"], conflict_zone,
                )
            except SimulationUnavailableError as exc:
                counterfactual = None
                unavailable_reason = str(exc)
        else:
            params = {
                "braking_delay_seconds": brake_delay,
                "assumed_deceleration_px_per_second_squared": deceleration,
                "deceleration_units": "image-plane px/s^2",
            }
            try:
                simulated = _simulate(
                    event,
                    engine_name,
                    (brake_delay, deceleration),
                    data["start_time_seconds"],
                )
                counterfactual = _measurement_pack(
                    simulated["scenario"]["cpa"],
                    simulated["scenario_pedestrian"],
                    simulated["scenario_vehicle"],
                    conflict_zone,
                )
            except SimulationUnavailableError as exc:
                counterfactual = None
                unavailable_reason = str(exc)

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
            if baseline_measurements.get("risk_score") is None:
                limitations.append(
                    "Baseline CPA and rule-based risk score "
                    "could not be established."
                )

            if unavailable_reason is not None:
                limitations.append(unavailable_reason)

            elif counterfactual is None or counterfactual.get("risk_score") is None:
                limitations.append(
                    "Counterfactual CPA and rule-based risk score "
                    "could not be established."
                )

        if scenario_name == "earlier_braking":
            limitations.append("Deceleration is an explicit image-plane assumption, not a measured vehicle braking capability.")
        if status == "NOT_EVALUATED":
            explanation = (
                f"{engine_name} could not be evaluated. "
                + " ".join(limitations)
            )
        else:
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
                    f"{baseline_cpa['closing_rate']:.2f} px/s. "
                    "The rule's time-related risk component is calculated "
                    f"from tCPA ({baseline_cpa['time_risk']:.3f})."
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
