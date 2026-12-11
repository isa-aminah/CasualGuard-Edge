"""Reusable counterfactual trajectory simulation calculations."""

import math

from app.video_processing import calculate_cpa_metrics, calculate_pet
from app.braking import braking_displacement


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
            valid_points.append([float(value) for value in point[:3]])
    return sorted(valid_points, key=lambda point: point[0])


def _position_at(path: list[list[float]], time: float) -> tuple[float, float] | None:
    if not path or time < path[0][0] or time > path[-1][0]:
        return None
    for index in range(1, len(path)):
        before, after = path[index - 1], path[index]
        if before[0] <= time <= after[0]:
            duration = after[0] - before[0]
            if duration <= 0:
                return after[1], after[2]
            fraction = (time - before[0]) / duration
            return (
                before[1] + (after[1] - before[1]) * fraction,
                before[2] + (after[2] - before[2]) * fraction,
            )
    return path[-1][1], path[-1][2]


def _velocity_at(path: list[list[float]], time: float) -> tuple[float, float] | None:
    for before, after in zip(path, path[1:]):
        if before[0] <= time <= after[0] and after[0] > before[0]:
            duration = after[0] - before[0]
            return (
                (after[1] - before[1]) / duration,
                (after[2] - before[2]) / duration,
            )
    return None


def _synchronized_paths(event: dict, start_time: float) -> tuple[list[list[float]], list[list[float]]]:
    pedestrian_path = _valid_path(event.get("pedestrian_path"))
    vehicle_path = _valid_path(event.get("vehicle_path"))
    vehicle_by_time = {point[0]: point for point in vehicle_path}
    synchronized = [
        (point, vehicle_by_time[point[0]])
        for point in pedestrian_path
        if point[0] in vehicle_by_time and point[0] >= start_time
    ]
    return (
        [pedestrian for pedestrian, _ in synchronized],
        [vehicle for _, vehicle in synchronized],
    )


def _pet(event: dict, pedestrian_path: list[list[float]], vehicle_path: list[list[float]]) -> float | None:
    conflict_zone = event.get("conflict_zone")
    if not isinstance(conflict_zone, dict):
        return None
    center = conflict_zone.get("center")
    radius = conflict_zone.get("radius")
    if (
        not isinstance(center, (list, tuple))
        or len(center) != 2
        or not isinstance(radius, (int, float))
    ):
        return None
    return calculate_pet(pedestrian_path, vehicle_path, tuple(center), float(radius))


def _path_speed(path: list[list[float]], time: float) -> float | None:
    velocity = _velocity_at(path, time)
    return math.hypot(*velocity) if velocity is not None else None


def _simulate(
    event: dict,
    scenario: str,
    value: float | tuple[float, float],
    selected_time: float | None = None,
) -> dict:
    """Recalculate baseline and intervention metrics on the same synchronized samples."""
    pedestrian_path = _valid_path(event.get("pedestrian_path"))
    vehicle_path = _valid_path(event.get("vehicle_path"))
    if len(pedestrian_path) < 2 or len(vehicle_path) < 2:
        raise ValueError("This event does not contain enough trajectory points to simulate.")

    if selected_time is None:
        selected_time = float(event.get("time_seconds", pedestrian_path[0][0]))
    baseline_pedestrian, baseline_vehicle = _synchronized_paths(event, selected_time)
    if len(baseline_pedestrian) < 2:
        raise ValueError("The selected observation has fewer than two synchronized future track samples.")

    selected_time = baseline_pedestrian[0][0]
    baseline_cpa = calculate_cpa_metrics(baseline_pedestrian, baseline_vehicle)
    baseline_pet = _pet(event, baseline_pedestrian, baseline_vehicle)
    baseline_speed = _path_speed(baseline_vehicle, selected_time)

    scenario_pedestrian: list[list[float]] = []
    scenario_vehicle: list[list[float]] = []
    vehicle_start = (baseline_vehicle[0][1], baseline_vehicle[0][2])

    brake_delay, deceleration = value if isinstance(value, tuple) else (0.0, 0.0)
    brake_time = selected_time + brake_delay
    brake_position = _position_at(baseline_vehicle, brake_time)
    brake_velocity = _velocity_at(baseline_vehicle, brake_time)
    brake_speed = math.hypot(*brake_velocity) if brake_velocity is not None else None
    brake_direction = (
        (brake_velocity[0] / brake_speed, brake_velocity[1] / brake_speed)
        if brake_velocity is not None and brake_speed and brake_speed > 0
        else None
    )

    for pedestrian_point, vehicle_point in zip(baseline_pedestrian, baseline_vehicle):
        time = vehicle_point[0]
        pedestrian_position = (pedestrian_point[1], pedestrian_point[2])
        simulated_vehicle = (vehicle_point[1], vehicle_point[2])

        if scenario == "Reduce vehicle speed":
            reduction = float(value)
            factor = 1.0 - reduction / 100.0
            simulated_vehicle = (
                vehicle_start[0] + (vehicle_point[1] - vehicle_start[0]) * factor,
                vehicle_start[1] + (vehicle_point[2] - vehicle_start[1]) * factor,
            )
        elif (
            scenario == "Earlier braking"
            and float(deceleration) > 0
            and brake_position is not None
            and brake_direction is not None
            and brake_speed is not None
            and time >= brake_time
        ):
            elapsed = time - brake_time
            traveled = braking_displacement(brake_speed, float(deceleration), elapsed)
            simulated_vehicle = (
                brake_position[0] + brake_direction[0] * traveled,
                brake_position[1] + brake_direction[1] * traveled,
            )
        elif scenario == "Alternative pedestrian timing":
            shift = float(value)
            shifted_position = _position_at(pedestrian_path, time - shift)
            if shifted_position is None:
                continue
            pedestrian_position = shifted_position

        scenario_pedestrian.append([time, *pedestrian_position])
        scenario_vehicle.append([time, *simulated_vehicle])

    if len(scenario_pedestrian) < 2:
        raise ValueError("The chosen pedestrian time shift leaves fewer than two overlapping track samples.")

    scenario_cpa = calculate_cpa_metrics(scenario_pedestrian, scenario_vehicle)
    scenario_pet = _pet(event, scenario_pedestrian, scenario_vehicle)
    return {
        "selected_time": selected_time,
        "simulation_horizon": baseline_pedestrian[-1][0] - selected_time,
        "time_step": (
            baseline_pedestrian[1][0] - baseline_pedestrian[0][0]
            if len(baseline_pedestrian) > 1
            else None
        ),
        "baseline": {
            "cpa": baseline_cpa,
            "pet": baseline_pet,
            "vehicle_speed": baseline_speed,
        },
        "scenario": {
            "cpa": scenario_cpa,
            "pet": scenario_pet,
            "vehicle_speed": _path_speed(scenario_vehicle, selected_time),
        },
        "pedestrian": baseline_pedestrian,
        "vehicle": baseline_vehicle,
        "scenario_pedestrian": scenario_pedestrian,
        "scenario_vehicle": scenario_vehicle,
    }
