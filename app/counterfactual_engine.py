"""Reusable counterfactual trajectory simulation calculations."""

import math

from app.video_processing import calculate_cpa_metrics, calculate_pet
from app.braking import braking_displacement

class SimulationUnavailableError(ValueError):
    """A simulation cannot be evaluated using the recorded evidence."""


def _valid_path(path: object) -> list[list[float]]:
    if not isinstance(path, list):
        return []

    points_by_time = {}

    for point in path:
        if (
            isinstance(point, list)
            and len(point) >= 3
            and all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in point[:3]
            )
        ):
            normalized = [float(value) for value in point[:3]]
            timestamp = normalized[0]

            if timestamp in points_by_time:
                if points_by_time[timestamp] != normalized:
                    raise ValueError(
                        "Conflicting trajectory positions "
                        "at the same timestamp."
                    )
                continue

            points_by_time[timestamp] = normalized

    return sorted(
        points_by_time.values(),
        key=lambda point: point[0],
    )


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

def _finite_number(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def _validate_intervention(
    scenario: str,
    value: object,
) -> float | tuple[float, float]:
    if scenario == "Reduce vehicle speed":
        reduction = _finite_number(value, "Speed reduction")
        if not 0.0 <= reduction <= 100.0:
            raise ValueError("Speed reduction must be between 0 and 100 percent.")
        return reduction

    if scenario == "Earlier braking":
        if not isinstance(value, tuple) or len(value) != 2:
            raise ValueError(
                "Braking requires a delay and a deceleration."
            )

        delay = _finite_number(value[0], "Braking delay")
        deceleration = _finite_number(value[1], "Deceleration")

        if delay < 0 or deceleration < 0:
            raise ValueError(
                "Braking delay and deceleration must be nonnegative."
            )

        return delay, deceleration

    if scenario == "Alternative pedestrian timing":
        return _finite_number(value, "Pedestrian time shift")

    raise ValueError(f"Unknown counterfactual scenario: {scenario!r}")

def _simulate(
    event: dict,
    scenario: str,
    value: float | tuple[float, float],
    selected_time: float | None = None,
) -> dict:
    """Recalculate baseline and intervention metrics on the same synchronized samples."""
    value = _validate_intervention(scenario, value)

    pedestrian_path = _valid_path(event.get("pedestrian_path"))
    vehicle_path = _valid_path(event.get("vehicle_path"))
    if len(pedestrian_path) < 2 or len(vehicle_path) < 2:
        raise SimulationUnavailableError("This event does not contain enough trajectory points to simulate.")

    if selected_time is None:
        selected_time = event.get(
            "time_seconds", pedestrian_path[0][0]
        )

    selected_time = _finite_number(
        selected_time, "Selected observation time"
    )
    baseline_pedestrian, baseline_vehicle = _synchronized_paths(event, selected_time)
    if len(baseline_pedestrian) < 2:
        raise SimulationUnavailableError("The selected observation has fewer than two synchronized future track samples.")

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
    if scenario == "Earlier braking" and float(deceleration) > 0:
        if brake_time >= baseline_vehicle[-1][0]:
            raise SimulationUnavailableError(
                "Braking scenario unavailable: no recorded observations "
                "after the assumed braking start time."
            )
        if (
            brake_position is None
            or brake_direction is None
            or brake_speed is None
        ):
            raise SimulationUnavailableError(
                "Braking scenario unavailable: the required vehicle "
                "motion could not be established."
            )

    for pedestrian_point, vehicle_point in zip(baseline_pedestrian, baseline_vehicle):
        time = vehicle_point[0]
        pedestrian_position = (pedestrian_point[1], pedestrian_point[2])
        simulated_vehicle = (vehicle_point[1], vehicle_point[2])

        if scenario == "Reduce vehicle speed" and value != 0.0:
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
        elif scenario == "Alternative pedestrian timing" and value != 0.0:
            shift = float(value)
            shifted_position = _position_at(pedestrian_path, time - shift)
            if shifted_position is None:
                raise SimulationUnavailableError(
                    "The chosen pedestrian time shift cannot be evaluated "
                    "over the complete baseline observation window."
                )
            pedestrian_position = shifted_position

        scenario_pedestrian.append([time, *pedestrian_position])
        scenario_vehicle.append([time, *simulated_vehicle])

    if len(scenario_pedestrian) < 2:
        raise RuntimeError(
            "Simulation produced fewer than two trajectory samples "
            "despite sufficient synchronized baseline observations."
        )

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
