"""Incremental pedestrian-vehicle risk evaluation for Path A."""

from __future__ import annotations

from app.video_processing import (
    PERSON_CLASS_ID,
    VEHICLE_CLASS_IDS,
    calculate_cpa_metrics,
    qualifies_near_miss,
)


class IncrementalRiskEvaluator:
    """Evaluate synchronized track observations without waiting for a full clip."""

    def __init__(
        self,
        history_seconds: float = 1.0,
        consecutive_observations: int = 2,
        minimum_risk_score: float = 0.30,
    ) -> None:
        if history_seconds <= 0:
            raise ValueError("History duration must be positive.")
        if consecutive_observations < 1:
            raise ValueError("Consecutive observations must be at least one.")
        if not 0.0 <= minimum_risk_score <= 1.0:
            raise ValueError("Minimum risk score must be between 0 and 1.")

        self.history_seconds = history_seconds
        self.consecutive_observations = consecutive_observations
        self.minimum_risk_score = minimum_risk_score
        self._paths: dict[tuple[str, int], list[list[float]]] = {}
        self._last_seen: dict[tuple[str, int], float] = {}
        self._consecutive: dict[tuple[int, int], int] = {}

    def update_frame(
        self,
        observations: list[dict],
        frame_time: float | None = None,
    ) -> list[dict]:
        """Process one frame, including frames with no detections."""
        if observations:
            observation_times = {float(item["time"]) for item in observations}
            if len(observation_times) != 1:
                raise ValueError("All observations must belong to the same frame.")

            observed_time = observation_times.pop()
            if frame_time is not None and float(frame_time) != observed_time:
                raise ValueError("Frame timestamp does not match observations.")
            frame_time = observed_time
        elif frame_time is None:
            raise ValueError("Frame timestamp is required when observations are empty.")

        frame_time = float(frame_time)

        for item in observations:
            class_id = int(item["class_id"])
            if class_id == PERSON_CLASS_ID:
                kind = "pedestrian"
            elif class_id in VEHICLE_CLASS_IDS:
                kind = "vehicle"
            else:
                continue

            track_id = int(item["track_id"])
            key = (kind, track_id)
            path = self._paths.setdefault(key, [])
            path.append([
                frame_time,
                float(item["x"]),
                float(item["y"]),
            ])
            self._last_seen[key] = frame_time

            cutoff = frame_time - self.history_seconds
            self._paths[key] = [
                point for point in path if point[0] >= cutoff
            ]

        stale_keys = [
            key for key, last_seen in self._last_seen.items()
            if frame_time - last_seen > self.history_seconds
        ]
        for key in stale_keys:
            self._paths.pop(key, None)
            self._last_seen.pop(key, None)

        pedestrians = {
            track_id: path
            for (kind, track_id), path in self._paths.items()
            if kind == "pedestrian" and path and path[-1][0] == frame_time
        }
        vehicles = {
            track_id: path
            for (kind, track_id), path in self._paths.items()
            if kind == "vehicle" and path and path[-1][0] == frame_time
        }

        current_candidates: set[tuple[int, int]] = set()
        warnings = []

        for pedestrian_id, pedestrian_path in pedestrians.items():
            for vehicle_id, vehicle_path in vehicles.items():
                pair = (pedestrian_id, vehicle_id)
                metrics = calculate_cpa_metrics(
                    pedestrian_path, vehicle_path
                )

                if (
                    metrics is None
                    or not qualifies_near_miss(metrics)
                    or metrics["risk_score"] < self.minimum_risk_score
                ):
                    continue

                current_candidates.add(pair)
                self._consecutive[pair] = self._consecutive.get(pair, 0) + 1

                if self._consecutive[pair] != self.consecutive_observations:
                    continue

                warnings.append({
                    "pedestrian_track_id": pedestrian_id,
                    "vehicle_track_id": vehicle_id,
                    "time_seconds": frame_time,
                    "t_cpa": metrics["t_cpa"],
                    "d_cpa": metrics["d_cpa"],
                    "ttc": metrics["ttc"],
                    "closing_rate": metrics["closing_rate"],
                    "risk_score": metrics["risk_score"],
                    "risk_level": (
                        "High" if metrics["risk_score"] >= 0.60 else "Medium"
                    ),
                    "distance_unit": "px",
                    "speed_unit": "px/s",
                    "location": "Uncalibrated image coordinates",
                    "calibrated": False,
                })

        # Missing detections and non-qualifying frames break the streak.
        for pair in list(self._consecutive):
            if pair not in current_candidates:
                self._consecutive[pair] = 0

        return warnings
