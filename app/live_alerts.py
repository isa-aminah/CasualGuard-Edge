"""Incremental Path A risk evaluation with distinct pair and episode identity."""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.interaction_identity import episode_identity, interaction_id
from app.track_roles import TrackRoleResolver
from app.video_processing import (
    CPA_MAX_DISTANCE_PX,
    calculate_cpa_metrics,
    qualifies_near_miss,
)


EPISODE_SEPARATION_DISTANCE_PX = 1.5 * CPA_MAX_DISTANCE_PX
EPISODE_SEPARATION_HOLD_SECONDS = 0.75
EPISODE_MISSING_TRACK_SECONDS = 1.0


@dataclass
class _EpisodeState:
    episode_id: str
    start_frame: int
    start_time: float
    separated_since: float | None = None


class IncrementalRiskEvaluator:
    """Evaluate Path A frames and emit one warning for each near-miss episode.

    An episode begins after the configured consecutive qualifying observations;
    its identity uses the first frame in that streak. It ends when both visible
    participants are non-qualifying and at least 120 px apart continuously for
    0.75 seconds, or when either participant has been missing for 1.0 second.
    Brief detection gaps and brief separation do not end an episode. Track IDs
    remain the pair identity, so a later episode receives a new episode ID while
    retaining the same pair ID.
    """

    def __init__(
        self,
        video_id: str | None = None,
        history_seconds: float = 1.0,
        consecutive_observations: int = 2,
        minimum_risk_score: float = 0.30,
        separation_distance_px: float = EPISODE_SEPARATION_DISTANCE_PX,
        separation_hold_seconds: float = EPISODE_SEPARATION_HOLD_SECONDS,
        missing_track_seconds: float = EPISODE_MISSING_TRACK_SECONDS,
    ) -> None:
        if history_seconds <= 0:
            raise ValueError("History duration must be positive.")
        if consecutive_observations < 1:
            raise ValueError("Consecutive observations must be at least one.")
        if not 0.0 <= minimum_risk_score <= 1.0:
            raise ValueError("Minimum risk score must be between 0 and 1.")
        if separation_distance_px <= 0 or separation_hold_seconds <= 0:
            raise ValueError("Episode separation thresholds must be positive.")
        if missing_track_seconds <= 0:
            raise ValueError("Missing-track timeout must be positive.")

        self.history_seconds = history_seconds
        self.consecutive_observations = consecutive_observations
        self.minimum_risk_score = minimum_risk_score
        self.separation_distance_px = separation_distance_px
        self.separation_hold_seconds = separation_hold_seconds
        self.missing_track_seconds = missing_track_seconds
        self.video_id = video_id
        self._role_resolver = TrackRoleResolver()
        self._paths: dict[tuple[str, int], list[list[float]]] = {}
        self._last_seen: dict[tuple[str, int], float] = {}
        self._consecutive: dict[tuple[int, int], int] = {}
        self._candidate_start: dict[tuple[int, int], tuple[int, float]] = {}
        self._episodes: dict[tuple[int, int], _EpisodeState] = {}
        self._completed_episodes: list[dict] = []
        self._last_frame_number = -1
        self._last_frame_time = 0.0

    def update_frame(
        self,
        observations: list[dict],
        frame_time: float | None = None,
        frame_number: int | None = None,
    ) -> list[dict]:
        """Process a frame, tolerating absent or incomplete detector rows."""
        valid: list[dict] = []
        for item in observations:
            try:
                normalized = {
                    **item,
                    "class_id": int(item["class_id"]),
                    "track_id": int(item["track_id"]),
                    "time": float(item["time"]),
                    "x": float(item["x"]),
                    "y": float(item["y"]),
                    "frame": int(item.get("frame", 0)),
                }
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if not all(math.isfinite(normalized[key]) for key in ("time", "x", "y")):
                continue
            valid.append(normalized)

        if valid:
            observation_times = {item["time"] for item in valid}
            if len(observation_times) != 1:
                raise ValueError("All observations must belong to the same frame.")
            observed_time = observation_times.pop()
            if frame_time is not None and float(frame_time) != observed_time:
                raise ValueError("Frame timestamp does not match observations.")
            frame_time = observed_time
            frame_numbers = {item["frame"] for item in valid}
            if len(frame_numbers) != 1:
                raise ValueError("All observations must belong to the same frame.")
            observed_frame_number = frame_numbers.pop()
            if frame_number is not None and int(frame_number) != observed_frame_number:
                raise ValueError("Frame number does not match observations.")
            frame_number = observed_frame_number
        elif frame_time is None:
            raise ValueError("Frame timestamp is required when observations are empty or incomplete.")
        elif frame_number is None:
            frame_number = self._last_frame_number + 1
        else:
            frame_number = int(frame_number)

        frame_time = float(frame_time)
        if not math.isfinite(frame_time):
            raise ValueError("Frame timestamp must be finite.")
        if frame_number < 0 or frame_number <= self._last_frame_number:
            raise ValueError("Frame numbers must increase during episode evaluation.")
        self._last_frame_number = frame_number
        self._last_frame_time = frame_time

        current: dict[tuple[str, int], dict] = {}
        for item in valid:
            assignment = self._role_resolver.observe({
                "track_id": item["track_id"],
                "class_id": item["class_id"],
                "frame": frame_number,
                "time": frame_time,
            })
            kind = assignment.role
            if kind == "uncertain":
                # A role conflict invalidates the old path for future pair
                # calculations. Keep last-seen times so active episodes close
                # through the normal missing-track lifecycle.
                self._paths.pop(("pedestrian", item["track_id"]), None)
                self._paths.pop(("vehicle", item["track_id"]), None)
                current.pop(("pedestrian", item["track_id"]), None)
                current.pop(("vehicle", item["track_id"]), None)
                continue

            key = (kind, item["track_id"])
            current[key] = item
            path = self._paths.setdefault(key, [])
            path.append([frame_time, item["x"], item["y"]])
            self._last_seen[key] = frame_time
            cutoff = frame_time - self.history_seconds
            self._paths[key] = [point for point in path if point[0] >= cutoff]

        pedestrians = {
            track_id: self._paths[("pedestrian", track_id)]
            for (kind, track_id) in current
            if kind == "pedestrian"
        }
        vehicles = {
            track_id: self._paths[("vehicle", track_id)]
            for (kind, track_id) in current
            if kind == "vehicle"
        }

        qualifying: dict[tuple[int, int], dict] = {}
        warnings: list[dict] = []
        for pedestrian_id, pedestrian_path in pedestrians.items():
            for vehicle_id, vehicle_path in vehicles.items():
                pair = (pedestrian_id, vehicle_id)
                metrics = calculate_cpa_metrics(
                    pedestrian_path,
                    vehicle_path,
                    eligible_only=True,
                    minimum_risk_score=self.minimum_risk_score,
                )
                if (
                    metrics is None
                    or not qualifies_near_miss(metrics)
                    or metrics["risk_score"] < self.minimum_risk_score
                ):
                    continue
                qualifying[pair] = metrics

        # Advance or close active episodes before considering a new streak.
        current_pair_positions = {
            pair: (current[("pedestrian", pair[0])], current[("vehicle", pair[1])])
            for pair in self._episodes
            if ("pedestrian", pair[0]) in current and ("vehicle", pair[1]) in current
        }
        for pair, state in list(self._episodes.items()):
            if pair in qualifying:
                state.separated_since = None
                continue

            positions = current_pair_positions.get(pair)
            if positions is None:
                last_seen = min(
                    self._last_seen.get(("pedestrian", pair[0]), -math.inf),
                    self._last_seen.get(("vehicle", pair[1]), -math.inf),
                )
                if frame_time - last_seen >= self.missing_track_seconds:
                    self._close_episode(
                        pair, state, frame_number, frame_time, "PARTICIPANT_MISSING"
                    )
                    self._episodes.pop(pair, None)
                    self._consecutive.pop(pair, None)
                    self._candidate_start.pop(pair, None)
                continue

            pedestrian, vehicle = positions
            distance = math.hypot(
                pedestrian["x"] - vehicle["x"], pedestrian["y"] - vehicle["y"]
            )
            if distance < self.separation_distance_px:
                state.separated_since = None
                continue
            if state.separated_since is None:
                state.separated_since = frame_time
            elif frame_time - state.separated_since >= self.separation_hold_seconds:
                self._close_episode(
                    pair, state, frame_number, frame_time, "SEPARATION"
                )
                self._episodes.pop(pair, None)
                self._consecutive.pop(pair, None)
                self._candidate_start.pop(pair, None)

        # Consecutive qualifying frames start at most one episode and warning.
        for pair, metrics in qualifying.items():
            if pair in self._episodes:
                continue
            pedestrian = current[("pedestrian", pair[0])]
            self._consecutive[pair] = self._consecutive.get(pair, 0) + 1
            if self._consecutive[pair] == 1:
                self._candidate_start[pair] = (pedestrian["frame"], frame_time)
            if self._consecutive[pair] < self.consecutive_observations:
                continue
            if self.video_id is None:
                raise ValueError("video_id is required to emit a live interaction warning.")

            start_frame, start_time = self._candidate_start.get(
                pair, (pedestrian["frame"], frame_time)
            )
            pair_id = interaction_id(self.video_id, pair[0], pair[1])
            episode_id = episode_identity(pair_id, start_frame)
            self._episodes[pair] = _EpisodeState(episode_id, start_frame, start_time)
            self._consecutive[pair] = 0
            self._candidate_start.pop(pair, None)
            warnings.append({
                "interaction_id": pair_id,
                "episode_id": episode_id,
                "episode_start_frame": start_frame,
                "episode_start_time": start_time,
                "pedestrian_track_id": pair[0],
                "vehicle_track_id": pair[1],
                "frame_number": pedestrian["frame"],
                "time_seconds": frame_time,
                "t_cpa": metrics["t_cpa"],
                "d_cpa": metrics["d_cpa"],
                "ttc": metrics["ttc"],
                "closing_rate": metrics["closing_rate"],
                "risk_score": metrics["risk_score"],
                "risk_level": "High" if metrics["risk_score"] >= 0.60 else "Medium",
                "distance_unit": "px",
                "speed_unit": "px/s",
                "location": "Uncalibrated image coordinates",
                "calibrated": False,
            })

        for pair in list(self._consecutive):
            if pair not in qualifying and pair not in self._episodes:
                self._consecutive[pair] = 0
                self._candidate_start.pop(pair, None)

        stale_keys = [
            key for key, last_seen in self._last_seen.items()
            if frame_time - last_seen > max(self.history_seconds, self.missing_track_seconds)
        ]
        active_tracks = {
            (kind, track_id)
            for pedestrian_id, vehicle_id in self._episodes
            for kind, track_id in (("pedestrian", pedestrian_id), ("vehicle", vehicle_id))
        }
        for key in stale_keys:
            self._paths.pop(key, None)
            if key not in active_tracks:
                self._last_seen.pop(key, None)

        return warnings

    def _close_episode(
        self,
        pair: tuple[int, int],
        state: _EpisodeState,
        end_frame: int,
        end_time: float,
        close_reason: str,
    ) -> None:
        if self.video_id is None:
            return
        self._completed_episodes.append({
            "video_id": self.video_id,
            "interaction_id": interaction_id(self.video_id, pair[0], pair[1]),
            "episode_id": state.episode_id,
            "pedestrian_track_id": pair[0],
            "vehicle_track_id": pair[1],
            "start_frame": state.start_frame,
            "start_time_seconds": state.start_time,
            "end_frame": int(end_frame),
            "end_time_seconds": float(end_time),
            "close_reason": close_reason,
        })

    def finish(
        self,
        end_frame: int | None = None,
        end_time_seconds: float | None = None,
    ) -> list[dict]:
        """Close episodes still active at normal video end and return all closures."""
        final_frame = self._last_frame_number if end_frame is None else int(end_frame)
        final_time = (
            self._last_frame_time
            if end_time_seconds is None
            else float(end_time_seconds)
        )
        if final_frame < 0 or not math.isfinite(final_time) or final_time < 0:
            raise ValueError("A valid final frame and timestamp are required.")
        for pair, state in list(self._episodes.items()):
            self._close_episode(pair, state, final_frame, final_time, "VIDEO_END")
            self._episodes.pop(pair, None)
        return [dict(item) for item in self._completed_episodes]
