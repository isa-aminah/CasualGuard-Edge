"""Chronological role resolution shared by live and finalized track processing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping


PERSON_CLASS_ID = 0
VEHICLE_CLASS_IDS = frozenset({2, 3, 5, 7})


@dataclass(frozen=True)
class TrackRoleAssignment:
    """Immutable role evidence as known at one point in processing."""

    track_id: int
    role: str
    detector_role: str
    detector_class_ids: tuple[int, ...]
    observation_count: int
    provenance: tuple[str, ...]
    classifier_role: str | None
    conflict: bool
    conflict_reasons: tuple[str, ...]

    def as_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "role": self.role,
            "detector_role": self.detector_role,
            "detector_class_ids": list(self.detector_class_ids),
            "observation_count": self.observation_count,
            "provenance": list(self.provenance),
            "classifier_role": self.classifier_role,
            "conflict": self.conflict,
            "conflict_reasons": list(self.conflict_reasons),
        }


@dataclass
class _TrackRoleState:
    last_frame: int = -1
    detector_class_ids: set[int] | None = None
    observation_count: int = 0
    classifier_role: str | None = None
    classifier_source: str | None = None

    def __post_init__(self) -> None:
        if self.detector_class_ids is None:
            self.detector_class_ids = set()


class TrackRoleResolver:
    """Resolve detector roles online and replay the same logic at finalization.

    A recognized COCO class establishes a provisional role immediately, so
    Path A does not wait for future observations. Vehicle subtype changes are
    compatible. If one track is observed as both a person and a vehicle, its
    role becomes uncertain and remains so. A whole-track classifier is only a
    validator: disagreement downgrades the final role to uncertain and never
    changes a pedestrian role into vehicle or vice versa.
    """

    def __init__(self) -> None:
        self._states: dict[int, _TrackRoleState] = {}

    def observe(self, observation: Mapping) -> TrackRoleAssignment:
        """Consume one detector observation using only evidence seen so far."""
        try:
            track_id = int(observation["track_id"])
            class_id = int(observation["class_id"])
            frame = int(observation["frame"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Role observations need integer track, class, and frame IDs.") from exc
        if track_id < 0 or frame < 0:
            raise ValueError("Track and frame IDs must be non-negative.")

        state = self._states.setdefault(track_id, _TrackRoleState())
        if frame < state.last_frame:
            raise ValueError("Track-role observations must be processed chronologically.")
        state.last_frame = frame

        if class_id == PERSON_CLASS_ID or class_id in VEHICLE_CLASS_IDS:
            assert state.detector_class_ids is not None
            state.detector_class_ids.add(class_id)
            state.observation_count += 1
        return self._assignment(track_id, state)

    def replay(self, observations: Iterable[Mapping]) -> list[TrackRoleAssignment]:
        """Replay rows in deterministic frame/time/track/class order.

        Returned assignments correspond to the sorted observation order. Live
        callers should use :meth:`observe` directly as each frame arrives.
        """
        rows = list(observations)
        try:
            rows.sort(key=self._observation_order)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Role replay rows need track, class, and frame IDs.") from exc
        return [self.observe(row) for row in rows]

    def resolve_classifier(
        self,
        track_id: int,
        label: object,
        *,
        source: str = "xgboost",
    ) -> TrackRoleAssignment:
        """Record a final classifier result without allowing role reversal."""
        try:
            normalized_track_id = int(track_id)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Classifier track ID must be an integer.") from exc
        if normalized_track_id < 0:
            raise ValueError("Track ID must be non-negative.")

        state = self._states.setdefault(normalized_track_id, _TrackRoleState())
        state.classifier_role = self._normalize_role(label)
        state.classifier_source = str(source) if source else "classifier"
        return self._assignment(normalized_track_id, state)

    def assignment(self, track_id: int) -> TrackRoleAssignment:
        """Return the current assignment, or an uncertain empty-evidence result."""
        normalized_track_id = int(track_id)
        state = self._states.get(normalized_track_id)
        if state is None:
            state = _TrackRoleState()
        return self._assignment(normalized_track_id, state)

    @staticmethod
    def _observation_order(observation: Mapping) -> tuple:
        time_value = observation.get("time", observation.get("timestamp_sec", 0.0))
        return (
            int(observation["frame"]),
            float(time_value),
            int(observation["track_id"]),
            int(observation["class_id"]),
        )

    @staticmethod
    def _normalize_role(label: object) -> str | None:
        normalized = str(label).strip().lower() if label is not None else ""
        if normalized in {"pedestrian", "person"}:
            return "pedestrian"
        if normalized == "vehicle":
            return "vehicle"
        if normalized in {"uncertain", "unknown", ""}:
            return "uncertain"
        return None

    @staticmethod
    def _assignment(track_id: int, state: _TrackRoleState) -> TrackRoleAssignment:
        class_ids = tuple(sorted(state.detector_class_ids or ()))
        detector_roles = set()
        if PERSON_CLASS_ID in class_ids:
            detector_roles.add("pedestrian")
        if any(class_id in VEHICLE_CLASS_IDS for class_id in class_ids):
            detector_roles.add("vehicle")

        reasons: list[str] = []
        if len(detector_roles) > 1:
            detector_role = "uncertain"
            reasons.append("CONTRADICTORY_DETECTOR_CLASSES")
        elif not detector_roles:
            detector_role = "uncertain"
            reasons.append("INSUFFICIENT_DETECTOR_EVIDENCE")
        else:
            detector_role = next(iter(detector_roles))

        role = detector_role
        provenance = ["yolo_coco_class_sequence"] if class_ids else []
        if state.classifier_role is not None:
            provenance.append(state.classifier_source or "classifier")
            if state.classifier_role in {"pedestrian", "vehicle"}:
                if detector_role in {"pedestrian", "vehicle"} and state.classifier_role != detector_role:
                    reasons.append("CLASSIFIER_DISAGREEMENT")
                    role = "uncertain"
            # A classifier's uncertain result cannot erase clear detector
            # evidence; it also cannot resolve contradictory detector rows.

        if detector_role == "uncertain":
            role = "uncertain"
        return TrackRoleAssignment(
            track_id=track_id,
            role=role,
            detector_role=detector_role,
            detector_class_ids=class_ids,
            observation_count=state.observation_count,
            provenance=tuple(provenance),
            classifier_role=state.classifier_role,
            conflict=bool(reasons and any(
                reason in {"CONTRADICTORY_DETECTOR_CLASSES", "CLASSIFIER_DISAGREEMENT"}
                for reason in reasons
            )),
            conflict_reasons=tuple(reasons),
        )
