from unittest.mock import patch

import pytest

from app.track_roles import TrackRoleResolver
from app.video_processing import _finalize_track_classifications


def observation(track_id, class_id, frame, *, time=None):
    return {
        "track_id": track_id,
        "class_id": class_id,
        "frame": frame,
        "time": frame / 25 if time is None else time,
    }


def test_consistent_pedestrian_observations_resolve_from_detector_evidence():
    resolver = TrackRoleResolver()

    first = resolver.observe(observation(1, 0, 0))
    later = resolver.observe(observation(1, 0, 1))

    assert first.role == "pedestrian"
    assert later.role == "pedestrian"
    assert later.detector_class_ids == (0,)
    assert later.provenance == ("yolo_coco_class_sequence",)
    assert not later.conflict


def test_consistent_vehicle_subclasses_resolve_to_vehicle():
    resolver = TrackRoleResolver()

    assignments = [
        resolver.observe(observation(2, class_id, frame))
        for frame, class_id in enumerate((2, 3, 5, 7))
    ]

    assert {assignment.role for assignment in assignments} == {"vehicle"}
    assert assignments[-1].detector_class_ids == (2, 3, 5, 7)
    assert not assignments[-1].conflict


def test_mixed_pedestrian_and_vehicle_detector_evidence_is_uncertain():
    resolver = TrackRoleResolver()
    resolver.observe(observation(3, 0, 0))

    mixed = resolver.observe(observation(3, 3, 1))

    assert mixed.role == "uncertain"
    assert mixed.detector_role == "uncertain"
    assert mixed.conflict
    assert mixed.conflict_reasons == ("CONTRADICTORY_DETECTOR_CLASSES",)


def test_insufficient_or_unsupported_detector_evidence_is_uncertain():
    resolver = TrackRoleResolver()

    empty = resolver.assignment(4)
    unsupported = resolver.observe(observation(4, 1, 0))

    assert empty.role == "uncertain"
    assert empty.conflict_reasons == ("INSUFFICIENT_DETECTOR_EVIDENCE",)
    assert unsupported.role == "uncertain"
    assert unsupported.observation_count == 0


def test_observations_must_be_processed_chronologically_per_track():
    resolver = TrackRoleResolver()
    resolver.observe(observation(5, 0, 3))

    with pytest.raises(ValueError, match="chronologically"):
        resolver.observe(observation(5, 0, 2))


def test_replay_sorts_and_resolves_identically_on_repeated_runs():
    rows = [
        observation(9, 2, 2),
        observation(8, 0, 0),
        observation(9, 3, 3),
        observation(8, 0, 1),
    ]

    first = TrackRoleResolver().replay(rows)
    second = TrackRoleResolver().replay(rows)

    assert [item.as_dict() for item in first] == [item.as_dict() for item in second]
    assert [(item.track_id, item.role) for item in first] == [
        (8, "pedestrian"),
        (8, "pedestrian"),
        (9, "vehicle"),
        (9, "vehicle"),
    ]


def test_xgboost_disagreement_downgrades_to_uncertain_without_reversing_role():
    resolver = TrackRoleResolver()
    detector_assignment = resolver.observe(observation(10, 0, 0))

    final_assignment = resolver.resolve_classifier(10, "VEHICLE")

    assert detector_assignment.role == "pedestrian"
    assert final_assignment.detector_role == "pedestrian"
    assert final_assignment.classifier_role == "vehicle"
    assert final_assignment.role == "uncertain"
    assert final_assignment.conflict_reasons == ("CLASSIFIER_DISAGREEMENT",)


def test_classifier_cannot_resolve_contradictory_detector_evidence():
    resolver = TrackRoleResolver()
    resolver.observe(observation(11, 0, 0))
    resolver.observe(observation(11, 2, 1))

    result = resolver.resolve_classifier(11, "VEHICLE")

    assert result.role == "uncertain"
    assert result.conflict
    assert result.conflict_reasons == ("CONTRADICTORY_DETECTOR_CLASSES",)


def test_future_observation_does_not_change_an_earlier_assignment():
    resolver = TrackRoleResolver()

    earlier = resolver.observe(observation(12, 0, 0))
    later = resolver.observe(observation(12, 2, 1))

    assert earlier.role == "pedestrian"
    assert later.role == "uncertain"
    assert earlier.role == "pedestrian"


def test_finalizer_uses_detector_role_and_does_not_allow_xgboost_role_reversal():
    tracked_objects = {
        13: {
            "observations": [
                {"frame": frame, "time": frame / 25, "class_id": 0, "confidence": 0.9}
                for frame in range(5)
            ]
        }
    }
    with patch(
        "app.video_processing.classify_track",
        return_value={"label": "VEHICLE", "probability": 0.91, "probabilities": {"VEHICLE": 0.91}},
    ):
        pedestrians, vehicles = _finalize_track_classifications(tracked_objects)

    track = tracked_objects[13]
    assert pedestrians == set()
    assert vehicles == set()
    assert track["kind"] == "uncertain"
    assert track["role_resolution"]["detector_role"] == "pedestrian"
    assert track["role_resolution"]["classifier_role"] == "vehicle"
    assert track["role_resolution"]["conflict_reasons"] == ["CLASSIFIER_DISAGREEMENT"]
