import copy
import unittest
from app.episode_inputs import build_episode_inputs

from app.episode_assessments import (
    build_episode_final_assessments,
    event_frame_in_episode_bounds,
    matching_episodes_for_event,
)
from app.interaction_identity import episode_identity, interaction_id
from video_library_postgres import (
    _analysis_payload_for_storage,
    _episode_assessment_values,
    VideoLibraryError,
)


VIDEO_ID = "a" * 64
PED_ID = 11
VEH_ID = 23
PAIR_ID = interaction_id(VIDEO_ID, PED_ID, VEH_ID)


def make_episode(start=20, end=40, start_time=2.0, end_time=4.0):
    return {
        "video_id": VIDEO_ID,
        "interaction_id": PAIR_ID,
        "episode_id": episode_identity(PAIR_ID, start),
        "pedestrian_track_id": PED_ID,
        "vehicle_track_id": VEH_ID,
        "start_frame": start,
        "end_frame": end,
        "start_time_seconds": start_time,
        "end_time_seconds": end_time,
        "close_reason": "SEPARATION",
    }


def make_tracks(*, vehicle_classes=(2,), sparse=False):
    frames = [0, 10, 20, 25, 30, 35, 40, 50] if sparse else list(range(0, 51, 2))
    pedestrian, vehicle = [], []
    for frame in frames:
        time = frame / 10
        pedestrian.append({
            "frame": frame, "time": time, "x": 35 - 10 * time, "y": 0,
            "class_id": 0, "confidence": 0.9, "box": [0, 0, 2, 2],
        })
        vehicle.append({
            "frame": frame, "time": time, "x": 0, "y": 0,
            "class_id": vehicle_classes[min(len(vehicle_classes) - 1, 0)],
            "confidence": 0.9, "box": [0, 0, 4, 4],
        })
    return {
        PED_ID: {"observations": pedestrian},
        VEH_ID: {"observations": vehicle},
    }


class EpisodeFinalAssessmentTests(unittest.TestCase):
    def assess(self, episode, tracks=None):
        return build_episode_final_assessments(
            [episode], tracks or make_tracks(), fps=10
        )[0]

    def test_episode_receives_qualified_assessment(self):
        result = self.assess(make_episode())
        self.assertEqual(result["status"], "QUALIFIED")
        self.assertEqual((result["interaction_id"], result["episode_id"]), (PAIR_ID, make_episode()["episode_id"]))
        self.assertTrue(20 <= result["closest_frame"] <= 40)
        self.assertGreater(result["metrics"]["closing_rate"], 0)

    def test_assessment_uses_recorded_frame_not_reconstructed_frame(self):
        tracks = make_tracks()

        for track in tracks.values():
            for row in track["observations"]:
                row["frame"] += 100

        episode = make_episode(
            start=120,
            end=140,
            start_time=2.0,
            end_time=4.0,
        )

        result = self.assess(episode, tracks)

        self.assertEqual(result["status"], "QUALIFIED")

        frame_by_time = {
            row["time"]: row["frame"]
            for row in tracks[PED_ID]["observations"]
        }

        reference_time = result["metrics"]["frame_time"]

        self.assertEqual(
            result["closest_frame"],
            frame_by_time[reference_time],
        )

        self.assertNotEqual(
            result["closest_frame"],
            round(reference_time * 10),
        )

        self.assertTrue(
            120 <= result["closest_frame"] <= 140
        )

    def test_episode_receives_non_qualified_assessment(self):
        tracks = make_tracks()
        for row in tracks[PED_ID]["observations"]:
            row["x"] = 100 + row["time"]
        result = self.assess(make_episode(), tracks)
        self.assertEqual(result["status"], "NOT_QUALIFIED")

    def test_conflicting_roles_produce_role_conflict(self):
        tracks = make_tracks(vehicle_classes=(2, 0))
        tracks[VEH_ID]["observations"][1]["class_id"] = 0
        result = self.assess(make_episode(), tracks)
        self.assertEqual(result["status"], "ROLE_CONFLICT")
        self.assertTrue(result["role_evidence"]["vehicle_track"]["conflict"])

    def test_classifier_disagreement_is_preserved_in_assessment(self):
        tracks = make_tracks()
        tracks[PED_ID]["role_resolution"] = {
            "classifier_role": "vehicle",
            "provenance": ["yolo_coco_class_sequence", "xgboost_validation"],
        }
        result = self.assess(make_episode(), tracks)
        evidence = result["role_evidence"]["pedestrian_track"]
        self.assertEqual(result["status"], "ROLE_CONFLICT")
        self.assertIn("CLASSIFIER_DISAGREEMENT", evidence["conflict_reasons"])
        self.assertIn("final_track_classifier", evidence["provenance"])

    def test_insufficient_observations_are_not_qualified(self):
        result = self.assess(
            make_episode(start=21, end=24, start_time=2.1, end_time=2.4),
            make_tracks(sparse=True),
        )
        self.assertEqual(result["status"], "INSUFFICIENT_DATA")

    def test_closest_event_before_episode_is_not_attached(self):
        episode = make_episode(start=40, end=50, start_time=4, end_time=5)
        result = self.assess(episode)
        self.assertEqual(result["status"], "OUTSIDE_EPISODE_BOUNDS")
        self.assertLess(result["closest_frame"], episode["start_frame"])

    def test_closest_event_inside_episode_is_assessed(self):
        result = self.assess(make_episode(start=30, end=40, start_time=3, end_time=4))
        self.assertEqual(result["status"], "QUALIFIED")
        self.assertTrue(30 <= result["closest_frame"] <= 40)

    def test_closest_event_after_episode_is_not_attached(self):
        episode = make_episode(start=0, end=10, start_time=0, end_time=1)
        pair_event = {"interaction_id": PAIR_ID, "closest_frame": 11}
        self.assertFalse(event_frame_in_episode_bounds(pair_event, episode))

    def test_pair_event_frame_inside_episode_can_be_matched(self):
        episode = make_episode()
        self.assertTrue(event_frame_in_episode_bounds(
            {"interaction_id": PAIR_ID, "closest_frame": 30}, episode
        ))

    def test_pair_event_frame_before_episode_cannot_be_matched(self):
        episode = make_episode(start=20, end=40)
        self.assertFalse(event_frame_in_episode_bounds(
            {"interaction_id": PAIR_ID, "closest_frame": 19}, episode
        ))

    def test_pair_identity_alone_does_not_match_an_event_to_episode(self):
        episode = make_episode()
        self.assertFalse(event_frame_in_episode_bounds(
            {"interaction_id": "another-pair", "closest_frame": 30}, episode
        ))

    def test_event_matches_only_the_episode_containing_its_closest_frame(self):
        episodes = [
            make_episode(start=20, end=30, start_time=2, end_time=3),
            make_episode(start=40, end=50, start_time=4, end_time=5),
        ]
        matches = matching_episodes_for_event(
            {"closest_frame": 45},
            episodes,
            interaction_id=PAIR_ID,
        )
        self.assertEqual(
            [row["episode_id"] for row in matches],
            [episodes[1]["episode_id"]],
        )

    def test_event_without_frame_evidence_does_not_match_by_pair_alone(self):
        episodes = [make_episode()]
        self.assertEqual(
            matching_episodes_for_event(
                {"interaction_id": PAIR_ID},
                episodes,
            ),
            [],
        )

    def test_same_pair_multiple_episodes_get_distinct_assessments(self):
        episodes = [make_episode(20, 30, 2, 3), make_episode(40, 50, 4, 5)]
        results = build_episode_final_assessments(episodes, make_tracks(), fps=10)
        self.assertEqual([row["interaction_id"] for row in results], [PAIR_ID, PAIR_ID])
        self.assertNotEqual(results[0]["episode_id"], results[1]["episode_id"])
        self.assertEqual(len(results), 2)

    def test_pair_level_summaries_are_separate(self):
        # The assessment API consumes episodes only, never pair event summaries.
        result = self.assess(make_episode())
        self.assertNotIn("event_id", result)

    def test_saved_pair_event_structure_remains_unchanged(self):
        event = {"event_id": "ABC-001", "interaction_id": PAIR_ID, "closest_frame": 30}
        original = copy.deepcopy(event)
        payload = _analysis_payload_for_storage({
            "events": [event], "episode_assessments": [{"episode_id": "e"}],
            "episode_inputs": [{"episode_id": "e"}], "analysis_session_id": "s",
        })
        self.assertEqual(payload["events"], [original])
        self.assertNotIn("episode_assessments", payload)
        self.assertNotIn("episode_inputs", payload)
        self.assertNotIn("analysis_session_id", payload)

    def test_storage_normalization_keeps_metrics_provenance_and_explanation(self):
        result = self.assess(make_episode())
        values = _episode_assessment_values(result)
        self.assertEqual(values["role_provenance"], result["role_evidence"])
        self.assertEqual(values["metrics"], result["metrics"])
        self.assertEqual(values["explanation"]["reason"], result["reason"])
        self.assertEqual(values["assessment_version"], "episode-final-v2")
        self.assertEqual(values["policy_version"], "tcpa-dcpa-closing-rate-v2")

    def test_storage_rejects_unknown_status_and_nonfinite_metrics(self):
        result = self.assess(make_episode())
        with self.assertRaises(VideoLibraryError):
            _episode_assessment_values({**result, "status": "RUNNING"})
        with self.assertRaises(VideoLibraryError):
            _episode_assessment_values({**result, "metrics": {"t_cpa": float("nan")}})

    def test_storage_rejects_closest_frame_outside_non_outside_assessment(self):
        result = self.assess(make_episode())
        with self.assertRaises(VideoLibraryError):
            _episode_assessment_values({**result, "closest_frame": 41})

    def test_mismatched_timestamps_are_insufficient_in_both_components(self):
        episode = make_episode()
        tracks = make_tracks()

        for row in tracks[VEH_ID]["observations"]:
            if 20 < row["frame"] <= 40:
                row["time"] -= 0.01

        assessment = self.assess(episode, tracks)
        snapshot = build_episode_inputs(
            [episode], tracks,
            source_analysis_version=6,
            source_model="model",
        )[0]

        self.assertEqual(
            assessment["status"], "INSUFFICIENT_DATA"
        )
        self.assertEqual(
            assessment["episode_observation_count"], 1
        )
        self.assertEqual(
            snapshot["completion_state"], "INCOMPLETE"
        )
        self.assertIsNone(snapshot["input_fingerprint"])

    def test_conflicting_observations_are_rejected_by_both_components(self):
        episode = make_episode()
        tracks = make_tracks()

        duplicate = dict(
            tracks[PED_ID]["observations"][12]
        )
        duplicate["x"] += 20
        tracks[PED_ID]["observations"].append(duplicate)

        assessment = self.assess(episode, tracks)
        snapshot = build_episode_inputs(
            [episode], tracks,
            source_analysis_version=6,
            source_model="model",
        )[0]

        self.assertEqual(
            assessment["status"], "INSUFFICIENT_DATA"
        )
        self.assertEqual(
            assessment["reason"],
            "INCONSISTENT_TRACK_OBSERVATIONS",
        )
        self.assertEqual(
            snapshot["completion_state"], "INCOMPLETE"
        )
        self.assertEqual(
            snapshot["incomplete_reason"],
            "INCONSISTENT_TRACK_OBSERVATIONS",
        )

    def test_detector_role_conflict_prevents_complete_snapshot(self):
        episode = make_episode()
        tracks = make_tracks()

        tracks[PED_ID]["observations"][1]["class_id"] = 2

        assessment = self.assess(episode, tracks)
        snapshot = build_episode_inputs(
            [episode], tracks,
            source_analysis_version=6,
            source_model="model",
        )[0]

        self.assertEqual(
            assessment["status"], "ROLE_CONFLICT"
        )
        self.assertEqual(
            snapshot["completion_state"], "INCOMPLETE"
        )
        self.assertEqual(
            snapshot["incomplete_reason"],
            "CONFLICTING_ROLE_EVIDENCE",
        )
        self.assertIsNone(snapshot["input_fingerprint"])

    def test_classifier_disagreement_prevents_complete_snapshot(self):
        episode = make_episode()
        tracks = make_tracks()

        tracks[PED_ID]["role_resolution"] = {
            "classifier_role": "vehicle",
        }

        assessment = self.assess(episode, tracks)
        snapshot = build_episode_inputs(
            [episode], tracks,
            source_analysis_version=6,
            source_model="model",
        )[0]

        self.assertEqual(
            assessment["status"], "ROLE_CONFLICT"
        )
        self.assertEqual(
            snapshot["completion_state"], "INCOMPLETE"
        )
        self.assertEqual(
            snapshot["incomplete_reason"],
            "CONFLICTING_ROLE_EVIDENCE",
        )

    def test_identical_duplicates_preserve_assessment_metrics(self):
        episode = make_episode()
        tracks = make_tracks()

        original = self.assess(episode, tracks)

        duplicate = dict(
            tracks[PED_ID]["observations"][12]
        )
        tracks[PED_ID]["observations"].append(duplicate)

        updated = self.assess(episode, tracks)

        self.assertEqual(
            original["status"], updated["status"]
        )
        self.assertEqual(
            original["metrics"], updated["metrics"]
        )
        self.assertEqual(
            original["episode_observation_count"],
            updated["episode_observation_count"],
        )

    def test_uncertain_participant_role_prevents_complete_snapshot(self):
        episode = make_episode()
        tracks = make_tracks()

        for row in tracks[PED_ID]["observations"]:
            row["class_id"] = 1

        assessment = self.assess(episode, tracks)
        snapshot = build_episode_inputs(
            [episode], tracks,
            source_analysis_version=6,
            source_model="model",
        )[0]

        self.assertEqual(
            assessment["status"], "INSUFFICIENT_DATA"
        )
        self.assertEqual(
            assessment["reason"], "ROAD_USER_ROLE_UNCERTAIN"
        )
        self.assertEqual(
            snapshot["completion_state"], "INCOMPLETE"
        )
        self.assertEqual(
            snapshot["incomplete_reason"],
            "ROAD_USER_ROLE_UNCERTAIN",
        )

if __name__ == "__main__":
    unittest.main()
