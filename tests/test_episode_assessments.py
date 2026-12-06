import copy
import unittest

from app.episode_assessments import (
    build_episode_final_assessments,
    event_frame_in_episode_bounds,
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
        self.assertEqual(values["assessment_version"], "episode-final-v1")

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


if __name__ == "__main__":
    unittest.main()
