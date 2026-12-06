import unittest

from app.episode_inputs import build_episode_inputs, verify_episode_input_fingerprint


class EpisodeInputTests(unittest.TestCase):
    def setUp(self):
        self.episode = {
            "video_id": "v" * 64,
            "interaction_id": f"{'v' * 64}-P1-V2",
            "episode_id": f"{'v' * 64}-P1-V2-E00000025",
            "pedestrian_track_id": 1,
            "vehicle_track_id": 2,
            "start_frame": 25,
            "start_time_seconds": 1.0,
            "end_frame": 50,
            "end_time_seconds": 2.0,
            "close_reason": "SEPARATION",
        }
        self.tracks = {
            1: {"observations": [
                {"frame": f, "time": f / 25, "x": f, "y": 10,
                 "box": [f, 0, f + 5, 20], "class_id": 0, "confidence": .9}
                for f in (0, 12, 25, 37, 50)
            ]},
            2: {"observations": [
                {"frame": f, "time": f / 25, "x": f + 10, "y": 10,
                 "box": [f, 0, f + 10, 20], "class_id": 3, "confidence": .8}
                for f in (0, 12, 25, 37, 50)
            ]},
        }

    def test_snapshot_contains_context_bounds_units_and_stable_fingerprint(self):
        first = build_episode_inputs(
            [self.episode], self.tracks, source_analysis_version=6, source_model="model"
        )[0]
        second = build_episode_inputs(
            [self.episode], self.tracks, source_analysis_version=6, source_model="model"
        )[0]
        self.assertEqual(first["completion_state"], "COMPLETE")
        self.assertEqual(first["context_start_frame"], 0)
        self.assertEqual(first["units"]["position"], "px")
        self.assertEqual(first["input_fingerprint"], second["input_fingerprint"])
        self.assertTrue(verify_episode_input_fingerprint(first))
        self.assertEqual(first["track_data"]["vehicle"]["observations"][0]["class_id"], 3)

    def test_incomplete_episode_has_no_fingerprint_or_eligible_snapshot(self):
        sparse_tracks = {
            1: {"observations": self.tracks[1]["observations"][:1]},
            2: {"observations": self.tracks[2]["observations"][:1]},
        }
        snapshot = build_episode_inputs(
            [{**self.episode, "close_reason": "VIDEO_END"}], sparse_tracks,
            source_analysis_version=6, source_model="model",
        )[0]
        self.assertEqual(snapshot["completion_state"], "INCOMPLETE")
        self.assertIsNone(snapshot["input_fingerprint"])
        self.assertFalse(verify_episode_input_fingerprint(snapshot))

    def test_interrupted_episode_is_rejected_as_incomplete_lifecycle(self):
        with self.assertRaisesRegex(ValueError, "normally closed"):
            build_episode_inputs(
                [{**self.episode, "close_reason": "INTERRUPTED"}], self.tracks,
                source_analysis_version=6, source_model="model",
            )


if __name__ == "__main__":
    unittest.main()
