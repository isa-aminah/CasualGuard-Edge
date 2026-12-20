import unittest
from unittest.mock import patch

from app.live_alerts import IncrementalRiskEvaluator


class IncrementalRiskEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.evaluator = IncrementalRiskEvaluator(
            video_id="a" * 64,
            history_seconds=1.0,
            consecutive_observations=2,
            minimum_risk_score=0.30,
        )

    @staticmethod
    def frame(time):
        return [
            {
                "track_id": 1,
                "class_id": 0,
                "frame": round(time * 25),
                "time": time,
                "x": 0.0,
                "y": 0.0,
            },
            {
                "track_id": 2,
                "class_id": 2,
                "frame": round(time * 25),
                "time": time,
                "x": 10.0 - 5.0 * time,
                "y": 5.0,
            },
        ]

    def test_warning_requires_consecutive_qualifying_frames(self):
        self.assertEqual(self.evaluator.update_frame(self.frame(0.0)), [])
        self.assertEqual(self.evaluator.update_frame(self.frame(0.1)), [])

        warnings = self.evaluator.update_frame(self.frame(0.2))

        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0]["pedestrian_track_id"], 1)
        self.assertEqual(warnings[0]["vehicle_track_id"], 2)
        self.assertEqual(warnings[0]["interaction_id"], f"{'a' * 64}-P1-V2")
        self.assertEqual(warnings[0]["frame_number"], 5)
        self.assertEqual(warnings[0]["time_seconds"], 0.2)

    def test_warning_is_not_repeated_during_same_qualifying_streak(self):
        self.evaluator.update_frame(self.frame(0.0))
        self.evaluator.update_frame(self.frame(0.1))

        first_warning = self.evaluator.update_frame(self.frame(0.2))
        later_warnings = self.evaluator.update_frame(self.frame(0.3))

        self.assertEqual(len(first_warning), 1)
        self.assertEqual(later_warnings, [])

    def test_same_pair_can_warn_again_after_a_separate_episode(self):
        evaluator = IncrementalRiskEvaluator(
            video_id="a" * 64,
            consecutive_observations=2,
            minimum_risk_score=0.30,
            separation_distance_px=50.0,
            separation_hold_seconds=0.2,
        )
        metrics = {
            "risk_score": 0.7,
            "t_cpa": 1.0,
            "d_cpa": 4.0,
            "ttc": 1.2,
            "closing_rate": 2.0,
        }
        qualifying = {"value": True}

        def frame(time, vehicle_x, frame_number):
            return [
                {"track_id": 1, "class_id": 0, "frame": frame_number,
                 "time": time, "x": 0.0, "y": 0.0},
                {"track_id": 2, "class_id": 2, "frame": frame_number,
                 "time": time, "x": vehicle_x, "y": 0.0},
            ]

        with patch(
            "app.live_alerts.calculate_cpa_metrics",
            side_effect=lambda *_args, **_kwargs: metrics if qualifying["value"] else None,
        ), patch(
            "app.live_alerts.qualifies_near_miss",
            side_effect=lambda result: result is not None,
        ):
            self.assertEqual(evaluator.update_frame(frame(0.0, 10.0, 0)), [])
            first = evaluator.update_frame(frame(0.1, 10.0, 1))
            self.assertEqual(len(first), 1)
            self.assertEqual(evaluator.update_frame(frame(0.2, 10.0, 2)), [])

            qualifying["value"] = False
            evaluator.update_frame(frame(0.3, 200.0, 3))
            evaluator.update_frame(frame(0.6, 200.0, 6))

            qualifying["value"] = True
            self.assertEqual(evaluator.update_frame(frame(0.7, 10.0, 7)), [])
            second = evaluator.update_frame(frame(0.8, 10.0, 8))

        self.assertEqual(len(second), 1)
        self.assertEqual(first[0]["interaction_id"], second[0]["interaction_id"])
        self.assertNotEqual(first[0]["episode_id"], second[0]["episode_id"])
        closed = evaluator.finish(9, 0.9)
        self.assertEqual(closed[0]["close_reason"], "SEPARATION")
        self.assertEqual(closed[0]["end_frame"], 6)

    def test_video_end_closes_active_episode_with_frame_and_timestamp(self):
        evaluator = IncrementalRiskEvaluator(video_id="b" * 64)
        evaluator.update_frame(self.frame(0.0))
        evaluator.update_frame(self.frame(0.1))
        evaluator.update_frame(self.frame(0.2))

        closed = evaluator.finish(9, 0.36)

        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0]["close_reason"], "VIDEO_END")
        self.assertEqual(closed[0]["end_frame"], 9)
        self.assertEqual(closed[0]["end_time_seconds"], 0.36)

    def test_missing_participant_closes_after_timeout(self):
        evaluator = IncrementalRiskEvaluator(video_id="c" * 64)
        evaluator.update_frame(self.frame(0.0))
        evaluator.update_frame(self.frame(0.1))
        evaluator.update_frame(self.frame(0.2))
        evaluator.update_frame([], frame_time=0.3, frame_number=8)
        evaluator.update_frame([], frame_time=1.21, frame_number=30)

        closed = evaluator.finish(31, 1.24)

        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0]["close_reason"], "PARTICIPANT_MISSING")
        self.assertEqual(closed[0]["end_frame"], 30)
        self.assertEqual(closed[0]["end_time_seconds"], 1.21)

    def test_incomplete_detection_rows_are_ignored_safely(self):
        self.assertEqual(
            self.evaluator.update_frame([{"class_id": 0}], frame_time=0.1),
            [],
        )

    def test_non_target_classes_are_ignored(self):
        warnings = self.evaluator.update_frame([
            {
                "track_id": 5,
                "class_id": 1,
                "time": 0.0,
                "x": 10.0,
                "y": 10.0,
            }
        ])

        self.assertEqual(warnings, [])
        self.assertEqual(self.evaluator._paths, {})

    def test_mixed_frame_timestamps_are_rejected(self):
        with self.assertRaises(ValueError):
            self.evaluator.update_frame([
                {"track_id": 1, "class_id": 0, "time": 0.0, "x": 0, "y": 0},
                {"track_id": 2, "class_id": 2, "time": 0.1, "x": 1, "y": 1},
            ])

    def test_empty_frame_breaks_consecutive_streak(self):
        self.evaluator.update_frame(self.frame(0.0))
        self.evaluator.update_frame(self.frame(0.1))

        self.assertEqual(
            self.evaluator.update_frame([], frame_time=0.2),
            [],
        )

        self.assertEqual(self.evaluator.update_frame(self.frame(0.3)), [])
        warnings = self.evaluator.update_frame(self.frame(0.4))

        self.assertEqual(len(warnings), 1)

    def test_empty_frame_requires_timestamp(self):
        with self.assertRaises(ValueError):
            self.evaluator.update_frame([])


if __name__ == "__main__":
    unittest.main()
