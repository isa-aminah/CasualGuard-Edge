import unittest

from app.live_alerts import IncrementalRiskEvaluator


class IncrementalRiskEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.evaluator = IncrementalRiskEvaluator(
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
                "time": time,
                "x": 0.0,
                "y": 0.0,
            },
            {
                "track_id": 2,
                "class_id": 2,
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

    def test_warning_is_not_repeated_during_same_qualifying_streak(self):
        self.evaluator.update_frame(self.frame(0.0))
        self.evaluator.update_frame(self.frame(0.1))

        first_warning = self.evaluator.update_frame(self.frame(0.2))
        later_warnings = self.evaluator.update_frame(self.frame(0.3))

        self.assertEqual(len(first_warning), 1)
        self.assertEqual(later_warnings, [])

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
