import importlib.util
import unittest
from pathlib import Path
from app.counterfactual_engine import (
    _simulate,
    _valid_path,
    SimulationUnavailableError,
)

PAGE_PATH = Path(__file__).resolve().parents[1] / "app" / "pages" / "4_Counterfactual_Analysis.py"
PAGE_SPEC = importlib.util.spec_from_file_location("counterfactual_page", PAGE_PATH)
counterfactual_page = importlib.util.module_from_spec(PAGE_SPEC)
PAGE_SPEC.loader.exec_module(counterfactual_page)


class CounterfactualAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.event = {
            "time_seconds": 0.0,
            "distance_unit": "px",
            "pedestrian_path": [
                [0.0, 5.0, 0.0],
                [1.0, 5.0, 0.0],
                [2.0, 5.0, 0.0],
                [3.0, 5.0, 0.0],
            ],
            "vehicle_path": [
                [0.0, 0.0, 0.0],
                [1.0, 2.0, 0.0],
                [2.0, 4.0, 0.0],
                [3.0, 6.0, 0.0],
            ],
        }

    def test_missing_vehicle_motion_has_specific_exception(self):
        self.event["vehicle_path"] = [
            [point[0], 0.0, 0.0]
            for point in self.event["vehicle_path"]
        ]

        with self.assertRaisesRegex(
            SimulationUnavailableError,
            "required vehicle motion",
        ):
            _simulate(
                self.event,
                "Earlier braking",
                (0.0, 2.0),
            )

    def test_invalid_parameters_are_not_simulation_unavailability(self):
        with self.assertRaises(ValueError) as caught:
            _simulate(
                self.event,
                "Reduce vehicle speed",
                -10.0,
            )

        self.assertNotIsInstance(
            caught.exception,
            SimulationUnavailableError,
        )

    def test_identical_trajectory_duplicates_are_removed(self):
        path = [
            [1.0, 20.0, 10.0],
            [1.0, 20.0, 10.0],
            [2.0, 50.0, 20.0],
        ]

        self.assertEqual(
            _valid_path(path),
            [
                [1.0, 20.0, 10.0],
                [2.0, 50.0, 20.0],
            ],
        )

    def test_conflicting_trajectory_positions_are_rejected(self):
        path = [
            [1.0, 20.0, 10.0],
            [1.0, 35.0, 15.0],
            [2.0, 50.0, 20.0],
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Conflicting trajectory positions",
        ):
            _valid_path(path)

    def test_trajectory_timestamps_are_sorted(self):
        path = [
            [3.0, 30.0, 10.0],
            [1.0, 10.0, 10.0],
            [2.0, 20.0, 10.0],
        ]

        self.assertEqual(
            _valid_path(path),
            [
                [1.0, 10.0, 10.0],
                [2.0, 20.0, 10.0],
                [3.0, 30.0, 10.0],
            ],
        )

    def test_nonfinite_trajectory_points_are_excluded(self):
        path = [
            [1.0, 20.0, 10.0],
            [2.0, float("nan"), 10.0],
            [3.0, 30.0, float("inf")],
            [float("inf"), 40.0, 10.0],
        ]

        self.assertEqual(
            _valid_path(path),
            [[1.0, 20.0, 10.0]],
        )

    def test_boolean_trajectory_values_are_excluded(self):
        path = [
            [True, 20.0, 10.0],
            [2.0, False, 10.0],
            [3.0, 30.0, True],
            [4.0, 40.0, 10.0],
        ]

        self.assertEqual(
            _valid_path(path),
            [[4.0, 40.0, 10.0]],
        )

    def test_repeated_timestamp_does_not_create_extra_samples(self):
        path = [
            [1.0, 20.0, 10.0],
            [1.0, 20.0, 10.0],
            [1.0, 20.0, 10.0],
        ]

        self.assertEqual(len(_valid_path(path)), 1)

    def test_position_at_interpolates_between_points(self):
        position = counterfactual_page._position_at(
            [[0.0, 0.0, 0.0], [2.0, 10.0, 20.0]],
            1.0,
        )
        self.assertEqual(position, (5.0, 10.0))

    def test_position_at_returns_none_outside_track(self):
        position = counterfactual_page._position_at(
            [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]],
            0.5,
        )
        self.assertIsNone(position)

    def test_simulate_rejects_insufficient_track_points(self):
        with self.assertRaisesRegex(ValueError, "not contain enough"):
            counterfactual_page._simulate(
                {
                    "pedestrian_path": [[0.0, 1.0, 1.0]],
                    "vehicle_path": [[0.0, 2.0, 2.0]],
                },
                "Reduce vehicle speed",
                20.0,
            )

    def test_zero_interventions_preserve_the_selected_baseline(self):
        scenarios = (
            ("Reduce vehicle speed", 0.0),
            ("Earlier braking", (0.0, 0.0)),
            ("Earlier braking", (10.0, 0.0)),
            ("Alternative pedestrian timing", 0.0),
        )
        for scenario, value in scenarios:
            with self.subTest(scenario=scenario, value=value):
                result = _simulate(self.event, scenario, value, 0.0)

                self.assertEqual(
                    result["baseline"], result["scenario"]
                )
                self.assertEqual(
                    result["pedestrian"],
                    result["scenario_pedestrian"],
                )
                self.assertEqual(
                    result["vehicle"],
                    result["scenario_vehicle"],
                )

    def test_speed_reduction_recomputes_speed_and_risk_delta(self):
        result = counterfactual_page._simulate(
            self.event,
            "Reduce vehicle speed",
            50.0,
            0.0,
        )
        self.assertAlmostEqual(result["baseline"]["vehicle_speed"], 2.0)
        self.assertAlmostEqual(result["scenario"]["vehicle_speed"], 1.0)
        baseline_risk = result["baseline"]["cpa"]["risk_score"]
        scenario_risk = result["scenario"]["cpa"]["risk_score"]
        self.assertAlmostEqual(scenario_risk - baseline_risk, -0.25, places=3)

    def test_baseline_stays_fixed_while_intervention_values_change(self):
        first = counterfactual_page._simulate(
            self.event,
            "Reduce vehicle speed",
            20.0,
            0.0,
        )
        second = counterfactual_page._simulate(
            self.event,
            "Reduce vehicle speed",
            60.0,
            0.0,
        )
        self.assertEqual(first["baseline"], second["baseline"])
        self.assertNotEqual(first["scenario"]["vehicle_speed"], second["scenario"]["vehicle_speed"])

    def test_braking_applies_assumed_constant_deceleration_after_delay(self):
        result = counterfactual_page._simulate(
            self.event,
            "Earlier braking",
            (0.0, 0.5),
            0.0,
        )
        self.assertEqual(result["baseline"]["vehicle_speed"], 2.0)
        self.assertLess(result["scenario_vehicle"][-1][1], result["vehicle"][-1][1])

    def test_pedestrian_time_shift_rejects_incomplete_window(self):
        with self.assertRaisesRegex(
            ValueError, "complete baseline observation window"
        ):
            counterfactual_page._simulate(
                self.event,
                "Alternative pedestrian timing",
                0.5,
                0.0,
            )

    def test_pedestrian_time_shift_preserves_complete_window(self):
        event = {
            **self.event,
            "pedestrian_path": [
                [0.0, 4.0, 0.0],
                [1.0, 5.0, 0.0],
                [2.0, 6.0, 0.0],
                [3.0, 7.0, 0.0],
            ],
        }

        result = counterfactual_page._simulate(
            event,
            "Alternative pedestrian timing",
            0.5,
            1.0,
        )

        self.assertEqual(
            result["scenario_pedestrian"],
            [
                [1.0, 4.5, 0.0],
                [2.0, 5.5, 0.0],
                [3.0, 6.5, 0.0],
            ],
        )
        self.assertEqual(
            [point[0] for point in result["pedestrian"]],
            [point[0] for point in result["scenario_pedestrian"]],
        )
        self.assertEqual(result["vehicle"], result["scenario_vehicle"])
        self.assertEqual(result["simulation_horizon"], 2.0)

    def test_comparison_shows_delta_r_as_scenario_minus_baseline(self):
        from unittest.mock import patch

        result = counterfactual_page._simulate(
            self.event,
            "Reduce vehicle speed",
            50.0,
            0.0,
        )

        expected_delta = (
            result["scenario"]["cpa"]["risk_score"]
            - result["baseline"]["cpa"]["risk_score"]
        )

        with patch.object(counterfactual_page.st, "columns") as columns:
            from unittest.mock import MagicMock
            cards = [MagicMock() for _ in range(3)]
            columns.return_value = cards

            counterfactual_page._render_risk_cards(result)

            args = cards[2].metric.call_args.args
            self.assertEqual(args[0], "Risk score change")
            self.assertEqual(args[1], f"{expected_delta:+.3f}")

    def test_risk_card_delta_displays_neutral_unchanged_and_directional_states(self):
        from unittest.mock import MagicMock, patch

        for baseline, scenario, expected_value, expected_delta, expected_color in (
            (0.5, 0.5, "0.000", "Unchanged", "off"),
            (0.4, 0.6, "+0.200", "↑ Higher", "normal"),
            (0.6, 0.4, "-0.200", "↓ Lower", "inverse"),
        ):
            with self.subTest(baseline=baseline, scenario=scenario):
                result = {
                    "baseline": {"cpa": {"risk_score": baseline}},
                    "scenario": {"cpa": {"risk_score": scenario}},
                }
                with patch.object(counterfactual_page.st, "columns") as columns:
                    cards = [MagicMock() for _ in range(3)]
                    columns.return_value = cards
                    counterfactual_page._render_risk_cards(result)

                args, kwargs = cards[2].metric.call_args
                self.assertEqual(args[1], expected_value)
                self.assertEqual(kwargs["delta"], expected_delta)
                self.assertEqual(kwargs["delta_color"], expected_color)

    def test_scenario_statement_reports_intervention_and_risk_direction(self):
        result = counterfactual_page._simulate(
            self.event,
            "Reduce vehicle speed",
            50.0,
            0.0,
        )

        statement = counterfactual_page._scenario_interpretation(
            result,
            "Reduce vehicle speed",
            50.0,
        )

        delta = (
            result["scenario"]["cpa"]["risk_score"]
            - result["baseline"]["cpa"]["risk_score"]
        )

        self.assertIn("50%", statement)
        self.assertIn("risk", statement.lower())
        self.assertNotIn("unavailable", statement.lower())

        if delta < -1e-9:
            self.assertTrue(
                "lowered" in statement or "decreased" in statement
            )
        elif delta > 1e-9:
            self.assertIn("increased", statement)
        else:
            self.assertIn("unchanged", statement)

    def test_comparison_preserves_signed_pet(self):
        result = {
            "baseline": {"pet": -0.177},
            "scenario": {"pet": 0.123},
        }

        rows = counterfactual_page._comparison_rows(
            result, "px", "Reduce vehicle speed"
        )

        pet_row = next(
            row for row in rows
            if row[0] == "Post-encroachment time (PET)"
        )

        self.assertEqual(pet_row[1], "-0.18 s")
        self.assertEqual(pet_row[2], "0.12 s")
        self.assertEqual(pet_row[3], "+0.30 s")

    def test_braking_at_or_after_last_observation_is_rejected(self):
        for delay in (3.0, 4.0):
            with self.subTest(delay=delay):
                with self.assertRaisesRegex(
                    ValueError, "no recorded observations"
                ):
                    counterfactual_page._simulate(
                        self.event,
                        "Earlier braking",
                        (delay, 1.0),
                        0.0,
                    )

    def test_braking_without_vehicle_motion_is_rejected(self):
        event = {
            **self.event,
            "vehicle_path": [
                [point[0], 0.0, 0.0]
                for point in self.event["vehicle_path"]
            ],
        }
        with self.assertRaisesRegex(
            ValueError, "required vehicle motion"
        ):
            counterfactual_page._simulate(
                event, "Earlier braking", (0.0, 1.0), 0.0
            )

    def test_unknown_scenario_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError, "Unknown counterfactual scenario"
        ):
            _simulate(self.event, "Unknown scenario", 0.0, 0.0)

    def test_invalid_speed_reductions_are_rejected(self):
        invalid_values = (
            -20.0,
            150.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            "20",
            None,
            True,
            (20.0, 0.0),
        )

        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "Speed reduction"
                ):
                    _simulate(
                        self.event,
                        "Reduce vehicle speed",
                        value,
                        0.0,
                    )

    def test_full_speed_reduction_keeps_vehicle_stationary(self):
        result = _simulate(
            self.event, "Reduce vehicle speed", 100.0, 0.0
        )

        self.assertEqual(
            result["scenario_vehicle"],
            [
                [point[0], 0.0, 0.0]
                for point in result["vehicle"]
            ],
        )
        self.assertEqual(
            result["scenario"]["vehicle_speed"], 0.0
        )

    def test_invalid_braking_parameters_are_rejected(self):
        invalid_values = (
            (-1.0, 1.0),
            (0.0, -1.0),
            (float("nan"), 1.0),
            (0.0, float("inf")),
            (float("inf"), 0.0),
            ("1", 1.0),
            (0.0, True),
            (0.0,),
            (0.0, 1.0, 2.0),
            1.0,
            None,
        )

        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    _simulate(
                        self.event,
                        "Earlier braking",
                        value,
                        0.0,
                    )

    def test_invalid_pedestrian_time_shifts_are_rejected(self):
        invalid_values = (
            float("nan"),
            float("inf"),
            float("-inf"),
            "0.5",
            None,
            True,
            (0.5, 0.0),
        )

        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "Pedestrian time shift"
                ):
                    _simulate(
                        self.event,
                        "Alternative pedestrian timing",
                        value,
                        0.0,
                    )

    def test_invalid_selected_observation_times_are_rejected(self):
        invalid_times = (
            float("nan"),
            float("inf"),
            float("-inf"),
            "1.0",
            True,
        )

        for selected_time in invalid_times:
            with self.subTest(selected_time=selected_time):
                with self.assertRaisesRegex(
                    ValueError, "Selected observation time"
                ):
                    _simulate(
                        self.event,
                        "Reduce vehicle speed",
                        20.0,
                        selected_time,
                    )

    def test_invalid_default_observation_time_is_rejected(self):
        event = {
            **self.event,
            "time_seconds": float("nan"),
        }

        with self.assertRaisesRegex(
            ValueError, "Selected observation time"
        ):
            _simulate(event, "Reduce vehicle speed", 20.0)

if __name__ == "__main__":
    unittest.main()
