from __future__ import annotations

import json
import unittest
from unittest.mock import patch
from app.counterfactual_engine import _simulate

from app.braking import braking_displacement
from app.causal_diagnostics import (
    MODEL_VERSION,
    ZERO_INTERVENTION_TOLERANCE,
    calculate_episode_diagnostics,
    _measurement_pack,
    _validate_measurements,
    _scenario_record,
)
from app.episode_inputs import _canonical_fingerprint, build_episode_inputs


class EpisodeCausalDiagnosticTests(unittest.TestCase):
    VIDEO_ID = "a" * 64

    def make_snapshot(self, *, crossing=False, boxes=True):
        pedestrian_track_id, vehicle_track_id = 1, 2
        interaction_id = f"{self.VIDEO_ID}-P1-V2"
        episode = {
            "video_id": self.VIDEO_ID,
            "interaction_id": interaction_id,
            "episode_id": f"{interaction_id}-E00000025",
            "pedestrian_track_id": pedestrian_track_id,
            "vehicle_track_id": vehicle_track_id,
            "start_frame": 25,
            "start_time_seconds": 1.0,
            "end_frame": 75,
            "end_time_seconds": 3.0,
            "close_reason": "VIDEO_END",
        }
        tracks = {pedestrian_track_id: {"observations": []}, vehicle_track_id: {"observations": []}}
        for frame in range(0, 76, 5):
            time_seconds = frame / 25
            if crossing:
                pedestrian_x, pedestrian_y = -10.0 + 5.0 * time_seconds, 0.0
                vehicle_x, vehicle_y = 0.0, 10.0 - 5.0 * time_seconds
            else:
                pedestrian_x, pedestrian_y = 0.0, 0.0
                vehicle_x, vehicle_y = 20.0 - 5.0 * time_seconds, 5.0
            for track_id, class_id, x, y in (
                (pedestrian_track_id, 0, pedestrian_x, pedestrian_y),
                (vehicle_track_id, 2, vehicle_x, vehicle_y),
            ):
                observation = {
                    "frame": frame,
                    "time": time_seconds,
                    "x": x,
                    "y": y,
                    "class_id": class_id,
                    "confidence": 0.9,
                    "box": [x - 5.0, y - 5.0, x + 5.0, y + 5.0],
                }
                tracks[track_id]["observations"].append(observation)
        snapshot = build_episode_inputs(
            [episode], tracks, source_analysis_version=6, source_model="synthetic-model"
        )[0]
        if not boxes:
            for track in snapshot["track_data"].values():
                for observation in track["observations"]:
                    observation.pop("box_px", None)
            payload = {
                key: value for key, value in snapshot.items()
                if key not in {"input_fingerprint", "completion_state", "incomplete_reason"}
            }
            snapshot["input_fingerprint"] = _canonical_fingerprint(payload)
        return snapshot

    def test_pet_excludes_pre_episode_bounding_boxes(self):
        snapshot = self.make_snapshot(crossing=True)

        original = calculate_episode_diagnostics(snapshot)

        for track in snapshot["track_data"].values():
            for row in track["observations"]:
                if row["frame"] < snapshot["start_frame"]:
                    row["box_px"] = [
                        -1000.0, -1000.0, 1000.0, 1000.0
                    ]

        payload = {
            key: value
            for key, value in snapshot.items()
            if key not in {
                "input_fingerprint",
                "completion_state",
                "incomplete_reason",
            }
        }
        snapshot["input_fingerprint"] = _canonical_fingerprint(payload)

        from app.causal_diagnostics import _estimated_conflict_zone

        with patch(
            "app.causal_diagnostics._estimated_conflict_zone",
            wraps=_estimated_conflict_zone,
        ) as zone_mock:
            updated = calculate_episode_diagnostics(snapshot)

        zone_mock.assert_called_once()

        _, pedestrian_boxes, vehicle_boxes = zone_mock.call_args.args

        expected_count = updated["derived_factors"][
            "synchronized_observation_count"
        ]

        self.assertEqual(len(pedestrian_boxes), expected_count)
        self.assertEqual(len(vehicle_boxes), expected_count)

        for row in pedestrian_boxes + vehicle_boxes:
            self.assertGreaterEqual(
                row["frame"], snapshot["start_frame"]
            )
            self.assertLessEqual(
                row["frame"], snapshot["end_frame"]
            )
            self.assertNotEqual(
                row["bounding_box_px"],
                [-1000.0, -1000.0, 1000.0, 1000.0],
            )

        original_metrics = original["derived_factors"]["baseline_metrics"]
        updated_metrics = updated["derived_factors"]["baseline_metrics"]

        self.assertIsNotNone(original_metrics["pet_seconds"])
        self.assertEqual(original_metrics, updated_metrics)

    def test_pet_excludes_unmatched_bounding_boxes(self):
        snapshot = self.make_snapshot(crossing=True)

        for row in snapshot["track_data"]["vehicle"]["observations"]:
            if row["frame"] == 50:
                row["frame"] = 51

        payload = {
            key: value
            for key, value in snapshot.items()
            if key not in {
                "input_fingerprint",
                "completion_state",
                "incomplete_reason",
            }
        }
        snapshot["input_fingerprint"] = _canonical_fingerprint(payload)

        original = calculate_episode_diagnostics(snapshot)

        for row in snapshot["track_data"]["vehicle"]["observations"]:
            if row["frame"] == 51:
                row["box_px"] = [
                    -1000.0, -1000.0, 1000.0, 1000.0
                ]

        for row in snapshot["track_data"]["pedestrian"]["observations"]:
            if row["frame"] == 50:
                row["box_px"] = [
                    -1000.0, -1000.0, 1000.0, 1000.0
                ]

        snapshot["input_fingerprint"] = _canonical_fingerprint(payload)

        from app.causal_diagnostics import _estimated_conflict_zone

        with patch(
            "app.causal_diagnostics._estimated_conflict_zone",
            wraps=_estimated_conflict_zone,
        ) as zone_mock:
            updated = calculate_episode_diagnostics(snapshot)

        zone_mock.assert_called_once()

        _, pedestrian_boxes, vehicle_boxes = zone_mock.call_args.args

        expected_count = updated["derived_factors"][
            "synchronized_observation_count"
        ]

        self.assertEqual(len(pedestrian_boxes), expected_count)
        self.assertEqual(len(vehicle_boxes), expected_count)

        for row in pedestrian_boxes + vehicle_boxes:
            self.assertGreaterEqual(
                row["frame"], snapshot["start_frame"]
            )
            self.assertLessEqual(
                row["frame"], snapshot["end_frame"]
            )
            self.assertNotEqual(
                row["bounding_box_px"],
                [-1000.0, -1000.0, 1000.0, 1000.0],
            )

        self.assertEqual(
            updated["derived_factors"]["synchronized_observation_count"],
            10,
        )

        self.assertEqual(
            original["derived_factors"]["baseline_metrics"],
            updated["derived_factors"]["baseline_metrics"],
        )

    def test_velocity_fallback_reports_pre_episode_context(self):
        snapshot = self.make_snapshot()

        for track in snapshot["track_data"].values():
            track["observations"] = [
                row
                for row in track["observations"]
                if row["frame"] in {15, 25, 35, 45, 55, 65, 75}
            ]

        payload = {
            key: value
            for key, value in snapshot.items()
            if key not in {
                "input_fingerprint",
                "completion_state",
                "incomplete_reason",
            }
        }
        snapshot["input_fingerprint"] = _canonical_fingerprint(payload)

        result = calculate_episode_diagnostics(snapshot)
        derived = result["derived_factors"]

        self.assertEqual(result["calculation_status"], "COMPLETE")

        self.assertTrue(
            derived["episode_start_velocity_uses_pre_episode_context"]
        )

        self.assertEqual(
            derived["episode_start_velocity_reference_time_seconds"],
            1.0,
        )

        velocity = derived[
            "vehicle_velocity_at_episode_start_px_per_second"
        ]

        self.assertAlmostEqual(velocity[0], -5.0)
        self.assertAlmostEqual(velocity[1], 0.0)

    def test_measurement_reference_metadata_is_explicit(self):
        result = calculate_episode_diagnostics(self.make_snapshot())
        derived = result["derived_factors"]

        self.assertEqual(
            derived["episode_start_velocity_reference_time_seconds"],
            1.0,
        )

        self.assertEqual(
            derived["baseline_metrics"]["frame_time_seconds"],
            derived["relative_motion_at_cpa"]["frame_time_seconds"],
        )

        self.assertIn(
            "vehicle_speed_px_per_second",
            derived["velocity_reference_definitions"],
        )

        self.assertIn(
            "same-time",
            derived["measurement_difference_definition"],
        )

    def test_mismatched_frames_are_not_synchronized(self):
        snapshot = self.make_snapshot()

        for row in snapshot["track_data"]["vehicle"]["observations"]:
            if row["frame"] >= snapshot["start_frame"]:
                row["frame"] += 1

        payload = {
            key: value
            for key, value in snapshot.items()
            if key not in {
                "input_fingerprint",
                "completion_state",
                "incomplete_reason",
            }
        }

        snapshot["input_fingerprint"] = _canonical_fingerprint(payload)

        result = calculate_episode_diagnostics(snapshot)

        self.assertEqual(
            result["calculation_status"],
            "INSUFFICIENT_DATA",
        )

        self.assertEqual(
            result["derived_factors"]["synchronized_observation_count"],
            0,
        )

        self.assertEqual(
            result["counterfactual_scenarios"],
            [],
        )

    def test_unmatched_episode_sample_preserves_zero_interventions(self):
        snapshot = self.make_snapshot()

        for row in snapshot["track_data"]["vehicle"]["observations"]:
            if row["frame"] == 50:
                row["frame"] = 51
                row["x_px"] += 1000.0

        payload = {
            key: value
            for key, value in snapshot.items()
            if key not in {
                "input_fingerprint",
                "completion_state",
                "incomplete_reason",
            }
        }

        snapshot["input_fingerprint"] = _canonical_fingerprint(payload)

        result = calculate_episode_diagnostics(
            snapshot,
            speed_reduction_percent=0.0,
            deceleration_px_s2=0.0,
            pedestrian_time_shift_seconds=0.0,
        )

        self.assertEqual(
            result["calculation_status"],
            "COMPLETE",
        )

        self.assertEqual(
            result["derived_factors"]["synchronized_observation_count"],
            10,
        )

        baseline = result["derived_factors"]["baseline_metrics"]

        for scenario in result["counterfactual_scenarios"]:
            with self.subTest(scenario=scenario["scenario_name"]):
                self.assertEqual(
                    scenario["status"],
                    "AVAILABLE",
                )

                self.assertEqual(
                    scenario["counterfactual_measurements"],
                    baseline,
                )

                self.assertAlmostEqual(
                    scenario["risk_score_difference"],
                    0.0,
                )

    def test_identical_snapshot_duplicates_preserve_baseline(self):
        snapshot = self.make_snapshot()

        original = calculate_episode_diagnostics(snapshot)

        observations = snapshot["track_data"]["pedestrian"]["observations"]

        observations.append(dict(observations[7]))

        payload = {
            key: value
            for key, value in snapshot.items()
            if key not in {
                "input_fingerprint",
                "completion_state",
                "incomplete_reason",
            }
        }

        snapshot["input_fingerprint"] = _canonical_fingerprint(payload)

        updated = calculate_episode_diagnostics(snapshot)

        self.assertEqual(
            original["derived_factors"]["synchronized_observation_count"],
            updated["derived_factors"]["synchronized_observation_count"],
        )

        self.assertEqual(
            original["derived_factors"]["baseline_metrics"],
            updated["derived_factors"]["baseline_metrics"],
        )

    def test_observations_after_episode_end_are_excluded(self):
        snapshot = self.make_snapshot()

        original = calculate_episode_diagnostics(snapshot)

        for track in snapshot["track_data"].values():
            observations = track["observations"]

            extra = dict(observations[-1])
            extra["frame"] = snapshot["end_frame"] + 5
            extra["time_seconds"] = snapshot["end_time_seconds"] + 0.2
            extra["x_px"] += 1000.0

            observations.append(extra)

        payload = {
            key: value
            for key, value in snapshot.items()
            if key not in {
                "input_fingerprint",
                "completion_state",
                "incomplete_reason",
            }
        }

        snapshot["input_fingerprint"] = _canonical_fingerprint(payload)

        updated = calculate_episode_diagnostics(snapshot)

        self.assertEqual(
            original["derived_factors"],
            updated["derived_factors"],
        )

        self.assertEqual(
            original["measured_factors"],
            updated["measured_factors"],
        )

    def test_identical_snapshot_produces_deterministic_json(self):
        snapshot = self.make_snapshot()
        first = calculate_episode_diagnostics(snapshot)
        second = calculate_episode_diagnostics(snapshot)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True, allow_nan=False),
                         json.dumps(second, sort_keys=True, allow_nan=False))
        self.assertEqual(first["model_version"], MODEL_VERSION)

    def test_velocity_and_relative_motion_use_measured_tracks_and_context(self):
        result = calculate_episode_diagnostics(self.make_snapshot())
        derived = result["derived_factors"]
        self.assertTrue(derived["episode_start_velocity_uses_pre_episode_context"])
        self.assertAlmostEqual(derived["pedestrian_velocity_at_episode_start_px_per_second"][0], 0.0, places=6)
        self.assertAlmostEqual(derived["vehicle_velocity_at_episode_start_px_per_second"][0], -5.0, places=6)
        self.assertAlmostEqual(
            derived["relative_motion_at_cpa"]["relative_velocity_px_per_second"][0], 5.0,
            places=6,
        )

    def test_ttc_cpa_and_rule_risk_reuse_existing_metrics(self):
        from app.video_processing import calculate_cpa_metrics

        snapshot = self.make_snapshot()
        result = calculate_episode_diagnostics(snapshot)
        pedestrian = [[item["time_seconds"], item["x_px"], item["y_px"]]
                      for item in snapshot["track_data"]["pedestrian"]["observations"]
                      if item["time_seconds"] >= snapshot["start_time_seconds"]]
        vehicle = [[item["time_seconds"], item["x_px"], item["y_px"]]
                   for item in snapshot["track_data"]["vehicle"]["observations"]
                   if item["time_seconds"] >= snapshot["start_time_seconds"]]
        expected = calculate_cpa_metrics(pedestrian, vehicle)
        actual = result["derived_factors"]["baseline_metrics"]
        self.assertAlmostEqual(actual["t_cpa_seconds"], expected["t_cpa"])
        self.assertAlmostEqual(actual["d_cpa_px"], expected["d_cpa"])
        self.assertAlmostEqual(actual["ttc_seconds"], expected["ttc"])
        self.assertAlmostEqual(actual["risk_score"], expected["risk_score"])

    def test_pet_is_computed_when_zone_occupancy_is_supported_and_unavailable_without_boxes(self):
        supported = calculate_episode_diagnostics(self.make_snapshot(crossing=True))
        self.assertIsNotNone(supported["derived_factors"]["baseline_metrics"]["pet_seconds"])
        unsupported = calculate_episode_diagnostics(self.make_snapshot(boxes=False))
        self.assertIsNone(unsupported["derived_factors"]["baseline_metrics"]["pet_seconds"])
        self.assertEqual(unsupported["derived_factors"]["pet_availability"]["status"], "UNAVAILABLE")
        self.assertTrue(any(
            factor["name"] == "post_encroachment_time"
            for factor in unsupported["unavailable_factors"]
        ))

    def test_factor_categories_and_identity_are_explicit(self):
        snapshot = self.make_snapshot()
        result = calculate_episode_diagnostics(snapshot)
        self.assertEqual(result["interaction_id"], snapshot["interaction_id"])
        self.assertEqual(result["episode_id"], snapshot["episode_id"])
        self.assertEqual(result["input_fingerprint"], snapshot["input_fingerprint"])
        self.assertEqual(len(result["measured_factors"]["pedestrian"]["observations"]), 16)
        self.assertIn("constant_velocity_projection", {
            item["name"] for item in result["assumed_factors"]
        })
        self.assertIn("visibility", {item["name"] for item in result["unavailable_factors"]})
        self.assertEqual(result["units"]["position"], "image-plane px")

    def test_reduced_speed_scenario_recalculates_risk(self):
        result = calculate_episode_diagnostics(self.make_snapshot(), speed_reduction_percent=30)
        scenario = next(x for x in result["counterfactual_scenarios"] if x["scenario_name"] == "reduced_vehicle_speed")
        self.assertEqual(scenario["intervention_parameters"]["vehicle_displacement_reduction_percent"], 30.0)
        self.assertNotEqual(scenario["risk_score_difference"], 0.0)
        self.assertEqual(scenario["scenario_data"]["input_fingerprint"], result["input_fingerprint"])
        self.assertIn("scenario minus baseline", scenario["explanation"])

    def test_earlier_braking_uses_capped_braking_displacement_and_units(self):
        # Vehicle speed is 2 px/s; delay is 0.5 s; stopping time is 2 s.
        pedestrian = [[0.0, 0.0, 5.0], [0.5, 0.0, 5.0], [1.0, 0.0, 5.0],
                      [1.5, 0.0, 5.0], [2.5, 0.0, 5.0], [3.5, 0.0, 5.0]]
        vehicle = [[0.0, 0.0, 0.0], [0.5, 1.0, 0.0], [1.0, 2.0, 0.0],
                   [1.5, 3.0, 0.0], [2.5, 5.0, 0.0], [3.5, 7.0, 0.0]]
        simulated = _simulate(
            {
                "pedestrian_path": pedestrian,
                "vehicle_path": vehicle,
            },
            "Earlier braking",
            (.5, 1.0),
            0.0,
        )
        braked = simulated["scenario_vehicle"]
        self.assertEqual(braked[0], vehicle[0])  # Before braking starts.
        self.assertAlmostEqual(braked[2][1], 1.0 + braking_displacement(2.0, 1.0, .5))
        stop_distance = braking_displacement(2.0, 1.0, 2.0)
        self.assertAlmostEqual(braked[4][1], 1.0 + stop_distance)  # At stopping time.
        self.assertAlmostEqual(braked[5][1], 1.0 + stop_distance)  # After stopping.
        self.assertGreaterEqual(braked[5][1], braked[4][1])

        diagnostic = calculate_episode_diagnostics(
            self.make_snapshot(), braking_delay_seconds=.2, deceleration_px_s2=2.0
        )
        scenario = next(x for x in diagnostic["counterfactual_scenarios"] if x["scenario_name"] == "earlier_braking")
        self.assertEqual(scenario["intervention_parameters"]["deceleration_units"], "image-plane px/s^2")
        self.assertIsNotNone(scenario["counterfactual_measurements"]["risk_score"])

    def test_alternative_crossing_time_interpolates_only_in_recorded_range(self):
        normal = calculate_episode_diagnostics(
            self.make_snapshot(crossing=True), pedestrian_time_shift_seconds=.2
        )
        timing = next(x for x in normal["counterfactual_scenarios"] if x["scenario_name"] == "alternative_pedestrian_crossing_time")
        self.assertEqual(timing["status"], "AVAILABLE")
        outside = calculate_episode_diagnostics(
            self.make_snapshot(), pedestrian_time_shift_seconds=100.0
        )
        outside_scenario = next(x for x in outside["counterfactual_scenarios"] if x["scenario_name"] == "alternative_pedestrian_crossing_time")
        self.assertEqual(outside_scenario["status"], "NOT_EVALUATED")
        self.assertIsNone(outside_scenario["counterfactual_measurements"])
        self.assertIsNone(
            outside_scenario["risk_score_difference"]
        )

        self.assertIn(
            "complete baseline observation window",
            outside_scenario["explanation"],
        )

        self.assertEqual(
            outside_scenario["baseline_measurements"],
            outside["derived_factors"]["baseline_metrics"],
        )

        self.assertIsNotNone(
            outside_scenario["baseline_measurements"]["risk_score"]
        )

    def test_zero_interventions_reproduce_baseline_with_documented_tolerance(self):
        result = calculate_episode_diagnostics(
            self.make_snapshot(), speed_reduction_percent=0,
            braking_delay_seconds=0, deceleration_px_s2=0,
            pedestrian_time_shift_seconds=0,
        )
        self.assertEqual(result["zero_intervention_tolerance"], ZERO_INTERVENTION_TOLERANCE)
        for scenario in result["counterfactual_scenarios"]:
            with self.subTest(scenario=scenario["scenario_name"]):
                self.assertEqual(scenario["risk_score_difference"], 0.0)
                for key, baseline_value in scenario["baseline_measurements"].items():
                    counterfactual_value = scenario["counterfactual_measurements"][key]
                    if isinstance(baseline_value, (int, float)):
                        self.assertAlmostEqual(
                            counterfactual_value, baseline_value,
                            delta=ZERO_INTERVENTION_TOLERANCE,
                        )

    def test_recommendations_require_improved_scenario_evidence(self):
        result = calculate_episode_diagnostics(self.make_snapshot())
        suggested = {item.get("scenario") for item in result["recommendations"]
                     if item["category"] == "counterfactual_suggestion"}
        actually_improved = {
            item["scenario_name"] for item in result["counterfactual_scenarios"]
            if item["risk_score_difference"] is not None
            and item["risk_score_difference"] < 0
            and (
                item["scenario_name"] == "reduced_vehicle_speed"
                or (
                    item["metric_differences"]["d_cpa_px"] is not None
                    and item["metric_differences"]["d_cpa_px"] > 0
                )
            )
        }
        self.assertEqual(suggested, actually_improved)
        self.assertTrue(all("not a proven" in item["qualification"]
                            for item in result["recommendations"]
                            if item["category"] == "counterfactual_suggestion"))

    def test_insufficient_tracks_return_explicit_status(self):
        snapshot = self.make_snapshot()
        snapshot["track_data"]["pedestrian"]["observations"] = snapshot["track_data"]["pedestrian"]["observations"][:1]
        snapshot["track_data"]["vehicle"]["observations"] = snapshot["track_data"]["vehicle"]["observations"][:1]
        payload = {key: value for key, value in snapshot.items()
                   if key not in {"input_fingerprint", "completion_state", "incomplete_reason"}}
        snapshot["input_fingerprint"] = _canonical_fingerprint(payload)
        result = calculate_episode_diagnostics(snapshot)
        self.assertEqual(result["calculation_status"], "INSUFFICIENT_DATA")
        self.assertEqual(result["counterfactual_scenarios"], [])

    def test_invalid_identity_fingerprint_and_scenario_parameters_are_rejected(self):
        snapshot = self.make_snapshot()
        bad_snapshot = dict(snapshot, input_fingerprint="0" * 64)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            calculate_episode_diagnostics(bad_snapshot)
        with self.assertRaisesRegex(ValueError, "between 0 and 100"):
            calculate_episode_diagnostics(snapshot, speed_reduction_percent=101)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            calculate_episode_diagnostics(snapshot, deceleration_px_s2=-1)
        with self.assertRaisesRegex(ValueError, "finite number"):
            calculate_episode_diagnostics(snapshot, pedestrian_time_shift_seconds=float("inf"))

    def test_diagnostic_and_scenario_outputs_are_json_serializable_for_stage_b(self):
        result = calculate_episode_diagnostics(self.make_snapshot())
        serialized = json.dumps(result, allow_nan=False)
        self.assertIn('"input_fingerprint"', serialized)
        for scenario in result["counterfactual_scenarios"]:
            self.assertIsInstance(scenario["scenario_data"], dict)
            self.assertIsInstance(scenario["result_data"], dict)
            json.dumps(scenario["scenario_data"], allow_nan=False)
            json.dumps(scenario["result_data"], allow_nan=False)

    def test_braking_at_or_after_window_end_is_not_evaluated(self):
        for delay in (2.0, 3.0):
            with self.subTest(delay=delay):
                result = calculate_episode_diagnostics(
                    self.make_snapshot(),
                    braking_delay_seconds=delay,
                    deceleration_px_s2=2.0,
                )
                scenario = next(
                    item for item in result["counterfactual_scenarios"]
                    if item["scenario_name"] == "earlier_braking"
                )
                self.assertEqual(scenario["status"], "NOT_EVALUATED")
                self.assertIsNone(scenario["counterfactual_measurements"])
                self.assertIsNone(scenario["risk_score_difference"])
                self.assertIn(
                    "no recorded observations",
                    scenario["explanation"],
                )

                self.assertTrue(
                    any(
                        "no recorded observations" in reason
                        for reason in scenario["limitations"]
                    )
                )

                self.assertEqual(
                    scenario["baseline_measurements"],
                    result["derived_factors"]["baseline_metrics"],
                )

                self.assertIsNotNone(
                    scenario["baseline_measurements"]["risk_score"]
                )

    def test_zero_deceleration_preserves_baseline_even_with_long_delay(self):
        result = calculate_episode_diagnostics(
            self.make_snapshot(),
            braking_delay_seconds=3.0,
            deceleration_px_s2=0.0,
        )
        scenario = next(
            item for item in result["counterfactual_scenarios"]
            if item["scenario_name"] == "earlier_braking"
        )
        self.assertEqual(scenario["status"], "AVAILABLE")
        self.assertEqual(
            scenario["baseline_measurements"],
            scenario["counterfactual_measurements"],
        )
        self.assertEqual(scenario["risk_score_difference"], 0.0)

    def test_partial_braking_matches_shared_engine(self):
        snapshot = self.make_snapshot()
        event = {
            f"{role}_path": [
                [point["time_seconds"], point["x_px"], point["y_px"]]
                for point in snapshot["track_data"][role]["observations"]
            ]
            for role in ("pedestrian", "vehicle")
        }

        simulated = _simulate(
            event, "Earlier braking", (0.2, 1.0), 1.0
        )
        result = calculate_episode_diagnostics(
            snapshot,
            braking_delay_seconds=0.2,
            deceleration_px_s2=1.0,
        )
        scenario = next(
            item for item in result["counterfactual_scenarios"]
            if item["scenario_name"] == "earlier_braking"
        )

        self.assertEqual(scenario["status"], "AVAILABLE")
        self.assertAlmostEqual(
            scenario["baseline_measurements"]["risk_score"],
            simulated["baseline"]["cpa"]["risk_score"],
        )
        self.assertAlmostEqual(
            scenario["counterfactual_measurements"]["risk_score"],
            simulated["scenario"]["cpa"]["risk_score"],
        )
    def test_relative_motion_matches_baseline_cpa(self):
        snapshot = self.make_snapshot()

        for point in snapshot["track_data"]["vehicle"]["observations"]:
            t = point["time_seconds"]
            if t < 1.0:
                point["x_px"] = 15.0 + 30.0 * (1.0 - t)
            else:
                point["x_px"] = 15.0 - 5.0 * (t - 1.0)

        payload = {
            key: value for key, value in snapshot.items()
            if key not in {
                "input_fingerprint",
                "completion_state",
                "incomplete_reason",
            }
        }
        snapshot["input_fingerprint"] = _canonical_fingerprint(payload)

        result = calculate_episode_diagnostics(snapshot)
        derived = result["derived_factors"]
        relative = derived["relative_motion_at_cpa"]
        baseline = derived["baseline_metrics"]

        self.assertIsNotNone(relative)
        self.assertAlmostEqual(
            relative["vehicle_velocity_px_per_second"][0],
            -5.0,
        )

        rx, ry = relative["relative_position_px"]
        vx, vy = relative["relative_velocity_px_per_second"]

        expected_tcpa = -(rx * vx + ry * vy) / (vx * vx + vy * vy)

        self.assertAlmostEqual(
            expected_tcpa,
            baseline["t_cpa_seconds"],
        )

    def test_unexpected_simulation_errors_are_not_hidden(self):
        for error_type in (ValueError, RuntimeError):
            with self.subTest(error_type=error_type.__name__):
                with patch(
                    "app.causal_diagnostics._simulate",
                    side_effect=error_type("Unexpected simulation error"),
                ):
                    with self.assertRaisesRegex(
                        error_type,
                        "Unexpected simulation error",
                    ):
                        calculate_episode_diagnostics(
                            self.make_snapshot()
                        )

    def test_unavailable_scenario_cpa_preserves_baseline(self):
        original_simulate = _simulate

        def simulate_without_scenario_cpa(*args, **kwargs):
            simulated = original_simulate(*args, **kwargs)
            simulated["scenario"]["cpa"] = None
            return simulated

        with patch(
            "app.causal_diagnostics._simulate",
            side_effect=simulate_without_scenario_cpa,
        ):
            result = calculate_episode_diagnostics(
                self.make_snapshot(),
                speed_reduction_percent=0.0,
                deceleration_px_s2=0.0,
                pedestrian_time_shift_seconds=0.0,
            )

        baseline = result["derived_factors"]["baseline_metrics"]

        self.assertIsNotNone(baseline["risk_score"])

        for scenario in result["counterfactual_scenarios"]:
            self.assertEqual(
                scenario["status"], "NOT_EVALUATED"
            )

            self.assertEqual(
                scenario["baseline_measurements"], baseline
            )

            self.assertIsNone(
                scenario["risk_score_difference"]
            )

            self.assertIn(
                "Counterfactual CPA",
                scenario["explanation"],
            )

    def test_unavailable_baseline_cpa_has_explicit_reason(self):
        with patch(
            "app.causal_diagnostics.calculate_cpa_metrics",
            return_value=None,
        ):
            result = calculate_episode_diagnostics(
                self.make_snapshot(),
                speed_reduction_percent=0.0,
                deceleration_px_s2=0.0,
                pedestrian_time_shift_seconds=0.0,
            )

        self.assertEqual(
            result["calculation_status"],
            "CPA_UNAVAILABLE",
        )

        baseline = result["derived_factors"]["baseline_metrics"]

        self.assertIsNone(baseline["risk_score"])

        self.assertEqual(
            len(result["counterfactual_scenarios"]),
            3,
        )

        for scenario in result["counterfactual_scenarios"]:
            self.assertEqual(
                scenario["status"],
                "NOT_EVALUATED",
            )

            self.assertIn(
                "Baseline CPA",
                scenario["explanation"],
            )

            self.assertEqual(
                scenario["baseline_measurements"],
                baseline,
            )

            self.assertIsNone(
                scenario["risk_score_difference"]
            )

    def test_invalid_risk_measurements_are_rejected(self):
        result = calculate_episode_diagnostics(self.make_snapshot())
        baseline = result["derived_factors"]["baseline_metrics"]

        for value in (
            -0.1, 1.1, float("nan"), float("inf"), True
        ):
            with self.subTest(value=value):
                invalid = dict(baseline)
                invalid["risk_score"] = value

                with self.assertRaises(ValueError):
                    _validate_measurements(invalid)

    def test_inconsistent_risk_category_is_rejected(self):
        result = calculate_episode_diagnostics(self.make_snapshot())
        baseline = dict(
            result["derived_factors"]["baseline_metrics"]
        )

        baseline["risk_score"] = 0.9
        baseline["risk_level"] = "LOW"

        with self.assertRaisesRegex(
            ValueError, "Risk category"
        ):
            _validate_measurements(baseline)

    def test_inconsistent_scenario_status_is_rejected(self):
        snapshot = self.make_snapshot()
        result = calculate_episode_diagnostics(snapshot)
        baseline = result["derived_factors"]["baseline_metrics"]

        with self.assertRaisesRegex(
            ValueError, "Scenario status"
        ):
            _scenario_record(
                "reduced_vehicle_speed",
                {},
                baseline,
                None,
                [],
                [],
                "Test scenario",
                snapshot["input_fingerprint"],
                "AVAILABLE",
            )

    def test_scenario_persistence_payload_matches_result(self):
        result = calculate_episode_diagnostics(self.make_snapshot())

        for scenario in result["counterfactual_scenarios"]:
            persisted = scenario["result_data"]

            for key in (
                "status",
                "baseline_measurements",
                "counterfactual_measurements",
                "metric_differences",
                "risk_score_difference",
                "explanation",
                "limitations",
            ):
                self.assertEqual(
                    scenario[key], persisted[key]
                )

            if scenario["status"] == "AVAILABLE":
                before = scenario["baseline_measurements"]["risk_score"]
                after = scenario["counterfactual_measurements"]["risk_score"]

                self.assertAlmostEqual(
                    scenario["risk_score_difference"],
                    after - before,
                )
            else:
                self.assertIsNone(
                    scenario["risk_score_difference"]
                )

    def test_unavailable_measurements_preserve_field_names(self):
        result = calculate_episode_diagnostics(self.make_snapshot())

        available = result["derived_factors"]["baseline_metrics"]

        unavailable = _measurement_pack(
            None, [], [], None
        )

        self.assertEqual(set(available), set(unavailable))

        self.assertTrue(
            all(value is None for value in unavailable.values())
        )

if __name__ == "__main__":
    unittest.main()
