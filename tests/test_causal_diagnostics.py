from __future__ import annotations

import json
import unittest

from app.braking import braking_displacement
from app.causal_diagnostics import (
    MODEL_VERSION,
    ZERO_INTERVENTION_TOLERANCE,
    _braking_paths,
    calculate_episode_diagnostics,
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
        _, braked = _braking_paths(pedestrian, vehicle, .5, 1.0)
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


if __name__ == "__main__":
    unittest.main()
