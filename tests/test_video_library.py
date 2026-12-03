import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from concurrent.futures import ThreadPoolExecutor
from video_library import claim_mqtt_delivery

from video_library import (
    VideoLibraryError,
    delete_video,
    get_video,
    get_alert_reviews,
    get_mqtt_delivery,
    record_mqtt_delivery,
    save_video,
    set_alert_status,
    videos_directory,
)


class VideoLibraryDeletionTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.environment = patch.dict(
            os.environ,
            {"CAUSALGUARD_DATA_DIR": self.temporary_directory.name},
        )
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.temporary_directory.cleanup()

    def test_deleting_video_removes_library_record_and_all_video_files(self):
        video = save_video(b"original clip bytes", "crossing.mp4")
        processed_path = videos_directory() / f"{video['video_id']}_tracked.mp4"
        processed_path.write_bytes(b"annotated clip bytes")

        from video_library import record_analysis

        record_analysis(
            video["video_id"],
            {
                "processed_filename": processed_path.name,
                "model_name": "test-model",
                "frames_processed": 1,
                "pedestrian_tracks": 1,
                "vehicle_tracks": 1,
                "pedestrian_detections": 1,
                "vehicle_detections": 1,
            },
        )

        delete_video(video["video_id"])

        self.assertIsNone(get_video(video["video_id"]))
        self.assertFalse((videos_directory() / video["stored_filename"]).exists())
        self.assertFalse(processed_path.exists())
        self.assertEqual(list(Path(videos_directory()).iterdir()), [])

    def test_deleting_unknown_video_reports_a_library_error(self):
        with self.assertRaisesRegex(VideoLibraryError, "no longer in the saved library"):
            delete_video("a" * 64)

    def test_invalid_ids_are_rejected_without_touching_storage(self):
        with self.assertRaisesRegex(VideoLibraryError, "ID is invalid"):
            delete_video("..")

        self.assertFalse(Path(videos_directory()).exists())

    def test_deleting_video_also_removes_its_persisted_alert_review_status(self):
        video = save_video(b"clip with alert", "alert.mp4")
        set_alert_status(video["video_id"], "EV-001", "Acknowledged")

        delete_video(video["video_id"])

        self.assertNotIn((video["video_id"], "EV-001"), get_alert_reviews())

    def test_reanalysis_clears_review_status_for_recomputed_event_ids(self):
        video = save_video(b"clip that is reanalyzed", "reanalyzed.mp4")
        from video_library import record_analysis

        result = {
            "processed_filename": f"{video['video_id']}_tracked.mp4",
            "model_name": "test-model",
            "frames_processed": 1,
            "pedestrian_tracks": 1,
            "vehicle_tracks": 1,
            "pedestrian_detections": 1,
            "vehicle_detections": 1,
        }
        record_analysis(video["video_id"], result)
        set_alert_status(video["video_id"], "EV-001", "Acknowledged")
        record_analysis(video["video_id"], result)

        self.assertNotIn((video["video_id"], "EV-001"), get_alert_reviews())


class MQTTDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.environment = patch.dict(
            os.environ,
            {"CAUSALGUARD_DATA_DIR": self.temporary_directory.name},
        )
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.temporary_directory.cleanup()

    def test_record_and_retrieve_published_delivery(self):
        record = record_mqtt_delivery(
            "video-001", "EV-001", "HIGH", "PUBLISHED"
        )

        self.assertEqual(record["delivery_status"], "PUBLISHED")
        self.assertEqual(record["risk_level"], "HIGH")
        self.assertIsNotNone(record["published_at"])

        retrieved = get_mqtt_delivery("video-001", "EV-001")
        self.assertEqual(retrieved, record)

    def test_same_event_record_is_updated_not_duplicated(self):
        record_mqtt_delivery(
            "video-001", "EV-001", "HIGH", "FAILED"
        )
        updated = record_mqtt_delivery(
            "video-001", "EV-001", "HIGH", "PUBLISHED"
        )

        self.assertEqual(updated["delivery_status"], "PUBLISHED")

    def test_same_event_id_in_different_videos_is_separate(self):
        record_mqtt_delivery(
            "video-001", "EV-001", "HIGH", "PUBLISHED"
        )
        record_mqtt_delivery(
            "video-002", "EV-001", "MEDIUM", "FAILED"
        )

        first = get_mqtt_delivery("video-001", "EV-001")
        second = get_mqtt_delivery("video-002", "EV-001")

        self.assertEqual(first["delivery_status"], "PUBLISHED")
        self.assertEqual(second["delivery_status"], "FAILED")

    def test_invalid_delivery_status_is_rejected(self):
        from video_library import VideoLibraryError

        with self.assertRaises(VideoLibraryError):
            record_mqtt_delivery(
                "video-001", "EV-001", "HIGH", "UNKNOWN"
            )

    def test_unknown_delivery_returns_none(self):
        self.assertIsNone(
            get_mqtt_delivery("video-001", "EV-001")
        )


class MQTTDeliveryClaimTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.environment = patch.dict(
            os.environ,
            {"CAUSALGUARD_DATA_DIR": self.temporary_directory.name},
        )
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.temporary_directory.cleanup()

    def test_first_claim_succeeds(self):
        result = claim_mqtt_delivery(
            "video-001", "EV-001", "HIGH"
        )
        self.assertTrue(result)

    def test_second_claim_for_pending_event_is_rejected(self):
        claim_mqtt_delivery("video-001", "EV-001", "HIGH")

        result = claim_mqtt_delivery(
            "video-001", "EV-001", "HIGH"
        )
        self.assertFalse(result)

    def test_published_event_cannot_be_claimed_again(self):
        record_mqtt_delivery(
            "video-001", "EV-001", "HIGH", "PUBLISHED"
        )

        result = claim_mqtt_delivery(
            "video-001", "EV-001", "HIGH"
        )
        self.assertFalse(result)

    def test_failed_event_can_be_claimed_again(self):
        record_mqtt_delivery(
            "video-001", "EV-001", "HIGH", "FAILED"
        )

        result = claim_mqtt_delivery(
            "video-001", "EV-001", "HIGH"
        )
        self.assertTrue(result)

    def test_only_one_simultaneous_claim_succeeds(self):
        def attempt_claim():
            return claim_mqtt_delivery(
                "video-001", "EV-001", "HIGH"
            )

        with ThreadPoolExecutor(max_workers=5) as executor:
            results = list(executor.map(
                lambda _: attempt_claim(),
                range(5),
            ))

        self.assertEqual(results.count(True), 1)
        self.assertEqual(results.count(False), 4)


if __name__ == "__main__":
    unittest.main()
