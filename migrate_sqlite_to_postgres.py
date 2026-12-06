import json
import argparse
import sqlite3
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

import video_library
from video_library_postgres import _postgres_settings


def inventory_sqlite(source_path: Path) -> dict[str, int]:
    """Validate and count legacy SQLite records using a read-only connection."""
    if not source_path.is_file():
        raise FileNotFoundError(f"SQLite source database was not found: {source_path}")
    source = sqlite3.connect(
        f"file:{Path(source_path).resolve().as_posix()}?mode=ro", uri=True
    )
    source.row_factory = sqlite3.Row
    try:
        if source.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError("SQLite integrity check failed.")
        rows = source.execute("SELECT * FROM videos ORDER BY uploaded_at").fetchall()
        events_count = 0
        points_count = 0
        for row in rows:
            data = json.loads(row["analysis_json"]) if row["analysis_json"] else {}
            events = data.get("events", [])
            events_count += len(events)
            points_count += sum(
                len(event.get(path_key) or [])
                for event in events
                for path_key in ("pedestrian_path", "vehicle_path")
            )
        return {
            "videos": len(rows),
            "events": events_count,
            "trajectory_points": points_count,
        }
    finally:
        source.close()


def main():
    parser = argparse.ArgumentParser(
        description="Inventory legacy SQLite data, with optional separately approved migration."
    )
    parser.add_argument("--apply", action="store_true", help="copy data after an explicit confirmation")
    args = parser.parse_args()
    source_path = video_library.database_path()

    print("SOURCE:", source_path)
    inventory = inventory_sqlite(source_path)
    expected_videos = inventory["videos"]
    expected_events = inventory["events"]
    expected_points = inventory["trajectory_points"]
    print("Source videos:", expected_videos)
    print("Source events:", expected_events)
    print("Expected trajectory points:", expected_points)

    if not args.apply:
        print("DRY RUN ONLY. No PostgreSQL data was changed.")
        print("Review this inventory and obtain approval before using --apply.")
        return

    if input("Type MIGRATE to confirm copying these records into PostgreSQL: ").strip() != "MIGRATE":
        print("Migration cancelled. No PostgreSQL data was changed.")
        return

    source = sqlite3.connect(
        f"file:{Path(source_path).resolve().as_posix()}?mode=ro", uri=True
    )
    source.row_factory = sqlite3.Row
    source_rows = source.execute(
        "SELECT * FROM videos ORDER BY uploaded_at"
    ).fetchall()

    destination = psycopg.connect(**_postgres_settings())

    try:
        with destination.transaction():
            with destination.cursor() as cur:

                # Refuse to overwrite an existing migration.
                for table in (
                    "videos",
                    "analysis_runs",
                    "interaction_events",
                    "trajectory_data",
                    "alert_reviews",
                    "mqtt_delivery_log",
                    "app_settings",
                    "causal_results",
                    "counterfactual_results",
                    "tracked_objects",
                    "live_risk_observations",
                    "safety_alerts",
                    "causal_analysis_jobs",
                    "device_status",
                ):
                    cur.execute(f"SELECT COUNT(*) FROM {table}")
                    count = cur.fetchone()[0]

                    if count != 0:
                        raise RuntimeError(
                            f"Destination table {table} is not empty. "
                            "Migration stopped safely."
                        )

                migrated_events = 0
                migrated_points = 0

                for row in source_rows:
                    data = (
                        json.loads(row["analysis_json"])
                        if row["analysis_json"]
                        else {}
                    )

                    uploaded_at = row["uploaded_at"]
                    processed_at = row["processed_at"] or uploaded_at

                    # 1. Video metadata
                    cur.execute(
                        """
                        INSERT INTO videos (
                            video_id,
                            original_name,
                            stored_filename,
                            size_bytes,
                            uploaded_at
                        )
                        VALUES (%s, %s, %s, %s, %s)
                        """,
                        (
                            row["video_id"],
                            row["original_name"],
                            row["stored_filename"],
                            row["size_bytes"],
                            uploaded_at,
                        ),
                    )

                    # 2. Complete analysis run
                    cur.execute(
                        """
                        INSERT INTO analysis_runs (
                            video_id,
                            analysis_version,
                            model_name,
                            video_codec,
                            processed_filename,
                            frames_processed,
                            pedestrian_tracks,
                            vehicle_tracks,
                            pedestrian_detections,
                            vehicle_detections,
                            video_width,
                            video_height,
                            analysis_data,
                            created_at
                        )
                        VALUES (
                            %s, %s, %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, %s, %s, %s
                        )
                        RETURNING analysis_id
                        """,
                        (
                            row["video_id"],
                            data.get("analysis_version", 1),
                            data.get("model_name") or row["model_name"],
                            data.get("video_codec"),
                            data.get("processed_filename") or row["processed_filename"],
                            data.get("frames_processed") or row["frames_processed"],
                            data.get("pedestrian_tracks") or row["pedestrian_tracks"],
                            data.get("vehicle_tracks") or row["vehicle_tracks"],
                            data.get("pedestrian_detections") or row["pedestrian_detections"],
                            data.get("vehicle_detections") or row["vehicle_detections"],
                            data.get("video_width"),
                            data.get("video_height"),
                            Jsonb(data) if data else None,
                            processed_at,
                        ),
                    )

                    analysis_id = cur.fetchone()[0]

                    # 3. Interaction events and their trajectories
                    for event in data.get("events", []):

                        cur.execute(
                            """
                            INSERT INTO interaction_events (
                                analysis_id, event_id, interaction,
                                pedestrian_track_id, vehicle_track_id,
                                event_time, time_seconds,
                                distance, distance_unit, relative_motion,
                                ttc, t_cpa, d_cpa, closing_rate, pet,
                                conflict_zone,
                                pedestrian_speed, vehicle_speed,
                                speed_unit, relative_speed,
                                risk_time_component, risk_distance_component,
                                risk_score, risk_level,
                                location, calibrated,
                                shared_observation_duration_s,
                                trajectory_coverage_warning,
                                event_data
                            )
                            VALUES (
                                %s, %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, %s, %s, %s,
                                %s, %s, %s
                            )
                            RETURNING interaction_id
                            """,
                            (
                                analysis_id,
                                event["event_id"],
                                event.get("interaction"),
                                event.get("pedestrian_track_id"),
                                event.get("vehicle_track_id"),
                                event.get("time"),
                                event.get("time_seconds"),
                                event.get("distance"),
                                event.get("distance_unit"),
                                event.get("relative_motion"),
                                event.get("ttc"),
                                event.get("t_cpa"),
                                event.get("d_cpa"),
                                event.get("closing_rate"),
                                event.get("pet"),
                                Jsonb(event["conflict_zone"])
                                if event.get("conflict_zone") is not None else None,
                                event.get("pedestrian_speed"),
                                event.get("vehicle_speed"),
                                event.get("speed_unit"),
                                event.get("relative_speed"),
                                event.get("risk_time_component"),
                                event.get("risk_distance_component"),
                                event.get("risk_score"),
                                event.get("risk_level"),
                                event.get("location"),
                                event.get("calibrated"),
                                event.get("shared_observation_duration_s"),
                                event.get("trajectory_coverage_warning"),
                                Jsonb(event),
                            ),
                        )

                        interaction_id = cur.fetchone()[0]
                        migrated_events += 1

                        # 4. Store timestamped trajectory coordinates
                        for road_user, path_key in (
                            ("PEDESTRIAN", "pedestrian_path"),
                            ("VEHICLE", "vehicle_path"),
                        ):
                            path = event.get(path_key) or []

                            for point_index, point in enumerate(path):
                                if len(point) != 3:
                                    raise ValueError(
                                        f"Invalid trajectory point: {point}"
                                    )

                                cur.execute(
                                    """
                                    INSERT INTO trajectory_data (
                                        interaction_id,
                                        road_user_type,
                                        point_index,
                                        timestamp_seconds,
                                        x_coordinate,
                                        y_coordinate
                                    )
                                    VALUES (%s, %s, %s, %s, %s, %s)
                                    """,
                                    (
                                        interaction_id,
                                        road_user,
                                        point_index,
                                        float(point[0]),
                                        float(point[1]),
                                        float(point[2]),
                                    ),
                                )
                                migrated_points += 1

                # 5. Existing alert reviews
                for review in source.execute(
                    "SELECT * FROM alert_reviews"
                ).fetchall():
                    cur.execute(
                        """
                        INSERT INTO alert_reviews
                        (video_id, event_id, status, updated_at)
                        VALUES (%s, %s, %s, %s)
                        """,
                        (
                            review["video_id"],
                            review["event_id"],
                            review["status"],
                            review["updated_at"],
                        ),
                    )

                # 6. Existing MQTT delivery records
                for delivery in source.execute(
                    "SELECT * FROM mqtt_delivery_log"
                ).fetchall():
                    cur.execute(
                        """
                        INSERT INTO mqtt_delivery_log (
                            video_id, event_id, risk_level,
                            delivery_status, published_at, updated_at
                        )
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            delivery["video_id"],
                            delivery["event_id"],
                            delivery["risk_level"],
                            delivery["delivery_status"],
                            delivery["published_at"],
                            delivery["updated_at"],
                        ),
                    )

                # 7. Existing application settings
                for setting in source.execute(
                    "SELECT * FROM app_settings"
                ).fetchall():
                    cur.execute(
                        """
                        INSERT INTO app_settings
                        (setting_key, setting_json, updated_at)
                        VALUES (%s, %s, %s)
                        """,
                        (
                            setting["setting_key"],
                            Jsonb(json.loads(setting["setting_json"])),
                            setting["updated_at"],
                        ),
                    )

                # 8. Verify before transaction commits
                checks = {
                    "videos": expected_videos,
                    "analysis_runs": expected_videos,
                    "interaction_events": expected_events,
                    "trajectory_data": expected_points,
                }

                print("\nMIGRATION VERIFICATION:")

                for table, expected in checks.items():
                    cur.execute(f"SELECT COUNT(*) FROM {table}")
                    actual = cur.fetchone()[0]

                    print(f"{table}: {actual} / {expected}")

                    if actual != expected:
                        raise RuntimeError(
                            f"Count mismatch in {table}. "
                            "Migration will roll back."
                        )

                if migrated_events != expected_events:
                    raise RuntimeError("Event migration count mismatch.")

                if migrated_points != expected_points:
                    raise RuntimeError("Trajectory migration count mismatch.")

        print("\nMIGRATION SUCCESSFUL")
        print("Videos:", expected_videos)
        print("Events:", migrated_events)
        print("Trajectory points:", migrated_points)
        print("Original SQLite database was not modified.")

    finally:
        destination.close()
        source.close()


if __name__ == "__main__":
    main()
