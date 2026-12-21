
-- Allow each MQTT alert to have its own unique event ID.
-- Preserve the episode ID as a separate relationship.

ALTER TABLE mqtt_delivery_log
    DROP CONSTRAINT IF EXISTS ck_mqtt_event_id_matches_episode;
