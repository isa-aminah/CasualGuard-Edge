CREATE TABLE IF NOT EXISTS interaction_identities (
    interaction_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    pedestrian_track_id INTEGER NOT NULL,
    vehicle_track_id INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (video_id, pedestrian_track_id, vehicle_track_id)
);

ALTER TABLE live_risk_observations
    ADD COLUMN IF NOT EXISTS interaction_id TEXT,
    ADD COLUMN IF NOT EXISTS frame_number INTEGER,
    ADD COLUMN IF NOT EXISTS snapshot_filename TEXT;
ALTER TABLE safety_alerts ADD COLUMN IF NOT EXISTS interaction_id TEXT;
ALTER TABLE mqtt_delivery_log ADD COLUMN IF NOT EXISTS interaction_id TEXT;
ALTER TABLE interaction_events ADD COLUMN IF NOT EXISTS stable_interaction_id TEXT;
ALTER TABLE causal_analysis_jobs ADD COLUMN IF NOT EXISTS stable_interaction_id TEXT;

ALTER TABLE live_risk_observations ADD CONSTRAINT fk_live_observation_interaction
    FOREIGN KEY (interaction_id) REFERENCES interaction_identities(interaction_id) ON DELETE CASCADE;
ALTER TABLE safety_alerts ADD CONSTRAINT fk_safety_alert_interaction
    FOREIGN KEY (interaction_id) REFERENCES interaction_identities(interaction_id) ON DELETE CASCADE;
ALTER TABLE mqtt_delivery_log ADD CONSTRAINT fk_mqtt_interaction
    FOREIGN KEY (interaction_id) REFERENCES interaction_identities(interaction_id) ON DELETE CASCADE;
ALTER TABLE interaction_events ADD CONSTRAINT fk_event_stable_interaction
    FOREIGN KEY (stable_interaction_id) REFERENCES interaction_identities(interaction_id) ON DELETE SET NULL;
ALTER TABLE causal_analysis_jobs ADD CONSTRAINT fk_causal_job_stable_interaction
    FOREIGN KEY (stable_interaction_id) REFERENCES interaction_identities(interaction_id) ON DELETE SET NULL;

CREATE UNIQUE INDEX IF NOT EXISTS uq_live_observation_interaction_frame
    ON live_risk_observations(interaction_id, frame_number)
    WHERE interaction_id IS NOT NULL AND frame_number IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_interaction_identity_video
    ON interaction_identities(video_id);
