CREATE TABLE IF NOT EXISTS near_miss_episodes (
    episode_id TEXT PRIMARY KEY,
    interaction_id TEXT NOT NULL REFERENCES interaction_identities(interaction_id) ON DELETE CASCADE,
    video_id TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    start_frame INTEGER NOT NULL CHECK (start_frame >= 0),
    start_time_seconds DOUBLE PRECISION NOT NULL CHECK (start_time_seconds >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (interaction_id, start_frame),
    UNIQUE (episode_id, interaction_id)
);

ALTER TABLE live_risk_observations ADD COLUMN IF NOT EXISTS episode_id TEXT;
ALTER TABLE safety_alerts ADD COLUMN IF NOT EXISTS episode_id TEXT;
ALTER TABLE mqtt_delivery_log
    ADD COLUMN IF NOT EXISTS episode_id TEXT,
    ADD COLUMN IF NOT EXISTS broker_acknowledged_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS device_acknowledged_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS attempt_count INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS last_error TEXT;

ALTER TABLE safety_alerts
    DROP CONSTRAINT IF EXISTS safety_alerts_video_id_interaction_key_key;

ALTER TABLE live_risk_observations
    ADD CONSTRAINT fk_live_observation_episode_pair
    FOREIGN KEY (episode_id, interaction_id)
    REFERENCES near_miss_episodes(episode_id, interaction_id) ON DELETE CASCADE;
ALTER TABLE safety_alerts
    ADD CONSTRAINT fk_safety_alert_episode_pair
    FOREIGN KEY (episode_id, interaction_id)
    REFERENCES near_miss_episodes(episode_id, interaction_id) ON DELETE CASCADE;
ALTER TABLE mqtt_delivery_log
    ADD CONSTRAINT fk_mqtt_delivery_episode_pair
    FOREIGN KEY (episode_id, interaction_id)
    REFERENCES near_miss_episodes(episode_id, interaction_id) ON DELETE CASCADE;

ALTER TABLE live_risk_observations
    ADD CONSTRAINT ck_live_observation_episode_pair
    CHECK (episode_id IS NULL OR interaction_id IS NOT NULL);
ALTER TABLE safety_alerts
    ADD CONSTRAINT ck_safety_alert_episode_pair
    CHECK (episode_id IS NULL OR interaction_id IS NOT NULL);
ALTER TABLE mqtt_delivery_log
    ADD CONSTRAINT ck_mqtt_delivery_episode_pair
    CHECK (episode_id IS NULL OR interaction_id IS NOT NULL);
ALTER TABLE mqtt_delivery_log
    ADD CONSTRAINT ck_mqtt_event_id_matches_episode
    CHECK (episode_id IS NULL OR event_id = episode_id);
ALTER TABLE mqtt_delivery_log
    ADD CONSTRAINT ck_mqtt_attempt_count_nonnegative
    CHECK (attempt_count >= 0);

CREATE UNIQUE INDEX IF NOT EXISTS uq_safety_alert_video_episode
    ON safety_alerts(video_id, episode_id)
    WHERE episode_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_near_miss_episode_interaction
    ON near_miss_episodes(interaction_id, start_time_seconds);
