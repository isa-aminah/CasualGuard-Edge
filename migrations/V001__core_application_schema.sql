CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    original_name TEXT NOT NULL,
    stored_filename TEXT NOT NULL UNIQUE,
    size_bytes BIGINT NOT NULL CHECK (size_bytes > 0),
    uploaded_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS analysis_runs (
    analysis_id BIGSERIAL PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    analysis_version INTEGER NOT NULL DEFAULT 1,
    model_name TEXT NOT NULL,
    video_codec TEXT,
    processed_filename TEXT NOT NULL,
    frames_processed INTEGER NOT NULL DEFAULT 0 CHECK (frames_processed >= 0),
    pedestrian_tracks INTEGER NOT NULL DEFAULT 0 CHECK (pedestrian_tracks >= 0),
    vehicle_tracks INTEGER NOT NULL DEFAULT 0 CHECK (vehicle_tracks >= 0),
    pedestrian_detections INTEGER NOT NULL DEFAULT 0 CHECK (pedestrian_detections >= 0),
    vehicle_detections INTEGER NOT NULL DEFAULT 0 CHECK (vehicle_detections >= 0),
    video_width INTEGER,
    video_height INTEGER,
    analysis_data JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS interaction_events (
    interaction_id BIGSERIAL PRIMARY KEY,
    analysis_id BIGINT NOT NULL REFERENCES analysis_runs(analysis_id) ON DELETE CASCADE,
    event_id TEXT NOT NULL,
    interaction TEXT,
    pedestrian_track_id INTEGER,
    vehicle_track_id INTEGER,
    event_time TEXT,
    time_seconds DOUBLE PRECISION,
    distance DOUBLE PRECISION,
    distance_unit TEXT NOT NULL DEFAULT 'px',
    relative_motion TEXT,
    ttc DOUBLE PRECISION,
    t_cpa DOUBLE PRECISION,
    d_cpa DOUBLE PRECISION,
    closing_rate DOUBLE PRECISION,
    pet DOUBLE PRECISION,
    conflict_zone JSONB,
    pedestrian_speed DOUBLE PRECISION,
    vehicle_speed DOUBLE PRECISION,
    speed_unit TEXT NOT NULL DEFAULT 'px/s',
    relative_speed DOUBLE PRECISION,
    risk_time_component DOUBLE PRECISION,
    risk_distance_component DOUBLE PRECISION,
    risk_score DOUBLE PRECISION,
    risk_level TEXT,
    location TEXT,
    calibrated BOOLEAN NOT NULL DEFAULT FALSE,
    shared_observation_duration_s DOUBLE PRECISION,
    trajectory_coverage_warning BOOLEAN,
    event_data JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (analysis_id, event_id)
);

CREATE TABLE IF NOT EXISTS tracked_objects (
    track_summary_id BIGSERIAL PRIMARY KEY,
    analysis_id BIGINT NOT NULL REFERENCES analysis_runs(analysis_id) ON DELETE CASCADE,
    track_id BIGINT NOT NULL,
    road_user_type TEXT NOT NULL CHECK (road_user_type IN ('PEDESTRIAN', 'VEHICLE', 'UNCERTAIN')),
    classification_method TEXT,
    classification_probability DOUBLE PRECISION,
    summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (analysis_id, track_id)
);

CREATE TABLE IF NOT EXISTS trajectory_data (
    trajectory_point_id BIGSERIAL PRIMARY KEY,
    interaction_id BIGINT NOT NULL REFERENCES interaction_events(interaction_id) ON DELETE CASCADE,
    road_user_type TEXT NOT NULL CHECK (road_user_type IN ('PEDESTRIAN', 'VEHICLE')),
    point_index INTEGER NOT NULL CHECK (point_index >= 0),
    timestamp_seconds DOUBLE PRECISION NOT NULL,
    x_coordinate DOUBLE PRECISION NOT NULL,
    y_coordinate DOUBLE PRECISION NOT NULL,
    UNIQUE (interaction_id, road_user_type, point_index)
);

CREATE TABLE IF NOT EXISTS live_risk_observations (
    observation_id BIGSERIAL PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    interaction_key TEXT NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    video_time_seconds DOUBLE PRECISION NOT NULL,
    risk_score DOUBLE PRECISION NOT NULL CHECK (risk_score BETWEEN 0 AND 1),
    risk_level TEXT NOT NULL CHECK (risk_level IN ('LOW', 'MEDIUM', 'HIGH')),
    metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (video_id, interaction_key, video_time_seconds)
);

CREATE TABLE IF NOT EXISTS safety_alerts (
    alert_id BIGSERIAL PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    interaction_key TEXT NOT NULL,
    risk_level TEXT NOT NULL CHECK (risk_level IN ('LOW', 'MEDIUM', 'HIGH')),
    risk_score DOUBLE PRECISION NOT NULL CHECK (risk_score BETWEEN 0 AND 1),
    alert_status TEXT NOT NULL DEFAULT 'NEW',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (video_id, interaction_key)
);

CREATE TABLE IF NOT EXISTS mqtt_delivery_log (
    delivery_id BIGSERIAL PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    event_id TEXT NOT NULL,
    risk_level TEXT NOT NULL CHECK (risk_level IN ('MEDIUM', 'HIGH')),
    delivery_status TEXT NOT NULL CHECK (delivery_status IN ('PENDING', 'PUBLISHED', 'FAILED')),
    published_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (video_id, event_id)
);

CREATE TABLE IF NOT EXISTS causal_analysis_jobs (
    job_id BIGSERIAL PRIMARY KEY,
    interaction_id BIGINT NOT NULL REFERENCES interaction_events(interaction_id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'QUEUED' CHECK (status IN ('QUEUED', 'RUNNING', 'COMPLETE', 'FAILED')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    UNIQUE (interaction_id)
);

CREATE TABLE IF NOT EXISTS causal_results (
    causal_result_id BIGSERIAL PRIMARY KEY,
    interaction_id BIGINT NOT NULL REFERENCES interaction_events(interaction_id) ON DELETE CASCADE,
    model_version TEXT NOT NULL,
    causal_graph JSONB,
    input_variables JSONB,
    causal_effects JSONB,
    result_data JSONB,
    processing_status TEXT NOT NULL DEFAULT 'PENDING',
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS counterfactual_results (
    counterfactual_id BIGSERIAL PRIMARY KEY,
    interaction_id BIGINT NOT NULL REFERENCES interaction_events(interaction_id) ON DELETE CASCADE,
    causal_result_id BIGINT REFERENCES causal_results(causal_result_id) ON DELETE SET NULL,
    scenario_name TEXT NOT NULL,
    intervention JSONB NOT NULL DEFAULT '{}'::jsonb,
    baseline_metrics JSONB,
    counterfactual_metrics JSONB,
    risk_change DOUBLE PRECISION,
    processing_status TEXT NOT NULL DEFAULT 'PENDING',
    result_data JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS device_status (
    device_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL CHECK (mode IN ('SIMULATION', 'PHYSICAL')),
    status TEXT NOT NULL CHECK (status IN ('ONLINE', 'OFFLINE', 'UNKNOWN')),
    last_heartbeat_at TIMESTAMPTZ,
    status_data JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS alert_reviews (
    video_id TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    event_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('New', 'Acknowledged', 'Resolved')),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (video_id, event_id)
);

CREATE TABLE IF NOT EXISTS app_settings (
    setting_key TEXT PRIMARY KEY,
    setting_json JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_analysis_runs_video_created
    ON analysis_runs(video_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_interaction_events_analysis_time
    ON interaction_events(analysis_id, time_seconds);
CREATE INDEX IF NOT EXISTS idx_interaction_events_risk
    ON interaction_events(risk_level, risk_score DESC);
CREATE INDEX IF NOT EXISTS idx_trajectory_interaction_time
    ON trajectory_data(interaction_id, timestamp_seconds);
CREATE INDEX IF NOT EXISTS idx_live_risk_video_time
    ON live_risk_observations(video_id, video_time_seconds);
CREATE INDEX IF NOT EXISTS idx_safety_alerts_video_created
    ON safety_alerts(video_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_mqtt_delivery_status_updated
    ON mqtt_delivery_log(delivery_status, updated_at);
CREATE INDEX IF NOT EXISTS idx_causal_jobs_status_created
    ON causal_analysis_jobs(status, created_at);
CREATE INDEX IF NOT EXISTS idx_causal_results_interaction_created
    ON causal_results(interaction_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_counterfactual_interaction_created
    ON counterfactual_results(interaction_id, created_at DESC);
