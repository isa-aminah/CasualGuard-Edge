CREATE TABLE IF NOT EXISTS video_analysis_sessions (
    session_id UUID PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    status TEXT NOT NULL CHECK (status IN ('RUNNING', 'COMPLETED', 'INTERRUPTED')),
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_heartbeat_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_frame INTEGER CHECK (last_frame IS NULL OR last_frame >= 0),
    last_time_seconds DOUBLE PRECISION CHECK (
        last_time_seconds IS NULL OR last_time_seconds >= 0
    ),
    finished_at TIMESTAMPTZ,
    failure_code TEXT
);

ALTER TABLE near_miss_episodes
    ADD COLUMN IF NOT EXISTS end_frame INTEGER,
    ADD COLUMN IF NOT EXISTS end_time_seconds DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS close_reason TEXT,
    ADD COLUMN IF NOT EXISTS completion_state TEXT;

ALTER TABLE near_miss_episodes
    ADD CONSTRAINT ck_episode_end_frame_after_start
        CHECK (end_frame IS NULL OR end_frame >= start_frame),
    ADD CONSTRAINT ck_episode_end_time_after_start
        CHECK (end_time_seconds IS NULL OR end_time_seconds >= start_time_seconds),
    ADD CONSTRAINT ck_episode_close_reason
        CHECK (close_reason IS NULL OR close_reason IN (
            'SEPARATION', 'PARTICIPANT_MISSING', 'VIDEO_END', 'INTERRUPTED'
        )),
    ADD CONSTRAINT ck_episode_completion_state
        CHECK (completion_state IS NULL OR completion_state IN (
            'OPEN', 'COMPLETE', 'INCOMPLETE'
        ));

CREATE TABLE IF NOT EXISTS video_analysis_session_episodes (
    session_id UUID NOT NULL REFERENCES video_analysis_sessions(session_id) ON DELETE CASCADE,
    episode_id TEXT NOT NULL,
    interaction_id TEXT NOT NULL,
    start_frame INTEGER NOT NULL CHECK (start_frame >= 0),
    start_time_seconds DOUBLE PRECISION NOT NULL CHECK (start_time_seconds >= 0),
    end_frame INTEGER,
    end_time_seconds DOUBLE PRECISION,
    close_reason TEXT CHECK (close_reason IS NULL OR close_reason IN (
        'SEPARATION', 'PARTICIPANT_MISSING', 'VIDEO_END', 'INTERRUPTED'
    )),
    completion_state TEXT NOT NULL CHECK (completion_state IN (
        'OPEN', 'COMPLETE', 'INCOMPLETE'
    )),
    incomplete_reason TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (session_id, episode_id),
    FOREIGN KEY (episode_id, interaction_id)
        REFERENCES near_miss_episodes(episode_id, interaction_id) ON DELETE CASCADE,
    CHECK (end_frame IS NULL OR end_frame >= start_frame),
    CHECK (end_time_seconds IS NULL OR end_time_seconds >= start_time_seconds)
);

CREATE INDEX IF NOT EXISTS idx_analysis_sessions_status_heartbeat
    ON video_analysis_sessions(status, last_heartbeat_at);
CREATE INDEX IF NOT EXISTS idx_session_episodes_episode
    ON video_analysis_session_episodes(episode_id, completion_state);

CREATE TABLE IF NOT EXISTS episode_trajectory_snapshots (
    snapshot_id BIGSERIAL PRIMARY KEY,
    session_id UUID NOT NULL,
    episode_id TEXT NOT NULL,
    interaction_id TEXT NOT NULL,
    video_id TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    input_fingerprint TEXT NOT NULL CHECK (input_fingerprint ~ '^[0-9a-f]{64}$'),
    source_analysis_version INTEGER NOT NULL CHECK (source_analysis_version > 0),
    source_model TEXT NOT NULL,
    context_start_frame INTEGER NOT NULL CHECK (context_start_frame >= 0),
    context_start_time_seconds DOUBLE PRECISION NOT NULL CHECK (
        context_start_time_seconds >= 0
    ),
    start_frame INTEGER NOT NULL CHECK (start_frame >= 0),
    start_time_seconds DOUBLE PRECISION NOT NULL CHECK (start_time_seconds >= 0),
    end_frame INTEGER NOT NULL CHECK (end_frame >= start_frame),
    end_time_seconds DOUBLE PRECISION NOT NULL CHECK (
        end_time_seconds >= start_time_seconds
    ),
    close_reason TEXT NOT NULL CHECK (close_reason IN (
        'SEPARATION', 'PARTICIPANT_MISSING', 'VIDEO_END'
    )),
    units JSONB NOT NULL CHECK (jsonb_typeof(units) = 'object'),
    track_data JSONB NOT NULL CHECK (jsonb_typeof(track_data) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (episode_id, input_fingerprint),
    FOREIGN KEY (session_id, episode_id)
        REFERENCES video_analysis_session_episodes(session_id, episode_id) ON DELETE CASCADE,
    FOREIGN KEY (episode_id, interaction_id)
        REFERENCES near_miss_episodes(episode_id, interaction_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_episode_snapshots_video_episode
    ON episode_trajectory_snapshots(video_id, episode_id, created_at DESC);
