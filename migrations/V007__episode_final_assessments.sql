CREATE TABLE episode_final_assessments (
    assessment_id BIGSERIAL PRIMARY KEY,
    interaction_id TEXT NOT NULL,
    episode_id TEXT NOT NULL,
    analysis_id BIGINT REFERENCES analysis_runs(analysis_id) ON DELETE SET NULL,
    session_id UUID NOT NULL REFERENCES video_analysis_sessions(session_id) ON DELETE CASCADE,
    assessment_version TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN (
        'QUALIFIED', 'NOT_QUALIFIED', 'ROLE_CONFLICT',
        'INSUFFICIENT_DATA', 'OUTSIDE_EPISODE_BOUNDS'
    )),
    role_provenance JSONB NOT NULL CHECK (jsonb_typeof(role_provenance) = 'object'),
    metrics JSONB NOT NULL CHECK (jsonb_typeof(metrics) = 'object'),
    explanation JSONB NOT NULL CHECK (jsonb_typeof(explanation) = 'object'),
    start_frame INTEGER NOT NULL CHECK (start_frame >= 0),
    end_frame INTEGER NOT NULL CHECK (end_frame >= start_frame),
    closest_frame INTEGER CHECK (closest_frame IS NULL OR closest_frame >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (episode_id, session_id, assessment_version),
    FOREIGN KEY (episode_id, interaction_id)
        REFERENCES near_miss_episodes(episode_id, interaction_id) ON DELETE CASCADE,
    FOREIGN KEY (session_id, episode_id)
        REFERENCES video_analysis_session_episodes(session_id, episode_id) ON DELETE CASCADE
);

CREATE INDEX idx_episode_final_assessments_episode
    ON episode_final_assessments(episode_id, created_at DESC);
CREATE INDEX idx_episode_final_assessments_session
    ON episode_final_assessments(session_id, status);
CREATE UNIQUE INDEX uq_episode_final_assessment_analysis_version
    ON episode_final_assessments(episode_id, analysis_id, assessment_version)
    WHERE analysis_id IS NOT NULL;
