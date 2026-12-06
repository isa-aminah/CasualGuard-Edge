ALTER TABLE episode_trajectory_snapshots
    ADD CONSTRAINT uq_episode_snapshot_id_fingerprint
    UNIQUE (snapshot_id, input_fingerprint);

CREATE TABLE causal_diagnostic_jobs (
    job_id BIGSERIAL PRIMARY KEY,
    snapshot_id BIGINT NOT NULL,
    input_fingerprint TEXT NOT NULL,
    diagnostic_version TEXT NOT NULL,
    model_version TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'QUEUED'
        CHECK (status IN ('QUEUED', 'RUNNING', 'COMPLETE', 'FAILED')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    max_attempts INTEGER NOT NULL DEFAULT 3 CHECK (max_attempts > 0),
    available_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    worker_id TEXT,
    lease_expires_at TIMESTAMPTZ,
    heartbeat_at TIMESTAMPTZ,
    fencing_token BIGINT NOT NULL DEFAULT 0 CHECK (fencing_token >= 0),
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (attempts <= max_attempts),
    CHECK (
        (status = 'RUNNING' AND worker_id IS NOT NULL AND lease_expires_at IS NOT NULL)
        OR status <> 'RUNNING'
    ),
    UNIQUE (snapshot_id, diagnostic_version, model_version),
    UNIQUE (job_id, input_fingerprint, diagnostic_version, model_version),
    FOREIGN KEY (snapshot_id, input_fingerprint)
        REFERENCES episode_trajectory_snapshots(snapshot_id, input_fingerprint)
        ON DELETE CASCADE
);

CREATE INDEX idx_causal_diagnostic_jobs_claim
    ON causal_diagnostic_jobs(status, available_at, lease_expires_at, created_at);
CREATE INDEX idx_causal_diagnostic_jobs_snapshot
    ON causal_diagnostic_jobs(snapshot_id, diagnostic_version, model_version);

CREATE TABLE causal_diagnostic_results (
    causal_result_id BIGSERIAL PRIMARY KEY,
    job_id BIGINT NOT NULL UNIQUE,
    input_fingerprint TEXT NOT NULL,
    diagnostic_version TEXT NOT NULL,
    model_version TEXT NOT NULL,
    causal_graph JSONB,
    input_variables JSONB,
    causal_effects JSONB,
    result_data JSONB NOT NULL CHECK (jsonb_typeof(result_data) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (job_id, input_fingerprint, diagnostic_version, model_version)
        REFERENCES causal_diagnostic_jobs(
            job_id, input_fingerprint, diagnostic_version, model_version
        ) ON DELETE CASCADE
);

CREATE TABLE counterfactual_scenario_results (
    scenario_result_id BIGSERIAL PRIMARY KEY,
    job_id BIGINT NOT NULL,
    input_fingerprint TEXT NOT NULL,
    scenario_name TEXT NOT NULL,
    scenario_version TEXT NOT NULL,
    diagnostic_version TEXT NOT NULL,
    model_version TEXT NOT NULL,
    scenario_data JSONB NOT NULL CHECK (jsonb_typeof(scenario_data) = 'object'),
    result_data JSONB NOT NULL CHECK (jsonb_typeof(result_data) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (job_id, scenario_name, scenario_version),
    FOREIGN KEY (job_id, input_fingerprint, diagnostic_version, model_version)
        REFERENCES causal_diagnostic_jobs(
            job_id, input_fingerprint, diagnostic_version, model_version
        ) ON DELETE CASCADE
);

CREATE INDEX idx_counterfactual_scenario_results_job
    ON counterfactual_scenario_results(job_id, scenario_name, scenario_version);
