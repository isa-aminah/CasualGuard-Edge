ALTER TABLE causal_results
    ADD COLUMN IF NOT EXISTS job_id BIGINT
    REFERENCES causal_analysis_jobs(job_id) ON DELETE CASCADE;

CREATE UNIQUE INDEX IF NOT EXISTS idx_causal_results_job_id
    ON causal_results(job_id)
    WHERE job_id IS NOT NULL;
