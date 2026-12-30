CREATE TABLE IF NOT EXISTS pipeline_runs (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source text NOT NULL CHECK (source IN ('snapshot', 'api')),
    started_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    finished_at timestamptz,
    status text NOT NULL CHECK (status IN ('running', 'success', 'failed')),
    window_start timestamptz,
    window_end timestamptz,
    rows_received integer,
    rows_changed integer,
    missing_quarters integer,
    delay_minutes integer,
    quality_status text CHECK (quality_status IN ('ok', 'alert')),
    error text
);

-- One current observation per quarter. A later API revision supersedes the snapshot.
CREATE TABLE IF NOT EXISTS raw_load (
    timestamp_utc timestamptz PRIMARY KEY,
    load_mw numeric(12,4) NOT NULL CHECK (load_mw > 0 AND load_mw < 'Infinity'),
    ingested_at timestamptz NOT NULL,
    run_id bigint NOT NULL REFERENCES pipeline_runs(id),
    CHECK (mod(extract(epoch FROM timestamp_utc), 900) = 0)
);

-- Append changes only. This preserves the values known before a revision.
CREATE TABLE IF NOT EXISTS load_versions (
    timestamp_utc timestamptz NOT NULL,
    load_mw numeric(12,4) NOT NULL,
    ingested_at timestamptz NOT NULL,
    run_id bigint NOT NULL REFERENCES pipeline_runs(id),
    PRIMARY KEY (timestamp_utc, run_id)
);

CREATE TABLE IF NOT EXISTS hourly_load (
    timestamp_utc timestamptz PRIMARY KEY,
    valid_quarters smallint NOT NULL CHECK (valid_quarters BETWEEN 1 AND 4),
    load_mw numeric(13,6),
    updated_at timestamptz NOT NULL,
    CHECK ((valid_quarters = 4) = (load_mw IS NOT NULL))
);
