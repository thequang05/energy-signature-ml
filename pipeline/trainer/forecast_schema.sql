-- Filled from the files in output/gloelecload/biweekly, which remain the source of truth.
CREATE TABLE IF NOT EXISTS forecasts (
    target_time_utc timestamptz NOT NULL,
    role text NOT NULL CHECK (role IN ('official', 'shadow')),
    target_date date NOT NULL,          -- German calendar day
    version text NOT NULL,
    model text NOT NULL,
    forecast_mw double precision NOT NULL CHECK (forecast_mw > 0 AND forecast_mw < 'Infinity'),
    backfilled boolean NOT NULL,        -- true when made after the actual load was released
    issued_at timestamptz NOT NULL,
    PRIMARY KEY (target_time_utc, role)
);

CREATE TABLE IF NOT EXISTS daily_scores (
    target_date date NOT NULL,
    role text NOT NULL CHECK (role IN ('official', 'shadow')),
    version text NOT NULL,
    model text NOT NULL,
    backfilled boolean NOT NULL,
    mae_mw double precision NOT NULL,
    rmse_mw double precision NOT NULL,
    mape_pct double precision NOT NULL,
    PRIMARY KEY (target_date, role)
);

CREATE TABLE IF NOT EXISTS retraining_decisions (
    cycle text PRIMARY KEY,
    test_start date NOT NULL,
    test_end date NOT NULL,
    champion text NOT NULL,
    challenger text NOT NULL,
    champion_mae_mw double precision NOT NULL,
    challenger_mae_mw double precision NOT NULL,
    promoted boolean NOT NULL,
    report jsonb NOT NULL
);

-- One row per hour for the API and dashboard. The average is for comparison only.
CREATE OR REPLACE VIEW forecast_comparison AS
SELECT target_time_utc, o.target_date, a.load_mw::double precision AS actual_mw,
       o.model AS official_model, o.forecast_mw AS official_mw,
       s.model AS shadow_model, s.forecast_mw AS shadow_mw,
       (o.forecast_mw + s.forecast_mw) / 2 AS average_mw
FROM (SELECT * FROM forecasts WHERE role = 'official') o
LEFT JOIN (SELECT * FROM forecasts WHERE role = 'shadow') s USING (target_time_utc)
LEFT JOIN hourly_load a ON a.timestamp_utc = target_time_utc;
