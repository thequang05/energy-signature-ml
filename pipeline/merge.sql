-- The caller holds the ingestion lock and has validated the staging timestamps.
WITH changed AS (
    INSERT INTO raw_load (timestamp_utc, load_mw, ingested_at, run_id)
    SELECT timestamp_utc, load_mw, %(received_at)s, %(run_id)s FROM staging
    ON CONFLICT (timestamp_utc) DO UPDATE
    SET load_mw = EXCLUDED.load_mw,
        ingested_at = EXCLUDED.ingested_at,
        run_id = EXCLUDED.run_id
    WHERE %(allow_revision)s AND raw_load.load_mw IS DISTINCT FROM EXCLUDED.load_mw
    RETURNING *
)
INSERT INTO load_versions (timestamp_utc, load_mw, ingested_at, run_id)
SELECT timestamp_utc, load_mw, ingested_at, run_id FROM changed;
