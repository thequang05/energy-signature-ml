-- Read all quarters of affected hours, even when the requested interval is partial.
INSERT INTO hourly_load (timestamp_utc, valid_quarters, load_mw, updated_at)
SELECT date_trunc('hour', timestamp_utc, 'UTC'), count(*),
       CASE WHEN count(*) = 4 THEN avg(load_mw) END, max(ingested_at)
FROM raw_load
WHERE timestamp_utc >= date_trunc('hour', %(first)s::timestamptz, 'UTC')
  AND timestamp_utc < date_trunc('hour', %(last)s::timestamptz, 'UTC') + interval '1 hour'
GROUP BY 1
ON CONFLICT (timestamp_utc) DO UPDATE
SET valid_quarters = EXCLUDED.valid_quarters,
    load_mw = EXCLUDED.load_mw,
    updated_at = EXCLUDED.updated_at
WHERE (hourly_load.valid_quarters, hourly_load.load_mw, hourly_load.updated_at)
      IS DISTINCT FROM (EXCLUDED.valid_quarters, EXCLUDED.load_mw, EXCLUDED.updated_at);
