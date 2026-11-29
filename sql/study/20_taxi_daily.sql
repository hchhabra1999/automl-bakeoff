-- Forecasting at scale: daily yellow-taxi pickups per zone, 2017-2019, zero-filled (real data, ~260 series).
-- Run: bq query --dataset_id=bakeoff_study --use_legacy_sql=false < this file
CREATE OR REPLACE TABLE taxi_daily AS
WITH trips AS (
  SELECT DATE(pickup_datetime) AS ds, pickup_location_id AS zone FROM `bigquery-public-data.new_york_taxi_trips.tlc_yellow_trips_2017`
  UNION ALL
  SELECT DATE(pickup_datetime), pickup_location_id FROM `bigquery-public-data.new_york_taxi_trips.tlc_yellow_trips_2018`
  UNION ALL
  SELECT DATE(pickup_datetime), pickup_location_id FROM `bigquery-public-data.new_york_taxi_trips.tlc_yellow_trips_2019`
),
daily AS (
  SELECT ds, zone, COUNT(*) AS trips FROM trips
  WHERE ds BETWEEN DATE '2017-01-01' AND DATE '2019-12-31' AND zone IS NOT NULL
  GROUP BY ds, zone
),
busy_zones AS (   -- keep zones that are active throughout (drops decommissioned / rare zones)
  SELECT zone FROM daily GROUP BY zone HAVING COUNT(*) >= 1000 AND SUM(trips) >= 50000
)
SELECT gd AS ds, z.zone, COALESCE(d.trips, 0) AS units
FROM UNNEST(GENERATE_DATE_ARRAY(DATE '2017-01-01', DATE '2019-12-31')) AS gd
CROSS JOIN busy_zones z
LEFT JOIN daily d ON d.ds = gd AND d.zone = z.zone;
