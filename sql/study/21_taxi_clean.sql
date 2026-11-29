-- Regression + classification at scale: cleaned 2022 yellow-taxi trips with a stable hash bucket so that
-- samples of any size are NESTED (a 1M sample contains the 100k sample) and reproducible.
-- split: Jan-Oct = train pool, Nov-Dec = test pool (time-ordered). Run with --dataset_id=bakeoff_study
CREATE OR REPLACE TABLE taxi_clean AS
SELECT
  MOD(ABS(FARM_FINGERPRINT(CONCAT(CAST(pickup_datetime AS STRING), '|', CAST(dropoff_datetime AS STRING), '|',
       pickup_location_id, '|', dropoff_location_id, '|', CAST(fare_amount AS STRING), '|', CAST(trip_distance AS STRING)))),
       1000000) AS bucket,
  IF(EXTRACT(MONTH FROM pickup_datetime) <= 10, 'train', 'test') AS split,
  pickup_location_id, dropoff_location_id,
  EXTRACT(HOUR FROM pickup_datetime) AS hour,
  EXTRACT(DAYOFWEEK FROM pickup_datetime) AS dow,
  EXTRACT(MONTH FROM pickup_datetime) AS month,
  CAST(trip_distance AS FLOAT64) AS trip_distance,
  passenger_count, rate_code, vendor_id,
  CAST(fare_amount AS FLOAT64) AS fare_amount,
  TIMESTAMP_DIFF(dropoff_datetime, pickup_datetime, SECOND) / 60.0 AS duration_min,
  IF(payment_type = '1' AND fare_amount > 0, CAST(tip_amount / fare_amount < 0.2 AS INT64), NULL) AS low_tip   -- 1 = tip under 20% (the minority class)
FROM `bigquery-public-data.new_york_taxi_trips.tlc_yellow_trips_2022`
WHERE pickup_datetime >= TIMESTAMP '2022-01-01' AND pickup_datetime < TIMESTAMP '2023-01-01'
  AND pickup_location_id IS NOT NULL AND dropoff_location_id IS NOT NULL
  AND trip_distance BETWEEN 0.1 AND 100 AND fare_amount > 0 AND passenger_count BETWEEN 1 AND 6
  AND TIMESTAMP_DIFF(dropoff_datetime, pickup_datetime, MINUTE) BETWEEN 1 AND 180;
