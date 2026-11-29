-- Vertex AutoML inputs for the study. Run with --dataset_id=bakeoff_study
-- Tabular test sets WITHOUT the answer column (Vertex batch prediction rejects/ignores the target).
CREATE OR REPLACE TABLE reg_test_in AS
SELECT hour, dow, month, trip_distance, passenger_count, pickup_location_id, dropoff_location_id, rate_code, vendor_id
FROM reg_test;

CREATE OR REPLACE TABLE clf_test_in AS
SELECT hour, dow, month, trip_distance, passenger_count, pickup_location_id, dropoff_location_id, rate_code, vendor_id, fare_amount
FROM clf_test;

-- Forecasting: ONE training run on data up to the day before window W1 (2019-09-05); later windows are predicted by
-- rolling forward with context rows. TRAIN / VALIDATE / TEST carve the last 28 days into two 14-day blocks (all before W1).
CREATE OR REPLACE TABLE vertex_taxi_train AS
SELECT ds, zone, CAST(units AS FLOAT64) AS units,
       CASE WHEN ds <= DATE '2019-08-07' THEN 'TRAIN' WHEN ds <= DATE '2019-08-21' THEN 'VALIDATE' ELSE 'TEST' END AS split
FROM taxi_daily
WHERE ds <= DATE '2019-09-04';
