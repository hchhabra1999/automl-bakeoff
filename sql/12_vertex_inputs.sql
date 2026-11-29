-- Inputs for Vertex AI AutoML. Run with: bq query --dataset_id=bakeoff_features --use_legacy_sql=false < this file
-- Forecasting: ONE training run on data up to the day before window W1 (2026-08-22); rolled forward
-- at prediction time via context rows (cost control: a retrain per window would be 4x the node-hours).
-- Vertex requires non-empty TRAIN/VALIDATE/TEST: the last 28 days are carved into 14 VALIDATE + 14 TEST,
-- all before W1 (2026-08-23), so no backtest window leaks into training.
CREATE OR REPLACE TABLE vertex_forecast_train AS
SELECT ds, category, CAST(units AS FLOAT64) AS units,
       CASE WHEN ds <= DATE '2026-07-25' THEN 'TRAIN'
            WHEN ds <= DATE '2026-08-08' THEN 'VALIDATE'
            ELSE 'TEST' END AS split
FROM daily_category_demand
WHERE ds <= DATE '2026-08-22';

-- Tabular: time-based split on first-order date. TEST rows are scored by our own code, not by Vertex.
CREATE OR REPLACE TABLE vertex_tabular AS
SELECT user_id, first_order_date, age, gender, country, traffic_source, days_since_signup,
       first_order_dow, first_order_month, n_items, order_value, avg_item_price, max_item_price,
       n_categories, n_brands, women_share, label,
       CASE WHEN first_order_date <= DATE '2025-12-31' THEN 'TRAIN'
            WHEN first_order_date <= DATE '2026-03-31' THEN 'VALIDATE'
            ELSE 'TEST' END AS split
FROM repeat_purchase
WHERE first_order_date >= DATE '2022-01-01';

-- Unlabelled test rows for batch prediction (user_id kept so scores can be joined back).
CREATE OR REPLACE TABLE vertex_tabular_test AS
SELECT * EXCEPT (label, split, first_order_date) FROM vertex_tabular WHERE split = 'TEST';
