-- Task A table: gross units per category per ORDER day (orders.created_at), zero-filled.
-- Fixed cutoff = last complete day; training history starts 2023-01-01 (see docs/data_profile.md).
-- Run with: bq query --dataset_id=bakeoff_features --use_legacy_sql=false < this file
DECLARE cutoff DATE DEFAULT DATE '2026-11-27';
DECLARE start_d DATE DEFAULT DATE '2023-01-01';

CREATE OR REPLACE TABLE daily_category_demand AS
WITH cats AS (
  SELECT DISTINCT category FROM `bigquery-public-data.thelook_ecommerce.products`
),
grid AS (
  SELECT d AS ds, c.category
  FROM UNNEST(GENERATE_DATE_ARRAY(start_d, cutoff)) AS d
  CROSS JOIN cats c
),
demand AS (
  SELECT DATE(o.created_at) AS ds, p.category,
         COUNT(*) AS units, ROUND(SUM(oi.sale_price), 2) AS revenue
  FROM `bigquery-public-data.thelook_ecommerce.order_items` oi
  JOIN `bigquery-public-data.thelook_ecommerce.orders` o ON o.order_id = oi.order_id
  JOIN `bigquery-public-data.thelook_ecommerce.products` p ON p.id = oi.product_id
  WHERE DATE(o.created_at) BETWEEN start_d AND cutoff
  GROUP BY ds, p.category
)
SELECT g.ds, g.category, COALESCE(d.units, 0) AS units, COALESCE(d.revenue, 0) AS revenue
FROM grid g
LEFT JOIN demand d ON d.ds = g.ds AND d.category = g.category;
