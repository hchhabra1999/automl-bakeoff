-- Task B table: one row per first-time buyer. Features use only what is known at the first order
-- (no item status, which resolves later). Label = second order within 90 days of the first.
-- Only first orders with a fully observed 90-day window (<= cutoff - 90 days) are kept.
DECLARE cutoff DATE DEFAULT DATE '2026-11-27';
DECLARE label_days INT64 DEFAULT 90;

CREATE OR REPLACE TABLE repeat_purchase AS
WITH ord AS (
  SELECT order_id, user_id, created_at, DATE(created_at) AS d,
         ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY created_at, order_id) AS rn
  FROM `bigquery-public-data.thelook_ecommerce.orders`
  WHERE DATE(created_at) <= cutoff
),
first_o AS (SELECT * FROM ord WHERE rn = 1),
second_o AS (SELECT user_id, d AS second_d FROM ord WHERE rn = 2),
first_items AS (
  SELECT oi.order_id,
         COUNT(*) AS n_items,
         ROUND(SUM(oi.sale_price), 2) AS order_value,
         ROUND(AVG(oi.sale_price), 2) AS avg_item_price,
         ROUND(MAX(oi.sale_price), 2) AS max_item_price,
         COUNT(DISTINCT p.category) AS n_categories,
         COUNT(DISTINCT p.brand) AS n_brands,
         ROUND(COUNTIF(p.department = 'Women') / COUNT(*), 3) AS women_share
  FROM `bigquery-public-data.thelook_ecommerce.order_items` oi
  JOIN `bigquery-public-data.thelook_ecommerce.products` p ON p.id = oi.product_id
  GROUP BY oi.order_id
)
SELECT f.user_id,
       f.d AS first_order_date,
       u.age, u.gender, u.country, u.traffic_source,
       DATE_DIFF(f.d, DATE(u.created_at), DAY) AS days_since_signup,
       EXTRACT(DAYOFWEEK FROM f.d) AS first_order_dow,
       EXTRACT(MONTH FROM f.d) AS first_order_month,
       fi.n_items, fi.order_value, fi.avg_item_price, fi.max_item_price,
       fi.n_categories, fi.n_brands, fi.women_share,
       IF(s.second_d IS NOT NULL AND DATE_DIFF(s.second_d, f.d, DAY) <= label_days, 1, 0) AS label
FROM first_o f
JOIN `bigquery-public-data.thelook_ecommerce.users` u ON u.id = f.user_id
LEFT JOIN second_o s ON s.user_id = f.user_id
LEFT JOIN first_items fi ON fi.order_id = f.order_id
WHERE f.d <= DATE_SUB(cutoff, INTERVAL label_days DAY);
