-- Category volume, revenue, active span and sparsity (share of days with at least one sale)
WITH daily AS (
  SELECT p.category, DATE(oi.created_at) AS d, COUNT(*) AS units, SUM(oi.sale_price) AS revenue
  FROM `bigquery-public-data.thelook_ecommerce.order_items` oi
  JOIN `bigquery-public-data.thelook_ecommerce.products` p ON p.id = oi.product_id
  GROUP BY 1, 2
)
SELECT category,
       SUM(units) AS total_units,
       ROUND(SUM(revenue), 0) AS total_revenue,
       MIN(d) AS first_day, MAX(d) AS last_day,
       COUNT(*) AS active_days,
       DATE_DIFF(MAX(d), MIN(d), DAY) + 1 AS span_days,
       ROUND(100 * COUNT(*) / (DATE_DIFF(MAX(d), MIN(d), DAY) + 1), 1) AS pct_days_with_sales,
       ROUND(AVG(units), 2) AS avg_units_on_active_days
FROM daily
GROUP BY category
ORDER BY total_units DESC
