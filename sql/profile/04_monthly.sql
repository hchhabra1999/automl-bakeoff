-- Monthly item volume: trend, seasonality, and whether the latest month is partial
SELECT DATE_TRUNC(DATE(created_at), MONTH) AS month,
       COUNT(*) AS items,
       COUNT(DISTINCT order_id) AS orders,
       COUNT(DISTINCT user_id) AS buyers,
       ROUND(SUM(sale_price), 0) AS revenue
FROM `bigquery-public-data.thelook_ecommerce.order_items`
GROUP BY month
ORDER BY month
