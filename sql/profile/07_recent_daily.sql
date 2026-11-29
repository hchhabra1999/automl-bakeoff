-- Last 21 days: daily items, and how many items are dated after the latest order (future-dated)
SELECT DATE(created_at) AS d, COUNT(*) AS items, COUNT(DISTINCT order_id) AS orders
FROM `bigquery-public-data.thelook_ecommerce.order_items`
WHERE DATE(created_at) >= DATE_SUB(DATE '2026-12-02', INTERVAL 20 DAY)
GROUP BY d ORDER BY d
