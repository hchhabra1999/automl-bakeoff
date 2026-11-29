-- Order item status mix (cancellations and returns matter for what "demand" means)
SELECT status, COUNT(*) AS n_items,
       ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM `bigquery-public-data.thelook_ecommerce.order_items`
GROUP BY status
ORDER BY n_items DESC
