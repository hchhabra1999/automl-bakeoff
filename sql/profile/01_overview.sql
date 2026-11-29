-- Row counts and date ranges per source table
SELECT 'order_items' AS tbl, COUNT(*) AS n_rows, MIN(created_at) AS min_ts, MAX(created_at) AS max_ts
FROM `bigquery-public-data.thelook_ecommerce.order_items`
UNION ALL
SELECT 'orders', COUNT(*), MIN(created_at), MAX(created_at)
FROM `bigquery-public-data.thelook_ecommerce.orders`
UNION ALL
SELECT 'users', COUNT(*), MIN(created_at), MAX(created_at)
FROM `bigquery-public-data.thelook_ecommerce.users`
UNION ALL
SELECT 'products', COUNT(*), NULL, NULL
FROM `bigquery-public-data.thelook_ecommerce.products`
