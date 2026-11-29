-- Is order_items.created_at the order time, or later? Gap distribution in days.
SELECT DATE_DIFF(DATE(oi.created_at), DATE(o.created_at), DAY) AS days_item_after_order,
       COUNT(*) AS n_items
FROM `bigquery-public-data.thelook_ecommerce.order_items` oi
JOIN `bigquery-public-data.thelook_ecommerce.orders` o USING (order_id)
GROUP BY 1 ORDER BY 1
