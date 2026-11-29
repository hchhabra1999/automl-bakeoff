-- Yearly growth and whether a November jump is seasonal (repeats every year) or a one-off
SELECT EXTRACT(YEAR FROM created_at) AS yr,
       COUNT(*) AS items,
       COUNTIF(EXTRACT(MONTH FROM created_at) = 10) AS oct_items,
       COUNTIF(EXTRACT(MONTH FROM created_at) = 11) AS nov_items,
       ROUND(SAFE_DIVIDE(COUNTIF(EXTRACT(MONTH FROM created_at) = 11),
                         COUNTIF(EXTRACT(MONTH FROM created_at) = 10)), 2) AS nov_to_oct_ratio
FROM `bigquery-public-data.thelook_ecommerce.order_items`
GROUP BY yr ORDER BY yr
