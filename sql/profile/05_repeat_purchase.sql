-- Task B base rate: share of first-time buyers who order again within 90 days.
-- Only users whose 90-day window is fully observed are counted (no right-censoring bias).
WITH max_d AS (
  SELECT MAX(DATE(created_at)) AS d FROM `bigquery-public-data.thelook_ecommerce.orders`
),
ord AS (
  SELECT user_id, DATE(created_at) AS d,
         ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY created_at) AS rn
  FROM `bigquery-public-data.thelook_ecommerce.orders`
),
first_o AS (SELECT user_id, d AS first_d FROM ord WHERE rn = 1),
second_o AS (SELECT user_id, d AS second_d FROM ord WHERE rn = 2)
SELECT COUNT(*) AS first_time_buyers_with_full_window,
       COUNTIF(s.second_d IS NOT NULL AND DATE_DIFF(s.second_d, f.first_d, DAY) <= 90) AS repeated_within_90d,
       ROUND(100 * COUNTIF(s.second_d IS NOT NULL AND DATE_DIFF(s.second_d, f.first_d, DAY) <= 90) / COUNT(*), 2) AS repeat_rate_pct
FROM first_o f
LEFT JOIN second_o s USING (user_id)
CROSS JOIN max_d
WHERE DATE_DIFF(max_d.d, f.first_d, DAY) >= 90
