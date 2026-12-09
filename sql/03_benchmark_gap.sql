-- Weighted share of the linked sample versus the benchmark, per category.
WITH totals AS (
    SELECT SUM(weight) AS w_total, COUNT(*) AS n_total FROM linked
),
age AS (
    SELECT 'age_bracket' AS dimension, age_bracket AS category,
           SUM(weight) AS w, COUNT(*) AS n
    FROM linked GROUP BY age_bracket
),
reg AS (
    SELECT 'region', region, SUM(weight), COUNT(*) FROM linked GROUP BY region
),
gen AS (
    SELECT 'gender', gender, SUM(weight), COUNT(*) FROM linked GROUP BY gender
),
cats AS (
    SELECT * FROM age UNION ALL SELECT * FROM reg UNION ALL SELECT * FROM gen
)
SELECT c.dimension,
       c.category,
       ROUND(1.0 * c.n / t.n_total, 6)           AS unweighted_share,
       ROUND(c.w / t.w_total, 6)                 AS weighted_share,
       b.share                                   AS benchmark_share,
       ROUND(100.0 * (c.w / t.w_total - b.share), 4) AS weighted_gap_pp
FROM cats c
CROSS JOIN totals t
JOIN benchmarks b
  ON b.dimension = c.dimension AND b.category = c.category
ORDER BY c.dimension, c.category;
