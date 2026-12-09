-- Completeness of the keys used for weighting, and basic weight sanity.
SELECT 'pct_rows_missing_weighting_keys' AS check_name,
       ROUND(100.0 * SUM(CASE WHEN region IS NULL OR gender IS NULL OR age_bracket IS NULL
                              THEN 1 ELSE 0 END) / COUNT(*), 4) AS value
FROM linked
UNION ALL
SELECT 'abs_diff_weight_sum_vs_row_count',
       ROUND(ABS(SUM(weight) - COUNT(*)), 6)
FROM linked
UNION ALL
SELECT 'max_weight_to_mean_ratio',
       ROUND(MAX(weight) / AVG(weight), 4)
FROM linked
UNION ALL
SELECT 'min_weight',
       ROUND(MIN(weight), 6)
FROM linked;
