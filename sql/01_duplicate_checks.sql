-- Each survey respondent and each telemetry record must be linked at most once.
SELECT 'duplicate_respondent_ids' AS check_name,
       COUNT(*) - COUNT(DISTINCT respondent_id) AS value
FROM linked
UNION ALL
SELECT 'duplicate_record_ids',
       COUNT(*) - COUNT(DISTINCT record_id)
FROM linked;
