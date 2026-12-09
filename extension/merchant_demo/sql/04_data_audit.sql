-- Unpivot the ledger reconciliation so this query can feed a CSV or quality dashboard.
SELECT 'applications' AS metric, COUNT(*) AS value FROM applications
UNION ALL SELECT 'unique_merchants', COUNT(*) FROM merchants
UNION ALL SELECT 'merchant_week_statements', COUNT(*) FROM payment_weeks
UNION ALL SELECT 'scheduled_installments', COUNT(*) FROM installments
UNION ALL SELECT 'mature_applications', COUNT(*) FROM applications, snapshot
    WHERE date(app_date, '+90 days') <= as_of_date
UNION ALL SELECT 'same_day_or_future_statements_excluded', COUNT(*)
    FROM applications a JOIN payment_weeks w USING (merchant_id)
    WHERE w.week_end >= a.app_date
UNION ALL SELECT 'delayed_statements_excluded_in_90d', COUNT(*)
    FROM applications a JOIN payment_weeks w USING (merchant_id)
    WHERE w.week_end >= date(a.app_date, '-90 days') AND w.week_end < a.app_date
      AND w.published_on >= a.app_date;
