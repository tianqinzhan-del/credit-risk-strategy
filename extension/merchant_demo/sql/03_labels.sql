-- The as-of ledger is complete through as_of_date end-of-day.
-- A payment made ON due+30 has already cleared by that day's close.
SELECT a.app_id,
       MAX(CASE WHEN date(i.due_on, '+30 days') <= date(a.app_date, '+90 days')
                     AND (i.paid_on IS NULL OR i.paid_on > date(i.due_on, '+30 days'))
                THEN 1 ELSE 0 END) AS bad
FROM applications a
JOIN installments i USING(app_id)
CROSS JOIN snapshot s
WHERE date(a.app_date, '+90 days') <= s.as_of_date
GROUP BY a.app_id
HAVING COUNT(*) = 3;
