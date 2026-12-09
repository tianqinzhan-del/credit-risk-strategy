-- The unit of observation is a funded contract at its first funded month-end.
-- Day offsets in the minimized source are signed relative to that month-end.
CREATE TEMP TABLE review_pool AS
WITH calendar AS (
    SELECT l.*, date(month || '-01','+1 month','-1 day') AS anchor,
           CASE WHEN month BETWEEN '2012-01' AND '2015-12' THEN 'train'
                WHEN month BETWEEN '2018-01' AND '2018-12' THEN 'calibration'
                WHEN month BETWEEN '2021-01' AND '2021-06' THEN 'selection'
                WHEN month BETWEEN '2023-07' AND '2024-06' THEN 'test' END AS split
    FROM loans l
)
SELECT *,
       CASE WHEN split IS NULL THEN 'outside_windows'
            WHEN approval_lag IS NULL OR approval_lag < 0 THEN 'bad_origination_dates'
            WHEN gross_usd IS NULL OR gross_usd <= 0 THEN 'invalid_amount'
            WHEN pay_day <= 0 OR charge_day <= 0 THEN 'closed_at_month_end'
            ELSE 'open' END AS eligibility,
       CASE WHEN date(anchor,'+730 days') > '2026-09-30' THEN 'immature'
            WHEN timing_error = 1 THEN 'invalid_outcome_dates'
            WHEN status = 'CHGOFF' AND charge_day IS NULL THEN 'charge_date_missing'
            WHEN status = 'PIF' AND pay_day IS NULL THEN 'pay_date_missing'
            WHEN status NOT IN ('PIF','CHGOFF','EXEMPT')
                OR (status <> 'CHGOFF' AND (charge_day IS NOT NULL OR charge_amount > 0))
                OR (status <> 'PIF' AND pay_day IS NOT NULL) THEN 'status_conflict'
            ELSE 'observed' END AS outcome_quality
FROM calendar;

-- This ranking uses the entire open cohort. Later outcome quality filters cannot
-- affect an earlier priority feature. Null / nonpositive rates have no rank.
CREATE TEMP TABLE rate_reference AS
SELECT row_id, percent_rank() OVER (PARTITION BY month ORDER BY rate) AS rate_rank
FROM review_pool
WHERE eligibility = 'open' AND rate > 0;
CREATE UNIQUE INDEX rate_reference_id ON rate_reference(row_id);
