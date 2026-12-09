-- Never give status, resolution dates, balance charged off, or term to X.
SELECT p.row_id, p.month, p.split, p.gross_usd, p.trade_program,
       ln(p.gross_usd) AS f_log_gross,
       CASE WHEN p.guaranteed BETWEEN 0 AND p.gross_usd
            THEN 1.0*p.guaranteed/p.gross_usd END AS f_guarantee_share,
       CASE WHEN p.rate > 0 THEN p.rate END AS f_initial_rate,
       r.rate_rank AS f_rate_rank,
       p.approval_lag AS f_approval_lag_days,
       COALESCE(p.sector,'Unknown') AS c_sector,
       COALESCE(p.program,'Unknown') AS c_program,
       COALESCE(p.rate_type,'Unknown') AS c_rate_type,
       COALESCE(p.revolver,'Unknown') AS c_revolver,
       COALESCE(p.business_type,'Unknown') AS c_business_type,
       COALESCE(p.age_group,'Unknown') AS c_age,
       CASE WHEN p.outcome_quality <> 'observed' THEN NULL
            WHEN p.charge_day BETWEEN 1 AND 730 THEN 1 ELSE 0 END AS bad,
       CASE WHEN p.outcome_quality <> 'observed' THEN NULL
            WHEN p.charge_day BETWEEN 1 AND 730
                 THEN CASE WHEN p.charge_amount >= 0 THEN p.charge_amount END
            ELSE 0.0 END AS chargeoff_usd
FROM review_pool p LEFT JOIN rate_reference r USING(row_id)
WHERE p.eligibility = 'open'
ORDER BY p.month, p.row_id;
