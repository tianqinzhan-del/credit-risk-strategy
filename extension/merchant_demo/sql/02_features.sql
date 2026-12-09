-- At the start of application day, only statements published by yesterday exist.
-- Date windows select complete weekly statements by their closing date.
WITH eligible AS (
    SELECT a.app_id, w.*,
           CASE WHEN w.week_end >= date(a.app_date, '-30 days') THEN 1 ELSE 0 END AS recent
    FROM applications a
    JOIN payment_weeks w ON w.merchant_id = a.merchant_id
        AND w.week_end >= date(a.app_date, '-90 days')
        AND w.week_end < a.app_date
        AND w.published_on < a.app_date
), totals AS (
    SELECT app_id,
           COUNT(*) AS weeks_90,
           SUM(recent) AS weeks_30,
           SUM(gross_usd * recent) AS gmv_30,
           SUM(gross_usd * (1-recent)) AS gmv_prior,
           AVG(gross_usd) AS gmv_mean,
           AVG(gross_usd * gross_usd) AS gmv_mean_sq,
           SUM(orders * recent) AS orders_30,
           SUM(refunds * recent) AS refunds_30,
           SUM(mean_settle_days * orders * recent) AS settle_order_days_30,
           SUM(orders) AS orders_90,
           SUM(crossborder_orders) AS crossborder_90,
           SUM(disputes) AS disputes_90
    FROM eligible GROUP BY app_id
)
SELECT a.app_id, a.merchant_id, a.app_date, m.region, a.request_usd,
       CAST(julianday(a.app_date) - julianday(m.opened_on) AS INTEGER) AS f_tenure_days,
       a.is_partner AS f_is_partner, a.kyc_enhanced AS f_kyc_enhanced,
       t.gmv_30 AS f_gmv_30d,
       (t.gmv_30 / NULLIF(t.weeks_30,0)) /
           NULLIF(t.gmv_prior / NULLIF(t.weeks_90 - t.weeks_30,0),0) AS f_gmv_trend,
       1.0 * t.refunds_30 / NULLIF(t.orders_30,0) AS f_refund_rate_30d,
       1.0 * t.disputes_90 / NULLIF(t.orders_90,0) AS f_dispute_rate_90d,
       t.settle_order_days_30 / NULLIF(t.orders_30,0) AS f_settle_lag_30d,
       1.0 * t.crossborder_90 / NULLIF(t.orders_90,0) AS f_crossborder_share_90d,
       SQRT(MAX(0, t.gmv_mean_sq - t.gmv_mean*t.gmv_mean))
           / NULLIF(t.gmv_mean,0) AS f_sales_cv_90d,
       t.weeks_90 AS f_observed_weeks_90d,
       a.request_usd / NULLIF(t.gmv_30,0) AS f_request_to_gmv
FROM applications a
JOIN merchants m USING (merchant_id)
LEFT JOIN totals t USING (app_id)
ORDER BY a.app_date, a.app_id;
