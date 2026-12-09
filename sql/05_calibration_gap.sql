-- Historical diagnosis only. No partial outcomes before the entire window matures.
-- Bind :as_of to YYYY-MM-DD. The snapshot cannot recreate reporting delays.
WITH cohort AS (
  SELECT q.row_id, q.month, q.p_tree,
         CASE WHEN q.gross_usd <= 50000 THEN 'up_to_50k'
              WHEN q.gross_usd <= 350000 THEN '50k_to_350k'
              ELSE 'above_350k' END AS band
  FROM queue q
  WHERE date(q.month||'-01','+1 month','-1 day','+730 days') <= date(:as_of)
)
SELECT month,band,COUNT(*) AS loans,SUM(o.bad) AS actual,
       SUM(c.p_tree) AS expected,SUM(o.bad)-SUM(c.p_tree) AS gap,
       SUM(o.bad)/NULLIF(SUM(c.p_tree),0) AS oe,
       SUM(c.p_tree*(1-c.p_tree)) AS independent_variance
FROM cohort c JOIN outcomes o USING(row_id)
GROUP BY month,band ORDER BY month,gap DESC;
