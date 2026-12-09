-- Change one decision variable only. Keep the same tree score, month,
-- capacity and tie-break key in both queues. Join outcomes after ranking.
WITH probability_order AS (
    SELECT row_id, picked, slots,
           CASE WHEN gross_usd <= 50000 THEN 'small'
                WHEN gross_usd <= 350000 THEN 'middle' ELSE 'large' END AS band,
           ROW_NUMBER() OVER (PARTITION BY month ORDER BY p_tree DESC, row_id) AS prob_rank
    FROM queue
), membership AS (
    SELECT row_id, band,
           CASE WHEN picked = 1 AND prob_rank <= slots THEN 'both'
                WHEN picked = 1 THEN 'enter'
                WHEN prob_rank <= slots THEN 'leave'
                ELSE 'neither' END AS movement
    FROM probability_order
)
SELECT m.movement, m.band, COUNT(*) AS n, SUM(o.bad) AS events,
       ROUND(SUM(o.chargeoff_usd), 2) AS amount
FROM membership m JOIN outcomes o USING (row_id)
GROUP BY m.movement, m.band ORDER BY m.movement, m.band;
