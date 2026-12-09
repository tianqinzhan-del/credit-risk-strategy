-- Materialized, pre-outcome queue is joined to the performance table only here.
WITH moves AS (
    SELECT CASE WHEN q.picked AND q.size_picked THEN 'both'
                WHEN q.picked THEN 'new_only'
                WHEN q.size_picked THEN 'size_only' ELSE 'neither' END AS movement,
           q.month, q.gross_usd, o.bad, o.chargeoff_usd
    FROM queue q JOIN outcomes o USING(row_id)
)
SELECT movement, count(*) AS loans, sum(bad) AS events,
       round(sum(chargeoff_usd),2) AS recorded_usd, round(sum(gross_usd),2) AS approval_usd
FROM moves GROUP BY movement ORDER BY movement;
