-- Standalone reconstruction from decision-time scores. The outcomes table is absent here.
CREATE VIEW ranked AS
WITH priority AS (
    SELECT d.*, p.method, p.capacity_pct,
           CASE p.method
             WHEN 'amount' THEN gross_usd
             WHEN 'lr' THEN p_lr
             WHEN 'tree' THEN p_tree
             WHEN 'lr_value' THEN p_lr * gross_usd
             WHEN 'tree_value' THEN p_tree * gross_usd
             WHEN 'lr_blend' THEN p_lr * p_lr * gross_usd
             WHEN 'tree_blend' THEN p_tree * p_tree * gross_usd
           END AS priority_score
    FROM inputs d CROSS JOIN frozen_policy p
), ordered AS (
    SELECT *,
           row_number() OVER (PARTITION BY month ORDER BY priority_score DESC,row_id) AS queue_rank,
           row_number() OVER (PARTITION BY month ORDER BY gross_usd DESC,row_id) AS size_rank,
           cast(count(*) OVER (PARTITION BY month) * capacity_pct / 100 AS INTEGER) AS slots
    FROM priority
)
SELECT *, queue_rank<=slots AS picked, size_rank<=slots AS size_picked FROM ordered;
