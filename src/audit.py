"""Independent ranking using decision-time inputs only. Reconcile every test loan."""
import json
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import pandas as pd
import joblib

from .model import score_loans
from .policy import _priorities, _rank


SQL = Path(__file__).resolve().parents[1] / "sql"


def unknown_outcome_sensitivity(test, policy, out):
    """Restore loans with unresolved outcome timing and bound count recall after re-ranking."""
    unknown = pd.read_csv(out / "excluded_unlabeled.csv", dtype={"c_sector": "string"})
    features = ["row_id", "month", "p_lr", "p_tree", "gross_usd"]
    original = test[features + ["bad"]].copy()
    if len(unknown):
        bundle = joblib.load(out / "risk_models.joblib")
        extra = score_loans(unknown, bundle)[features]
        combined = pd.concat([original, extra], ignore_index=True)
    else:
        combined = original
    if not combined.row_id.is_unique:
        raise ValueError("Unexpected duplicate review ID")
    picks = []
    for month, cohort in combined.groupby("month", sort=True):
        priorities = _priorities(cohort[features])
        ranks = _rank(priorities[policy["selected_method"]], cohort.row_id.to_numpy())
        slots = len(cohort) * round(policy["capacity_rate"] * 100) // 100
        picks.append(cohort.assign(selected=ranks <= slots))
    evaluated = pd.concat(picks)
    selected_unknown = int((evaluated.selected & evaluated.bad.isna()).sum())
    missed_unknown = len(unknown) - selected_unknown
    known_hits = int(evaluated.loc[evaluated.selected, "bad"].sum())
    events = int(original.bad.sum())
    return {"restored": len(unknown), "restored_selected": selected_unknown,
            "all_reviewed": int(evaluated.selected.sum()), "known_hits": known_hits,
            "recall_low": known_hits / (events + missed_unknown),
            "recall_high": (known_hits + selected_unknown) / (events + selected_unknown)}


def audit_queues(scored, policy, out):
    test = scored.loc[scored.split.eq("test")].copy()
    input_cols = ["row_id", "month", "gross_usd", "p_lr", "p_tree"]
    reference = pd.read_csv(out / "policy_decisions.csv", float_precision="round_trip")
    if not test.row_id.is_unique or len(reference) != len(test):
        raise ValueError("Incomplete or duplicated test queue")
    frozen = pd.DataFrame([{"method": policy["selected_method"],
                            "capacity_pct": round(100 * policy["capacity_rate"])}])
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / "review.sqlite"
        with closing(sqlite3.connect(path)) as db:
            test[input_cols].to_sql("inputs", db, index=False)
            frozen.to_sql("frozen_policy", db, index=False)
            db.executescript((SQL / "03_frozen_queue.sql").read_text(encoding="utf-8"))
            db.execute("CREATE TABLE queue AS SELECT * FROM ranked")
            db.execute("CREATE UNIQUE INDEX queue_id ON queue(row_id)")
            db.execute("CREATE INDEX batch_order ON queue(month,queue_rank)")
            queue = pd.read_sql_query("SELECT * FROM queue", db)
            check = queue.merge(reference, on="row_id", validate="one_to_one")
            if len(check) != len(test):
                raise ValueError("Python and SQL queue populations differ")
            for actual, expected in [("queue_rank", "selected_rank"), ("size_rank", "amount_rank"),
                                     ("slots", "quota"), ("picked", "selected_flag"), ("size_picked", "amount_flag")]:
                if not np.array_equal(check[actual].to_numpy(), check[expected].to_numpy()):
                    raise ValueError(f"Ranking mismatch in {actual} vs {expected}")
            test[["row_id", "bad", "chargeoff_usd"]].to_sql("outcomes", db, index=False)
            db.execute("CREATE UNIQUE INDEX outcome_id ON outcomes(row_id)")
            db.commit()
            moves = pd.read_sql_query((SQL / "04_audit.sql").read_text(encoding="utf-8"), db)
            gaps = pd.read_sql_query((SQL / "05_calibration_gap.sql").read_text(encoding="utf-8"),
                                     db, params={"as_of": "2026-09-30"})
            by_month = pd.read_sql_query("""
                SELECT month, count(*) AS n, sum(picked) AS reviewed,
                       sum(bad) AS events, sum(bad*picked) AS hits, sum(bad*size_picked) AS base_hits,
                       sum(chargeoff_usd) AS recorded, sum(chargeoff_usd*picked) AS captured,
                       sum(chargeoff_usd*size_picked) AS base_captured,
                       sum(picked AND NOT size_picked) AS swapped
                FROM queue JOIN outcomes USING(row_id) GROUP BY month ORDER BY month
            """, db)
            examples = []
            for month, block in queue.groupby("month", sort=True):
                edge = int(block.slots.iloc[0])
                selected = block.loc[block.queue_rank.isin([1, edge, edge + 1])].sort_values("queue_rank")
                examples.extend(selected.merge(test[["row_id", "bad", "chargeoff_usd"]],
                                                on="row_id", validate="one_to_one").to_dict("records"))
        path.replace(out / "review.sqlite")
    chosen = policy["test"][policy["selected_method"]]
    if len(by_month) != 12 or int(by_month.hits.sum()) != chosen["hits"]:
        raise ValueError("Incomplete test months or inconsistent counts")
    if not np.isclose(by_month.captured.sum(), chosen["captured_usd"], rtol=0, atol=.01):
        raise ValueError("Captured amounts did not reconcile")
    if int(gaps.actual.sum()) != chosen["events"] or int(gaps.loans.sum()) != len(test):
        raise ValueError("Unreconciled diagnosis cohort")
    gaps.to_csv(out / "calibration_gap.csv", index=False)
    moves.to_csv(out / "queue_movements.csv", index=False)
    by_month.to_csv(out / "sql_monthly.csv", index=False)
    trade = test.loc[test.trade_program.eq(1)].merge(
        queue[["row_id", "picked"]], on="row_id", validate="one_to_one")
    trade_summary = {"n": len(trade), "events": int(trade.bad.sum()),
                     "reviewed": int(trade.picked.sum()), "hits": int((trade.bad * trade.picked).sum())}
    audit = {"reconciled": len(check), "moves": moves.to_dict("records"),
             "trade_program": trade_summary,
             "unknown_sensitivity": unknown_outcome_sensitivity(test, policy, out),
             "monthly": by_month.to_dict("records"), "examples": examples}
    (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
    return audit
