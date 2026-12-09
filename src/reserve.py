"""Exploratory large-loan review floors, evaluated after observing holdout results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


THRESHOLD_USD = 350_000
RESERVE_PCTS = (0, 5, 10, 20)


def _reserve_queue(ranked, reserve_pct):
    """Start with the highest-ranked large loans, then fill the remaining monthly slots."""
    if not 0 <= reserve_pct <= 100 or int(reserve_pct) != reserve_pct:
        raise ValueError("Reserve must be an integer percentage from zero through 100")
    if ranked.quota.nunique(dropna=False) != 1 or not ranked.gross_usd.gt(0).all():
        raise ValueError("Expected one monthly quota and positive approved amounts")
    if not np.array_equal(ranked.selected_rank.to_numpy(), np.arange(1, len(ranked) + 1)):
        raise ValueError("Rows must be in complete frozen priority order")
    k = int(ranked.quota.iloc[0])
    if not 0 <= k <= len(ranked) or k != ranked.quota.iloc[0]:
        raise ValueError("Invalid monthly quota")
    large = np.flatnonzero(ranked.gross_usd.to_numpy() > THRESHOLD_USD)
    reserved = min(len(large), k * int(reserve_pct) // 100)
    selected = np.zeros(len(ranked), dtype=bool)
    selected[large[:reserved]] = True
    selected[np.flatnonzero(~selected)[:k - reserved]] = True
    return selected, reserved


def _tally(rows, selected, reserved):
    base = rows.selected_flag.to_numpy(dtype=bool)
    large = rows.gross_usd.to_numpy() > THRESHOLD_USD
    added = selected & ~base
    lost = ~selected & base
    if added.sum() != lost.sum() or np.any(added & ~large) or np.any(lost & large):
        raise ValueError("Reserve changed capacity or displaced a previously selected large loan")
    events = rows.bad.to_numpy(dtype=bool)
    amount = rows.chargeoff_usd.fillna(0).clip(lower=0).to_numpy(dtype=float)
    return {
        "n": len(rows), "events": int(events.sum()), "amount_usd": float(amount.sum()),
        "reserved_slots": reserved, "reviewed": int(selected.sum()),
        "hits": int((selected & events).sum()), "captured_usd": float(amount[selected].sum()),
        "large_n": int(large.sum()), "large_events": int((large & events).sum()),
        "large_amount_usd": float(amount[large].sum()), "large_reviewed": int((large & selected).sum()),
        "large_hits": int((large & selected & events).sum()),
        "large_captured_usd": float(amount[large & selected].sum()),
        "swapped_in": int(added.sum()), "swapped_out": int(lost.sum()),
        "added_hits": int((added & events).sum()), "lost_hits": int((lost & events).sum()),
        "added_usd": float(amount[added].sum()), "lost_usd": float(amount[lost].sum()),
    }


def _report(totals, pct):
    report = {"reserve_rate": pct / 100, **totals}
    for prefix in ["", "large_"]:
        events = totals[prefix + "events"]
        amount = totals[prefix + "amount_usd"]
        report[prefix + "event_recall"] = totals[prefix + "hits"] / events if events else None
        report[prefix + "amount_recall"] = totals[prefix + "captured_usd"] / amount if amount else None
    report["net_hits"] = totals["added_hits"] - totals["lost_hits"]
    report["net_captured_usd"] = totals["added_usd"] - totals["lost_usd"]
    return report


def reserve_scenarios(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    test = pd.read_csv(out_dir / "policy_decisions.csv", float_precision="round_trip")
    if (test.empty or not test.row_id.is_unique or test.month.isna().any()
            or not test.bad.isin([0, 1]).all() or not test.selected_flag.isin([0, 1]).all()):
        raise ValueError("Invalid frozen test file")
    if (test.bad.eq(0) & test.chargeoff_usd.fillna(0).ne(0)).any():
        raise ValueError("Non-event rows cannot contain an in-window charge-off amount")
    test = test.sort_values(["month", "selected_rank"])
    scenarios, monthly = [], []
    for pct in RESERVE_PCTS:
        by_month = []
        for month, rows in test.groupby("month", sort=True):
            inputs = rows[["gross_usd", "selected_rank", "quota"]]
            selected, reserved = _reserve_queue(inputs, pct)
            if pct == 0 and not np.array_equal(selected, rows.selected_flag.to_numpy(dtype=bool)):
                raise ValueError("Zero reserve must reproduce the frozen queue")
            totals = _tally(rows, selected, reserved)
            by_month.append(totals)
            monthly.append({"month": month, **_report(totals, pct)})
        overall = {key: sum(r[key] for r in by_month) for key in by_month[0]}
        scenarios.append(_report(overall, pct))
    result = {"status": "post_hoc_exploration", "threshold_usd": THRESHOLD_USD,
              "months": int(test.month.nunique()), "scenarios": scenarios}
    pd.DataFrame(monthly).to_csv(out_dir / "reserve_monthly.csv", index=False)
    (out_dir / "reserve_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result
