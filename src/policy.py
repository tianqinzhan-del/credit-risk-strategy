"""Month-end review queues on funded SBA loans, evaluated only after ranking."""
from pathlib import Path
import json

import numpy as np
import pandas as pd


CAPACITY = 10
CAPACITY_GRID = (5, 10, 15, 20)
METHODS = ("amount", "lr", "tree", "lr_value", "tree_value", "lr_blend", "tree_blend")
DECISION_COLUMNS = ["row_id", "month", "gross_usd", "p_lr", "p_tree"]
BOOT_SEED = 27091
REPLICATES = 5000
AGGREGATES = ["n", "events", "amount_usd", "events_without_positive_amount", "reviewed",
              "hits", "captured_usd", "gross_reviewed_usd"]


def _priorities(inputs):
    """Scores are ranking utilities only. No event or charge-off field is read."""
    amount = inputs.gross_usd.to_numpy(dtype=float)
    lr = inputs.p_lr.to_numpy(dtype=float)
    tree = inputs.p_tree.to_numpy(dtype=float)
    if (not np.isfinite(amount).all() or np.any(amount <= 0)
            or not inputs[["p_lr", "p_tree"]].apply(lambda col: col.between(0, 1).all()).all()):
        raise ValueError("Expected positive approvals and two finite probabilities")
    return {"amount": amount, "lr": lr, "tree": tree,
            "lr_value": lr * amount, "tree_value": tree * amount,
            "lr_blend": lr * lr * amount, "tree_blend": tree * tree * amount}


def _rank(scores, ids):
    """One-based rank with an outcome-independent tie break, stable across row order."""
    order = np.lexsort((ids, -scores))
    rank = np.empty(len(ids), dtype=int)
    rank[order] = np.arange(1, len(ids) + 1)
    return rank


def _totals(cohort, weights):
    labels = cohort.bad.to_numpy(dtype=int)
    recorded = cohort.chargeoff_usd.to_numpy(dtype=float, na_value=np.nan)
    eligible_amount = np.isfinite(recorded) & (recorded > 0) & (labels == 1)
    amount = np.where(eligible_amount, recorded, 0.0)
    return {
        "n": len(labels), "events": int(labels.sum()), "amount_usd": float(amount.sum()),
        "events_without_positive_amount": int(np.sum((labels == 1) & ~eligible_amount)),
        "reviewed": float(weights.sum()), "hits": float((labels * weights).sum()),
        "captured_usd": float((amount * weights).sum()),
        "gross_reviewed_usd": float((cohort.gross_usd.to_numpy() * weights).sum()),
    }


def _metrics(totals):
    values = {col: totals[col] for col in AGGREGATES}
    n, events, amount = int(values["n"]), int(values["events"]), float(values["amount_usd"])
    reviewed, hits = float(values["reviewed"]), float(values["hits"])
    if np.isclose(reviewed, round(reviewed), rtol=0, atol=1e-8):
        reviewed = int(round(reviewed))
    precision = hits / reviewed if reviewed else None
    recall = hits / events if events else None
    amount_recall = float(values["captured_usd"]) / amount if amount else None
    objective = (recall + amount_recall) / 2 if events and amount else None
    return {"n": n, "events": events, "amount_usd": amount,
            "events_without_positive_amount": int(values["events_without_positive_amount"]),
            "reviewed": reviewed, "review_rate": reviewed / n, "hits": hits,
            "captured_usd": float(values["captured_usd"]),
            "gross_reviewed_usd": float(values["gross_reviewed_usd"]),
            "precision": precision, "event_recall": recall, "amount_recall": amount_recall,
            "lift": precision / (events / n) if events and reviewed else None, "objective": objective}


def _replay(frame, capacities, frozen_method=None):
    """Build complete monthly queues. Labels are used only to tally the fixed actions."""
    results, ledgers, segments = [], [], []
    for month, cohort in frame.groupby("month", sort=True):
        inputs = cohort.loc[:, DECISION_COLUMNS].copy()
        scores = _priorities(inputs)
        ranks = {k: _rank(v, inputs.row_id.to_numpy()) for k, v in scores.items()}
        n = len(inputs)
        for percent in capacities:
            quota = n * percent // 100
            weights = {k: (rank <= quota).astype(float) for k, rank in ranks.items()}
            weights["random"] = np.full(n, quota / n)
            for method, weight in weights.items():
                results.append({"month": month, "method": method, "capacity_rate": percent / 100,
                                **_totals(cohort, weight)})
        if frozen_method is None:
            continue
        quota = n * CAPACITY // 100
        inputs["quota"] = quota
        inputs["selected_score"] = scores[frozen_method]
        for key, method in [("selected", frozen_method), ("amount", "amount")]:
            inputs[f"{key}_rank"] = ranks[method]
            inputs[f"{key}_flag"] = (ranks[method] <= quota).astype(int)
        inputs[["bad", "chargeoff_usd"]] = cohort[["bad", "chargeoff_usd"]]
        ledgers.append(inputs)
        bands = pd.cut(inputs.gross_usd, [0, 50_000, 350_000, np.inf],
                       labels=["up_to_50k", "50k_to_350k", "above_350k"])
        for band, positions in inputs.groupby(bands, observed=True).indices.items():
            subset = inputs.iloc[positions]
            for key in ["selected", "amount"]:
                flag = subset[f"{key}_flag"].to_numpy()
                segments.append({"amount_band": str(band), "queue": key, **_totals(subset, flag)})
    return pd.DataFrame(results), ledgers, pd.DataFrame(segments)


def _aggregate(book, keys):
    grouped = book.groupby(keys, as_index=False, sort=True)[AGGREGATES].sum()
    return [{**{k: row[k] for k in keys}, **_metrics(row)} for row in grouped.to_dict("records")]


def _by_method(book):
    grouped = book.groupby("method", as_index=False, sort=True)[AGGREGATES].sum()
    return {row["method"]: _metrics(row) for row in grouped.to_dict("records")}


def _select(summary, event_weight=0.5):
    # The explicit order in METHODS resolves a tie after objective and event recall.
    eligible = [name for name in METHODS if summary[name]["objective"] is not None]
    if not eligible or not summary["amount"]["reviewed"]:
        raise ValueError("Insufficient selection-period quota, event count or recorded amount")
    def preference(method):
        row = summary[method]
        utility = event_weight * row["event_recall"] + (1 - event_weight) * row["amount_recall"]
        return utility, row["event_recall"]

    return max(eligible, key=preference)


def _selection_sensitivity(book, summary):
    """Diagnostic only. The deployment candidate always uses the full 50/50 selection."""
    omissions = []
    for month in sorted(book.month.unique()):
        reduced = book.loc[book.month.ne(month)]
        if reduced.empty:
            continue
        measures = _by_method(reduced)
        feasible = measures["amount"]["objective"] is not None and measures["amount"]["reviewed"] > 0
        omissions.append({"excluded_month": month, "events_remaining": measures["amount"]["events"],
                          "method": _select(measures) if feasible else None})
    return {"omit_one_month": omissions,
            "weights": [{"event_weight": w, "method": _select(summary, w)}
                        for w in (0.25, 0.50, 0.75)]}


def _paired(book, selected, reference="amount"):
    """Resample intact calendar months, keeping all methods on the same monthly queue."""
    base = book.loc[book.method.eq(reference)].set_index("month").sort_index()
    target = book.loc[book.method.eq(selected)].set_index("month").sort_index()
    denominators = ["events", "amount_usd", "reviewed"]
    if not base.index.equals(target.index) or not np.allclose(base[denominators], target[denominators]):
        raise ValueError("Pairing requires identical months, outcomes and quotas")
    rng = np.random.default_rng(BOOT_SEED)
    weights = rng.multinomial(len(base), np.full(len(base), 1 / len(base)), size=REPLICATES)
    # First row is the observed portfolio. The remaining rows are paired replicates.
    weights = np.vstack([np.ones(len(base), dtype=int), weights])
    contrasts = {}
    for name, numerator, denominator in [("event_recall", "hits", "events"),
                                         ("amount_recall", "captured_usd", "amount_usd"),
                                         ("precision", "hits", "reviewed")]:
        num = weights @ (target[numerator] - base[numerator]).to_numpy()
        den = weights @ base[denominator].to_numpy()
        contrasts[name] = np.divide(num, den, out=np.full(len(den), np.nan), where=den > 0)
    contrasts["objective"] = (contrasts["event_recall"] + contrasts["amount_recall"]) / 2
    output = {}
    for key, series in contrasts.items():
        valid = series[1:][np.isfinite(series[1:])]
        if not len(valid) or not np.isfinite(series[0]):
            raise ValueError("Insufficient test outcome for paired intervals")
        lo, hi = np.percentile(valid, [2.5, 97.5])
        output[key] = {"estimate": float(series[0]), "lo95": float(lo),
                       "hi95": float(hi), "valid_replicates": int(len(valid))}
    return output


def evaluate(scored: pd.DataFrame, out_dir: Path) -> dict:
    """Select once on the development queue, then report the frozen OOT comparison."""
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    selection = scored.loc[scored.split.eq("selection")].reset_index(drop=True)
    test = scored.loc[scored.split.eq("test")].reset_index(drop=True)
    if selection.empty or test.empty or selection.month.max() >= test.month.min():
        raise ValueError("Need ordered, disjoint selection and test cohorts")
    checks = pd.concat([selection, test], ignore_index=True)
    if checks.row_id.isna().any() or not checks.row_id.is_unique or not checks.bad.isin([0, 1]).all():
        raise ValueError("Expected unique loan keys and observed binary outcomes")
    if checks.month.isna().any() or (checks.bad.eq(0) & checks.chargeoff_usd.fillna(0).ne(0)).any():
        raise ValueError("Inconsistent month or out-of-window loss")
    board, _, _ = _replay(selection, [CAPACITY])
    selection_metrics = _by_method(board)
    selected = _select(selection_metrics)
    stability = _selection_sensitivity(board, selection_metrics)
    test_book, ledgers, size_book = _replay(test, CAPACITY_GRID, selected)
    main = test_book.loc[test_book.capacity_rate.eq(CAPACITY / 100)].copy()
    main["quarter"] = pd.to_datetime(main.month + "-01").dt.to_period("Q").astype(str)
    monthly = _aggregate(main, ["month", "method"])
    quarterly = _aggregate(main, ["quarter", "method"])
    size_summary = _aggregate(size_book, ["amount_band", "queue"])
    by_month = {(row["month"], row["method"]): row for row in monthly}
    wins = {"months": int(main.month.nunique())}
    for metric in ["event_recall", "amount_recall", "objective"]:
        values = [(by_month[m, selected][metric], by_month[m, "amount"][metric]) for m in main.month.unique()]
        pairs = [(a, b) for a, b in values if a is not None and b is not None]
        wins[metric] = sum(a > b for a, b in pairs)
        wins[metric + "_valid_months"] = len(pairs)
    result = {"selected_method": selected, "capacity_rate": CAPACITY / 100,
              "selection": selection_metrics, "test": _by_method(main),
              "selection_sensitivity": stability,
              "sensitivity": _aggregate(test_book, ["capacity_rate", "method"]),
              "monthly": monthly, "quarterly": quarterly, "size_segments": size_summary,
              "paired_vs_amount": _paired(main, selected), "month_wins_vs_amount": wins,
              "paired_vs_tree": _paired(main, selected, "tree"),
              "paired_vs_lr_blend": _paired(main, selected, "lr_blend"),
              "bootstrap_month_replicates": REPLICATES, "seed": BOOT_SEED}
    ledger = pd.concat(ledgers, ignore_index=True).sort_values(["month", "selected_rank"])
    ledger.to_csv(out_dir / "policy_decisions.csv", index=False)
    for key in ("monthly", "quarterly", "size_segments", "sensitivity"):
        pd.DataFrame(result[key]).to_csv(out_dir / f"policy_{key}.csv", index=False)
    (out_dir / "policy_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    return result
