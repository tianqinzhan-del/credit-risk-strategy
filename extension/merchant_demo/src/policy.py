"""Offline underwriting policy selection and frozen time-based evaluation."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Economics:
    # All rates apply once over the 90-day loan life.
    good_loan_yield: float = 0.060
    funding_rate: float = 0.0125
    severity_per_bad: float = 0.45
    utilization: float = 0.80
    servicing_per_approval_usd: float = 12.0
    cut_loss_multiplier: float = 1.0


BASE = Economics()
METHODS = {"rules": "rule_score", "logistic": "pd_lr", "tree": "pd_hat"}
FULL_LEVELS = np.arange(0, 96, 5)
APPROVE_LEVELS = np.arange(55, 101, 5)
CUT_FRACTIONS = (0.5, 0.75)
BOOT_REPS = 2000
BOOT_SEED = 74019


def _rule_score(frame):
    # Four fixed, capped contributions. A larger value indicates more risk.
    components = (
        (35, frame.f_request_to_gmv / 0.65),
        (25, frame.f_dispute_rate_90d / 0.012),
        (25, frame.f_refund_rate_30d / 0.07),
        (15, (1.15 - frame.f_gmv_trend) / 0.35),
    )
    return sum(weight * values.clip(0, 2) for weight, values in components)


def _thresholds(risk, levels, method):
    values = dict(zip(levels, np.percentile(risk, levels)))
    if 0 in values:
        values[0] = -1.0  # Empty full-amount tier.
    if 100 in values:
        values[100] = 200.0 if method == "rules" else 1.0
    return values


def _fractions(risk, full_ceiling, approve_ceiling, cut_fraction):
    return np.select([risk <= full_ceiling, risk <= approve_ceiling], [1.0, cut_fraction], 0.0)


def _cashflows(request, bad, fraction, terms=BASE):
    approved = fraction > 0
    ead = request * fraction * terms.utilization
    severity = terms.severity_per_bad * np.where(
        approved & (fraction < 1), terms.cut_loss_multiplier, 1.0
    )
    loss = ead * bad * severity
    revenue = ead * (1 - bad) * terms.good_loan_yield
    funding = ead * terms.funding_rate
    service = approved * terms.servicing_per_approval_usd
    return {
        "ead": ead,
        "loss": loss,
        "revenue": revenue,
        "funding": funding,
        "service": service,
        "pnl": revenue - funding - service - loss,
    }


def _measure(request, bad, fraction, caps, terms=BASE):
    approved = fraction > 0
    flows = _cashflows(request, bad, fraction, terms)
    sums = {key: value.sum().item() for key, value in flows.items()}
    n = len(request)
    ead = sums["ead"]
    metrics = {
        "n": n,
        "approval_rate": float(approved.mean()),
        "full_rate": float(np.mean(fraction == 1)),
        "cut_rate": float(np.mean(approved & (fraction < 1))),
        "decline_rate": float(np.mean(~approved)),
        "approved_bad_rate": float(bad[approved].mean()) if approved.any() else None,
        "ead_usd": ead,
        "ead_share": ead / request.sum().item(),
        "loss_usd": sums["loss"],
        "loss_rate": sums["loss"] / ead if ead else None,
        "revenue_usd": sums["revenue"],
        "funding_usd": sums["funding"],
        "servicing_usd": sums["service"],
        "pnl_usd": sums["pnl"],
        "pnl_per_application_usd": sums["pnl"] / n,
    }
    breach = {
        "approval": max(0, caps["approval_rate_min"] - metrics["approval_rate"]),
        "loss": max(0, (metrics["loss_rate"] or 0) - caps["loss_rate_max"]),
        "ead": max(0, metrics["ead_share"] - caps["ead_share_max"]),
    }
    metrics["feasible"] = all(value <= 1e-12 for value in breach.values())
    metrics["constraint_breach_score"] = (
        breach["approval"] / caps["approval_rate_min"]
        + breach["loss"] / caps["loss_rate_max"]
        + breach["ead"] / caps["ead_share_max"]
    )
    return metrics


def _pareto(frame):
    # On the feasible set prefer higher P&L, higher approval and lower loss.
    values = frame[["pnl_usd", "approval_rate", "loss_rate"]].to_numpy(copy=True)
    values[:, 2] *= -1
    valid = frame.feasible.to_numpy()
    candidates = values[valid]
    answer = np.zeros(len(frame), dtype=bool)
    for idx in np.flatnonzero(valid):
        dominates = (candidates >= values[idx]).all(axis=1) & (candidates > values[idx]).any(axis=1)
        answer[idx] = not np.any(dominates)
    return answer


def _select(method, train, select, caps):
    col = METHODS[method]
    risk = select[col].to_numpy()
    request = select.request_usd.to_numpy()
    bad = select.bad.to_numpy()
    low = _thresholds(train[col], FULL_LEVELS, method)
    high = _thresholds(train[col], APPROVE_LEVELS, method)
    candidates = []
    for full_level, full_ceiling in low.items():
        for approve_level, approve_ceiling in high.items():
            if full_level > approve_level:
                continue
            ratios = CUT_FRACTIONS if full_level < approve_level else CUT_FRACTIONS[:1]
            for cut in ratios:
                frac = _fractions(risk, full_ceiling, approve_ceiling, cut)
                candidates.append({
                    "method": method, "full_train_percentile": int(full_level),
                    "approve_train_percentile": int(approve_level),
                    "full_ceiling": float(full_ceiling), "approve_ceiling": float(approve_ceiling),
                    "cut_fraction": cut, **_measure(request, bad, frac, caps),
                })
    frontier = pd.DataFrame(candidates)
    frontier["pareto"] = _pareto(frontier)
    # If infeasible, the smallest normalized breach identifies a diagnostic reference.
    best = frontier.sort_values(
        ["feasible", "constraint_breach_score", "pnl_usd", "loss_rate", "approval_rate"],
        ascending=[False, True, False, True, False], kind="stable"
    ).index[0]
    frontier["chosen"] = frontier.index == best
    chosen = candidates[best]
    rule = {key: chosen[key] for key in
            ["full_ceiling", "approve_ceiling", "cut_fraction", "full_train_percentile",
             "approve_train_percentile"]}
    rule["selection_feasible"] = chosen["feasible"]
    rule["candidate_count"] = len(frontier)
    rule["feasible_count"] = int(frontier.feasible.sum())
    return rule, frontier


def _apply(frame, method, rule):
    return _fractions(frame[METHODS[method]].to_numpy(), rule["full_ceiling"],
                      rule["approve_ceiling"], rule["cut_fraction"])


def _evaluate(frame, fraction, caps, terms=BASE):
    return _measure(frame.request_usd.to_numpy(), frame.bad.to_numpy(), fraction, caps, terms)


def _paired_intervals(frame, tree, baseline):
    """Fixed monthly volumes, resampling paired merchant applications within each month."""
    rng = np.random.default_rng(BOOT_SEED)
    request, bad = frame.request_usd.to_numpy(), frame.bad.to_numpy()
    a, b = _cashflows(request, bad, tree), _cashflows(request, bad, baseline)
    # Recompute both exposure-weighted loss ratios for every replicate.
    values = np.column_stack((
        a["pnl"] - b["pnl"], (tree > 0).astype(int) - (baseline > 0).astype(int),
        a["loss"], a["ead"], b["loss"], b["ead"],
    ))
    totals = np.zeros((BOOT_REPS, values.shape[1]))
    for positions in frame.groupby("month", sort=True).indices.values():
        block = values[positions]
        for start in range(0, BOOT_REPS, 64):
            end = min(start + 64, BOOT_REPS)
            draw = rng.integers(len(block), size=(end - start, len(block)))
            totals[start:end] += block[draw].sum(axis=1)

    def contrasts(sums):
        return {
            "pnl_usd": sums[..., 0],
            "pnl_per_application_usd": sums[..., 0] / len(frame),
            "approval_rate_pp": 100 * sums[..., 1] / len(frame),
            "loss_rate_pp": 100 * (sums[..., 2] / sums[..., 3] - sums[..., 4] / sums[..., 5]),
        }

    actual, samples = contrasts(values.sum(axis=0)), contrasts(totals)
    return {
        key: {"estimate": float(actual[key]), "lo95": float(np.percentile(reps, 2.5)),
              "hi95": float(np.percentile(reps, 97.5))}
        for key, reps in samples.items()
    }


def evaluate_policy(scored_df: pd.DataFrame, out_dir: Path) -> dict:
    """Choose three offer policies on the selection period and replay on the final holdout."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = scored_df.loc[scored_df.split.isin(["train", "selection", "test"])].copy()
    if frame.app_id.duplicated().any() or frame.merchant_id.duplicated().any():
        raise ValueError("This study requires one independent application per merchant.")
    if (frame.request_usd <= 0).any() or not frame.bad.isin([0, 1]).all():
        raise ValueError("Expected positive USD requests and mature binary labels.")
    inputs = ["request_usd", "f_request_to_gmv", "f_dispute_rate_90d",
              "f_refund_rate_30d", "f_gmv_trend", "pd_hat", "pd_lr"]
    if not np.isfinite(frame[inputs]).all().all():
        raise ValueError("Policy inputs must be finite. Check the feature mart and model scores.")
    if not frame[["pd_hat", "pd_lr"]].apply(lambda col: col.between(0, 1).all()).all():
        raise ValueError("PDs must be probabilities.")
    frame["rule_score"] = _rule_score(frame)
    frame["month"] = pd.to_datetime(frame.app_date).dt.to_period("M").astype(str)
    train, select, test = (frame.loc[frame.split.eq(k)].reset_index(drop=True)
                           for k in ["train", "selection", "test"])
    if min(map(len, (train, select, test))) == 0:
        raise ValueError("Missing train, selection or test split.")
    # Dynamic loss appetite is fixed using only fully seasoned training vintages.
    blind_loss = float(np.average(train.bad, weights=train.request_usd) * BASE.severity_per_bad)
    if blind_loss <= 0:
        raise ValueError("Training vintages must have observed bad loans.")
    caps = {"approval_rate_min": 0.60, "loss_rate_max": 0.85 * blind_loss, "ead_share_max": 0.65}
    scenarios = {
        "base": BASE,
        "higher_loss_severity": replace(BASE, severity_per_bad=0.55),
        "higher_funding_rate": replace(BASE, funding_rate=0.0225),
        "lower_yield": replace(BASE, good_loan_yield=0.05),
        "cut_tier_higher_loss": replace(BASE, cut_loss_multiplier=1.35),
    }
    summary = {
        "assumptions": asdict(BASE), "constraints": caps, "train_full_offer_loss_rate": blind_loss,
        "thresholds": {}, "selection": {}, "test": {}, "paired_bootstrap": {}, "sensitivity": [],
        "bootstrap_replicates": BOOT_REPS, "bootstrap_seed": BOOT_SEED,
    }
    frontiers, monthly, by_region, fractions = [], [], [], {}
    decisions = test[["app_id", "merchant_id", "app_date", "region", "request_usd", "bad",
                      "pd_hat", "pd_lr", "rule_score"]].copy()
    for method in METHODS:
        rule, frontier = _select(method, train, select, caps)
        frontiers.append(frontier)
        summary["thresholds"][method] = rule
        summary["selection"][method] = _evaluate(select, _apply(select, method, rule), caps)
        fraction = _apply(test, method, rule)
        fractions[method] = fraction
        summary["test"][method] = _evaluate(test, fraction, caps)
        for dimension, dest in [("month", monthly), ("region", by_region)]:
            for label, positions in test.groupby(dimension, sort=True).indices.items():
                metrics = _evaluate(test.iloc[positions], fraction[positions], caps)
                dest.append({dimension: label, "method": method, **metrics})
        for label, terms in scenarios.items():
            summary["sensitivity"].append({
                "scenario": label, "method": method, **asdict(terms),
                **_evaluate(test, fraction, caps, terms),
            })
        decisions[f"{method}_action"] = np.select(
            [fraction == 1, fraction > 0], ["FULL", "CUT"], "DECLINE")
        decisions[f"{method}_limit_usd"] = test.request_usd * fraction
        flows = _cashflows(test.request_usd.to_numpy(), test.bad.to_numpy(), fraction)
        decisions[f"{method}_ead_usd"] = flows["ead"]
        decisions[f"{method}_pnl_usd"] = flows["pnl"]
    for baseline in ["rules", "logistic"]:
        summary["paired_bootstrap"][f"tree_minus_{baseline}"] = _paired_intervals(
            test, fractions["tree"], fractions[baseline])
    tree_gates = {
        "selection_constraints_met": summary["selection"]["tree"]["feasible"],
        "oot_constraints_met": summary["test"]["tree"]["feasible"],
        "both_comparators_feasible_in_selection": all(
            summary["selection"][name]["feasible"] for name in ["rules", "logistic"]),
        "paired_pnl_lower_bound_above_rules": summary["paired_bootstrap"]["tree_minus_rules"]["pnl_usd"]["lo95"] > 0,
        "paired_pnl_lower_bound_above_logistic": summary["paired_bootstrap"]["tree_minus_logistic"]["pnl_usd"]["lo95"] > 0,
    }
    summary["go_live"] = {
        "next_step": "shadow_pilot" if all(tree_gates.values()) else "retain_challenger",
        "gates": tree_gates,
    }
    pd.concat(frontiers, ignore_index=True).to_csv(out_dir / "policy_frontier.csv", index=False)
    pd.DataFrame(monthly).to_csv(out_dir / "policy_monthly.csv", index=False)
    pd.DataFrame(by_region).to_csv(out_dir / "policy_regions.csv", index=False)
    pd.DataFrame(summary["sensitivity"]).to_csv(out_dir / "policy_sensitivity.csv", index=False)
    decisions.to_csv(out_dir / "policy_decisions.csv", index=False)
    (out_dir / "policy_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary
