"""Pre-score incident handling using another query against the as-of ledger."""
from contextlib import closing
import json
from math import sqrt
from pathlib import Path
import sqlite3

import joblib
import numpy as np
import pandas as pd

from .policy import _apply
from .portfolio_data import SQL
from .risk_model import score_applications


TOLERANCE_DAYS = 0.02
MIN_WEEKS = 3
WITHHELD_MODULUS = 50

# rank=1 identifies an eligible latest statement for the paired omission drill.
# Keep applications with no surviving statement so the manual queue includes them.
REFERENCE_SQL = """
WITH study AS (
    SELECT app_id,merchant_id,app_date FROM applications
    WHERE app_date >= '2025-07-01' AND app_date < '2026-01-01'
), available AS (
    SELECT s.app_id,w.orders,w.gross_usd,w.mean_settle_days,
           row_number() OVER (PARTITION BY s.app_id ORDER BY w.week_end DESC) AS recency
    FROM study AS s JOIN payment_weeks AS w ON w.merchant_id=s.merchant_id
    WHERE w.week_end >= date(s.app_date,'-30 days') AND w.week_end < s.app_date
      AND w.published_on < s.app_date
), common_ledger AS (
    SELECT * FROM available
    WHERE :drop_mod = 0 OR app_id % :drop_mod <> 0 OR recency > 1
)
SELECT s.app_id, count(w.recency) AS ref_weeks, coalesce(sum(w.orders),0) AS ref_orders,
       sum(w.gross_usd) AS ref_gmv,
       sum(w.mean_settle_days*w.orders)/nullif(1.0*sum(w.orders),0) AS ref_days
FROM study AS s LEFT JOIN common_ledger AS w ON w.app_id=s.app_id
GROUP BY s.app_id
"""


def reconcile(features, reference):
    """Compare incoming fields with eligible weekly statements, using no labels."""
    if "bad" in features.columns:
        raise ValueError("Reconciliation takes decision-time inputs only")
    rows = features.merge(reference, on="app_id", how="left", validate="one_to_one")
    complete = (
        rows.ref_weeks.ge(MIN_WEEKS) & rows.ref_orders.gt(0) & rows.ref_days.gt(0)
        & np.isfinite(rows.ref_days)
        & (rows.f_gmv_30d - rows.ref_gmv).abs().le(0.011)
    )
    reported = rows.f_settle_lag_30d
    rows["reported_lag_days"] = reported.copy()
    rows["reported_minus_reference_days"] = reported - rows.ref_days
    mismatch = complete & (~np.isfinite(reported) | (reported - rows.ref_days).abs().gt(TOLERANCE_DAYS + 1e-10))
    rows["control_status"] = np.select([~complete, mismatch], ["REVIEW", "REPLACE"], "PASS")
    rows.loc[mismatch, "f_settle_lag_30d"] = rows.loc[mismatch, "ref_days"]
    rows.loc[~complete, "f_settle_lag_30d"] = np.nan
    return rows


def _decisions(rows, bundle, rule):
    # The scorer is deliberately never called on any unresolved manual case.
    eligible = rows.loc[rows.control_status.ne("REVIEW")]
    actions = pd.Series("REVIEW", index=rows.app_id, name="action")
    if len(eligible):
        scored = score_applications(eligible, bundle)
        fraction = _apply(scored, "tree", rule)
        actions.loc[eligible.app_id] = np.select([fraction == 1, fraction > 0], ["FULL", "CUT"], "DECLINE")
    return actions


def _metrics(actions, baseline):
    manual = actions.eq("REVIEW")
    approved = actions.isin(["FULL", "CUT"])
    return {
        "n": len(actions), "approved": int(approved.sum()), "manual": int(manual.sum()),
        "automatic_approval_share": float(approved.mean()),
        "final_approval_bounds": [float(approved.mean()), float((approved | manual).mean())],
        "unresolved_or_changed_from_clean": int(actions.ne(baseline).sum()),
        "automatic_changed_from_clean": int((~manual & actions.ne(baseline)).sum()),
    }


def run_settlement_control(warehouse: Path, out_dir: Path, policy: dict) -> dict:
    out_dir, warehouse = Path(out_dir), Path(warehouse)
    db = warehouse / "merchant_credit.sqlite" if warehouse.is_dir() else warehouse
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.create_function("sqrt", 1, sqrt, deterministic=True)
        feature_sql = (SQL / "02_features.sql").read_text(encoding="utf-8").rstrip().rstrip(";")
        features = pd.read_sql_query(
            f"SELECT * FROM ({feature_sql}) WHERE app_date >= ? AND app_date < ?",
            conn, params=("2025-07-01", "2026-01-01"))
        references = {m: pd.read_sql_query(REFERENCE_SQL, conn, params={"drop_mod": m})
                      for m in (0, WITHHELD_MODULUS)}
    bundle = joblib.load(out_dir / "risk_model.joblib")
    rule = policy["thresholds"]["tree"]
    incident = features.copy()
    partner = incident.f_is_partner.eq(1)
    incident.loc[partner, "f_settle_lag_30d"] += 1.0
    affected_ids = set(features.loc[partner, "app_id"])
    baseline = _decisions(features.assign(control_status="PASS"), bundle, rule)
    if int(baseline.isin(["FULL", "CUT"]).sum()) != round(policy["test"]["tree"]["approval_rate"] * len(baseline)):
        raise ValueError("Clean approval count differs from frozen test report")
    summary = {
        "period": ["2025-07", "2025-12"], "n": len(features), "faulty_partner_inputs": len(affected_ids),
        "duration_tolerance_days": TOLERANCE_DAYS, "minimum_reference_weeks": MIN_WEEKS,
        "withheld_latest_statement_modulus": WITHHELD_MODULUS, "scenarios": {},
    }
    raw_fault = _decisions(incident.assign(control_status="PASS"), bundle, rule)
    summary["scenarios"]["incident_no_control"] = _metrics(raw_fault, baseline)
    for name, inputs, modulus in [("clean", features, 0), ("incident_repaired", incident, 0),
                                  ("incident_incomplete_ledger", incident, WITHHELD_MODULUS)]:
        rows = reconcile(inputs, references[modulus])
        actions = _decisions(rows, bundle, rule)
        corrected = set(rows.loc[rows.control_status.eq("REPLACE"), "app_id"])
        truth = set() if name == "clean" else affected_ids
        held = set(rows.loc[rows.control_status.eq("REVIEW"), "app_id"])
        tp = len(corrected & truth)
        traces = []
        for status, group in rows.groupby("control_status", sort=True):
            # Prefer an application whose raw action differed during the incident.
            changed = group.loc[group.app_id.isin(raw_fault.index[raw_fault.ne(baseline)])]
            row = (changed if len(changed) else group).iloc[0]
            app_id = int(row.app_id)
            traces.append({
                "app_id": app_id, "status": status, "reported_lag_days": float(row.reported_lag_days),
                "reference_lag_days": float(row.ref_days) if pd.notna(row.ref_days) else None,
                "reference_weeks": int(row.ref_weeks), "reported_gmv_usd": float(row.f_gmv_30d),
                "reference_gmv_usd": float(row.ref_gmv) if pd.notna(row.ref_gmv) else None,
                "clean_action": baseline.at[app_id], "controlled_action": actions.at[app_id],
                "incoming_action_before_control": baseline.at[app_id] if name == "clean" else raw_fault.at[app_id],
            })
        summary["scenarios"][name] = {
            **_metrics(actions, baseline),
            "pass": int(rows.control_status.eq("PASS").sum()),
            "detected_and_repaired": len(corrected), "confirmed_faults": tp,
            "false_alarms": len(corrected - truth), "unresolved_faults_in_manual_queue": len(held & truth),
            "missed_faults_released": len(truth - corrected - held),
            "confirmed_repair_recall": tp / len(truth) if truth else None,
            "examples": traces,
        }
    (out_dir / "settlement_control.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return summary
