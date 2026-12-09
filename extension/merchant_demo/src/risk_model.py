"""Out-of-time PD estimation, probability calibration and vintage monitoring."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


SEED = 40672
HORIZON_DAYS = 90
SNAPSHOT = "2026-04-30"
# Calendar windows are locked before training. Ends are exclusive.
WINDOWS = {
    "train": ("1900-01-01", "2024-01-01"),
    "calibration": ("2024-05-01", "2024-08-01"),
    "selection": ("2024-11-01", "2025-04-01"),
    "test": ("2025-07-01", "2026-01-01"),
}
MODEL_COLS = {"tree": "pd_hat", "logistic": "pd_lr"}


def _partition(dates):
    result = pd.Series("gap", index=dates.index, dtype=object)
    for name, (start, end) in WINDOWS.items():
        result.loc[(dates >= start) & (dates < end)] = name
    return result


def _metrics(labels, score):
    n = len(labels)
    bads = int(np.sum(labels))
    row = {"n": n, "bads": bads, "bad_rate": bads / n,
           "mean_pd": float(np.mean(score)), "brier": float(brier_score_loss(labels, score))}
    if 0 < bads < n:
        fpr, tpr, _ = roc_curve(labels, score)
        row.update(roc_auc=float(roc_auc_score(labels, score)),
                   average_precision=float(average_precision_score(labels, score)),
                   ks=float(np.max(tpr - fpr)))
    else:
        row.update(roc_auc=None, average_precision=None, ks=None)
    return row


def _bucket(score, inner_edges):
    # Equality goes to the higher band, identical in reference and monitoring.
    return np.searchsorted(inner_edges, np.asarray(score), side="right")


def _calibration_table(holdout, inner_edges):
    table = []
    bucket = _bucket(holdout.pd_hat, inner_edges)
    for b in np.unique(bucket):
        rows = holdout.loc[bucket == b]
        n = len(rows)
        rate = float(rows.bad.mean())
        z = 1.96
        den = 1 + z * z / n
        center = (rate + z * z / (2 * n)) / den
        half = z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / den
        table.append({"bin": int(b + 1), "n": n, "mean_pd": float(rows.pd_hat.mean()),
                      "bads": int(rows.bad.sum()), "bad_rate": rate,
                      "wilson_low": float(center - half), "wilson_high": float(center + half)})
    return table


def score_applications(frame, bundle):
    """Score application-time features, accepting frames without a label."""
    features = bundle["features"]
    missing = sorted(set(features) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing features: {missing}")
    scored = frame.copy()
    x = frame.loc[:, features]
    with threadpool_limits(limits=1):
        for name, output_col in MODEL_COLS.items():
            raw_score = bundle["models"][name].decision_function(x).reshape(-1, 1)
            scored[output_col] = bundle["calibrators"][name].predict_proba(raw_score)[:, 1]
    return scored


def monitor_snapshot(scored_test, bundle, as_of):
    """Monitor by origination month as of EOD; publish outcomes only for mature cohorts."""
    as_of = pd.Timestamp(as_of).normalize()
    dates = pd.to_datetime(scored_test.app_date)
    visible = scored_test.loc[dates <= as_of].copy()
    visible["month"] = dates.loc[visible.index].dt.to_period("M")
    ref = np.asarray(bundle["reference_counts"], dtype=float)
    bins = bundle["score_inner_edges"]
    ref_share = (ref + 0.5) / (ref.sum() + 0.5 * len(ref))
    output = []
    for month, rows in visible.groupby("month", sort=True):
        n = len(rows)
        observed = np.bincount(_bucket(rows.pd_hat, bins), minlength=len(ref))
        share = (observed + 0.5) / (n + 0.5 * len(ref))
        psi = float(np.sum((share - ref_share) * np.log(share / ref_share)))
        psi_alert = "RED" if psi >= 0.25 else ("AMBER" if psi >= 0.10 else "GREEN")
        if n < 200:
            psi_alert = "LOW_N"
        partner_baseline = bundle["partner_share_baseline"]
        partner_share = float(rows.f_is_partner.mean()) if partner_baseline is not None else None
        share_delta = partner_share - partner_baseline if partner_share is not None else None
        channel_flag = "UNAVAILABLE"
        if share_delta is not None:
            channel_flag = "RED" if abs(share_delta) >= 0.20 else ("AMBER" if abs(share_delta) >= 0.10 else "GREEN")
            if n < 200:
                channel_flag = "LOW_N"
        # Conservative: use calendar vintage end, including any not-yet-seen applicants.
        mature_on = month.end_time.normalize() + pd.Timedelta(days=HORIZON_DAYS)
        mature = as_of >= mature_on
        expected = float(rows.pd_hat.mean())
        bad_rate = float(rows.bad.mean()) if mature else None
        bads = int(rows.bad.sum()) if mature else None
        oe = bad_rate / expected if mature and expected > 0 else None
        flag = "PENDING"
        if mature:
            flag = "LOW_N" if n < 250 or n * expected < 10 else "GREEN"
            if flag == "GREEN" and oe is not None and abs(bad_rate - expected) >= 0.015:
                if oe > 1.3:
                    flag = "UNDERPREDICT"
                elif oe < 0.7:
                    flag = "OVERPREDICT"
        output.append({"month": str(month), "as_of": as_of.date().isoformat(), "n": n,
                       "mean_pd": expected, "score_psi": psi, "psi_alert": psi_alert,
                       "partner_share": partner_share, "partner_share_baseline": partner_baseline,
                       "partner_share_delta": share_delta, "channel_alert": channel_flag,
                       "latest_label_date": mature_on.date().isoformat(), "mature": bool(mature),
                       "bads": bads, "bad_rate": bad_rate, "oe_ratio": oe,
                       "calibration_alert": flag})
        if partner_baseline is not None:
            for is_partner, channel in [(1, "partner"), (0, "direct")]:
                group = rows.loc[rows.f_is_partner.eq(is_partner)]
                output[-1][f"{channel}_n"] = len(group)
                output[-1][f"{channel}_mean_pd"] = float(group.pd_hat.mean()) if len(group) else None
                output[-1][f"{channel}_bad_rate"] = float(group.bad.mean()) if mature and len(group) else None
    return output


def fit_score(df: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Fit on historical cohorts and return scored rows plus reproducible diagnostics."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.to_datetime(df["app_date"], errors="raise")
    if dates.isna().any() or df.app_id.isna().any() or df.app_id.duplicated().any():
        raise ValueError("Each application needs a unique ID and a valid observation date.")
    if not df.bad.isin([0, 1]).all():
        raise ValueError("Expected matured binary 90-day outcomes.")
    features = sorted(c for c in df.columns if c.startswith("f_"))
    if not features or any(not pd.api.types.is_numeric_dtype(df[c]) for c in features):
        raise ValueError("Expected numeric application-time f_* features.")
    split = _partition(dates)
    masks = {name: split.eq(name) for name in WINDOWS}
    for name, mask in masks.items():
        if df.loc[mask, "bad"].nunique() != 2:
            raise ValueError(f"The {name} split must contain both classes.")
    for previous, following in zip(list(WINDOWS)[:-1], list(WINDOWS)[1:]):
        mature = dates[masks[previous]].max() + pd.Timedelta(days=HORIZON_DAYS)
        if mature >= dates[masks[following]].min():
            raise ValueError(f"{previous} labels were unavailable before {following}.")
    if dates[masks["test"]].max() + pd.Timedelta(days=HORIZON_DAYS) > pd.Timestamp(SNAPSHOT):
        raise ValueError("The final evaluation snapshot contains immature test labels.")

    x = df.loc[:, features]
    y = df.bad.astype("int8")
    train, cal = masks["train"], masks["calibration"]
    bundle = {
        "sklearn_version": sklearn.__version__, "features": features,
        "models": {
            "tree": HistGradientBoostingClassifier(
                learning_rate=0.065, max_iter=130, max_leaf_nodes=12, min_samples_leaf=75,
                l2_regularization=5.0, early_stopping=False, random_state=SEED),
            "logistic": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                      StandardScaler(), LogisticRegression(max_iter=500, C=1.0)),
        },
        "calibrators": {},
    }
    with threadpool_limits(limits=1):
        for name, model in bundle["models"].items():
            model.fit(x.loc[train], y.loc[train])
            raw_score = model.decision_function(x.loc[cal]).reshape(-1, 1)
            calibrator = LogisticRegression(C=1000, max_iter=500)
            bundle["calibrators"][name] = calibrator.fit(raw_score, y.loc[cal])
    scored = score_applications(df, bundle)
    scored["split"] = split
    ref_score = scored.loc[train, "pd_hat"]
    inner = np.unique(np.quantile(ref_score, np.arange(1, 10) / 10))
    bundle["score_inner_edges"] = inner
    bundle["reference_counts"] = np.bincount(_bucket(ref_score, inner), minlength=len(inner) + 1)
    bundle["partner_share_baseline"] = float(df.loc[train, "f_is_partner"].mean()) if "f_is_partner" in features else None
    test = scored.loc[masks["test"]]
    metric_rows, raw_rows = [], []
    for name, mask in masks.items():
        data = scored.loc[mask]
        for method, output_col in MODEL_COLS.items():
            metric_rows.append({"split": name, "model": method, **_metrics(data.bad, data[output_col])})
    with threadpool_limits(limits=1):
        for method, model in bundle["models"].items():
            p_raw = model.predict_proba(test[features])[:, 1]
            raw_rows.append({"split": "test", "model": method, **_metrics(test.bad, p_raw)})
        # Frozen model interpretation on selection only; test metrics are for reporting.
        selected = masks["selection"]
        perm = permutation_importance(bundle["models"]["tree"], x.loc[selected], y.loc[selected],
                                      scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1)
    importance = sorted(
        ({"feature": feature, "auc_drop_mean": float(mean), "auc_drop_sd": float(sd)}
         for feature, mean, sd in zip(features, perm.importances_mean, perm.importances_std)),
        key=lambda row: row["auc_drop_mean"], reverse=True)
    calibration = _calibration_table(test, inner)
    region = [{"region": str(segment), **_metrics(rows.bad, rows.pd_hat)}
              for segment, rows in test.groupby("region", sort=True)]
    ece = sum(r["n"] * abs(r["mean_pd"] - r["bad_rate"]) for r in calibration) / len(test)
    diag = {
        "label_horizon_days": HORIZON_DAYS, "snapshot": SNAPSHOT, "seed": SEED,
        "features": features, "windows_end_exclusive": WINDOWS, "metrics": metric_rows,
        "test_uncalibrated": raw_rows, "test_ece": float(ece),
        "calibration": calibration, "importance": importance, "region_test": region,
        "reference_pd_inner_edges": inner.tolist(),
        "monitor": monitor_snapshot(test, bundle, SNAPSHOT),
        "monitor_at_test_close": monitor_snapshot(test, bundle, "2025-12-31"),
        "split_counts": {str(k): int(v) for k, v in split.value_counts().items()},
        "sklearn_version": sklearn.__version__,
    }
    for key, filename in [("metrics", "model_metrics"), ("calibration", "calibration"),
                          ("importance", "feature_importance"), ("monitor", "score_monitor"),
                          ("monitor_at_test_close", "score_monitor_at_test_close"),
                          ("region_test", "region_model_metrics")]:
        pd.DataFrame(diag[key]).to_csv(out_dir / f"{filename}.csv", index=False)
    joblib.dump(bundle, out_dir / "risk_model.joblib", compress=3)
    (out_dir / "model_diagnostics.json").write_text(
        json.dumps(diag, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return scored, diag
