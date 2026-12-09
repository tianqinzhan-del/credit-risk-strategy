"""Fixed-window SBA charge-off ranking, calibration and vintage diagnostics."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import NormalDist

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits

SEED = 40672
HORIZON = pd.Timedelta(days=730)
SNAPSHOT = "2026-09-30"
WINDOWS = {
    "train": ("2012-01", "2015-12"),
    "calibration": ("2018-01", "2018-12"),
    "selection": ("2021-01", "2021-06"),
    "test": ("2023-07", "2024-06"),
}
# Explicit allowlist. In particular, never infer the input list from prefixes.
NUMERIC = ["f_log_gross", "f_guarantee_share", "f_approval_lag_days"]
CATEGORICAL = ["c_sector", "c_program", "c_rate_type", "c_revolver", "c_business_type", "c_age"]
RATES = {"monthly_rank": ["f_rate_rank"], "without_rate": [], "absolute_rate": ["f_initial_rate"]}
MAIN = "monthly_rank"


def _end_of_month(month):
    return pd.Period(month, freq="M").end_time.normalize()


def _validate(frame):
    if frame.row_id.isna().any() or not frame.row_id.is_unique:
        raise ValueError("Each loan must have a unique row_id")
    if not frame.bad.isin([0, 1]).all() or set(frame.split.unique()) != set(WINDOWS):
        raise ValueError("Expected complete binary outcomes and four windows")
    masks = {name: frame.split.eq(name).to_numpy() for name in WINDOWS}
    previous_maturity = None
    for name, (first, last) in WINDOWS.items():
        block = frame.loc[masks[name], ["month", "bad"]]
        if block.month.isna().any() or not block.month.between(first, last).all():
            raise ValueError(f"Out-of-window month in {name}")
        if block.bad.nunique() < 2:
            raise ValueError(f"Need both outcome classes in {name}")
        if previous_maturity is not None and previous_maturity >= pd.Period(first, "M").start_time:
            raise ValueError("Previous labels incomplete at the next window")
        previous_maturity = _end_of_month(last) + HORIZON
    if previous_maturity > pd.Timestamp(SNAPSHOT):
        raise ValueError("Final cohort is not mature")
    return masks


def _inputs(frame, features):
    missing = set(features).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    x = frame.loc[:, features].copy()
    for field in features:
        if field in CATEGORICAL:
            x[field] = x[field].astype("string").fillna("Unknown").astype(object)
        else:
            x[field] = pd.to_numeric(x[field], errors="raise").astype("float64")
            if np.isinf(x[field]).any():
                raise ValueError(f"Unexpected infinity in {field}")
    # Days are skewed; prevent a small number of long lags dominating linear scores.
    if (x.f_approval_lag_days < 0).any():
        raise ValueError("Disbursement precedes approval")
    x["f_approval_lag_days"] = np.log1p(x.f_approval_lag_days)
    if "f_rate_rank" in x and not x.f_rate_rank.dropna().between(0, 1).all():
        raise ValueError("Rate rank must be in [0,1]")
    return x


def _estimators(numbers):
    numeric_lr = make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                            keep_empty_features=True), StandardScaler())
    prep_lr = ColumnTransformer([
        ("numeric", numeric_lr, numbers),
        ("factor", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ], sparse_threshold=1.0)
    # Treat business categories as unordered. Unseen values at scoring become NaNs.
    prep_tree = ColumnTransformer([
        ("numeric", "passthrough", numbers),
        ("factor", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                  max_categories=200), CATEGORICAL),
    ])
    tree = HistGradientBoostingClassifier(
        categorical_features=[False] * len(numbers) + [True] * len(CATEGORICAL),
        max_iter=85, max_leaf_nodes=10, min_samples_leaf=250, learning_rate=0.055,
        l2_regularization=8.0, early_stopping=False, random_state=SEED)
    return {"lr": make_pipeline(prep_lr, LogisticRegression(C=0.5, max_iter=500, tol=1e-6)),
            "tree": make_pipeline(prep_tree, tree)}


def _fit(frame, masks, variant):
    numeric = NUMERIC + RATES[variant]
    features = numeric + CATEGORICAL
    train, cal = masks["train"], masks["calibration"]
    x_train = _inputs(frame.loc[train], features)
    x_cal = _inputs(frame.loc[cal], features)
    models = _estimators(numeric)
    calibrators = {}
    for name, model in models.items():
        model.fit(x_train, frame.bad.loc[train].to_numpy())
        raw = model.decision_function(x_cal).reshape(-1, 1)
        calibrators[name] = LogisticRegression(C=100, max_iter=300, tol=1e-8).fit(
            raw, frame.bad.loc[cal].to_numpy())
    return {"sklearn_version": sklearn.__version__, "features": features,
            "models": models, "calibrators": calibrators, "variant": variant}


def score_loans(frame, bundle):
    """Score a month-end portfolio. Only the frozen feature columns are read."""
    x = _inputs(frame, bundle["features"])
    scored = frame.copy()
    with threadpool_limits(limits=2):
        for name, model in bundle["models"].items():
            raw = model.decision_function(x).reshape(-1, 1)
            scored["p_" + name] = bundle["calibrators"][name].predict_proba(raw)[:, 1]
    return scored


def _metrics(y, probability):
    count = len(y)
    events = int(np.sum(y))
    mean = float(np.mean(probability))
    rate = events / count
    result = {"n": count, "events": events, "event_rate": rate, "mean_pd": mean,
              "oe": rate / mean if mean > 0 else None, "brier": float(brier_score_loss(y, probability)),
              "auc": None, "ap": None, "ks": None}
    if 0 < events < count:
        fpr, tpr, _ = roc_curve(y, probability)
        result.update(auc=float(roc_auc_score(y, probability)),
                      ap=float(average_precision_score(y, probability)), ks=float(max(tpr - fpr)))
    return result


def paired_auc_difference(labels, tree, lr):
    """Paired DeLong comparison for frozen rankings, with half credit for ties."""
    y = np.asarray(labels)
    positive = y == 1
    cases, controls = int(positive.sum()), int((~positive).sum())
    if not np.isin(y, [0, 1]).all() or min(cases, controls) < 2:
        raise ValueError("DeLong requires at least two observations of both classes")

    def placements(score):
        score = np.asarray(score, dtype=float)
        if score.shape != y.shape or not np.isfinite(score).all():
            raise ValueError("Expected one finite score per loan")
        a, b = score[positive], score[~positive]
        sorted_a, sorted_b = np.sort(a), np.sort(b)
        wins_cases = (np.searchsorted(sorted_b, a, side="left")
                      + np.searchsorted(sorted_b, a, side="right")) / (2 * controls)
        wins_controls = 1 - (np.searchsorted(sorted_a, b, side="left")
                             + np.searchsorted(sorted_a, b, side="right")) / (2 * cases)
        return wins_cases, wins_controls

    tree_cases, tree_controls = placements(tree)
    lr_cases, lr_controls = placements(lr)
    case_delta, control_delta = tree_cases - lr_cases, tree_controls - lr_controls
    estimate = float(case_delta.mean())
    observed = roc_auc_score(y, tree) - roc_auc_score(y, lr)
    if not np.allclose([estimate, control_delta.mean()], observed, rtol=0, atol=1e-12):
        raise ValueError("Paired placements disagree with AUC contrast")
    se = float(np.sqrt(case_delta.var(ddof=1) / cases + control_delta.var(ddof=1) / controls))
    half = NormalDist().inv_cdf(0.975) * se
    return {"contrast": "tree_minus_lr", "estimate": estimate, "lower95": estimate - half,
            "upper95": estimate + half, "standard_error": se, "events": cases,
            "non_events": controls, "method": "Paired DeLong normal interval, independent loans"}


def _bins(score, edges):
    return np.searchsorted(edges, score, side="right")


def _counts(score, edges):
    return np.bincount(_bins(score, edges), minlength=len(edges) + 1)


def _reference(score):
    edges = np.unique(np.quantile(score, np.arange(1, 10) / 10))
    return {"edges": edges.tolist(), "counts": _counts(score, edges).tolist()}


def _psi(score, reference):
    observed = _counts(score, reference["edges"]) + 0.5
    expected = np.array(reference["counts"]) + 0.5
    actual, baseline = observed / observed.sum(), expected / expected.sum()
    return float(np.sum((actual - baseline) * np.log(actual / baseline)))


def _feature_drift(train, selection, test, features):
    """Compare each observed input to its policy-window distribution, including missing values."""
    rows = []
    for name in features:
        base, current = selection[name], test[name]
        if name in CATEGORICAL:
            a = base.astype("string").fillna("Unknown")
            b = current.astype("string").fillna("Unknown")
            labels = sorted(set(a) | set(b))
            ref = a.value_counts().reindex(labels, fill_value=0).to_numpy()
            seen = b.value_counts().reindex(labels, fill_value=0).to_numpy()
            missing_ref, missing_test = a.eq("Unknown").mean(), b.eq("Unknown").mean()
            new_share = float((~b.isin(a.unique())).mean())
            trained = train[name].astype("string").fillna("Unknown").unique()
            unseen_share = float((~b.isin(trained)).mean())
        else:
            ref_values, test_values = base.dropna().to_numpy(float), current.dropna().to_numpy(float)
            edges = np.unique(np.quantile(ref_values, np.arange(1, 10) / 10)) if len(ref_values) else []
            ref = np.r_[_counts(ref_values, edges), base.isna().sum()]
            seen = np.r_[_counts(test_values, edges), current.isna().sum()]
            missing_ref, missing_test = base.isna().mean(), current.isna().mean()
            new_share, unseen_share = None, None
        a_share, b_share = (ref + 0.5) / (ref + 0.5).sum(), (seen + 0.5) / (seen + 0.5).sum()
        psi = float(np.sum((b_share - a_share) * np.log(b_share / a_share)))
        rows.append({"feature": name, "psi": psi, "selection_missing_rate": float(missing_ref),
                     "test_missing_rate": float(missing_test), "new_category_rate": new_share,
                     "unseen_in_training_rate": unseen_share})
    return sorted(rows, key=lambda row: row["psi"], reverse=True)


def _guarantee_mix(selection, test):
    """Economic bands for interpretation, separate from empirical PSI cut points."""
    bands = ["below_75", "75_to_below_85", "85_to_below_90", "90_or_higher", "missing"]
    rows = []
    for stage, frame in [("selection", selection), ("test", test)]:
        # Published guarantee USD may differ from an exact fraction by cent rounding.
        fraction = frame.f_guarantee_share.round(4)
        labels = pd.cut(fraction, [-np.inf, 0.75, 0.85, 0.90, np.inf],
                        right=False, labels=bands[:-1]).astype("string").fillna("missing")
        for band in bands:
            loans = frame.loc[labels.eq(band)]
            n = len(loans)
            rows.append({"split": stage, "band": band, "n": n, "share": n / len(frame),
                         "events": int(loans.bad.sum()),
                         "event_rate": float(loans.bad.mean()) if n else None,
                         "tree_mean_pd": float(loans.p_tree.mean()) if n else None})
    return rows


def monitor_as_of(test, references, as_of):
    """Hide immature outcomes. Reference bins and frequencies are policy-window only."""
    cutoff = pd.Timestamp(as_of).normalize()
    records = []
    for month, block in test.groupby("month", sort=True):
        decision_day = _end_of_month(month)
        if decision_day > cutoff:
            continue
        mature_on = decision_day + HORIZON
        for name, ref in references.items():
            p = block["p_" + name].to_numpy()
            psi = _psi(p, ref)
            severity = "RED" if psi >= 0.25 else ("AMBER" if psi >= 0.10 else "GREEN")
            row = {"model": name, "month": str(month), "n": len(p), "mean_pd": float(p.mean()),
                   "psi": psi, "psi_alert": "LOW_N" if len(p) < 200 else severity,
                   "mature_on": mature_on.date().isoformat(), "as_of": cutoff.date().isoformat(),
                   "mature": cutoff >= mature_on, "calibration_alert": "PENDING",
                   "event_rate": None, "events": None, "oe": None, "auc": None, "ks": None,
                   "ap": None, "brier": None}
            if row["mature"]:
                row.update(_metrics(block.bad.to_numpy(), p))
                ratio = row["oe"]
                if p.sum() < 10 or ratio is None:
                    row["calibration_alert"] = "LOW_N"
                elif ratio > 1.3:
                    row["calibration_alert"] = "UNDERPREDICT"
                elif ratio < 0.7:
                    row["calibration_alert"] = "OVERPREDICT"
                else:
                    row["calibration_alert"] = "GREEN"
            records.append(row)
    return records


def _reliability(test, name, ref):
    p = test["p_" + name].to_numpy()
    bins = _bins(p, ref["edges"])
    y = test.bad.to_numpy()
    rows = []
    for band in np.unique(bins):
        member = bins == band
        n = int(member.sum())
        rate = float(y[member].mean())
        z = 1.96
        center = (rate + z*z/(2*n)) / (1 + z*z/n)
        half = z * np.sqrt(rate*(1-rate)/n + z*z/(4*n*n)) / (1 + z*z/n)
        rows.append({"model": name, "bin": int(band + 1), "n": n, "events": int(y[member].sum()),
                     "mean_pd": float(p[member].mean()), "event_rate": rate,
                     "wilson_low": float(max(0, center - half)), "wilson_high": float(min(1, center + half))})
    return rows


def _importance(selection, bundle):
    x = _inputs(selection, bundle["features"])
    y = selection.bad.to_numpy()
    results = []
    for name, model in bundle["models"].items():
        perm = permutation_importance(model, x, y, scoring="roc_auc", n_repeats=3,
                                      n_jobs=1, random_state=SEED)
        for field, value, sd in zip(x.columns, perm.importances_mean, perm.importances_std):
            results.append({"model": name, "feature": field, "auc_drop": float(value), "sd": float(sd)})
    return sorted(results, key=lambda row: (row["model"], -row["auc_drop"]))


def fit_score(df: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Train and calibrate two prespecified models; reserve later windows for diagnostics."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    masks = _validate(df)
    with threadpool_limits(limits=2):
        bundle = _fit(df, masks, MAIN)
        scored = score_loans(df, bundle)
        selection, test = (scored.loc[masks[k]] for k in ("selection", "test"))
        models = bundle["models"]
        refs = {k: _reference(selection["p_" + k].to_numpy()) for k in models}
        bundle["references"] = refs
        metrics = {}
        for window, mask in masks.items():
            rows = scored.loc[mask]
            metrics[window] = {k: _metrics(rows.bad.to_numpy(), rows["p_" + k].to_numpy())
                               for k in models}
        x_test = _inputs(test, bundle["features"])
        for name, model in models.items():
            raw = model.predict_proba(x_test)[:, 1]
            metrics["test"][name]["raw_brier"] = float(brier_score_loss(test.bad, raw))
            metrics["test"][name]["raw_mean_pd"] = float(raw.mean())
        sensitivity = []
        for variant in RATES:
            if variant == MAIN:
                sample = test
            else:
                alternative = _fit(df, masks, variant)
                sample = score_loans(df.loc[masks["test"]], alternative)
            for name in models:
                values = _metrics(sample.bad.to_numpy(), sample["p_" + name].to_numpy())
                sensitivity.append({"variant": variant, "model": name, **values})
        importance = _importance(selection, bundle)
    monthly = monitor_as_of(test, refs, SNAPSHOT)
    drift = _feature_drift(df.loc[masks["train"]], selection, test, bundle["features"])
    guarantee_mix = _guarantee_mix(selection, test)
    paired_auc = paired_auc_difference(test.bad, test.p_tree, test.p_lr)
    calibration = [row for name in models for row in _reliability(test, name, refs[name])]
    diag = {
        "window_months_inclusive": WINDOWS, "snapshot": SNAPSHOT, "seed": SEED,
        "sklearn_version": sklearn.__version__, "features": bundle["features"], "metrics": metrics,
        "calibrator": {name: {"slope": float(m.coef_[0, 0]), "intercept": float(m.intercept_[0])}
                       for name, m in bundle["calibrators"].items()},
        "reference_window": "selection", "references": refs, "monthly": monthly,
        "calibration": calibration, "importance": importance, "sensitivity": sensitivity, "drift": drift,
        "paired_auc": paired_auc, "guarantee_mix": guarantee_mix,
    }
    metric_rows = [{"split": split, "model": name, **values}
                   for split, group in metrics.items() for name, values in group.items()]
    for file, records in [("model_metrics", metric_rows), ("score_monitor", monthly),
                          ("score_monitor_at_close", monitor_as_of(test, refs, _end_of_month(WINDOWS["test"][1]))),
                          ("feature_drift", drift), ("guarantee_mix", guarantee_mix),
                          ("paired_auc", [paired_auc]),
                          ("calibration", calibration), ("feature_importance", importance),
                          ("rate_sensitivity", sensitivity)]:
        pd.DataFrame(records).to_csv(out_dir / f"{file}.csv", index=False)
    joblib.dump(bundle, out_dir / "risk_models.joblib", compress=3)
    (out_dir / "model_summary.json").write_text(
        json.dumps(diag, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    return scored, diag
