"""Minimize SBA releases, then build the month-end cohort and event labels in SQL."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SQL = ROOT / "sql"
SOURCE = "https://data.sba.gov/sites/default/files/uploaded_resources/"
FILES = [
    ("FOIA_7a_FY2010_FY2019_asof_260930.csv",
     "39aa32b71fb5dbb4bfb178c9b3d597c92bb6903622027c2f8360d13e57d0abb2"),
    ("FOIA_7a_FY2020_Present_asof_260930.csv",
     "b56194df6da2c22c318fcfc9f8f087152bc54e2be391c4cc70316514c37ef8e6"),
]
RAW_FIELDS = [
    "AsOfDate", "Program", "ApprovalDate", "FirstDisbursementDate", "GrossApproval",
    "SBAGuaranteedApproval", "ProcessingMethod", "InitialInterestRate", "TermInMonths",
    "FixedorVariableInterestInd", "NaicsCode", "BusinessType", "BusinessAge",
    "RevolverStatus", "LoanStatus", "PaidInFullDate", "ChargeOffDate", "GrossChargeOffAmount",
]
SNAPSHOT = "2026-09-30"
SHUFFLE_SEED = 367941
ARCHIVE_NAME = "sba_month_end.csv.gz"
MANIFEST_NAME = "sba_manifest.json"


def _sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _date(values):
    return pd.to_datetime(values, format="%Y-%m-%d", errors="coerce")


def _age_band(values):
    # The release changed the available answers. Keep comparable broad bands.
    values = values.fillna("").str.strip()
    return np.select([
        values.str.startswith("Startup"), values.eq("Change of Ownership"),
        values.str.startswith("New"),
        values.str.startswith(("Existing", "Less than")),
    ], ["Startup", "Change", "New", "Established"], default="Unknown")


def _minimize(raw):
    disbursed = _date(raw.FirstDisbursementDate)
    month = disbursed.dt.strftime("%Y-%m")
    selected = (month.between("2012-01", "2015-12") | month.between("2018-01", "2018-12")
                | month.between("2021-01", "2021-06") | month.between("2023-07", "2024-06"))
    audit = {"raw_rows": len(raw), "no_first_disbursement": int(disbursed.isna().sum()),
             "outside_windows": int((~selected & disbursed.notna()).sum()),
             "in_windows": int(selected.sum())}
    if not raw.AsOfDate.eq(SNAPSHOT).all() or not raw.Program.str.strip().eq("7A").all():
        raise ValueError("Unexpected SBA program or as-of date")
    raw = raw.loc[selected]
    funded, month = disbursed.loc[selected], month.loc[selected]
    anchor = funded + pd.offsets.MonthEnd(0)
    pay, charge = _date(raw.PaidInFullDate), _date(raw.ChargeOffDate)
    invalid = ((raw.PaidInFullDate.notna() & pay.isna())
               | (raw.ChargeOffDate.notna() & charge.isna())
               | (pay < funded) | (charge < funded) | (pay > SNAPSHOT) | (charge > SNAPSHOT))
    term = pd.to_numeric(raw.TermInMonths, errors="coerce")
    check_term = month.lt("2016-01") & term.gt(0)
    short_program = raw.ProcessingMethod.str.strip().replace({
        "SBA Express Program": "Express", "Preferred Lenders Program": "Preferred",
        "7a General": "General", "Small Loan Advantage Initiative": "Advantage",
        "Community Advantage Initiative": "Community",
    })
    short_program = short_program.where(short_program.isin(
        ["Express", "Preferred", "General", "Advantage", "Community"]), "Other")
    rows = pd.DataFrame({
        "month": month, "approval_lag": (funded - _date(raw.ApprovalDate)).dt.days,
        "gross_usd": pd.to_numeric(raw.GrossApproval, errors="coerce"),
        "guaranteed": pd.to_numeric(raw.SBAGuaranteedApproval, errors="coerce"),
        "rate": pd.to_numeric(raw.InitialInterestRate, errors="coerce"),
        "sector": raw.NaicsCode.str.strip().str.extract(r"^([1-9]\d)", expand=False),
        "program": short_program, "rate_type": raw.FixedorVariableInterestInd.str.strip(),
        "trade_program": raw.ProcessingMethod.str.contains(
            "International Trade|EWCP|Export Express", case=False, na=False).astype(int),
        "revolver": raw.RevolverStatus.str.strip(), "business_type": raw.BusinessType.str.strip(),
        "age_group": _age_band(raw.BusinessAge),
        "status": raw.LoanStatus.str.replace(r"\s+", "", regex=True).str.upper().fillna("UNKNOWN"),
        "pay_day": (pay - anchor).dt.days.astype("Int32"),
        "charge_day": (charge - anchor).dt.days.astype("Int32"),
        "charge_amount": pd.to_numeric(raw.GrossChargeOffAmount, errors="coerce"),
        "timing_error": invalid.astype(int),
        "audit_term_is_whole_year": term.mod(12).eq(0).astype("Int8").where(check_term),
    })
    return rows, audit


def prepare_from(paths):
    if len(paths) != 2:
        raise ValueError("Supply both dated files, FY2010–19 first")
    sources, pieces = [], []
    for path, (filename, digest) in zip(paths, FILES):
        if _sha(path) != digest:
            raise ValueError(f"Expected the 2026-09-30 snapshot of {filename}")
        counts = {}
        for raw in pd.read_csv(path, usecols=RAW_FIELDS, encoding="latin-1", dtype="string",
                               chunksize=100_000):
            rows, audit = _minimize(raw)
            if len(rows):
                pieces.append(rows)
            for field, value in audit.items():
                counts[field] = counts.get(field, 0) + value
        sources.append({"url": SOURCE + filename, "sha256": digest, "counts": counts})
    data = pd.concat(pieces, ignore_index=True)
    # Randomize the tie-break order. The exported ID contains no source identifier.
    order = np.random.default_rng(SHUFFLE_SEED).permutation(len(data))
    data = data.iloc[order].reset_index(drop=True)
    data.insert(0, "row_id", np.arange(1, len(data) + 1))
    DATA.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATA) as temp:
        archive = Path(temp) / ARCHIVE_NAME
        data.to_csv(archive, index=False, lineterminator="\n",
                    compression={"method": "gzip", "mtime": 0, "compresslevel": 4})
        manifest = {
            "as_of": SNAPSHOT, "catalog": "https://data.sba.gov/dataset/7a-504-foia",
            "license_as_listed": "U.S. Government Works", "sources": sources,
            "dictionary_url": SOURCE + "7a_504_foia_data_dictionary.xlsx",
            "dictionary_sha256": "777ba97a6f92e325f79905610816cb59d41f1971cd964c54dc30ef02730a3941",
            "shuffle_seed": SHUFFLE_SEED, "rows": len(data), "extract_sha256": _sha(archive),
        }
        target = Path(temp) / MANIFEST_NAME
        target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        archive.replace(DATA / ARCHIVE_NAME)
        target.replace(DATA / MANIFEST_NAME)


def _load_sql(conn, df):
    conn.create_function("ln", 1, math.log, deterministic=True)
    df.to_sql("loans", conn, index=False, if_exists="fail")
    conn.executescript((SQL / "01_cohort.sql").read_text(encoding="utf-8"))
    return pd.read_sql_query((SQL / "02_features.sql").read_text(encoding="utf-8"), conn)


def _audit(conn, frame, manifest):
    counts = {key: sum(s["counts"][key] for s in manifest["sources"])
              for key in manifest["sources"][0]["counts"]}
    if counts["raw_rows"] != counts["no_first_disbursement"] + counts["outside_windows"] + counts["in_windows"]:
        raise ValueError("Source flow does not reconcile")
    rows = pd.read_sql_query("""
        SELECT split, CASE WHEN eligibility='open' THEN outcome_quality ELSE eligibility END AS reason,
               count(*) AS n FROM review_pool GROUP BY 1,2 ORDER BY 1,2
    """, conn)
    by_split = {}
    for split, group in frame.groupby("split"):
        flow = rows.loc[rows.split.eq(split)]
        reasons = dict(zip(flow.reason, flow.n))
        retained = reasons.pop("observed")
        if len(group) != retained:
            raise ValueError("Unexpected change in group size")
        active = int(conn.execute("""
            SELECT count(*) FROM review_pool
            WHERE split=? AND status='EXEMPT' AND eligibility='open' AND outcome_quality='observed'
        """, (split,)).fetchone()[0])
        conflicting_closed_dates = int(conn.execute("""
            SELECT count(*) FROM review_pool WHERE split=? AND eligibility='closed_at_month_end'
                AND timing_error=1
        """, (split,)).fetchone()[0])
        cases = group.loc[group.bad.eq(1)]
        unknown = sum(n for k, n in reasons.items() if k in {
            "charge_date_missing", "pay_date_missing", "invalid_outcome_dates", "status_conflict"})
        by_split[split] = {
            "n": len(group), "events": len(cases), "event_rate": len(cases)/len(group),
            "in_windows": int(flow.n.sum()), "exclusions": reasons, "retained_exempt": active,
            "closed_exclusions_with_date_anomaly": conflicting_closed_dates,
            "unknown_outcomes": unknown,
            "event_rate_bounds_including_unknown": [
                len(cases)/(len(group)+unknown), (len(cases)+unknown)/(len(group)+unknown)],
            "positive_amount_events": int(cases.chargeoff_usd.gt(0).sum()),
            "missing_amount_events": int(cases.chargeoff_usd.isna().sum()),
            "zero_amount_events": int(cases.chargeoff_usd.eq(0).sum()),
            "chargeoffs_above_gross_approval": int(cases.chargeoff_usd.gt(cases.gross_usd).sum()),
            "chargeoff_usd": float(cases.chargeoff_usd.sum()),
            "missing_rate": int(group.f_initial_rate.isna().sum()),
        }
    if int(rows.n.sum()) != counts["in_windows"]:
        raise ValueError("Prepared extract does not reconcile")
    term_audit = {}
    for dimension, expression in [("status", "status"), ("event", "CASE WHEN charge_day BETWEEN 1 AND 730 THEN 1 ELSE 0 END")]:
        check = conn.execute(f"""
            SELECT {expression}, count(*),count(audit_term_is_whole_year),
                   sum(audit_term_is_whole_year), avg(audit_term_is_whole_year)
            FROM review_pool WHERE split='train' AND eligibility='open' AND outcome_quality='observed'
            GROUP BY 1 ORDER BY 1
        """)
        term_audit[dimension] = {str(label): {"n": n, "valid_term_n": valid,
            "whole_year_n": whole, "whole_year_rate": share} for label, n, valid, whole, share in check}
    return {**counts, "as_of": SNAPSHOT, "retained": len(frame), "splits": by_split,
            "term_audit": term_audit}


def build_frame(out: Path) -> pd.DataFrame:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DATA / MANIFEST_NAME).read_text(encoding="utf-8"))
    archive = DATA / ARCHIVE_NAME
    if _sha(archive) != manifest["extract_sha256"]:
        raise ValueError("SBA extract checksum mismatch")
    records = pd.read_csv(archive, dtype={"sector": "string"})
    if len(records) != manifest["rows"] or not records.row_id.is_unique:
        raise ValueError("Invalid SBA row count or tie-break keys")
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("PRAGMA temp_store=MEMORY")
        rows = _load_sql(conn, records)
        unknown = rows.loc[rows.split.eq("test") & rows.bad.isna()]
        unknown = unknown.drop(columns=["bad", "chargeoff_usd", "split"])
        frame = rows.loc[rows.bad.notna()].reset_index(drop=True)
        frame["bad"] = frame.bad.astype(int)
        audit = _audit(conn, frame, manifest)
    if not frame.row_id.is_unique or not frame.gross_usd.gt(0).all():
        raise ValueError("Invalid loan keys or amounts")
    if len(unknown) != audit["splits"]["test"]["unknown_outcomes"]:
        raise ValueError("Unresolved test rows do not reconcile")
    unknown.to_csv(out / "excluded_unlabeled.csv", index=False)
    (out / "data_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-from", type=Path, nargs=2, metavar=("OLDER_CSV", "NEWER_CSV"))
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    if args.prepare_from:
        prepare_from(args.prepare_from)
    print(build_frame(args.out).groupby("split").bad.agg(["size", "sum", "mean"]))
