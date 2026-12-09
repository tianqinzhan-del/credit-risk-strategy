"""Standalone synthetic merchant demo. No external datasets or network required."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

import pandas as pd

from src.policy import evaluate_policy
from src.portfolio_data import build_dataset
from src.risk_model import fit_score
from src.settlement_control import run_settlement_control


ROOT = Path(__file__).resolve().parent


def run(out: Path):
    out = Path(out).resolve()
    out.mkdir(exist_ok=True, parents=True)
    print("Synthetic merchant experiment only", flush=True)
    data = build_dataset(out)
    audit = (ROOT / "sql" / "04_data_audit.sql").read_text(encoding="utf-8")
    with closing(sqlite3.connect(out / "merchant_credit.sqlite")) as conn:
        pd.read_sql_query(audit, conn).to_csv(out / "data_audit.csv", index=False)
    scored, diagnostics = fit_score(data, out)
    policy = evaluate_policy(scored, out)
    control = run_settlement_control(out, out, policy)
    test = next(row for row in diagnostics["metrics"]
                if row["split"] == "test" and row["model"] == "tree")
    print(f"Simulated applications: {len(data):,}, OOT: {test['n']:,}, AUC: {test['roc_auc']:.4f}")
    for name, case in control["scenarios"].items():
        print(f"{name}: approved {case['approved']:,}, manual {case['manual']:,}, "
              f"changed decisions {case['automatic_changed_from_clean']:,}")
    print(f"Output directory: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "demo_output")
    run(parser.parse_args().out)
