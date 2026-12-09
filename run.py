"""Rebuild the retrospective SBA study from the included de-identified inputs."""
from pathlib import Path
import argparse

from src.warehouse import build_frame
from src.model import fit_score
from src.policy import evaluate
from src.audit import audit_queues
from src.report import render_reports
from src.reserve import reserve_scenarios


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    print("[1/5] SQL cohort, outcome and feature audit", flush=True)
    frame = build_frame(out)
    print(f"[2/5] Fitting and calibrating models: {len(frame):,} loans across four windows", flush=True)
    scored, model = fit_score(frame, out)
    print("[3/5] Selecting on 2021 data and replaying twelve frozen monthly queues", flush=True)
    policy = evaluate(scored, out)
    reserve_scenarios(out)
    print("[4/5] Independent SQLite re-ranking and portfolio attribution", flush=True)
    audit = audit_queues(scored, policy, out)
    print("[5/5] Writing offline dashboard and printable brief", flush=True)
    render_reports(model, policy, audit, out)
    print("Open", out / "dashboard.html", flush=True)


if __name__ == "__main__":
    main()
