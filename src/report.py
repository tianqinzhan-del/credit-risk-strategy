"""Self-contained report and print memo, built from the evaluated snapshots."""
from pathlib import Path
import json
import sqlite3
from contextlib import closing

import pandas as pd

from .brief import print_memo


LABELS = {
    "random": "随机抽查（期望）", "amount": "按获批额", "lr": "逻辑回归 p",
    "tree": "提升树 p", "lr_value": "逻辑回归 p × A", "tree_value": "提升树 p × A",
    "lr_blend": "逻辑回归 p² × A", "tree_blend": "提升树 p² × A",
}


def render_reports(model, policy, audit, out):
    source = json.loads((out / "data_audit.json").read_text(encoding="utf-8"))
    reserve = json.loads((out / "reserve_summary.json").read_text(encoding="utf-8"))
    prior = pd.read_csv(out / "score_monitor_at_close.csv")
    gaps = pd.read_csv(out / "calibration_gap.csv")
    query = Path(__file__).resolve().parents[1] / "sql/06_probability_overlap.sql"
    with closing(sqlite3.connect((out / "review.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        movements = pd.read_sql_query(query.read_text(encoding="utf-8"), db)
    fields = ["n", "events", "amount"]
    overlap = movements.groupby("movement")[fields].sum().to_dict("index")
    by_size = {}
    for band, group in movements.groupby("band"):
        by_size[band] = {}
        for key, part in [("mixed", "enter"), ("probability", "leave")]:
            by_size[band][key] = group.loc[group.movement.isin(["both", part]), fields].sum().to_dict()
    for key, part in [(policy["selected_method"], "enter"), ("tree", "leave")]:
        ref = policy["test"][key]
        for metric, field in [("reviewed", "n"), ("hits", "events"), ("captured_usd", "amount")]:
            if abs(overlap["both"][field] + overlap[part][field] - ref[metric]) > .005:
                raise ValueError(f"Queue overlap does not reconcile with {key} {metric}")
    movements.to_csv(out / "probability_overlap.csv", index=False)
    pack = {
        "labels": LABELS, "model": model, "policy": policy, "audit": audit,
        "source": source, "reserve": reserve, "prior": json.loads(prior.to_json(orient="records")),
        "gaps": json.loads(gaps.to_json(orient="records")), "overlap": overlap, "by_size": by_size,
    }
    raw = json.dumps(pack, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    (out / "dashboard.html").write_text(template.replace("__REVIEW_DATA__", raw), encoding="utf-8")
    (out / "brief.html").write_text(print_memo(pack), encoding="utf-8")


if __name__ == "__main__":
    reports = Path(__file__).resolve().parents[1] / "reports"
    summaries = [json.loads((reports / f"{name}.json").read_text(encoding="utf-8"))
                 for name in ["model_summary", "policy_summary", "audit"]]
    render_reports(*summaries, reports)
