"""Queue invariants including deterministic ties, fixed model choice and paired deltas."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.policy import _paired, _rank, evaluate


def fixture():
    rows = []
    for split, months in [("selection", ["2021-01", "2021-02"]),
                          ("test", ["2023-07", "2023-08", "2023-10"])]:
        for month in months:
            for j in range(23):
                bad = int(j in [0, 1, 12])
                rows.append({"row_id": len(rows) + 1, "month": month, "split": split,
                             "bad": bad, "chargeoff_usd": bad * (1000 + j * 100),
                             "gross_usd": 50_000 + j * 20_000, "p_lr": 0.3 - j * 0.01,
                             "p_tree": 0.01 + j * 0.01})
    return pd.DataFrame(rows)


class PolicyTest(unittest.TestCase):
    def test_cap_and_monthly_tie_order(self):
        ranks = _rank(np.array([0.4, 0.6, 0.6, 0.5]), np.array([8, 91, 7, 2]))
        np.testing.assert_array_equal(ranks, [4, 2, 1, 3])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            result = evaluate(fixture(), path)
            self.assertEqual(result["selected_method"], "lr")
            rows = pd.read_csv(path / "policy_decisions.csv", float_precision="round_trip")
            self.assertTrue(rows.selected_score.eq(rows.p_lr).all())
            self.assertTrue(rows.groupby("month").selected_flag.sum().eq(2).all())
            self.assertEqual(result["test"]["lr"]["hits"], 6)
            self.assertEqual(result["test"]["amount"]["hits"], 0)
            self.assertAlmostEqual(result["test"]["random"]["event_recall"], 2/23)
            self.assertAlmostEqual(result["test"]["lr"]["amount_recall"], 2100/4300)
            self.assertAlmostEqual(result["paired_vs_amount"]["event_recall"]["estimate"], 2/3)
            self.assertEqual(json.loads((path / "policy_summary.json").read_text())["selected_method"], "lr")
            sizes = {r["capacity_rate"]: r["reviewed"] for r in result["sensitivity"] if r["method"] == "lr"}
            self.assertEqual(sizes, {0.05: 3, 0.10: 6, 0.15: 9, 0.20: 12})

    def test_outcomes_do_not_affect_priorities(self):
        frame = fixture()
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            first = evaluate(frame, out)
            before = pd.read_csv(out / "policy_decisions.csv")
            in_test = frame.split.eq("test")
            frame.loc[in_test, "bad"] = 1 - frame.loc[in_test, "bad"]
            frame.loc[in_test, "chargeoff_usd"] = frame.loc[in_test, "bad"] * 9_000
            second = evaluate(frame.sample(frac=1, random_state=30), out)
            after = pd.read_csv(out / "policy_decisions.csv")
            self.assertEqual(first["selected_method"], second["selected_method"])
            columns = ["row_id", "quota", "selected_score", "selected_rank", "selected_flag", "amount_flag"]
            pd.testing.assert_frame_equal(before[columns], after[columns])
            self.assertNotEqual(first["test"]["lr"]["hits"], second["test"]["lr"]["hits"])

    def test_missing_amount_is_not_a_missing_event(self):
        frame = fixture()
        frame.loc[frame.bad.eq(1) & frame.row_id.mod(23).eq(1), "chargeoff_usd"] = np.nan
        with tempfile.TemporaryDirectory() as folder:
            row = evaluate(frame, Path(folder))["test"]["lr"]
        self.assertEqual(row["events"], 9)
        self.assertEqual(row["events_without_positive_amount"], 3)
        self.assertEqual(row["hits"], 6)
        self.assertAlmostEqual(row["amount_recall"], 1100 / 3300)

    def test_bootstrap_recomputes_pooled_ratios(self):
        book = pd.DataFrame([
            {"month": m, "method": k, "hits": h, "captured_usd": h * 1000,
             "reviewed": 2, "events": e, "amount_usd": 1000 * e}
            for m, e, ha, hl in [("2023-07", 1, 0, 1), ("2023-08", 3, 2, 1)]
            for k, h in [("amount", ha), ("lr", hl)]
        ])
        paired = _paired(book, "lr")
        self.assertEqual(paired["event_recall"]["estimate"], 0)
        self.assertAlmostEqual(paired["event_recall"]["lo95"], -1/3)
        self.assertEqual(paired["event_recall"]["hi95"], 1)
