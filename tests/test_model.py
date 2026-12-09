import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.model import (CATEGORICAL, WINDOWS, _reference, _validate, fit_score, monitor_as_of,
                       score_loans, paired_auc_difference)


def fixture():
    rng = np.random.default_rng(29568)
    frame = pd.DataFrame({"row_id": np.arange(2400), "split": np.repeat(list(WINDOWS), 600),
                          "month": np.repeat([dates[0] for dates in WINDOWS.values()], 600),
                          "f_log_gross": rng.normal(10, 1, 2400),
                          "f_approval_lag_days": rng.integers(0, 30, 2400),
                          "f_guarantee_share": rng.uniform(0.7, 0.9, 2400),
                          "f_rate_rank": rng.random(2400), "f_initial_rate": rng.normal(5, 1, 2400)})
    for c in CATEGORICAL:
        frame[c] = rng.choice(["A", "B", "C"], 2400)
    frame["bad"] = (frame.f_rate_rank + rng.normal(0, 0.3, 2400) > 0.9).astype(int)
    frame["f_fake_future"] = frame.bad
    frame.loc[1800:, "c_sector"] = "Unseen"
    frame.loc[::9, "f_rate_rank"] = np.nan
    return frame


class ModelTests(unittest.TestCase):
    def test_paired_auc_with_ties(self):
        # Explicitly enumerate this 2x3 case-control matrix as an independent check.
        y = np.array([1, 1, 0, 0, 0])
        tree = np.array([0.5, 0.9, 0.5, 0.5, 0.1])
        lr = np.array([0.5, 0.3, 0.7, 0.3, 0.2])
        delta = np.array([[0.5, 0.5, 1.0], [1.0, 1.0, 1.0]]) - np.array(
            [[0.0, 1.0, 1.0], [0.0, 0.5, 1.0]])
        se = np.sqrt(delta.mean(axis=1).var(ddof=1)/2 + delta.mean(axis=0).var(ddof=1)/3)
        result = paired_auc_difference(y, tree, lr)
        self.assertAlmostEqual(result["estimate"], float(delta.mean()))
        self.assertAlmostEqual(result["standard_error"], se)
        self.assertEqual(paired_auc_difference(y, tree, tree)["standard_error"], 0.0)

    def test_frozen_scores_ignore_late_labels_and_unknown_categories(self):
        df = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            scored, diag = fit_score(df, out)
            bundle = joblib.load(out / "risk_models.joblib")
            self.assertNotIn("f_fake_future", diag["features"])
            self.assertNotIn("f_initial_rate", diag["features"])
            self.assertEqual(len(diag["drift"]), 10)
            inputs = df[bundle["features"]]
            replay = score_loans(inputs, bundle)
            prob = ["p_lr", "p_tree"]
            self.assertTrue(np.isfinite(replay[prob]).all().all())
            np.testing.assert_allclose(replay[prob], scored[prob])
            df.loc[df.split.isin(["selection", "test"]), "bad"] ^= 1
            rerun, _ = fit_score(df, out)
            np.testing.assert_allclose(rerun[prob], scored[prob], atol=1e-12)

    def test_monitor_blocks_immature_outcomes_and_single_class_auc(self):
        test = pd.DataFrame({"month": ["2024-06"] * 3, "p_lr": [0.2, 0.4, 0.6]})
        ref = {"lr": _reference(test.p_lr)}
        mature = pd.Timestamp("2024-06-30") + pd.Timedelta(days=730)
        early = monitor_as_of(test, ref, mature - pd.Timedelta(days=1))[0]
        self.assertFalse(early["mature"])
        self.assertIsNone(early["event_rate"])
        self.assertEqual(early["calibration_alert"], "PENDING")
        final = monitor_as_of(test.assign(bad=0), ref, mature)[0]
        self.assertTrue(final["mature"])
        self.assertEqual(final["event_rate"], 0.0)
        self.assertIsNone(final["auc"])
        self.assertAlmostEqual(final["psi"], 0)

    def test_month_out_of_window_rejected(self):
        df = fixture()
        df.loc[0, "month"] = "2016-01"
        with self.assertRaisesRegex(ValueError, "Out-of-window"):
            _validate(df)
