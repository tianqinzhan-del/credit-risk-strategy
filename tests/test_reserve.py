"""Large-loan floor mechanics, no outcome-aware queue construction."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.reserve import _reserve_queue, reserve_scenarios


class ReserveTests(unittest.TestCase):
    def test_threshold_floor_shortage_and_backfill(self):
        frame = pd.DataFrame({"gross_usd": [350_000, 20, 30, 40, 365_000, 400_000, 50],
                              "selected_rank": np.arange(1, 8), "quota": 4})
        chosen, floor = _reserve_queue(frame, 25)
        self.assertEqual(floor, 1)
        np.testing.assert_array_equal(chosen, [1, 1, 1, 0, 1, 0, 0])
        chosen, floor = _reserve_queue(frame, 100)
        self.assertEqual(floor, 2)
        np.testing.assert_array_equal(chosen, [1, 1, 0, 0, 1, 1, 0])
        frame.loc[0, "gross_usd"] = 400_000
        chosen, floor = _reserve_queue(frame, 25)
        self.assertEqual(floor, 1)
        np.testing.assert_array_equal(chosen, [1, 1, 1, 1, 0, 0, 0])

    def test_omitted_capacity_and_paired_book(self):
        frame = pd.DataFrame({"row_id": np.arange(23), "month": "2024-03",
                              "gross_usd": [1000] * 20 + [500_000] * 3,
                              "selected_rank": np.arange(1, 24), "quota": 11,
                              "selected_flag": [1] * 11 + [0] * 12, "bad": 0, "chargeoff_usd": 0})
        frame.loc[[10, 20], "bad"] = 1
        frame.loc[[10, 20], "chargeoff_usd"] = [120, 800]
        with TemporaryDirectory() as folder:
            file = Path(folder) / "policy_decisions.csv"
            frame.sample(frac=1, random_state=42).to_csv(file, index=False)
            result = reserve_scenarios(Path(folder))["scenarios"]
            self.assertEqual([r["reserved_slots"] for r in result], [0, 0, 1, 2])
            self.assertEqual(result[2]["large_hits"], 1)
            self.assertEqual(result[2]["swapped_in"], 1)
            self.assertEqual(result[2]["net_hits"], 0)
            self.assertEqual(result[2]["net_captured_usd"], 680)
            self.assertEqual(result[2]["reviewed"], 11)
            self.assertAlmostEqual(result[2]["amount_recall"], 800 / 920)
            frame["bad"] = 0
            frame["chargeoff_usd"] = 0
            frame.to_csv(file, index=False)
            empty = reserve_scenarios(Path(folder))["scenarios"]
            self.assertEqual([r["swapped_in"] for r in result], [r["swapped_in"] for r in empty])
            self.assertIsNone(empty[2]["large_event_recall"])
