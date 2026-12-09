import sqlite3
import unittest

import pandas as pd

from src.warehouse import _load_sql, _minimize


def _row(row_id, **changes):
    values = dict(row_id=row_id, month="2023-07", approval_lag=2, gross_usd=4000,
                  guaranteed=3000, rate=7.5, sector="72", program="Express", rate_type="V",
                  trade_program=0,
                  revolver="Y", business_type="CORPORATION", age_group="Startup", status="EXEMPT",
                  pay_day=None, charge_day=None, charge_amount=0, timing_error=0,
                  audit_term_is_whole_year=None)
    return {**values, **changes}


def run_sql(*rows):
    with sqlite3.connect(":memory:") as conn:
        return _load_sql(conn, pd.DataFrame(rows)).set_index("row_id")


class WarehouseTests(unittest.TestCase):
    def test_eligibility_and_horizon_edges(self):
        result = run_sql(
            _row(1, status="PIF", pay_day=0),
            _row(2, status="CHGOFF", charge_day=0, charge_amount=4000),
            _row(3, status="CHGOFF", charge_day=1, charge_amount=4990),
            _row(4, status="CHGOFF", charge_day=730, charge_amount=2500),
            _row(5, status="CHGOFF", charge_day=731, charge_amount=1200),
            _row(6), _row(7, approval_lag=-1), _row(8, gross_usd=0),
            _row(9, month="2023-06"), _row(10, month="2024-06", status="PIF", pay_day=1),
        )
        self.assertEqual(result.bad.to_dict(), {3: 1, 4: 1, 5: 0, 6: 0, 10: 0})
        self.assertEqual(result.chargeoff_usd.to_dict(), {3: 4990, 4: 2500, 5: 0, 6: 0, 10: 0})
        self.assertEqual(result.f_guarantee_share.loc[6], 0.75)
        self.assertFalse(any("term" in x or "status" in x or "pay_day" in x for x in result))

    def test_unknown_outcomes_still_contribute_to_monthly_feature(self):
        rows = [_row(1, rate=4), _row(2, rate=5), _row(3, rate=7), _row(4, rate=0)]
        known = run_sql(*rows)
        rows[0].update(status="CHGOFF", charge_day=None)
        rows[2].update(pay_day=8, status="EXEMPT")
        issue = run_sql(*rows)
        self.assertTrue(issue.loc[[1, 3], "bad"].isna().all())
        self.assertAlmostEqual(issue.loc[2, "f_rate_rank"], 0.5)
        self.assertTrue(pd.isna(issue.loc[4, "f_rate_rank"]))
        pd.testing.assert_frame_equal(known.filter(regex="^[fc]_"), issue.filter(regex="^[fc]_"))

    def test_date_minimization_and_source_order(self):
        sample = {
            "ApprovalDate": "2023-07-01", "FirstDisbursementDate": "2023-07-31",
            "AsOfDate": "2026-09-30", "Program": " 7A", "PaidInFullDate": None,
            "ChargeOffDate": "2023-08-01", "GrossApproval": "20000",
            "SBAGuaranteedApproval": "10000", "InitialInterestRate": "8.5",
            "TermInMonths": "36", "ProcessingMethod": "SBA Express Program",
            "NaicsCode": "722511", "FixedorVariableInterestInd": "F", "RevolverStatus": "N",
            "LoanStatus": "CHGOFF", "BusinessType": "CORPORATION", "BusinessAge": "Unanswered",
            "GrossChargeOffAmount": "18000"
        }
        frame = pd.DataFrame([sample, {**sample, "ChargeOffDate":"2027-01-01"},
                              {**sample, "FirstDisbursementDate":None}], dtype="string")
        minimized, counts = _minimize(frame)
        self.assertEqual(counts["no_first_disbursement"], 1)
        self.assertEqual(minimized.charge_day.iloc[0], 1)
        self.assertEqual(minimized.timing_error.tolist(), [0, 1])
        self.assertEqual(minimized.sector.iloc[0], "72")
        self.assertTrue(minimized.audit_term_is_whole_year.isna().all())
        self.assertNotIn("FirstDisbursementDate", minimized)
        trade = pd.DataFrame([{**sample, "ProcessingMethod": method} for method in (
            "SBA Express Program", "Preferred Lenders with EWCP", "International Trade Loans",
            "export express", "Working Capital CAPLine")], dtype="string")
        trade_rows, _ = _minimize(trade)
        self.assertEqual(trade_rows.trade_program.tolist(), [0, 1, 1, 1, 0])
