"""Integration checks for the supplied archive using a disposable in-memory copy."""
import json
from contextlib import closing
from pathlib import Path
import sqlite3
import unittest


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        with closing(sqlite3.connect((REPORTS / "review.sqlite").as_uri() + "?mode=ro", uri=True)) as archived:
            archived.backup(self.db)

    def test_rebuild_ranks_in_absence_of_outcomes(self):
        self.db.execute("DROP TABLE outcomes")
        self.db.execute("DROP VIEW ranked")
        self.db.executescript((ROOT / "sql/03_frozen_queue.sql").read_text(encoding="utf-8"))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM (SELECT * FROM ranked EXCEPT SELECT * FROM queue)").fetchone()[0], 0)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM ranked").fetchone(),
                         self.db.execute("SELECT COUNT(*) FROM queue").fetchone())
        for n, picked, first, last in self.db.execute(
                "SELECT COUNT(*), SUM(picked), MIN(queue_rank), MAX(queue_rank) FROM ranked GROUP BY month"):
            self.assertEqual((picked, first, last), (n // 10, 1, n))

    def test_label_gate_and_gap_reconciliation(self):
        sql = (ROOT / "sql/05_calibration_gap.sql").read_text(encoding="utf-8")
        self.assertFalse(self.db.execute(sql, {"as_of": "2024-06-30"}).fetchall())
        first = self.db.execute(sql, {"as_of": "2025-07-30"}).fetchall()
        self.assertEqual({r[0] for r in first}, {"2023-07"})
        full = self.db.execute(sql, {"as_of": "2026-09-30"}).fetchall()
        n, actual, expected = self.db.execute(
            "SELECT COUNT(*), SUM(bad), SUM(p_tree) FROM queue JOIN outcomes USING(row_id)").fetchone()
        self.assertEqual(sum(r[2] for r in full), n)
        self.assertEqual(sum(r[3] for r in full), actual)
        self.assertAlmostEqual(sum(r[5] for r in full), actual - expected, places=7)

    def test_bounds_for_all_unknown_label_assignments(self):
        import itertools
        audit = json.loads((REPORTS / "audit.json").read_text(encoding="utf-8"))
        u = audit["unknown_sensitivity"]
        events = self.db.execute("SELECT SUM(bad) FROM outcomes").fetchone()[0]
        values = [(u["known_hits"] + sum(labels[:u["restored_selected"]])) / (events + sum(labels))
                  for labels in itertools.product((0, 1), repeat=u["restored"])]
        self.assertEqual((u["recall_low"], u["recall_high"]), (min(values), max(values)))

    def test_materialized_decisions_match_dashboard_examples(self):
        audit = json.loads((REPORTS / "audit.json").read_text(encoding="utf-8"))
        self.assertEqual(len(audit["examples"]), 36)
        for row in audit["examples"]:
            record = self.db.execute(
                "SELECT month,queue_rank,slots,picked,bad FROM queue JOIN outcomes USING(row_id) WHERE row_id=?",
                (row["row_id"],)).fetchone()
            self.assertEqual(record, tuple(row[k] for k in ("month", "queue_rank", "slots", "picked", "bad")))
            self.assertIn(row["queue_rank"], (1, row["slots"], row["slots"] + 1))
