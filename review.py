"""Inspect an archived review queue using the Python standard library."""
from contextlib import closing
from pathlib import Path
import argparse
import sqlite3


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--month", help="YYYY-MM for a frozen monthly queue")
    group.add_argument("--loan", type=int, help="Anonymous loan row ID")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--outcomes", action="store_true", help="Include outcomes for retrospective audit")
    parser.add_argument("--db", type=Path, default=ROOT / "reports" / "review.sqlite")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("Use a positive limit")
    with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        if args.month is None and args.loan is None:
            query = (ROOT / "sql" / "04_audit.sql").read_text(encoding="utf-8")
            records = db.execute(query)
        else:
            fields = "row_id,month,gross_usd,p_lr,p_tree,method,priority_score,queue_rank,size_rank,slots,picked"
            source = "ranked"
            if args.outcomes:
                fields += ",bad,chargeoff_usd"
                source += " JOIN outcomes USING(row_id)"
            condition = "row_id=?" if args.loan is not None else "month=? AND picked=1"
            value = args.loan if args.loan is not None else args.month
            records = db.execute(f"SELECT {fields} FROM {source} WHERE {condition} ORDER BY queue_rank LIMIT ?",
                                 (value, args.limit))
        rows = records.fetchall()
        if not rows:
            parser.error("No matching row in the test cohort")
        for row in rows:
            print(dict(row))


if __name__ == "__main__":
    main()
