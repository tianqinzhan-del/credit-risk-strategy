"""Generate the synthetic ledger, then derive point-in-time features and outcomes in SQL."""

from __future__ import annotations

from contextlib import closing
from math import sqrt
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


SQL = Path(__file__).resolve().parents[1] / "sql"
SEED = 20251231
AS_OF = "2026-04-30"
MONTHLY_APPLICATIONS = 750


def _sql(name: str) -> str:
    return (SQL / name).read_text(encoding="utf-8")


def _prepare(conn: sqlite3.Connection) -> None:
    # SQLite builds vary in which optional math functions they bundle.
    conn.create_function("sqrt", 1, lambda x: None if x is None else sqrt(x),
                         deterministic=True)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(_sql("01_schema.sql"))


def _iso(days: np.ndarray) -> np.ndarray:
    return days.astype("datetime64[D]").astype(str)


def _write(conn: sqlite3.Connection, table: str, columns: dict) -> None:
    pd.DataFrame(columns).to_sql(table, conn, index=False, if_exists="append")


def _simulate(conn: sqlite3.Connection, seed: int = SEED, start: str = "2022-01",
              end: str = "2025-12", as_of: str = AS_OF) -> None:
    rng = np.random.default_rng(seed)
    conn.execute("INSERT INTO snapshot VALUES (?)", (as_of,))
    origin = pd.Period("2022-01", freq="M").ordinal
    for month in pd.period_range(start, end, freq="M"):
        month_ix = month.ordinal - origin
        n = MONTHLY_APPLICATIONS
        ids = month_ix*n + np.arange(1, n+1)
        day0 = int(np.datetime64(month.start_time.date(), "D").astype(int))
        app_day = day0 + rng.integers(0, month.days_in_month, n)
        region = rng.choice(["APAC", "EU", "LATAM", "NA"], n, p=[.34, .26, .23, .17])
        # Partner onboarding expands gradually from April 2025.
        rollout = float(np.clip((month_ix - 38) / 6, 0, 1))
        partner = rng.random(n) < .26 + .24*rollout
        tenure = np.clip(105 + rng.gamma(1.65, 310, n), 105, 2600).astype(int)
        enhanced = rng.random(n) < np.clip(.42 + .00027*tenure - .12*partner, .2, .88)

        # Independent merchant traits drive both economic outcomes and noisy measurements.
        # These traits, simulated probabilities and future repayment records never enter X.
        liquidity = rng.normal(0, 1, n) + .23*partner
        operations = rng.normal(0, 1, n) + .15*partner
        borrowing = rng.normal(0, 1, n)
        volatility = rng.normal(0, 1, n)
        base_week = np.clip(rng.lognormal(np.log(8900), .73, n), 1000, 65000)
        request = np.round(np.clip(4.2*base_week*.34*np.exp(.49*borrowing + .06*liquidity),
                                   1000, 160000), 2)
        crossborder = np.clip(rng.beta(3, 3, n) + .07*(region == "LATAM"), .03, .97)
        risk_logit = (
            -3.40 + .39*liquidity + .17*operations + .16*borrowing
            + 1.68*((liquidity > .23) & (borrowing > .15))
            + 1.56*((operations > .38) & ~enhanced)
            + 1.22*((volatility > .40) & (tenure < 435))
            + .72*((operations > .82) & (crossborder > .62))
        )
        event = rng.random(n) < 1/(1 + np.exp(-risk_logit))
        _write(conn, "merchants", {
            "merchant_id": ids, "opened_on": _iso(app_day - tenure), "region": region,
        })
        _write(conn, "applications", {
            "app_id": ids, "merchant_id": ids, "app_date": _iso(app_day),
            "request_usd": request, "is_partner": partner.astype(int),
            "kyc_enhanced": enhanced.astype(int),
        })

        # 14 closed weeks preceding application and one post-application statement.
        # Each merchant has their own weekday close; even a pre-application close may arrive late.
        offsets = rng.integers(1, 8, (n, 1)) + 7*np.arange(-1, 14)
        week_end = app_day[:, None] - offsets
        report_lag = rng.choice([1, 2, 3, 4, 6], size=offsets.shape,
                                p=[.37, .32, .20, .08, .03])
        displacement = -.29*liquidity[:, None]*(offsets <= 30)
        weekly_sigma = (.09 + .31/(1 + np.exp(-1.45*volatility)))[:, None]
        gmv = base_week[:, None]*np.exp(displacement + weekly_sigma*rng.normal(size=offsets.shape))
        ticket = rng.uniform(22, 62, (n, 1))
        orders = np.maximum(1, rng.poisson(gmv/ticket))
        refund_p = np.clip(.036*np.exp(.50*operations + .13*liquidity), .004, .32)
        dispute_p = np.clip(.0060*np.exp(.69*operations - .17*enhanced), .0004, .095)
        lag = np.clip(2.35 + .36*operations[:, None] + .36*liquidity[:, None]
                      + .24*rng.normal(size=offsets.shape), .55, 8)
        _write(conn, "payment_weeks", {
            "merchant_id": np.repeat(ids, offsets.shape[1]),
            "week_end": _iso(week_end.ravel()),
            "published_on": _iso((week_end + report_lag).ravel()),
            "orders": orders.ravel(), "gross_usd": np.round(gmv.ravel(), 2),
            "refunds": rng.binomial(orders, refund_p[:, None]).ravel(),
            "disputes": rng.binomial(orders, dispute_p[:, None]).ravel(),
            "crossborder_orders": rng.binomial(orders, crossborder[:, None]).ravel(),
            "mean_settle_days": np.round(lag.ravel(), 3),
        })
        # Everyone takes the same product at full requested principal. Delinquent first
        # or second installments can cross DPD30 within 90 days; the third cannot.
        due = app_day[:, None] + np.array([30, 60, 90])
        late = np.clip(rng.gamma(1.2, 4, (n, 3)).astype(int) - 3, -3, 29)
        row = np.flatnonzero(event)
        col = rng.integers(0, 2, len(row))
        late[row, col] = rng.integers(31, 82, len(row))
        later_delinquency = rng.random(n) < .035
        late[later_delinquency, 2] = rng.integers(31, 71, later_delinquency.sum())
        paid_days = due + late
        paid = _iso(paid_days).astype(object)
        unresolved = rng.random(len(row)) < .25
        paid[row[unresolved], col[unresolved]] = None
        paid[paid_days > np.datetime64(as_of, "D").astype(int)] = None
        _write(conn, "installments", {
            "app_id": np.repeat(ids, 3), "sequence_no": np.tile([1, 2, 3], n),
            "due_on": _iso(due.ravel()), "paid_on": paid.ravel(),
        })


def verify_temporal_contract() -> None:
    """Run boundary fixtures against the exact production SQL; raise on a regression."""
    with closing(sqlite3.connect(":memory:")) as conn:
        _prepare(conn)
        conn.execute("INSERT INTO snapshot VALUES ('2025-05-01')")
        conn.executemany("INSERT INTO merchants VALUES (?, '2023-01-01', 'EU')",
                         [(1,), (2,), (3,), (4,)])
        conn.executemany("INSERT INTO applications VALUES (?, ?, ?, 100, 0, 1)", [
            (1, 1, "2025-01-31"), (2, 2, "2025-01-31"), (3, 3, "2025-02-01"),
            (4, 4, "2025-01-31"),
        ])
        conn.executemany("INSERT INTO payment_weeks VALUES (1, ?, ?, 10, ?, 0, 0, 5, 1)", [
            ("2024-11-02", "2024-11-05", 25),   # exactly 90 days earlier
            ("2025-01-01", "2025-01-03", 100),  # exactly 30 days earlier
            ("2025-01-22", "2025-01-23", 150),
            ("2025-01-28", "2025-01-31", 999),  # same-day posting unavailable at opening
            ("2025-01-30", "2025-02-03", 999),  # delayed posting
            ("2025-02-06", "2025-02-07", 999),  # future activity
            ("2024-11-01", "2024-11-03", 999),  # one day outside the window
        ])
        # app 1 reaches DPD30 exactly at horizon; app 2 pays at due+30 and a
        # later third installment cannot trigger; app 3 is one day too young;
        # app 4 has a missing scheduled installment and must be excluded.
        for app_id in [1, 2, 3, 4]:
            rows = [(app_id, 1, "2025-03-02", "2025-03-02"),
                    (app_id, 2, "2025-04-01", None if app_id == 1 else "2025-05-01"),
                    (app_id, 3, "2025-05-01", None)]
            conn.executemany("INSERT INTO installments VALUES (?,?,?,?)",
                             rows[:2] if app_id == 4 else rows)
        features = pd.read_sql_query(_sql("02_features.sql"), conn)
        first = features.set_index("app_id").loc[1]
        if first.f_gmv_30d != 250 or first.f_observed_weeks_90d != 3:
            raise ValueError("Point-in-time feature boundary regression")
        if dict(conn.execute(_sql("03_labels.sql")).fetchall()) != {1: 1, 2: 0}:
            raise ValueError("DPD30 horizon, schedule completeness or maturity regression")


def build_dataset(out_dir: Path) -> pd.DataFrame:
    """Rebuild the complete SQLite ledger atomically and return a mature modeling frame."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verify_temporal_contract()
    with TemporaryDirectory(dir=out_dir) as staging:
        db_path = Path(staging) / "merchant_credit.sqlite"
        with closing(sqlite3.connect(db_path)) as conn:
            _prepare(conn)
            _simulate(conn)
            features = pd.read_sql_query(_sql("02_features.sql"), conn)
            labels = pd.read_sql_query(_sql("03_labels.sql"), conn)
            frame = features.merge(labels, on="app_id", validate="one_to_one")
            if len(frame) != MONTHLY_APPLICATIONS*48 or frame.isna().any().any():
                raise ValueError("Incomplete application coverage, feature history, or mature labels")
            if not np.isfinite(frame.filter(like="f_")).all().all():
                raise ValueError("Non-finite underwriting feature")
        db_path.replace(out_dir / db_path.name)
    return frame.sort_values(["app_date", "app_id"], ignore_index=True)


def generate_replication(seed: int) -> pd.DataFrame:
    """Independent six-vintage population with a complete 90-day follow-up."""
    if seed == SEED:
        raise ValueError("A replication requires a seed distinct from model development")
    with closing(sqlite3.connect(":memory:")) as conn:
        _prepare(conn)
        _simulate(conn, seed=seed, start="2026-01", end="2026-06", as_of="2026-09-30")
        features = pd.read_sql_query(_sql("02_features.sql"), conn)
        labels = pd.read_sql_query(_sql("03_labels.sql"), conn)
    rows = features.merge(labels, on="app_id", validate="one_to_one")
    if len(rows) != 6 * MONTHLY_APPLICATIONS or rows.isna().any().any():
        raise ValueError("Incomplete challenge cohort")
    return rows.sort_values(["app_date", "app_id"], ignore_index=True)
