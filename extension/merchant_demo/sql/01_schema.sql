-- Every date uses an ISO calendar day. All monetary columns use USD.
CREATE TABLE snapshot(as_of_date TEXT PRIMARY KEY);
CREATE TABLE merchants(
    merchant_id INTEGER PRIMARY KEY,
    opened_on TEXT NOT NULL,
    region TEXT NOT NULL CHECK (region IN ('APAC', 'EU', 'LATAM', 'NA'))
);
CREATE TABLE applications(
    app_id INTEGER PRIMARY KEY,
    merchant_id INTEGER NOT NULL UNIQUE REFERENCES merchants,
    app_date TEXT NOT NULL,
    request_usd REAL NOT NULL CHECK(request_usd > 0),
    is_partner INTEGER NOT NULL CHECK(is_partner IN (0,1)),
    kyc_enhanced INTEGER NOT NULL CHECK(kyc_enhanced IN (0,1))
);
CREATE TABLE payment_weeks(
    merchant_id INTEGER NOT NULL REFERENCES merchants,
    week_end TEXT NOT NULL,
    published_on TEXT NOT NULL CHECK(published_on > week_end),
    orders INTEGER NOT NULL CHECK(orders > 0),
    gross_usd REAL NOT NULL CHECK(gross_usd > 0),
    refunds INTEGER NOT NULL CHECK(refunds BETWEEN 0 AND orders),
    disputes INTEGER NOT NULL CHECK(disputes BETWEEN 0 AND orders),
    crossborder_orders INTEGER NOT NULL CHECK(crossborder_orders BETWEEN 0 AND orders),
    mean_settle_days REAL NOT NULL CHECK(mean_settle_days > 0),
    PRIMARY KEY(merchant_id, week_end)
) WITHOUT ROWID;
CREATE TABLE installments(
    app_id INTEGER NOT NULL REFERENCES applications,
    sequence_no INTEGER NOT NULL CHECK(sequence_no BETWEEN 1 AND 3),
    due_on TEXT NOT NULL,
    paid_on TEXT,
    PRIMARY KEY(app_id, sequence_no)
) WITHOUT ROWID;
