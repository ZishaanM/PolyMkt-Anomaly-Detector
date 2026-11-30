import sqlite3
from datetime import datetime, timezone
from decimal import Decimal

import numpy as np
import pytest

from market_lab.models import Trade
from market_lab.paper import create_paper_ledger_trade, settle_paper_trade
from market_lab.shadow_backtest import (
    ACTIVITY,
    RESOLUTION,
    band_table,
    build_watch,
    paper_pnl,
    run,
    scores_for,
    select_top,
    unix_bucket,
    within_band,
)
from market_lab.trader_grade import trader_score


def test_hour_buckets_group_the_same_hour():
    opening = unix_bucket("2026-01-01T00:10:00+00:00", 1)
    assert unix_bucket("2026-01-01T00:59:59+00:00", 1) == opening
    assert unix_bucket("2026-01-01T01:00:00+00:00", 1) == opening + 1


def test_ten_percent_band_is_symmetric():
    assert within_band(0.40, 0.44, 0.10)
    assert within_band(0.40, 0.36, 0.10)
    assert not within_band(0.40, 0.45, 0.10)
    assert not within_band(0.40, 0.35, 0.10)


def test_vector_scores_match_the_grade():
    cases = [
        (15, 40_000, 410_000, 4, 4),
        (800, 1_000_000, 1_000_000, 70, 80),
        (0, 0, 0, 0, 0),
        (499, 100_000, 500_000, 80, 80),
        (800, 50_000, -100, 10, 40),
    ]
    columns = np.array(cases, dtype=np.float64).T
    got = scores_for(columns[0], columns[1], columns[2], columns[3], columns[4])
    for case, score in zip(cases, got):
        assert score == pytest.approx(trader_score(*case))


def test_tied_scores_prefer_the_wallet_with_more_fills():
    wallets = np.array([0, 1], dtype=np.int32)
    score = np.array([90.0, 90.0])
    chosen, _scores = select_top(wallets, score, np.array([600, 800]), np.array([1e6, 1e6]), 1)
    assert int(chosen[0]) == 1


def test_copy_pnl_matches_the_paper_ledger():
    trade = Trade(
        "t", "0x", "m", datetime(2026, 1, 1, tzinfo=timezone.utc), "buy", "yes",
        Decimal("1"), Decimal("0.42"), Decimal("0"),
    )
    settled = settle_paper_trade(create_paper_ledger_trade(trade, Decimal("0.42"), Decimal("100")), 1)
    assert paper_pnl(0.42, 1, 100) == pytest.approx(float(settled.pnl))


def test_a_trade_cannot_qualify_its_own_hour():
    activity = np.array(
        [(0, 0, 50, 10_000), (1, 1, 800, 1_000_000)],
        dtype=ACTIVITY,
    )
    resolutions = np.array(
        [(0, 0, 20_000, 20, 20), (1, 1, 1_000_000, 70, 80)],
        dtype=RESOLUTION,
    )
    watch = build_watch(activity, resolutions, n_wallets=2, top_k=1)
    assert 0 not in set(watch.hours.tolist())
    assert watch.hours.tolist() == [1]
    assert watch.wallets.tolist() == [0]
    assert watch.current_wallets.tolist() == [1]


def test_wider_band_keeps_a_price_that_already_ran():
    entry = np.array([0.40, 0.40, 0.40])
    copy = np.array([0.42, 0.50, 0.42])
    won = np.array([1, 1, -1])
    tight = {row["band"]: row for row in band_table(entry, copy, won, 100, [0.10, 0.30, None])}
    assert tight["10%"]["copies"] == 1
    assert tight["30%"]["copies"] == 2
    assert tight["any price"]["copies"] == 2
    assert tight["10%"]["return_on_risk"] == pytest.approx(paper_pnl(0.42, 1, 100) / 100)


def _market(path, trades, resolution, resolved_at, positions, names):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE markets (market_id TEXT, resolution INTEGER, resolved_at TEXT);
        CREATE TABLE trades (
            wallet TEXT, timestamp TEXT, side TEXT, outcome TEXT, price TEXT, quantity TEXT
        );
        CREATE TABLE resolution_positions (wallet TEXT, net_profit TEXT, won INTEGER);
        CREATE TABLE wallets (wallet TEXT, user_name TEXT);
        """
    )
    connection.execute(
        "INSERT INTO markets VALUES (?, ?, ?)",
        (path.stem, resolution, resolved_at),
    )
    connection.executemany("INSERT INTO trades VALUES (?, ?, ?, ?, ?, ?)", trades)
    connection.executemany("INSERT INTO resolution_positions VALUES (?, ?, ?)", positions)
    connection.executemany("INSERT INTO wallets VALUES (?, ?)", names)
    connection.commit()
    connection.close()


def test_hourly_copy_holds_to_resolution_inside_the_band(tmp_path):
    root = tmp_path / "data"
    markets = root / "geopolitics" / "markets"
    _market(
        markets / "early.sqlite3",
        [
            ("0xaaa", "2026-01-01T00:10:00+00:00", "buy", "yes", "0.25", "100"),
            ("0xaaa", "2026-01-01T03:10:00+00:00", "buy", "yes", "0.20", "10"),
        ],
        1,
        "2026-01-01T03:50:00+00:00",
        [("0xaaa", "300", 1)],
        [("0xaaa", "Alpha")],
    )
    _market(
        markets / "later.sqlite3",
        [
            ("0xaaa", "2026-01-01T05:00:00+00:00", "buy", "yes", "0.40", "10"),
            ("0xccc", "2026-01-01T05:20:00+00:00", "buy", "yes", "0.42", "1"),
            ("0xaaa", "2026-01-01T08:00:00+00:00", "sell", "yes", "0.90", "10"),
        ],
        1,
        "2026-01-02T00:00:00+00:00",
        [("0xaaa", "0", 0)],
        [],
    )
    _market(
        markets / "chase.sqlite3",
        [
            ("0xaaa", "2026-01-01T06:00:00+00:00", "buy", "yes", "0.40", "5"),
            ("0xccc", "2026-01-01T06:30:00+00:00", "buy", "yes", "0.50", "1"),
        ],
        1,
        "2026-01-02T00:00:00+00:00",
        [],
        [],
    )
    result = run(
        root,
        tmp_path / "copies.sqlite3",
        categories=("geopolitics",),
        band=0.10,
        top_k=100,
        workers=1,
    )
    connection = sqlite3.connect(result.output)
    rows = connection.execute(
        "SELECT market_id, reason, won, pnl, entry_price, copy_price FROM copies ORDER BY hour_start, market_id"
    ).fetchall()
    connection.close()
    assert [row[0] for row in rows] == ["later", "chase"]
    assert rows[0][1] == "taken"
    assert rows[0][2] == 1
    assert rows[0][3] == pytest.approx(paper_pnl(0.42, 1, 100))
    assert rows[0][4] == pytest.approx(0.40)
    assert rows[0][5] == pytest.approx(0.42)
    assert rows[1][1] == "outside_band"
    assert rows[1][3] == 0
    assert result.taken == 1
    assert result.pnl == pytest.approx(paper_pnl(0.42, 1, 100))
