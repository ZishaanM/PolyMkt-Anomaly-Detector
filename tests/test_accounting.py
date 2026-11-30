from datetime import datetime, timezone
from decimal import Decimal

from market_lab.accounting import reconstruct_positions
from market_lab.models import Market, Trade


def test_fifo_position_settles_winning_yes():
    markets = {"m1": Market("m1", "Test", "yes", 1, datetime.now(timezone.utc))}
    trades = [
        Trade("t1", "alice", "m1", datetime(2026, 1, 1, tzinfo=timezone.utc), "buy", "yes", Decimal("2"), Decimal("0.40")),
        Trade("t2", "alice", "m1", datetime(2026, 1, 2, tzinfo=timezone.utc), "buy", "yes", Decimal("1"), Decimal("0.60")),
    ]
    [position] = reconstruct_positions(trades, markets)
    assert position.quantity == Decimal("3")
    assert position.average_entry_price == Decimal("0.4666666666666666666666666667")
    assert position.net_profit == Decimal("1.60")
    assert position.won


def test_sell_cannot_exceed_inventory():
    markets = {"m1": Market("m1", "Test", "yes", 1, datetime.now(timezone.utc))}
    trades = [Trade("t1", "alice", "m1", datetime(2026, 1, 1, tzinfo=timezone.utc), "sell", "yes", Decimal("1"), Decimal("0.40"))]
    try:
        reconstruct_positions(trades, markets)
    except ValueError as error:
        assert "exceeds inventory" in str(error)
    else:
        raise AssertionError("Expected inventory error")


def test_one_broken_wallet_does_not_drop_the_rest():
    from market_lab.accounting import held_to_resolution

    markets = {"m1": Market("m1", "Test", "yes", 1, datetime.now(timezone.utc))}
    trades = [
        Trade("t1", "alice", "m1", datetime(2026, 1, 1, tzinfo=timezone.utc), "sell", "yes", Decimal("1"), Decimal("0.40")),
        Trade("t2", "bob", "m1", datetime(2026, 1, 1, tzinfo=timezone.utc), "buy", "yes", Decimal("1"), Decimal("0.40")),
    ]
    skipped = []
    [position] = held_to_resolution(trades, markets, skipped)
    assert position.wallet == "bob"
    assert skipped[0][0] == "alice"


def test_sold_before_resolution_is_not_a_resolution_bet():
    markets = {"m1": Market("m1", "Test", "yes", 1, datetime.now(timezone.utc))}
    trades = [
        Trade("t1", "alice", "m1", datetime(2026, 1, 1, tzinfo=timezone.utc), "buy", "yes", Decimal("2"), Decimal("0.40")),
        Trade("t2", "alice", "m1", datetime(2026, 1, 2, tzinfo=timezone.utc), "sell", "yes", Decimal("2"), Decimal("0.70")),
        Trade("t3", "bob", "m1", datetime(2026, 1, 1, tzinfo=timezone.utc), "buy", "yes", Decimal("2"), Decimal("0.40")),
        Trade("t4", "bob", "m1", datetime(2026, 1, 2, tzinfo=timezone.utc), "sell", "yes", Decimal("1"), Decimal("0.80")),
    ]
    from market_lab.accounting import held_to_resolution

    [position] = held_to_resolution(trades, markets)
    assert position.wallet == "bob"
    assert position.quantity == Decimal("1")
    assert position.net_profit == Decimal("0.60")


def test_fully_closed_position_is_reported():
    markets = {"m1": Market("m1", "Test", "yes", 1, datetime.now(timezone.utc))}
    trades = [
        Trade("t1", "alice", "m1", datetime(2026, 1, 1, tzinfo=timezone.utc), "buy", "yes", Decimal("2"), Decimal("0.40")),
        Trade("t2", "alice", "m1", datetime(2026, 1, 2, tzinfo=timezone.utc), "sell", "yes", Decimal("2"), Decimal("0.60")),
    ]
    [position] = reconstruct_positions(trades, markets)
    assert position.quantity == Decimal("2")
    assert position.payout == Decimal("0")
    assert position.net_profit == Decimal("0.40")
    assert position.won
