from datetime import datetime, timezone
from decimal import Decimal

from market_lab.evaluation import evaluate_holdout
from market_lab.analytics import rank_traders
from market_lab.models import Market, PositionResult, Trade
from market_lab.paper import simulate_delayed_copy
from market_lab.storage import Repository


def test_holdout_only_uses_wallets_with_enough_training_history():
    markets = {
        "early-1": Market("early-1", "Early 1", "yes", 1, datetime(2026, 1, 1, tzinfo=timezone.utc)),
        "early-2": Market("early-2", "Early 2", "yes", 1, datetime(2026, 1, 2, tzinfo=timezone.utc)),
        "late": Market("late", "Late", "yes", 0, datetime(2026, 2, 1, tzinfo=timezone.utc)),
    }
    trades = [
        Trade("a1", "alice", "early-1", datetime(2025, 12, 1, tzinfo=timezone.utc), "buy", "yes", Decimal("1"), Decimal("0.40")),
        Trade("a2", "alice", "early-2", datetime(2025, 12, 2, tzinfo=timezone.utc), "buy", "yes", Decimal("1"), Decimal("0.40")),
        Trade("a3", "alice", "late", datetime(2025, 12, 3, tzinfo=timezone.utc), "buy", "yes", Decimal("1"), Decimal("0.40")),
        Trade("b1", "bob", "early-1", datetime(2025, 12, 1, tzinfo=timezone.utc), "buy", "yes", Decimal("1"), Decimal("0.40")),
        Trade("b2", "bob", "late", datetime(2025, 12, 3, tzinfo=timezone.utc), "buy", "yes", Decimal("1"), Decimal("0.40")),
    ]
    result = evaluate_holdout(trades, markets, datetime(2026, 1, 15, tzinfo=timezone.utc), minimum_train_positions=2)
    assert result.eligible_wallets == ("alice",)
    assert result.test_profit == Decimal("-0.40")


def test_repository_deduplicates_trades(tmp_path):
    repository = Repository(tmp_path / "research.sqlite3")
    markets = [Market("m1", "Test", "yes", 1, datetime(2026, 1, 1, tzinfo=timezone.utc))]
    trades = [Trade("t1", "alice", "m1", datetime(2025, 1, 1, tzinfo=timezone.utc), "buy", "yes", Decimal("1"), Decimal("0.40"))]
    repository.upsert_markets(markets)
    assert repository.insert_trades(trades) == 1
    assert repository.insert_trades(trades) == 0
    assert repository.load_trades() == trades
    repository.close()


def test_paper_copy_applies_directional_slippage():
    trade = Trade("t1", "alice", "m1", datetime(2026, 1, 1, tzinfo=timezone.utc), "buy", "yes", Decimal("1"), Decimal("0.40"))
    [copy] = simulate_delayed_copy([trade], delay_seconds=60, slippage=Decimal("0.02"))
    assert copy.simulated_price == Decimal("0.42")
    assert copy.delay_seconds == 60


def test_no_side_edge_uses_the_held_outcome_price():
    result = PositionResult("alice", "m1", "no", Decimal("1"), Decimal("0.30"), Decimal("0.30"), Decimal("0"), Decimal("1"), Decimal("0"), Decimal("0.70"), True)
    [metric] = rank_traders([result])
    assert metric.average_edge == Decimal("0.70")
