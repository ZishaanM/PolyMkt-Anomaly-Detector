from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from .accounting import held_to_resolution
from .analytics import rank_traders
from .models import Market, PositionResult, Trade, TraderMetric


@dataclass(frozen=True)
class HoldoutResult:
    cutoff: datetime
    eligible_wallets: tuple[str, ...]
    train_metrics: tuple[TraderMetric, ...]
    test_positions: tuple[PositionResult, ...]
    test_profit: Decimal
    test_return_on_capital: Decimal


def evaluate_holdout(
    trades: list[Trade],
    markets: dict[str, Market],
    cutoff: datetime,
    minimum_train_positions: int = 3,
) -> HoldoutResult:
    all_positions = held_to_resolution(trades, markets)
    train_markets = {market_id: market for market_id, market in markets.items() if market.resolved_at and market.resolved_at <= cutoff}
    test_markets = {market_id: market for market_id, market in markets.items() if market.resolved_at and market.resolved_at > cutoff}
    train_positions = [position for position in all_positions if position.market_id in train_markets]
    test_positions = [position for position in all_positions if position.market_id in test_markets]
    train_metrics = rank_traders(train_positions)
    eligible = tuple(metric.wallet for metric in train_metrics if metric.resolved_positions >= minimum_train_positions)
    selected_test = tuple(position for position in test_positions if position.wallet in eligible)
    profit = sum((position.net_profit for position in selected_test), Decimal("0"))
    capital = sum((position.invested for position in selected_test), Decimal("0"))
    return HoldoutResult(cutoff, eligible, tuple(train_metrics), selected_test, profit, profit / capital if capital else Decimal("0"))
