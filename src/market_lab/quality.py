from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable

from .models import Market, Trade


@dataclass(frozen=True)
class QualityReport:
    total_trades: int
    duplicate_trade_ids: int
    missing_markets: int
    invalid_prices: int
    invalid_quantities: int
    unresolved_markets: int
    inventory_errors: int

    @property
    def ok(self) -> bool:
        return not any((self.duplicate_trade_ids, self.missing_markets, self.invalid_prices, self.invalid_quantities, self.inventory_errors))


def audit_data(trades: Iterable[Trade], markets: dict[str, Market]) -> QualityReport:
    trades = list(trades)
    identifiers = [trade.trade_id for trade in trades]
    duplicate_ids = len(identifiers) - len(set(identifiers))
    missing_markets = sum(trade.market_id not in markets for trade in trades)
    invalid_prices = sum(not Decimal("0") <= trade.price <= Decimal("1") for trade in trades)
    invalid_quantities = sum(trade.quantity <= 0 for trade in trades)
    unresolved = sum(market.resolution is None for market in markets.values())
    inventory = _inventory_errors(trades)
    return QualityReport(len(trades), duplicate_ids, missing_markets, invalid_prices, invalid_quantities, unresolved, inventory)


def _inventory_errors(trades: list[Trade]) -> int:
    balances: dict[tuple[str, str, str], Decimal] = {}
    errors = 0
    for trade in sorted(trades, key=lambda item: (item.timestamp, item.trade_id)):
        key = (trade.wallet, trade.market_id, trade.outcome)
        balance = balances.get(key, Decimal("0"))
        if trade.side == "sell" and trade.quantity > balance:
            errors += 1
        balances[key] = balance + trade.signed_quantity
    return errors
