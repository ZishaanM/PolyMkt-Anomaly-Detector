from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Iterable

from .models import Market, PositionResult, Trade


@dataclass
class _Lot:
    quantity: Decimal
    price: Decimal


@dataclass
class _TimedLot:
    quantity: Decimal
    price: Decimal
    timestamp: datetime


def reconstruct_positions(
    trades: Iterable[Trade], markets: dict[str, Market]
) -> list[PositionResult]:
    """Match sells against buys using FIFO and settle remaining inventory."""
    ordered = sorted(trades, key=lambda trade: (trade.timestamp, trade.trade_id))
    lots: dict[tuple[str, str, str], list[_Lot]] = defaultdict(list)
    bought_quantity = defaultdict(Decimal)
    total_cost = defaultdict(Decimal)
    proceeds = defaultdict(Decimal)
    fees = defaultdict(Decimal)

    for trade in ordered:
        key = (trade.wallet, trade.market_id, trade.outcome)
        fees[key] += trade.fee
        if trade.side == "buy":
            lots[key].append(_Lot(trade.quantity, trade.price))
            bought_quantity[key] += trade.quantity
            total_cost[key] += trade.quantity * trade.price
            continue

        remaining = trade.quantity
        proceeds[key] += remaining * trade.price
        while remaining > 0:
            if not lots[key]:
                raise ValueError(f"Sell exceeds inventory for {key}")
            lot = lots[key][0]
            matched = min(remaining, lot.quantity)
            lot.quantity -= matched
            remaining -= matched
            if lot.quantity == 0:
                lots[key].pop(0)

    results: list[PositionResult] = []
    for key in set(lots) | set(proceeds):
        wallet_lots = lots[key]
        wallet, market_id, outcome = key
        market = markets.get(market_id)
        if market is None or market.resolution is None:
            continue
        remaining_quantity = sum((lot.quantity for lot in wallet_lots), Decimal("0"))
        if bought_quantity[key] == 0:
            continue
        cost = total_cost[key]
        outcome_won = market.resolution == (1 if outcome == "yes" else 0)
        payout = remaining_quantity if outcome_won else Decimal("0")
        net_profit = proceeds[key] + payout - cost - fees[key]
        average = cost / bought_quantity[key]
        results.append(
            PositionResult(
                wallet=wallet,
                market_id=market_id,
                outcome=outcome,
                quantity=bought_quantity[key],
                average_entry_price=average,
                invested=cost,
                proceeds=proceeds[key],
                payout=payout,
                fees=fees[key],
                net_profit=net_profit,
                won=outcome_won,
            )
        )
    return results


def held_to_resolution(
    trades: Iterable[Trade],
    markets: dict[str, Market],
    skipped: list[tuple[str, str, str]] | None = None,
) -> list[PositionResult]:
    """Score only shares still held when the market resolved.

    A round trip sold before resolution is stored with the trades, and it is
    not a clean bet on the outcome. Redemptions are not sells, so shares kept
    until the official result stay in inventory here. A wallet whose sells
    exceed the buys we can see is left unscored; other wallets in the same
    market are still scored.
    """
    ordered = sorted(trades, key=lambda trade: (trade.timestamp, trade.trade_id))
    lots: dict[tuple[str, str, str], list[_TimedLot]] = defaultdict(list)
    unscored: set[tuple[str, str, str]] = set()
    for trade in ordered:
        key = (trade.wallet, trade.market_id, trade.outcome)
        if key in unscored:
            continue
        if trade.side == "buy":
            lots[key].append(_TimedLot(trade.quantity, trade.price, trade.timestamp))
            continue
        remaining = trade.quantity
        while remaining > 0:
            if not lots[key]:
                unscored.add(key)
                lots.pop(key, None)
                if skipped is not None:
                    skipped.append(key)
                break
            lot = lots[key][0]
            matched = min(remaining, lot.quantity)
            lot.quantity -= matched
            remaining -= matched
            if lot.quantity == 0:
                lots[key].pop(0)

    results: list[PositionResult] = []
    for key, wallet_lots in lots.items():
        held = [lot for lot in wallet_lots if lot.quantity > 0]
        quantity = sum((lot.quantity for lot in held), Decimal("0"))
        if quantity <= 0:
            continue
        wallet, market_id, outcome = key
        market = markets.get(market_id)
        if market is None or market.resolution is None:
            continue
        invested = sum((lot.quantity * lot.price for lot in held), Decimal("0"))
        won = market.resolution == (1 if outcome == "yes" else 0)
        payout = quantity if won else Decimal("0")
        results.append(
            PositionResult(
                wallet=wallet,
                market_id=market_id,
                outcome=outcome,
                quantity=quantity,
                average_entry_price=invested / quantity,
                invested=invested,
                proceeds=Decimal("0"),
                payout=payout,
                fees=Decimal("0"),
                net_profit=payout - invested,
                won=won,
                first_entry_at=min(lot.timestamp for lot in held),
            )
        )
    return results
