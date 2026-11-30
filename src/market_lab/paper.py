from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from .models import Trade


@dataclass(frozen=True)
class PaperCopy:
    source_trade_id: str
    wallet: str
    market_id: str
    outcome: str
    observed_price: Decimal
    simulated_price: Decimal
    quantity: Decimal
    delay_seconds: int


@dataclass(frozen=True)
class PaperLedgerTrade:
    source_trade_id: str
    wallet: str
    market_id: str
    outcome: str
    side: str
    observed_price: Decimal
    simulated_price: Decimal
    quantity: Decimal
    risked: Decimal
    observed_at: datetime
    status: str = "OPEN"
    pnl: Decimal = Decimal("0")


def create_paper_ledger_trade(trade: Trade, simulated_price: Decimal, risk_budget: Decimal) -> PaperLedgerTrade:
    if trade.side != "buy":
        raise ValueError("Paper ledger purchases currently require buy-side source trades")
    quantity = risk_budget / simulated_price if simulated_price > 0 else Decimal("0")
    return PaperLedgerTrade(trade.trade_id, trade.wallet, trade.market_id, trade.outcome, trade.side, trade.price, simulated_price, quantity, risk_budget, trade.timestamp)


def settle_paper_trade(trade: PaperLedgerTrade, resolution: int) -> PaperLedgerTrade:
    won = resolution == (1 if trade.outcome == "yes" else 0)
    payout = trade.quantity if won else Decimal("0")
    return PaperLedgerTrade(trade.source_trade_id, trade.wallet, trade.market_id, trade.outcome, trade.side, trade.observed_price, trade.simulated_price, trade.quantity, trade.risked, trade.observed_at, "SETTLED", payout - trade.risked)


def simulate_delayed_copy(trades: list[Trade], delay_seconds: int = 60, slippage: Decimal = Decimal("0.01"), quantity: Decimal = Decimal("1")) -> list[PaperCopy]:
    """Create paper fills only; this function cannot submit orders."""
    copies = []
    for trade in sorted(trades, key=lambda item: item.timestamp):
        direction = Decimal("1") if trade.side == "buy" else Decimal("-1")
        simulated_price = max(Decimal("0"), min(Decimal("1"), trade.price + direction * slippage))
        copies.append(PaperCopy(trade.trade_id, trade.wallet, trade.market_id, trade.outcome, trade.price, simulated_price, quantity, delay_seconds))
    return copies
