from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Literal

Side = Literal["buy", "sell"]
Outcome = Literal["yes", "no"]


@dataclass(frozen=True)
class Market:
    market_id: str
    question: str
    outcome: Outcome
    resolution: int | None
    resolved_at: datetime | None
    category: str | None = None


@dataclass(frozen=True)
class Trade:
    trade_id: str
    wallet: str
    market_id: str
    timestamp: datetime
    side: Side
    outcome: Outcome
    quantity: Decimal
    price: Decimal
    fee: Decimal = Decimal("0")
    market_slug: str | None = None
    user_name: str = ""

    @property
    def signed_quantity(self) -> Decimal:
        return self.quantity if self.side == "buy" else -self.quantity


@dataclass(frozen=True)
class PositionResult:
    wallet: str
    market_id: str
    outcome: Outcome
    quantity: Decimal
    average_entry_price: Decimal
    invested: Decimal
    proceeds: Decimal
    payout: Decimal
    fees: Decimal
    net_profit: Decimal
    won: bool
    first_entry_at: datetime | None = None


@dataclass(frozen=True)
class TraderMetric:
    wallet: str
    resolved_positions: int
    wins: int
    win_rate: Decimal
    net_profit: Decimal
    return_on_capital: Decimal
    average_edge: Decimal
    brier_score: Decimal
    conservative_win_rate: Decimal
    score: Decimal
