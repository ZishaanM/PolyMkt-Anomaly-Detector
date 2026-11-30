from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, getcontext
from math import log
from typing import Iterable

from .models import PositionResult, TraderMetric

getcontext().prec = 28


def rank_traders(results: Iterable[PositionResult], prior_alpha: Decimal = Decimal("1"), prior_beta: Decimal = Decimal("1")) -> list[TraderMetric]:
    grouped: dict[str, list[PositionResult]] = defaultdict(list)
    for result in results:
        grouped[result.wallet].append(result)

    metrics = []
    for wallet, positions in grouped.items():
        wins = sum(position.won for position in positions)
        count = len(positions)
        capital = sum((position.invested for position in positions), Decimal("0"))
        profit = sum((position.net_profit for position in positions), Decimal("0"))
        conservative = (Decimal(wins) + prior_alpha) / (Decimal(count) + prior_alpha + prior_beta)
        win_rate = Decimal(wins) / Decimal(count)
        edges = [Decimal(int(position.won)) - position.average_entry_price for position in positions]
        average_edge = sum(edges, Decimal("0")) / Decimal(count)
        brier = sum(((position.average_entry_price - Decimal(int(position.won))) ** 2 for position in positions), Decimal("0")) / Decimal(count)
        roc = profit / capital if capital else Decimal("0")
        score = roc + average_edge + (Decimal("1") - brier) * Decimal("0.1")
        metrics.append(TraderMetric(wallet, count, wins, win_rate, profit, roc, average_edge, brier, conservative, score))
    return sorted(metrics, key=lambda metric: metric.score, reverse=True)


def log_loss(results: Iterable[PositionResult], epsilon: Decimal = Decimal("0.0001")) -> Decimal:
    values = []
    for position in results:
        probability = position.average_entry_price if position.outcome == "yes" else Decimal("1") - position.average_entry_price
        probability = max(epsilon, min(Decimal("1") - epsilon, probability))
        actual = Decimal(int(position.won))
        values.append(-(actual * Decimal(str(log(float(probability)))) + (1 - actual) * Decimal(str(log(float(1 - probability))))))
    return sum(values, Decimal("0")) / Decimal(len(values)) if values else Decimal("0")
