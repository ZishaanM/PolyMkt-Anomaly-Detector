from __future__ import annotations

import csv
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from .models import Market, Trade


def parse_time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None


def load_markets(path: str | Path) -> dict[str, Market]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return {
            row["market_id"]: Market(row["market_id"], row["question"], row["outcome"], int(row["resolution"]) if row["resolution"] else None, parse_time(row["resolved_at"]))
            for row in csv.DictReader(handle)
        }


def load_trades(path: str | Path) -> list[Trade]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return [Trade(row["trade_id"], row["wallet"], row["market_id"], parse_time(row["timestamp"]), row["side"], row["outcome"], Decimal(row["quantity"]), Decimal(row["price"]), Decimal(row.get("fee") or "0"), user_name=row.get("user_name") or "") for row in csv.DictReader(handle)]
