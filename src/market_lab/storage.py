from __future__ import annotations

import sqlite3
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Iterable

from .models import Market, PositionResult, Trade
from .paper import PaperLedgerTrade


class Repository:
    """Small SQLite repository for normalized research data."""

    def __init__(self, path: str | Path = "market_lab.sqlite3") -> None:
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self._create_schema()

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS markets (
                market_id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                outcome TEXT NOT NULL,
                resolution INTEGER,
                resolved_at TEXT
            );
            CREATE TABLE IF NOT EXISTS trades (
                trade_id TEXT PRIMARY KEY,
                wallet TEXT NOT NULL,
                market_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                side TEXT NOT NULL,
                outcome TEXT NOT NULL,
                quantity TEXT NOT NULL,
                price TEXT NOT NULL,
                fee TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_trades_wallet_time ON trades(wallet, timestamp);
            CREATE INDEX IF NOT EXISTS idx_trades_market ON trades(market_id);
            CREATE INDEX IF NOT EXISTS idx_markets_resolved_at ON markets(resolved_at);
            CREATE TABLE IF NOT EXISTS wallets (
                wallet TEXT PRIMARY KEY,
                user_name TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS resolution_positions (
                wallet TEXT NOT NULL,
                market_id TEXT NOT NULL,
                outcome TEXT NOT NULL,
                quantity TEXT NOT NULL,
                average_entry_price TEXT NOT NULL,
                invested TEXT NOT NULL,
                payout TEXT NOT NULL,
                net_profit TEXT NOT NULL,
                won INTEGER NOT NULL,
                first_entry_at TEXT,
                PRIMARY KEY (wallet, market_id, outcome)
            );
            CREATE TABLE IF NOT EXISTS paper_trades (
                source_trade_id TEXT PRIMARY KEY,
                wallet TEXT NOT NULL,
                market_id TEXT NOT NULL,
                outcome TEXT NOT NULL,
                side TEXT NOT NULL,
                observed_price TEXT NOT NULL,
                simulated_price TEXT NOT NULL,
                quantity TEXT NOT NULL,
                risked TEXT NOT NULL,
                observed_at TEXT NOT NULL,
                status TEXT NOT NULL,
                pnl TEXT NOT NULL
            );
            """
        )
        columns = {row[1] for row in self.connection.execute("PRAGMA table_info(markets)")}
        if "category" not in columns:
            self.connection.execute("ALTER TABLE markets ADD COLUMN category TEXT")
        self.connection.commit()

    def upsert_markets(self, markets: Iterable[Market]) -> None:
        self.connection.executemany(
            """INSERT INTO markets (market_id, question, outcome, resolution, resolved_at, category)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(market_id) DO UPDATE SET question=excluded.question,
               outcome=excluded.outcome, resolution=excluded.resolution,
               resolved_at=excluded.resolved_at,
               category=COALESCE(excluded.category, markets.category)""",
            [(market.market_id, market.question, market.outcome, market.resolution, market.resolved_at.isoformat() if market.resolved_at else None, market.category) for market in markets],
        )
        self.connection.commit()

    def insert_trades(self, trades: Iterable[Trade]) -> int:
        trade_list = list(trades)
        rows = [(trade.trade_id, trade.wallet, trade.market_id, trade.timestamp.isoformat(), trade.side, trade.outcome, str(trade.quantity), str(trade.price), str(trade.fee)) for trade in trade_list]
        cursor = self.connection.executemany(
            "INSERT OR IGNORE INTO trades VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
        )
        names = [(trade.wallet, trade.user_name) for trade in trade_list if trade.user_name]
        self.connection.executemany(
            """INSERT INTO wallets (wallet, user_name) VALUES (?, ?)
               ON CONFLICT(wallet) DO UPDATE SET user_name=excluded.user_name
               WHERE excluded.user_name != ''""",
            names,
        )
        self.connection.commit()
        return cursor.rowcount

    def replace_resolution_positions(self, market_id: str, positions: Iterable[PositionResult]) -> None:
        self.connection.execute("DELETE FROM resolution_positions WHERE market_id = ?", (market_id,))
        self.connection.executemany(
            """INSERT INTO resolution_positions
               (wallet, market_id, outcome, quantity, average_entry_price, invested, payout, net_profit, won, first_entry_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    position.wallet,
                    position.market_id,
                    position.outcome,
                    str(position.quantity),
                    str(position.average_entry_price),
                    str(position.invested),
                    str(position.payout),
                    str(position.net_profit),
                    int(position.won),
                    position.first_entry_at.isoformat() if position.first_entry_at else None,
                )
                for position in positions
            ],
        )
        self.connection.commit()

    def load_markets(self) -> dict[str, Market]:
        rows = self.connection.execute("SELECT * FROM markets").fetchall()
        return {
            row["market_id"]: Market(
                row["market_id"], row["question"], row["outcome"], row["resolution"], _parse_time(row["resolved_at"]), row["category"] if "category" in row.keys() else None
            )
            for row in rows
        }

    def load_wallet_names(self) -> dict[str, str]:
        return {row["wallet"]: row["user_name"] for row in self.connection.execute("SELECT wallet, user_name FROM wallets")}

    def load_trades(self) -> list[Trade]:
        rows = self.connection.execute(
            """SELECT trades.*, wallets.user_name AS user_name
               FROM trades LEFT JOIN wallets ON wallets.wallet = trades.wallet
               ORDER BY trades.timestamp, trades.trade_id"""
        ).fetchall()
        return [
            Trade(
                row["trade_id"], row["wallet"], row["market_id"], _parse_time(row["timestamp"]), row["side"], row["outcome"],
                Decimal(row["quantity"]), Decimal(row["price"]), Decimal(row["fee"]), user_name=row["user_name"] or "",
            )
            for row in rows
        ]

    def insert_paper_trade(self, trade: PaperLedgerTrade) -> bool:
        cursor = self.connection.execute(
            """INSERT OR IGNORE INTO paper_trades VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (trade.source_trade_id, trade.wallet, trade.market_id, trade.outcome, trade.side, str(trade.observed_price), str(trade.simulated_price), str(trade.quantity), str(trade.risked), trade.observed_at.isoformat(), trade.status, str(trade.pnl)),
        )
        self.connection.commit()
        return cursor.rowcount == 1

    def load_paper_trades(self) -> list[PaperLedgerTrade]:
        rows = self.connection.execute("SELECT * FROM paper_trades ORDER BY observed_at, source_trade_id").fetchall()
        return [PaperLedgerTrade(row["source_trade_id"], row["wallet"], row["market_id"], row["outcome"], row["side"], Decimal(row["observed_price"]), Decimal(row["simulated_price"]), Decimal(row["quantity"]), Decimal(row["risked"]), _parse_time(row["observed_at"]), row["status"], Decimal(row["pnl"])) for row in rows]

    def settle_paper_trade(self, trade_id: str, status: str, pnl: Decimal) -> None:
        self.connection.execute("UPDATE paper_trades SET status = ?, pnl = ? WHERE source_trade_id = ?", (status, str(pnl), trade_id))
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()


def _parse_time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None
