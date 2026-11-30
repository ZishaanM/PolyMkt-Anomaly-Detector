"""Grade wallets from sealed market files.

Each market stays in its own database. This module only reads those files and
writes a new database, ``data/shadow/trader_grades.sqlite3``. Join that table
to a market file on ``wallet``.

The score follows PolymarketScan's published grade shape: half profit divided
by dollar volume, 35% the size of the profit on a log scale, and 15% win rate.
Their page does not publish the curves that turn those inputs into points, so
the curves below are the ones this project uses. The caps are theirs.

Profit is the sum of held-to-resolution results in the scanned categories.
Dollar volume is the sum of fill price times size, buys and sells. A wallet
that mostly sells before resolution can look weaker here than on a profile
that counts those round trips.
"""

from __future__ import annotations

import math
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

CATEGORIES = ("geopolitics", "elections", "economy", "finance")
OUTPUT = Path("data/shadow/trader_grades.sqlite3")


def return_points(profit: float, volume: float) -> float:
    """0 at no gain, 100 when profit equals dollar volume."""
    if volume <= 0 or profit <= 0:
        return 0.0
    ratio = profit / volume
    return max(0.0, min(100.0, math.log10(1 + ratio) / math.log10(2) * 100))


def profit_points(profit: float) -> float:
    """0 at $100 of profit, 100 at $1,000,000."""
    if profit <= 0:
        return 0.0
    return max(0.0, min(100.0, (math.log10(profit) - 2) / 4 * 100))


def win_points(wins: int, positions: int) -> float:
    """Neutral 50 until 20 settled positions, then the raw win rate."""
    if positions < 20:
        return 50.0
    return 100.0 * wins / positions


def trader_score(fills: int, volume: float, profit: float, wins: int, positions: int) -> float:
    raw = 0.50 * return_points(profit, volume) + 0.35 * profit_points(profit) + 0.15 * win_points(wins, positions)
    raw = min(99.0, max(2.0, raw))
    if profit <= 0:
        raw = min(raw, 45.0)
    if fills < 8:
        raw = min(raw, 55.0)
    elif fills < 30:
        raw = min(raw, 64.0)
    elif fills < 100:
        raw = min(raw, 78.0)
    elif fills < 500:
        raw = min(raw, 92.0)
    return raw


def grade_letter(score: float) -> str:
    """Letters anchored on the caps PolymarketScan publishes.

    45 is a D, 55 is a C-, 64 is a C+, 78 is a B+, and 92 is an A.
    A+ is the only band above that last cap, so it requires 500 fills.
    """
    if score > 92:
        return "A+"
    if score >= 88:
        return "A"
    if score >= 83:
        return "A-"
    if score >= 78:
        return "B+"
    if score >= 73:
        return "B"
    if score >= 68:
        return "B-"
    if score >= 64:
        return "C+"
    if score >= 60:
        return "C"
    if score >= 55:
        return "C-"
    if score >= 46:
        return "D+"
    if score >= 35:
        return "D"
    return "F"


def _scan_batch(paths: list[Path]) -> tuple[dict, dict, dict, int]:
    trades: dict[str, list] = {}
    positions: dict[str, list] = {}
    names: dict[str, str] = {}
    errors = 0
    for path in paths:
        uri = path.resolve().as_uri() + "?mode=ro"
        try:
            connection = sqlite3.connect(uri, uri=True)
        except sqlite3.Error:
            errors += 1
            continue
        try:
            for wallet, fills, volume, last, first in connection.execute(
                """SELECT lower(wallet), COUNT(*),
                          SUM(CAST(quantity AS REAL) * CAST(price AS REAL)),
                          MAX(timestamp), MIN(timestamp)
                   FROM trades GROUP BY lower(wallet)"""
            ):
                slot = trades.get(wallet)
                volume = float(volume or 0)
                if slot is None:
                    trades[wallet] = [int(fills), volume, last, first]
                else:
                    slot[0] += int(fills)
                    slot[1] += volume
                    if last and (slot[2] is None or last > slot[2]):
                        slot[2] = last
                    if first and (slot[3] is None or first < slot[3]):
                        slot[3] = first
            for wallet, held, markets, wins, profit, invested in connection.execute(
                """SELECT lower(wallet), COUNT(*), COUNT(DISTINCT market_id),
                          SUM(won), SUM(CAST(net_profit AS REAL)), SUM(CAST(invested AS REAL))
                   FROM resolution_positions GROUP BY lower(wallet)"""
            ):
                slot = positions.get(wallet)
                row = [int(held), int(markets), int(wins or 0), float(profit or 0), float(invested or 0)]
                if slot is None:
                    positions[wallet] = row
                else:
                    for index, value in enumerate(row):
                        slot[index] += value
            for wallet, name in connection.execute(
                "SELECT lower(wallet), user_name FROM wallets WHERE user_name != ''"
            ):
                current = names.get(wallet, "")
                if name and len(name) > len(current):
                    names[wallet] = name
        except sqlite3.Error:
            errors += 1
        finally:
            connection.close()
    return trades, positions, names, errors


def _merge(total: dict, names: dict[str, str], batch_trades: dict, batch_positions: dict, batch_names: dict) -> None:
    for wallet, row in batch_trades.items():
        slot = total.get(wallet)
        if slot is None:
            total[wallet] = [row[0], row[1], row[2], row[3], 0, 0, 0, 0.0, 0.0]
        else:
            slot[0] += row[0]
            slot[1] += row[1]
            if row[2] and (slot[2] is None or row[2] > slot[2]):
                slot[2] = row[2]
            if row[3] and (slot[3] is None or row[3] < slot[3]):
                slot[3] = row[3]
    for wallet, row in batch_positions.items():
        slot = total.get(wallet)
        if slot is None:
            total[wallet] = [0, 0.0, None, None, row[0], row[1], row[2], row[3], row[4]]
        else:
            slot[4] += row[0]
            slot[5] += row[1]
            slot[6] += row[2]
            slot[7] += row[3]
            slot[8] += row[4]
    for wallet, name in batch_names.items():
        current = names.get(wallet, "")
        if name and len(name) > len(current):
            names[wallet] = name


def scan_categories(root: Path, categories: tuple[str, ...] = CATEGORIES, workers: int = 12) -> tuple[dict, dict[str, str], int]:
    totals: dict = {}
    names: dict[str, str] = {}
    errors = 0
    for category in categories:
        files = list((root / category / "markets").glob("*.sqlite3"))
        batches = [files[index:index + 200] for index in range(0, len(files), 200)]
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_scan_batch, batch) for batch in batches]
            for future in as_completed(futures):
                batch_trades, batch_positions, batch_names, batch_errors = future.result()
                _merge(totals, names, batch_trades, batch_positions, batch_names)
                errors += batch_errors
                done += 1
                if done % 25 == 0 or done == len(batches):
                    print(f"{category}: {min(done * 200, len(files))}/{len(files)} files", flush=True)
    return totals, names, errors


def write_grades(path: Path, totals: dict, names: dict[str, str], categories: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    connection = sqlite3.connect(path)
    try:
        connection.executescript(
            """
            CREATE TABLE trader_grades (
                wallet TEXT PRIMARY KEY,
                user_name TEXT NOT NULL,
                fills INTEGER NOT NULL,
                volume_usd REAL NOT NULL,
                avg_fill_usd REAL NOT NULL,
                first_trade TEXT,
                last_trade TEXT,
                positions INTEGER NOT NULL,
                markets_held INTEGER NOT NULL,
                wins INTEGER NOT NULL,
                win_rate REAL,
                profit_usd REAL NOT NULL,
                invested_usd REAL NOT NULL,
                return_on_volume REAL,
                score REAL NOT NULL,
                grade TEXT NOT NULL
            );
            CREATE INDEX idx_trader_grades_grade ON trader_grades(grade);
            CREATE INDEX idx_trader_grades_score ON trader_grades(score DESC);
            CREATE TABLE grade_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        rows = []
        for wallet, slot in totals.items():
            fills, volume, last, first, positions, markets, wins, profit, invested = slot
            score = trader_score(fills, volume, profit, wins, positions)
            win_rate = (wins / positions) if positions else None
            roi = (profit / volume) if volume else None
            avg = (volume / fills) if fills else 0.0
            rows.append(
                (
                    wallet,
                    names.get(wallet, ""),
                    fills,
                    volume,
                    avg,
                    first,
                    last,
                    positions,
                    markets,
                    wins,
                    win_rate,
                    profit,
                    invested,
                    roi,
                    score,
                    grade_letter(score),
                )
            )
        connection.executemany(
            """INSERT INTO trader_grades (
                   wallet, user_name, fills, volume_usd, avg_fill_usd, first_trade, last_trade,
                   positions, markets_held, wins, win_rate, profit_usd, invested_usd,
                   return_on_volume, score, grade
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        connection.executemany(
            "INSERT INTO grade_meta (key, value) VALUES (?, ?)",
            [
                ("categories", ",".join(categories)),
                ("built_at", datetime.now(timezone.utc).isoformat()),
                ("profit", "sum of held-to-resolution net_profit"),
                ("volume", "sum of fill price times size"),
                ("score", "0.50*return + 0.35*log profit + 0.15*win rate, then sample-size caps"),
            ],
        )
        connection.commit()
    finally:
        connection.close()


def list_top(path: Path = OUTPUT, limit: int = 100) -> None:
    """Print the highest scores already saved. Does not rescan the market files."""
    connection = sqlite3.connect(path)
    try:
        print(f"Top {limit}")
        for rank, row in enumerate(
            connection.execute(
                """SELECT user_name, wallet, grade, ROUND(score, 1), fills, ROUND(profit_usd, 0),
                          ROUND(return_on_volume, 3), substr(last_trade, 1, 10)
                   FROM trader_grades ORDER BY score DESC, fills DESC LIMIT ?""",
                (limit,),
            ),
            start=1,
        ):
            name = row[0] or row[1][:10]
            print(f"{rank:3}  {row[2]:2} {row[3]:5}  {name}  fills={row[4]}  profit={row[5]}  return={row[6]}  last={row[7]}")
    finally:
        connection.close()


def summarize(path: Path, limit: int = 100) -> None:
    connection = sqlite3.connect(path)
    try:
        print("\nGrade counts")
        for grade, count in connection.execute(
            "SELECT grade, COUNT(*) FROM trader_grades GROUP BY grade ORDER BY MIN(score) DESC"
        ):
            print(f"  {grade:3} {count}")
    finally:
        connection.close()
    list_top(path, limit)


def build(root: Path = Path("data"), output: Path = OUTPUT, categories: tuple[str, ...] = CATEGORIES) -> Path:
    totals, names, errors = scan_categories(root, categories)
    print(f"wallets={len(totals)} read_errors={errors}", flush=True)
    write_grades(output, totals, names, categories)
    summarize(output)
    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Grade wallets from sealed market files, or print a saved ranking.")
    parser.add_argument("--top", type=int, nargs="?", const=100, help="Print this many saved scores and skip the rescan")
    args = parser.parse_args()
    if args.top is not None:
        list_top(OUTPUT, args.top)
    else:
        build()
