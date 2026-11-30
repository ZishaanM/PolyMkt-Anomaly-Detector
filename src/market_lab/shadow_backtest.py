"""Paper-copy the top 100 wallets, re-ranked every hour.

Reads the sealed market files and writes ``data/shadow/shadow_copies.sqlite3``.
It does not place orders, poll every minute, or link wallets that split their
trading across new addresses.

At the start of each hour the grade score is rebuilt from fills and from
held-to-resolution profits whose markets resolved before that hour. The top
100 wallets are the watch list for buys that print during the hour. A buy is
paper-copied for a fixed dollar size only when the last price in that same
hour is still within 10% of the price they paid. The paper share is held to
resolution. A sale before resolution is not followed.
"""

from __future__ import annotations

import argparse
import calendar
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from market_lab.trader_grade import CATEGORIES, grade_letter

OUTPUT = Path("data/shadow/shadow_copies.sqlite3")
SWEEP_BANDS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 1.00)
ACTIVITY = np.dtype([
    ("hour", np.int32),
    ("wallet", np.int32),
    ("fills", np.int64),
    ("volume", np.float64),
])
RESOLUTION = np.dtype([
    ("hour", np.int32),
    ("wallet", np.int32),
    ("profit", np.float64),
    ("wins", np.int64),
    ("positions", np.int64),
])
BUY = np.dtype([
    ("hour", np.int32),
    ("wallet", np.int32),
    ("market", np.int32),
    ("outcome", np.int8),
    ("won", np.int8),
    ("entry", np.float64),
    ("copy", np.float64),
])


@dataclass(frozen=True)
class WatchResult:
    hours: np.ndarray
    wallets: np.ndarray
    scores: np.ndarray
    current_wallets: np.ndarray
    current_scores: np.ndarray
    current_fills: np.ndarray
    current_profit: np.ndarray


@dataclass(frozen=True)
class BacktestResult:
    output: Path
    markets: int
    wallets: int
    read_errors: int
    watched: int
    taken: int
    pnl: float
    sweep: list[dict]


def unix_bucket(timestamp: str, interval_hours: int) -> int:
    """Hour index of a UTC timestamp. Buckets are ``interval_hours`` wide."""
    if len(timestamp) >= 19 and timestamp[4] == "-" and timestamp[10] == "T" and (
        timestamp.endswith("+00:00") or timestamp.endswith("Z") or len(timestamp) == 19
    ):
        unix = calendar.timegm((
            int(timestamp[0:4]),
            int(timestamp[5:7]),
            int(timestamp[8:10]),
            int(timestamp[11:13]),
            int(timestamp[14:16]),
            int(timestamp[17:19]),
        ))
    else:
        parsed = datetime.fromisoformat(timestamp)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        unix = int(parsed.timestamp())
    return unix // (interval_hours * 3600)


def bucket_start(bucket: int, interval_hours: int) -> str:
    unix = int(bucket) * interval_hours * 3600
    return datetime.fromtimestamp(unix, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def within_band(entry: float, later: float, band: float) -> bool:
    """True when ``later`` is at most ``band`` above or below ``entry``."""
    if entry <= 0 or later <= 0 or entry > 1 or later > 1:
        return False
    return abs(later - entry) / entry <= band + 1e-9


def paper_pnl(copy_price: float, won: int, budget: float) -> float:
    """Profit on one held-to-resolution paper buy of ``budget`` dollars."""
    payout = 1.0 if won == 1 else 0.0
    return budget * (payout / copy_price - 1.0)


def scores_for(fills: np.ndarray, volume: np.ndarray, profit: np.ndarray, wins: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Vector form of ``trader_score``. Same caps, same curves."""
    fills = np.asarray(fills)
    volume = np.asarray(volume, dtype=np.float64)
    profit = np.asarray(profit, dtype=np.float64)
    wins = np.asarray(wins, dtype=np.float64)
    positions = np.asarray(positions)
    return_points = np.zeros(fills.shape, dtype=np.float64)
    gained = (volume > 0) & (profit > 0)
    return_points[gained] = np.log10(1 + profit[gained] / volume[gained]) / np.log10(2) * 100
    return_points = np.clip(return_points, 0, 100)
    profit_points = np.zeros(fills.shape, dtype=np.float64)
    rich = profit > 0
    profit_points[rich] = (np.log10(profit[rich]) - 2) / 4 * 100
    profit_points = np.clip(profit_points, 0, 100)
    win_points = np.where(positions < 20, 50.0, 100.0 * wins / np.maximum(positions, 1))
    raw = np.clip(0.50 * return_points + 0.35 * profit_points + 0.15 * win_points, 2, 99)
    raw = np.where(profit <= 0, np.minimum(raw, 45), raw)
    raw = np.where(fills < 8, np.minimum(raw, 55), raw)
    raw = np.where((fills >= 8) & (fills < 30), np.minimum(raw, 64), raw)
    raw = np.where((fills >= 30) & (fills < 100), np.minimum(raw, 78), raw)
    raw = np.where((fills >= 100) & (fills < 500), np.minimum(raw, 92), raw)
    return raw


def select_top(wallet_ids: np.ndarray, score: np.ndarray, fills: np.ndarray, profit: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Highest scores, then more fills, then more profit. Best row first."""
    count = int(wallet_ids.size)
    if count == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, np.empty(0, dtype=np.float64)
    if count <= top_k:
        order = np.lexsort((wallet_ids, profit, fills, score))[::-1]
        return wallet_ids[order].astype(np.int32, copy=False), score[order]
    picked = np.argpartition(score, -top_k)[-top_k:]
    cutoff = score[picked].min()
    head = np.flatnonzero(score >= cutoff)
    order = np.lexsort((wallet_ids[head], profit[head], fills[head], score[head]))
    chosen = head[order[-top_k:]][::-1]
    return wallet_ids[chosen].astype(np.int32, copy=False), score[chosen]


def _rank_now(fills, volume, profit, wins, positions, touched: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    eligible = np.flatnonzero(touched & (profit > 0) & (fills > 0))
    if eligible.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
    score = scores_for(fills[eligible], volume[eligible], profit[eligible], wins[eligible], positions[eligible])
    return select_top(eligible, score, fills[eligible], profit[eligible], top_k)


def build_watch(activity: np.ndarray, resolutions: np.ndarray, n_wallets: int, top_k: int) -> WatchResult:
    """Watch list at the start of each hour.

    Fills and resolved profits from that hour count toward the next hour's
    ranking, so a trade cannot put its own wallet onto the list.
    """
    empty_ids = np.empty(0, dtype=np.int32)
    empty_scores = np.empty(0, dtype=np.float64)
    if n_wallets == 0:
        return WatchResult(empty_ids, empty_ids, empty_scores, empty_ids, empty_scores, empty_ids, empty_scores)
    fills = np.zeros(n_wallets, dtype=np.int64)
    volume = np.zeros(n_wallets, dtype=np.float64)
    profit = np.zeros(n_wallets, dtype=np.float64)
    wins = np.zeros(n_wallets, dtype=np.int64)
    positions = np.zeros(n_wallets, dtype=np.int64)
    touched = np.zeros(n_wallets, dtype=bool)
    if len(activity):
        activity = activity[np.argsort(activity["hour"], kind="mergesort")]
    if len(resolutions):
        resolutions = resolutions[np.argsort(resolutions["hour"], kind="mergesort")]
    act_hours = activity["hour"] if len(activity) else np.empty(0, dtype=np.int32)
    res_hours = resolutions["hour"] if len(resolutions) else np.empty(0, dtype=np.int32)
    hours = np.unique(np.concatenate([act_hours, res_hours])) if act_hours.size or res_hours.size else np.empty(0, dtype=np.int32)
    hour_parts: list[np.ndarray] = []
    wallet_parts: list[np.ndarray] = []
    score_parts: list[np.ndarray] = []
    for index, hour in enumerate(hours):
        ids, chosen = _rank_now(fills, volume, profit, wins, positions, touched, top_k)
        if ids.size:
            hour_parts.append(np.full(ids.size, int(hour), dtype=np.int32))
            wallet_parts.append(ids)
            score_parts.append(chosen)
        left = int(np.searchsorted(act_hours, hour, side="left"))
        right = int(np.searchsorted(act_hours, hour, side="right"))
        if right > left:
            wallets = activity["wallet"][left:right]
            np.add.at(fills, wallets, activity["fills"][left:right])
            np.add.at(volume, wallets, activity["volume"][left:right])
            touched[wallets] = True
        left = int(np.searchsorted(res_hours, hour, side="left"))
        right = int(np.searchsorted(res_hours, hour, side="right"))
        if right > left:
            wallets = resolutions["wallet"][left:right]
            np.add.at(profit, wallets, resolutions["profit"][left:right])
            np.add.at(wins, wallets, resolutions["wins"][left:right])
            np.add.at(positions, wallets, resolutions["positions"][left:right])
            touched[wallets] = True
        if index and index % 1000 == 0:
            print(f"ranked {index}/{len(hours)} hours", flush=True)
    current, current_scores = _rank_now(fills, volume, profit, wins, positions, touched, top_k)
    return WatchResult(
        np.concatenate(hour_parts) if hour_parts else empty_ids,
        np.concatenate(wallet_parts) if wallet_parts else empty_ids,
        np.concatenate(score_parts) if score_parts else empty_scores,
        current,
        current_scores,
        fills[current] if current.size else empty_ids,
        profit[current] if current.size else empty_scores,
    )


def _pack_keys(hours: np.ndarray, wallets: np.ndarray) -> np.ndarray:
    return (hours.astype(np.int64) << 32) | wallets.astype(np.int64)


def band_table(entry: np.ndarray, copy: np.ndarray, won: np.ndarray, budget: float, bands: list[float | None]) -> list[dict]:
    rows = []
    for band in bands:
        if band is None:
            mask = (won >= 0) & (entry > 0) & (copy > 0) & (copy <= 1) & (entry <= 1)
            label = "any price"
        else:
            moved = np.zeros(entry.shape, dtype=np.float64)
            valid = (won >= 0) & (entry > 0) & (copy > 0) & (copy <= 1) & (entry <= 1)
            np.divide(np.abs(copy - entry), entry, out=moved, where=entry > 0)
            mask = valid & (moved <= band + 1e-9)
            label = f"{band:.0%}"
        taken = int(mask.sum())
        if taken == 0:
            rows.append({"band": label, "copies": 0, "wins": 0, "pnl": 0.0, "return_on_risk": 0.0, "median_return": 0.0})
            continue
        pnl = budget * (np.where(won[mask] == 1, 1.0, 0.0) / copy[mask] - 1.0)
        total = float(pnl.sum())
        rows.append({
            "band": label,
            "copies": taken,
            "wins": int((won[mask] == 1).sum()),
            "pnl": total,
            "return_on_risk": total / (budget * taken),
            "median_return": float(np.median(pnl / budget)),
        })
    return rows


def _hour_bucket(hour_text: str, interval_hours: int, cache: dict[str, int]) -> int | None:
    """Bucket for a UTC hour prefix such as ``2026-01-01T05``."""
    if not hour_text or len(hour_text) < 13:
        return None
    slot = cache.get(hour_text)
    if slot is None:
        slot = unix_bucket(f"{hour_text}:00:00+00:00", interval_hours)
        cache[hour_text] = slot
    return slot


def _read_market(connection: sqlite3.Connection, market_id: str, interval_hours: int) -> tuple[list, list, list]:
    """Aggregate one sealed market in SQL. The file is opened read-only by the caller."""
    market = connection.execute("SELECT resolution, resolved_at FROM markets LIMIT 1").fetchone()
    resolution = None if market is None or market[0] is None else int(market[0])
    resolved_at = None if market is None else market[1]
    buckets: dict[str, int] = {}
    activity: list[tuple] = []
    for wallet, hour_text, fills, volume in connection.execute(
        """SELECT lower(wallet), substr(timestamp, 1, 13), COUNT(*),
                  SUM(CAST(price AS REAL) * CAST(quantity AS REAL))
           FROM trades GROUP BY 1, 2"""
    ):
        hour = _hour_bucket(hour_text, interval_hours, buckets)
        if wallet and hour is not None:
            activity.append((wallet, hour, int(fills), float(volume or 0)))
    close: dict[tuple[str, str], float] = {}
    for hour_text, outcome, price in connection.execute(
        """SELECT hour, outcome, price FROM (
               SELECT substr(timestamp, 1, 13) AS hour,
                      lower(outcome) AS outcome,
                      CAST(price AS REAL) AS price,
                      ROW_NUMBER() OVER (
                          PARTITION BY substr(timestamp, 1, 13), lower(outcome)
                          ORDER BY timestamp DESC
                      ) AS rn
               FROM trades
               WHERE lower(outcome) IN ('yes', 'no') AND CAST(price AS REAL) > 0
           ) WHERE rn = 1"""
    ):
        close[(hour_text, outcome)] = float(price)
    buys: list[tuple] = []
    for wallet, hour_text, outcome, price in connection.execute(
        """SELECT lower(wallet), substr(timestamp, 1, 13), lower(outcome), CAST(price AS REAL)
           FROM trades
           WHERE lower(side) = 'buy'"""
    ):
        hour = _hour_bucket(hour_text, interval_hours, buckets)
        if not wallet or hour is None or outcome not in {"yes", "no"}:
            continue
        entry = float(price or 0)
        copy = close.get((hour_text, outcome), entry)
        won = -1 if resolution is None else 1 if (outcome == "yes") == (resolution == 1) else 0
        buys.append((wallet, hour, market_id, 1 if outcome == "yes" else 0, won, entry, copy))
    resolutions: list[tuple] = []
    if resolved_at:
        try:
            resolved_hour = unix_bucket(resolved_at, interval_hours)
        except (TypeError, ValueError):
            resolved_hour = None
        if resolved_hour is not None:
            for wallet, net_profit, won in connection.execute(
                "SELECT lower(wallet), CAST(net_profit AS REAL), won FROM resolution_positions"
            ):
                if wallet:
                    resolutions.append((wallet, resolved_hour, float(net_profit or 0), int(won or 0)))
    return activity, buys, resolutions


def _scan_batch(paths: list[str], interval_hours: int) -> tuple[list, list, list, dict[str, str], int]:
    activity: list[tuple] = []
    buys: list[tuple] = []
    resolutions: list[tuple] = []
    names: dict[str, str] = {}
    errors = 0
    for path in paths:
        uri = Path(path).resolve().as_uri() + "?mode=ro"
        try:
            connection = sqlite3.connect(uri, uri=True)
        except sqlite3.Error:
            errors += 1
            continue
        try:
            file_activity, file_buys, file_resolutions = _read_market(connection, Path(path).stem, interval_hours)
            activity.extend(file_activity)
            buys.extend(file_buys)
            resolutions.extend(file_resolutions)
            for wallet, name in connection.execute("SELECT lower(wallet), user_name FROM wallets WHERE user_name != ''"):
                current = names.get(wallet, "")
                if name and len(name) > len(current):
                    names[wallet] = name
        except sqlite3.Error:
            errors += 1
        finally:
            connection.close()
    return activity, buys, resolutions, names, errors


def _empty(dtype: np.dtype) -> np.ndarray:
    return np.empty(0, dtype=dtype)


def _pack_buys(rows: list[tuple], intern, market_of) -> np.ndarray:
    out = np.empty(len(rows), dtype=BUY)
    for index, (wallet, hour, market_id, outcome, won, entry, copy) in enumerate(rows):
        out[index] = (hour, intern(wallet), market_of(market_id), outcome, won, entry, copy)
    return out


def _remember(names: dict[str, str], batch: dict[str, str]) -> None:
    for wallet, name in batch.items():
        if name and len(name) > len(names.get(wallet, "")):
            names[wallet] = name


def _open_events(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("CREATE TABLE activity (hour INTEGER, wallet INTEGER, fills INTEGER, volume REAL)")
    connection.execute("CREATE TABLE resolution (hour INTEGER, wallet INTEGER, profit REAL, wins INTEGER, positions INTEGER)")
    return connection


def _fetch_grouped(connection: sqlite3.Connection, query: str, dtype: np.dtype) -> np.ndarray:
    cursor = connection.execute(query)
    parts: list[np.ndarray] = []
    while True:
        rows = cursor.fetchmany(250000)
        if not rows:
            break
        part = np.empty(len(rows), dtype=dtype)
        for index, row in enumerate(rows):
            part[index] = row
        parts.append(part)
    if not parts:
        return _empty(dtype)
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def scan_markets(root: Path, cache: Path, categories: tuple[str, ...], interval_hours: int, workers: int) -> dict:
    wallet_ids: dict[str, int] = {}
    wallet_list: list[str] = []
    names: dict[str, str] = {}
    market_ids: dict[str, int] = {}
    market_list: list[str] = []
    buy_paths: list[Path] = []
    errors = 0
    markets = 0
    chunk = 0
    events = _open_events(cache / "events.sqlite3")

    def intern(wallet: str) -> int:
        slot = wallet_ids.get(wallet)
        if slot is None:
            slot = len(wallet_list)
            wallet_ids[wallet] = slot
            wallet_list.append(wallet)
        return slot

    def market_of(market_id: str) -> int:
        slot = market_ids.get(market_id)
        if slot is None:
            slot = len(market_list)
            market_ids[market_id] = slot
            market_list.append(market_id)
        return slot

    try:
        for category in categories:
            files = [str(path) for path in (root / category / "markets").glob("*.sqlite3")]
            markets += len(files)
            print(f"{category}: {len(files)} files", flush=True)
            batches = [files[index:index + 100] for index in range(0, len(files), 100)]
            done = 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_scan_batch, batch, interval_hours) for batch in batches]
                for future in as_completed(futures):
                    activity, buys, resolutions, batch_names, batch_errors = future.result()
                    errors += batch_errors
                    _remember(names, batch_names)
                    if activity:
                        events.executemany(
                            "INSERT INTO activity VALUES (?,?,?,?)",
                            ((hour, intern(wallet), int(fills), float(volume)) for wallet, hour, fills, volume in activity),
                        )
                    if resolutions:
                        events.executemany(
                            "INSERT INTO resolution VALUES (?,?,?,?,?)",
                            (
                                (hour, intern(wallet), float(profit), int(won), 1)
                                for wallet, hour, profit, won in resolutions
                            ),
                        )
                    if buys:
                        array = _pack_buys(buys, intern, market_of)
                        path = cache / f"buys_{chunk:05d}.npy"
                        np.save(path, array)
                        buy_paths.append(path)
                    events.commit()
                    chunk += 1
                    done += 1
                    if done % 5 == 0 or done == len(batches):
                        print(f"{category}: {min(done * 100, len(files))}/{len(files)} files", flush=True)
        print("Summing hourly wallet records", flush=True)
        activity_rows = _fetch_grouped(
            events,
            "SELECT hour, wallet, SUM(fills), SUM(volume) FROM activity GROUP BY hour, wallet",
            ACTIVITY,
        )
        resolution_rows = _fetch_grouped(
            events,
            "SELECT hour, wallet, SUM(profit), SUM(wins), SUM(positions) FROM resolution GROUP BY hour, wallet",
            RESOLUTION,
        )
    finally:
        events.close()
    return {
        "wallets": wallet_list,
        "names": names,
        "markets": market_list,
        "activity": activity_rows,
        "resolutions": resolution_rows,
        "buy_paths": buy_paths,
        "errors": errors,
        "market_count": markets,
    }


def _watch_index(watch: WatchResult) -> tuple[np.ndarray, np.ndarray]:
    if watch.hours.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    keys = _pack_keys(watch.hours, watch.wallets)
    order = np.argsort(keys)
    return keys[order], watch.scores[order]


def collect_watched(buy_paths: list[Path], watch_keys: np.ndarray, watch_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kept: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    if watch_keys.size == 0:
        return _empty(BUY), np.empty(0, dtype=np.float64)
    last = len(watch_keys) - 1
    for path in buy_paths:
        buys = np.load(path)
        if len(buys) == 0:
            continue
        keys = _pack_keys(buys["hour"], buys["wallet"])
        pos = np.searchsorted(watch_keys, keys)
        pos = np.clip(pos, 0, last)
        hit = watch_keys[pos] == keys
        if hit.any():
            kept.append(buys[hit])
            scores.append(watch_scores[pos[hit]])
    if not kept:
        return _empty(BUY), np.empty(0, dtype=np.float64)
    return np.concatenate(kept), np.concatenate(scores)


def sweep_bands(band: float) -> list[float | None]:
    bands = list(SWEEP_BANDS)
    if not any(abs(item - band) < 1e-12 for item in bands):
        bands.append(band)
        bands.sort()
    return [*bands, None]


def write_result(
    path: Path,
    scan: dict,
    watch: WatchResult,
    buys: np.ndarray,
    scores: np.ndarray,
    reasons: np.ndarray,
    pnl: np.ndarray,
    sweep: list[dict],
    settings: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    connection = sqlite3.connect(path)
    try:
        connection.executescript(
            """
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE current_ranking (
                rank INTEGER PRIMARY KEY,
                wallet TEXT NOT NULL,
                user_name TEXT NOT NULL,
                score REAL NOT NULL,
                grade TEXT NOT NULL,
                fills INTEGER NOT NULL,
                profit_usd REAL NOT NULL,
                hours_on_list INTEGER NOT NULL
            );
            CREATE TABLE watch_time (
                wallet TEXT PRIMARY KEY,
                user_name TEXT NOT NULL,
                hours_on_list INTEGER NOT NULL
            );
            CREATE TABLE copies (
                wallet TEXT NOT NULL,
                user_name TEXT NOT NULL,
                market_id TEXT NOT NULL,
                outcome TEXT NOT NULL,
                hour_start TEXT NOT NULL,
                entry_price REAL NOT NULL,
                copy_price REAL NOT NULL,
                won INTEGER NOT NULL,
                budget REAL NOT NULL,
                pnl REAL NOT NULL,
                score REAL NOT NULL,
                reason TEXT NOT NULL
            );
            CREATE TABLE band_sweep (
                band TEXT PRIMARY KEY,
                copies INTEGER NOT NULL,
                wins INTEGER NOT NULL,
                pnl REAL NOT NULL,
                return_on_risk REAL NOT NULL,
                median_return REAL NOT NULL
            );
            """
        )
        wallets = scan["wallets"]
        names = scan["names"]
        markets = scan["markets"]
        hours_on: dict[int, int] = {}
        if watch.wallets.size:
            unique, counts = np.unique(watch.wallets, return_counts=True)
            hours_on = {int(wallet): int(count) for wallet, count in zip(unique, counts)}
        connection.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            [(key, str(value)) for key, value in settings.items()],
        )
        connection.executemany(
            """INSERT INTO current_ranking
               (rank, wallet, user_name, score, grade, fills, profit_usd, hours_on_list)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    rank,
                    wallets[int(wallet)],
                    names.get(wallets[int(wallet)], ""),
                    float(score),
                    grade_letter(float(score)),
                    int(fills),
                    float(profit),
                    hours_on.get(int(wallet), 0),
                )
                for rank, (wallet, score, fills, profit) in enumerate(
                    zip(watch.current_wallets, watch.current_scores, watch.current_fills, watch.current_profit),
                    start=1,
                )
            ],
        )
        connection.executemany(
            "INSERT INTO watch_time (wallet, user_name, hours_on_list) VALUES (?, ?, ?)",
            [(wallets[wallet], names.get(wallets[wallet], ""), count) for wallet, count in hours_on.items()],
        )
        connection.executemany(
            """INSERT INTO band_sweep
               (band, copies, wins, pnl, return_on_risk, median_return)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [(row["band"], row["copies"], row["wins"], row["pnl"], row["return_on_risk"], row["median_return"]) for row in sweep],
        )
        reason_name = {0: "taken", 1: "outside_band", 2: "unresolved", 3: "bad_price"}
        interval = int(settings["interval_hours"])
        budget = float(settings["budget"])
        for start in range(0, len(buys), 20000):
            stop = start + 20000
            rows = []
            for wallet, market, outcome, hour, entry, copy, won, score, reason, profit in zip(
                buys["wallet"][start:stop],
                buys["market"][start:stop],
                buys["outcome"][start:stop],
                buys["hour"][start:stop],
                buys["entry"][start:stop],
                buys["copy"][start:stop],
                buys["won"][start:stop],
                scores[start:stop],
                reasons[start:stop],
                pnl[start:stop],
            ):
                address = wallets[int(wallet)]
                rows.append((
                    address,
                    names.get(address, ""),
                    markets[int(market)],
                    "yes" if int(outcome) == 1 else "no",
                    bucket_start(int(hour), interval),
                    float(entry),
                    float(copy),
                    int(won),
                    budget,
                    float(profit),
                    float(score),
                    reason_name[int(reason)],
                ))
            connection.executemany(
                """INSERT INTO copies (
                       wallet, user_name, market_id, outcome, hour_start, entry_price, copy_price,
                       won, budget, pnl, score, reason
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )
        connection.commit()
    finally:
        connection.close()


def _print_summary(result: BacktestResult, watch: WatchResult, scan: dict, band: float, budget: float) -> None:
    wallets = scan["wallets"]
    names = scan["names"]
    print("", flush=True)
    print(f"Watched buys: {result.watched}", flush=True)
    print(f"Paper buys within {band:.0%} : {result.taken}", flush=True)
    print(f"Paper P&L on ${budget:.0f} each: {result.pnl:.2f}", flush=True)
    if result.taken:
        print(f"Return on money risked: {result.pnl / (budget * result.taken):.1%}", flush=True)
    print("\nPrice band    Copies    Win rate    Return    Median copy", flush=True)
    for row in result.sweep:
        win_rate = (row["wins"] / row["copies"]) if row["copies"] else 0
        print(
            f"{row['band']:12}  {row['copies']:8}  {win_rate:9.1%}  {row['return_on_risk']:8.1%}  {row['median_return']:8.1%}",
            flush=True,
        )
    print("\nCurrent top of the hourly ranking", flush=True)
    for rank, (wallet, score) in enumerate(zip(watch.current_wallets, watch.current_scores), start=1):
        address = wallets[int(wallet)]
        name = names.get(address, "") or address[:10]
        print(f"{rank:3}  {grade_letter(float(score)):2} {float(score):5.1f}  {name}", flush=True)
        if rank == 20:
            break
    print(f"\nSaved {result.output}", flush=True)


def run(
    root: Path = Path("data"),
    output: Path = OUTPUT,
    categories: tuple[str, ...] = CATEGORIES,
    band: float = 0.10,
    top_k: int = 100,
    interval_hours: int = 1,
    budget: float = 100.0,
    workers: int = 4,
) -> BacktestResult:
    if band < 0 or top_k < 1 or interval_hours < 1 or budget <= 0:
        raise ValueError("band, top, interval, and budget must be positive")
    cache = output.parent / "_shadow_cache"
    if cache.exists():
        shutil.rmtree(cache)
    cache.mkdir(parents=True)
    try:
        print("Reading sealed markets", flush=True)
        scan = scan_markets(root, cache, categories, interval_hours, workers)
        print(f"wallets={len(scan['wallets'])} markets={scan['market_count']} read_errors={scan['errors']}", flush=True)
        activity = scan["activity"]
        resolutions = scan["resolutions"]
        print(f"Ranking {len(np.unique(activity['hour'])) if len(activity) else 0} hours", flush=True)
        watch = build_watch(activity, resolutions, len(scan["wallets"]), top_k)
        keys, key_scores = _watch_index(watch)
        buys, scores = collect_watched(scan["buy_paths"], keys, key_scores)
        print(f"Watched buy signals: {len(buys)}", flush=True)
        reasons, pnl = _judge(buys, band, budget)
        sweep = band_table(buys["entry"], buys["copy"], buys["won"], budget, sweep_bands(band))
        taken = int((reasons == 0).sum()) if len(reasons) else 0
        total = float(pnl.sum()) if len(pnl) else 0.0
        settings = {
            "categories": ",".join(categories),
            "built_at": datetime.now(timezone.utc).isoformat(),
            "band": band,
            "top_k": top_k,
            "interval_hours": interval_hours,
            "budget": budget,
            "markets": scan["market_count"],
            "wallets": len(scan["wallets"]),
            "read_errors": scan["errors"],
            "rule": (
                "Re-rank at the start of each hour from earlier fills and earlier resolutions. "
                f"Paper-buy ${budget:.0f} of each top-{top_k} buy when the hour's last price is within {band:.0%} "
                "of their price, and hold that paper share to resolution."
            ),
        }
        result = BacktestResult(output, scan["market_count"], len(scan["wallets"]), scan["errors"], len(buys), taken, total, sweep)
        write_result(output, scan, watch, buys, scores, reasons, pnl, sweep, settings)
        _print_summary(result, watch, scan, band, budget)
        return result
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def _judge(buys: np.ndarray, band: float, budget: float) -> tuple[np.ndarray, np.ndarray]:
    count = len(buys)
    reasons = np.full(count, 3, dtype=np.int8)
    pnl = np.zeros(count, dtype=np.float64)
    if count == 0:
        return reasons, pnl
    entry = buys["entry"]
    copy = buys["copy"]
    won = buys["won"]
    unresolved = won < 0
    valid = (~unresolved) & (entry > 0) & (copy > 0) & (entry <= 1) & (copy <= 1)
    moved = np.zeros(count, dtype=np.float64)
    np.divide(np.abs(copy - entry), entry, out=moved, where=entry > 0)
    inside = valid & (moved <= band + 1e-9)
    reasons[unresolved] = 2
    reasons[valid & ~inside] = 1
    reasons[~unresolved & ~valid] = 3
    reasons[inside] = 0
    pnl[inside] = budget * (np.where(won[inside] == 1, 1.0, 0.0) / copy[inside] - 1.0)
    return reasons, pnl


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper-copy the hourly top 100 from sealed market files.")
    parser.add_argument("--band", type=float, default=0.10, help="Copy when the hour's price is within this fraction of their fill")
    parser.add_argument("--top", type=int, default=100, help="How many wallets to watch after each hourly re-rank")
    parser.add_argument("--interval-hours", type=int, default=1, help="Hours between ranking updates and price checks")
    parser.add_argument("--budget", type=float, default=100.0, help="Paper dollars risked on each copied buy")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.root, args.output, CATEGORIES, args.band, args.top, args.interval_hours, args.budget, args.workers)


if __name__ == "__main__":
    main()
