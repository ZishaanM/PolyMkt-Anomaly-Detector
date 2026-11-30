"""Rank unusual purchases in sealed market files.

The pipeline has three stages, so more months or more categories only add work
where data is new:

1. Feature extraction, one parent event at a time, in worker processes. Each
   resolution month of a category becomes one cached file. A month is only
   recomputed when the markets in it change.
2. Wallet history across every category in the run.
3. Four models per category: an Isolation Forest, a Gaussian mixture, a
   statistics-only score, and a majority vote of the three. Then validation.

Only values known when the trade was placed feed the models. Everything that
needs hindsight (who won, later spikes, later prices, the actual resolution
time) is kept for validation and the report.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from .events import EventInfo, event_index_path, read_event_index, update_event_index


FEATURE_VERSION = 5

# Every input considered for the ML models. All are known when the purchase is placed.
CANDIDATE_FEATURES = (
    "log_dollars",
    "log_payout",
    "entry_price",
    "longshotness",
    "log_relative_size",
    "log_trailing_event_volume",
    "log_hours_to_scheduled_end",
    "log_market_age_hours",
    "life_fraction",
    "log_pre_volume_surge",
    "pre_price_move",
    "log_trailing_active_wallets",
    "log_wallet_prior_trades",
    "wallet_newness",
    "log_wallet_amount_ratio",
    "log_market_amount_ratio",
    "log_event_markets",
    "book_quietness",
    "near_resolution",
    "market_newness",
)

# The inputs the Isolation Forest and the Gaussian mixture use. Left out as redundant on the
# five-category run: entry_price (the same ranking as longshotness), log_payout (log_dollars plus
# longshotness), life_fraction (a function of age and time to the end), and
# log_trailing_event_volume (log_dollars minus log_relative_size, and tracks active wallets).
MODEL_FEATURES = (
    "log_dollars",
    "longshotness",
    "log_relative_size",
    "log_hours_to_scheduled_end",
    "log_market_age_hours",
    "log_pre_volume_surge",
    "pre_price_move",
    "log_trailing_active_wallets",
    "log_wallet_prior_trades",
    "log_wallet_amount_ratio",
    "log_market_amount_ratio",
    "log_event_markets",
)

# Statistics-only model: gold-informed "insider shape" hallmarks (higher = more anomalous).
# Dropped size ratios and book_quietness — known public outliers were mid/low on size and
# often traded into busy books. Kept longshot + fresh wallet; added near-resolution timing
# and young markets (both elevated in the gold set). Score = max percentile across these.
STATISTICAL_FEATURES = (
    "longshotness",
    "wallet_newness",
    "near_resolution",
    "market_newness",
)

# How to combine per-feature percentile ranks into one statistical score.
# "max" = extreme on any hallmark; "mean" = must look unusual on average (stricter).
STATISTICAL_AGGREGATION = "max"

MODEL_NAMES = ("isolation", "gmm", "statistical")

# Each model flags its top 1% of scored purchases; the consensus is a majority (two of three).
FLAG_PERCENTILE = 0.99

RETROSPECTIVE_FIELDS = (
    "won",
    "profit_if_held",
    "outcome_surprise",
    "hours_to_resolution",
    "in_volume_spike",
    "in_market_spike",
    "minutes_to_volume_spike",
    "next_volume_spike_ratio",
    "minutes_to_market_spike",
    "next_market_spike_ratio",
    "minutes_to_price_jump",
    "next_price_jump_move",
    "markout_1h",
    "markout_24h",
)

# A wallet or market whose usual purchase is under this many dollars is treated as this size,
# so dust trades do not turn an ordinary purchase into a thousand-fold outlier.
_SIZE_FLOOR = 10.0

_MARKOUTS = (("markout_1h", 3600), ("markout_24h", 86400))

_FLOAT_COLUMNS = (
    "entry_price",
    "hours_to_resolution",
    "hours_to_scheduled_end",
    "market_age_hours",
    "event_age_hours",
    "trailing_event_volume",
    "pre_volume_surge",
    "pre_price_move",
    "trailing_active_wallets",
    "market_amount_ratio",
    "minutes_to_volume_spike",
    "next_volume_spike_ratio",
    "minutes_to_market_spike",
    "next_market_spike_ratio",
    "minutes_to_price_jump",
    "next_price_jump_move",
    "markout_1h",
    "markout_24h",
)

_BOOL_COLUMNS = ("yes", "won", "in_volume_spike", "in_market_spike", "passive", "complete_set")

_FEATURE_DTYPES: dict[str, type] = {
    "tx_key": np.uint64,
    "wallet_key": np.uint64,
    "timestamp": np.int64,
    **{name: np.bool_ for name in _BOOL_COLUMNS},
    "quantity": np.float64,
    "dollars": np.float64,
    **{name: np.float32 for name in _FLOAT_COLUMNS},
}

_ALL_DTYPES: dict[str, type] = {
    "a_wallet": np.uint64,
    "a_ts": np.int64,
    "a_dollars": np.float32,
    "a_market": np.int32,
}

_TEMPERATURE_EVENT = re.compile(
    r"highest temperature in (?P<city>.+?) be .+? on (?P<date>[A-Z][a-z]+ \d{1,2})\??$",
    re.IGNORECASE,
)

_HEX = np.full(256, 255, dtype=np.uint8)
for _value, _char in enumerate(b"0123456789abcdef"):
    _HEX[_char] = _value
for _value, _char in enumerate(b"ABCDEF"):
    _HEX[_char] = 10 + _value
_HEX_WEIGHTS = np.uint64(16) ** np.arange(15, -1, -1, dtype=np.uint64)


@dataclass(frozen=True)
class DetectorConfig:
    bin_minutes: int = 15
    lookback_hours: float = 24.0
    baseline_hours: float = 168.0
    warmup_hours: float = 24.0
    surge_window_hours: tuple[float, ...] = (1.0, 6.0)
    minimum_spike_volume: float = 1000.0
    price_window_hours: tuple[float, ...] = (1.0, 6.0)
    minimum_price_move: float = 0.05
    persistence_hours: float = 1.0
    signal_horizon_hours: float = 168.0
    feature_floor_dollars: float = 100.0
    minimum_payout: float = 5000.0
    # Entry-price band for the detector. Buys at or above max are "riding the
    # wave" (almost no upside). Sells at or below min are the symmetric case.
    # Scored rows today are wallet-side buys, so max_entry_price is the active gate;
    # min_entry_price applies if/when sells are scored.
    min_entry_price: float = 0.05
    max_entry_price: float = 0.95

    @property
    def bin_seconds(self) -> int:
        return max(1, self.bin_minutes) * 60

    def bins_for(self, hours: float) -> int:
        return max(1, round(hours * 3600 / self.bin_seconds))

    @property
    def lookback_bins(self) -> int:
        return self.bins_for(self.lookback_hours)


@dataclass(frozen=True)
class MarketRef:
    market_id: str
    question: str
    resolved_at: datetime
    path: Path
    event_id: str
    trades: int = 0
    event_title: str = ""
    item_title: str = ""
    mutually_exclusive: bool = False
    market_start: datetime | None = None
    scheduled_end: datetime | None = None


@dataclass
class EventTrades:
    """Every stored trade row of one parent event, as arrays. Markets are numbered 0..n-1."""

    tx: np.ndarray
    wallet: np.ndarray
    market: np.ndarray
    ts: np.ndarray
    buy: np.ndarray
    yes: np.ndarray
    quantity: np.ndarray
    price: np.ndarray
    resolution: np.ndarray
    resolved_ts: np.ndarray
    start_ts: np.ndarray
    end_ts: np.ndarray


@dataclass
class VolumeSignal:
    """Weekly-high surges on one dollar-volume series.

    `surging` marks every bin inside a surge. A surge episode is a run of
    consecutive surging bins; for each one, `start` is its first bin, `width`
    the window (in bins) that fired there, `rolling` that window's volume, and
    `level` the amount it had to beat. `baseline_1h` is the weekly-high
    one-hour volume known at each bin.
    """

    surging: np.ndarray
    baseline_1h: np.ndarray
    start: np.ndarray
    width: np.ndarray
    rolling: np.ndarray
    level: np.ndarray


@dataclass
class PriceSignal:
    """Lasting price moves in one market. `start` indexes the priced bins where each episode begins."""

    start: np.ndarray
    move: np.ndarray


@dataclass
class CategoryResult:
    category: str
    columns: dict[str, np.ndarray]
    events: list[dict]
    markets: list[dict]
    summary: dict


# ---------------------------------------------------------------------------
# Market listing and event grouping
# ---------------------------------------------------------------------------


def infer_event_id(category: str, question: str, market_id: str, info: EventInfo | None = None) -> str:
    """Return the key that groups related markets.

    The Gamma event id from the sidecar index is exact and is used whenever it
    is present. Without it, city-temperature buckets fall back to a city-day
    key read from the question, and everything else stays a single market.
    Question text is never used to guess a relationship in other categories.
    """
    if info is not None and info.event_id:
        return f"event:{info.event_id}"
    if category.lower() == "weather":
        match = _TEMPERATURE_EVENT.search(question.strip())
        if match:
            city = re.sub(r"\s+", "-", match.group("city").strip().lower())
            date = re.sub(r"\s+", "-", match.group("date").strip().lower())
            return f"weather-temperature:{city}:{date}"
    return f"market:{market_id.lower()}"


def list_categories(root: Path) -> list[str]:
    """Every category folder that has at least one sealed market on record."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(
        entry.name
        for entry in root.iterdir()
        if entry.is_dir() and (entry / "completed.jsonl").exists() and (entry / "markets").is_dir()
    )


def list_market_refs(
    root: Path,
    category: str,
    max_markets: int | None = None,
    index: dict[str, EventInfo] | None = None,
) -> list[MarketRef]:
    root = Path(root)
    completed = root / category / "completed.jsonl"
    latest: dict[str, dict] = {}
    if completed.exists():
        with completed.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                market_id = str(row.get("market_id") or "").lower()
                if market_id:
                    latest[market_id] = row
    if index is None:
        index = read_event_index(root, category)
    folder = root / category / "markets"
    try:
        with os.scandir(folder) as entries:
            sealed = {entry.name[:-8].lower() for entry in entries if entry.name.endswith(".sqlite3")}
    except OSError:
        sealed = set()
    refs: list[MarketRef] = []
    for market_id, row in latest.items():
        resolved_at = _parse_time(row.get("resolved_at"))
        if market_id not in sealed or resolved_at is None:
            continue
        question = str(row.get("question") or market_id)
        info = index.get(market_id)
        refs.append(
            MarketRef(
                market_id=market_id,
                question=question,
                resolved_at=resolved_at,
                path=folder / f"{market_id}.sqlite3",
                event_id=infer_event_id(category, question, market_id, info),
                trades=int(row.get("trades") or 0),
                event_title=info.event_title if info else "",
                item_title=info.item_title if info else "",
                mutually_exclusive=bool(info.mutually_exclusive) if info else False,
                market_start=_parse_time(info.market_start) if info else None,
                scheduled_end=_parse_time(info.scheduled_end) if info else None,
            )
        )
    refs.sort(key=lambda item: (item.resolved_at, item.market_id))
    if max_markets is not None:
        refs = refs[:max_markets]
    return refs


def group_market_refs(refs: Iterable[MarketRef]) -> dict[str, list[MarketRef]]:
    groups: dict[str, list[MarketRef]] = {}
    for ref in refs:
        groups.setdefault(ref.event_id, []).append(ref)
    return groups


def refresh_event_index(
    root: Path,
    category: str,
    raw_directory: Path | None,
    log: Callable[[str], None] = print,
) -> dict[str, EventInfo]:
    """Read the sidecar index, first merging saved listing pages when sealed markets are missing from it."""
    root = Path(root)
    index = read_event_index(root, category)
    if raw_directory is None:
        return index
    completed = root / category / "completed.jsonl"
    wanted: set[str] = set()
    if completed.exists():
        with completed.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    wanted.add(str(json.loads(line).get("market_id") or "").lower())
                except json.JSONDecodeError:
                    continue
    wanted.discard("")
    missing = wanted - set(index)
    if not missing:
        return index
    marker = event_index_path(root, category).with_name(f"{category}-unmatched.json")
    try:
        unmatched = set(json.loads(marker.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, TypeError):
        unmatched = set()
    if missing <= unmatched:
        return index
    log(f"  {category}: {len(missing)} sealed markets have no event on record; reading saved listing pages.")
    counts = update_event_index(Path(raw_directory), root, category)
    index = read_event_index(root, category)
    still_missing = sorted(wanted - set(index))
    try:
        marker.write_text(json.dumps(still_missing), encoding="utf-8")
    except OSError:
        pass
    log(
        f"  {category}: event index now covers {len(wanted) - len(still_missing)} of {len(wanted)} sealed markets "
        f"({counts['pages_read']} pages read, {counts['pages_unreadable']} unreadable)."
    )
    return index


# ---------------------------------------------------------------------------
# Loading one event
# ---------------------------------------------------------------------------


def key64(values: Sequence[str]) -> np.ndarray:
    """Stable 64-bit keys for hex ids. The first 16 hex digits when the id is 0x-prefixed hex, a hash otherwise."""
    count = len(values)
    if count == 0:
        return np.zeros(0, dtype=np.uint64)
    try:
        raw = np.array(values, dtype="S18")
    except (UnicodeEncodeError, ValueError, TypeError):
        raw = np.array([b""] * count, dtype="S18")
    chars = raw.view(np.uint8).reshape(count, 18)
    digits = _HEX[chars[:, 2:]]
    is_hex = (chars[:, 0] == 48) & ((chars[:, 1] | 32) == 120) & (digits != 255).all(axis=1)
    keys = (np.where(digits == 255, 0, digits).astype(np.uint64) * _HEX_WEIGHTS).sum(axis=1, dtype=np.uint64)
    for position in np.flatnonzero(~is_hex).tolist():
        digest = hashlib.blake2b(str(values[position]).encode("utf-8"), digest_size=8).digest()
        keys[position] = int.from_bytes(digest, "big")
    return keys


def load_event_trades(refs: Sequence[MarketRef], chunk_rows: int = 200_000) -> tuple[EventTrades, list[MarketRef]]:
    """Read the sealed files of one event read-only. Unreadable or unresolved markets are left out."""
    columns: list[list[np.ndarray]] = [[] for _ in range(8)]
    loaded: list[MarketRef] = []
    resolution: list[int] = []
    resolved_ts: list[int] = []
    for ref in refs:
        try:
            connection = sqlite3.connect(f"file:{Path(ref.path).as_posix()}?mode=ro", uri=True)
        except sqlite3.Error:
            continue
        try:
            row = connection.execute("SELECT resolution, resolved_at FROM markets LIMIT 1").fetchone()
            if row is None or row[0] is None:
                continue
            cursor = connection.execute(
                """SELECT substr(trade_id, 1, 18), substr(wallet, 1, 18),
                          CAST(strftime('%s', timestamp) AS INTEGER),
                          lower(coalesce(side, '')) = 'buy',
                          lower(coalesce(outcome, '')) = 'yes',
                          CAST(quantity AS REAL), CAST(price AS REAL)
                   FROM trades"""
            )
            market_number = len(loaded)
            parts: list[list[np.ndarray]] = [[] for _ in range(8)]
            while True:
                rows = cursor.fetchmany(chunk_rows)
                if not rows:
                    break
                tx, wallet, ts, buy, yes, quantity, price = zip(*rows)
                ts_values = np.array(ts, dtype=np.float64)
                quantity_values = np.array(quantity, dtype=np.float64)
                price_values = np.array(price, dtype=np.float64)
                keep = np.isfinite(ts_values) & (quantity_values > 0) & (price_values > 0) & (price_values <= 1)
                parts[0].append(key64(tx)[keep])
                parts[1].append(key64(wallet)[keep])
                parts[2].append(np.full(int(keep.sum()), market_number, dtype=np.int32))
                parts[3].append(ts_values[keep].astype(np.int64))
                parts[4].append(np.array(buy, dtype=np.bool_)[keep])
                parts[5].append(np.array(yes, dtype=np.bool_)[keep])
                parts[6].append(quantity_values[keep])
                parts[7].append(price_values[keep])
        except sqlite3.Error:
            continue
        finally:
            connection.close()
        for target, part in zip(columns, parts):
            target.extend(part)
        loaded.append(ref)
        resolution.append(int(row[0]))
        resolved_ts.append(_epoch(_parse_time(row[1]) or ref.resolved_at))
    dtypes = (np.uint64, np.uint64, np.int32, np.int64, np.bool_, np.bool_, np.float64, np.float64)
    arrays = [
        np.concatenate(parts) if parts else np.zeros(0, dtype=dtype)
        for parts, dtype in zip(columns, dtypes)
    ]
    data = EventTrades(
        *arrays,
        resolution=np.array(resolution, dtype=np.int8),
        resolved_ts=np.array(resolved_ts, dtype=np.int64),
        start_ts=np.array([_epoch(ref.market_start) if ref.market_start else -1 for ref in loaded], dtype=np.int64),
        end_ts=np.array([_epoch(ref.scheduled_end) if ref.scheduled_end else -1 for ref in loaded], dtype=np.int64),
    )
    return data, loaded


# ---------------------------------------------------------------------------
# Statistical detectors
# ---------------------------------------------------------------------------


def _trailing_max(values: np.ndarray, length: int) -> np.ndarray:
    """result[i] = max(values[max(0, i - length + 1):i + 1])."""
    values = np.asarray(values, dtype=np.float64)
    count = len(values)
    length = max(1, length)
    result = np.empty(count)
    if count == 0:
        return result
    padded = np.concatenate((np.full(length - 1, -np.inf), values))
    windows = np.lib.stride_tricks.sliding_window_view(padded, length)
    step = max(1, 4_000_000 // length)
    for start in range(0, count, step):
        result[start:start + step] = windows[start:start + step].max(axis=1)
    return result


def detect_volume_spikes(volume: np.ndarray, config: DetectorConfig = DetectorConfig()) -> VolumeSignal:
    """Flag surges: rolling volume that sets a new high for the past week.

    `volume` is one value per consecutive time bin, zeros for quiet bins. For
    each window in `config.surge_window_hours` (1 and 6 hours by default), a
    bin surges when the window ending there holds more than any window of the
    same length that ended in the previous week, and at least
    `config.minimum_spike_volume` dollars. In a steady market a given hour sets
    a weekly high about once in 168 hours, so the false-alarm rate is known
    without tuning. Nothing surges before `config.warmup_hours` of history.
    """
    volume = np.asarray(volume, dtype=np.float64)
    count = len(volume)
    cumulative = np.concatenate(([0.0], np.cumsum(volume)))
    position = np.arange(count)
    eligible = position >= config.bins_for(config.warmup_hours)
    width = np.zeros(count, dtype=np.int64)
    rolling_at = np.zeros(count)
    level_at = np.zeros(count)
    baseline_1h = np.zeros(count)
    for number, hours in enumerate(sorted(config.surge_window_hours)):
        size = config.bins_for(hours)
        rolling = cumulative[position + 1] - cumulative[np.maximum(0, position + 1 - size)]
        span = max(1, config.bins_for(config.baseline_hours) - size + 1)
        earlier = _trailing_max(rolling, span)
        prior = np.where(position >= size, earlier[np.maximum(position - size, 0)], 0.0)
        if number == 0:
            baseline_1h = prior
        fires = eligible & (rolling > prior) & (rolling >= config.minimum_spike_volume)
        take = fires & (width == 0)
        width[take] = size
        rolling_at[take] = rolling[take]
        level_at[take] = np.maximum(prior[take], config.minimum_spike_volume)
    surging = width > 0
    start = np.flatnonzero(surging & ~np.r_[False, surging[:-1]])
    return VolumeSignal(surging, baseline_1h, start, width[start], rolling_at[start], level_at[start])


def detect_price_jumps(bins: np.ndarray, prices: np.ndarray, config: DetectorConfig = DetectorConfig()) -> PriceSignal:
    """Flag lasting price moves in one market.

    `bins` are the time bins that had a trade, in order, and `prices` the yes
    price in each. A bin starts a move when the price is at least
    `config.minimum_price_move` away from where it stood one window earlier
    (1 or 6 hours by default) and at least half of that move still stands
    `config.persistence_hours` later. The persistence check rules out a single
    print at the far side of a wide spread. The starting price is the median of
    the three priced bins ending one window earlier, so the price snapping back
    after such a print is not a move either.
    """
    bins = np.asarray(bins, dtype=np.int64)
    prices = np.asarray(prices, dtype=np.float64)
    count = len(prices)
    if count < 2:
        return PriceSignal(np.zeros(0, dtype=np.int64), np.zeros(0))
    position = np.arange(count)
    settled = np.median(np.stack([prices[np.maximum(position - back, 0)] for back in range(3)]), axis=0)
    best = np.zeros(count)
    later = np.searchsorted(bins, bins + config.bins_for(config.persistence_hours), side="right") - 1
    for hours in config.price_window_hours:
        reference = np.searchsorted(bins, bins - config.bins_for(hours), side="right") - 1
        known = reference >= 0
        anchor = settled[np.maximum(reference, 0)]
        move = np.where(known, prices - anchor, 0.0)
        after = prices[later] - anchor
        lasting = (np.sign(after) == np.sign(move)) & (np.abs(after) >= 0.5 * np.abs(move))
        qualifies = known & (np.abs(move) >= config.minimum_price_move - 1e-12) & lasting
        larger = qualifies & (np.abs(move) > np.abs(best))
        best[larger] = move[larger]
    jumping = best != 0
    start = np.flatnonzero(jumping & ~np.r_[False, jumping[:-1]])
    return PriceSignal(start, best[start])


def _trailing_distinct(wallet: np.ndarray, at_bin: np.ndarray, bins: int, lookback: int) -> np.ndarray:
    """Distinct wallets seen in the `lookback` bins before each bin.

    `wallet` and `at_bin` list each (wallet, bin) pair once, sorted by wallet
    then bin. A pair counts toward bin b when it is that wallet's most recent
    appearance before b and no more than `lookback` bins old.
    """
    size = bins + lookback + 3
    following = np.full(len(wallet), bins + lookback + 1, dtype=np.int64)
    if len(wallet) > 1:
        same = wallet[1:] == wallet[:-1]
        following[:-1][same] = at_bin[1:][same]
    change = np.bincount(at_bin + 1, minlength=size).astype(np.float64)
    change -= np.bincount(following + 1, minlength=size)
    stale = following >= at_bin + lookback + 1
    change -= np.bincount(at_bin[stale] + lookback + 1, minlength=size)
    change += np.bincount(following[stale] + 1, minlength=size)
    return np.cumsum(change)[:bins]


def _next_signal(
    signal_bins: np.ndarray,
    trade_bins: np.ndarray,
    judge: Callable[[np.ndarray, np.ndarray], np.ndarray],
    attempts: int = 6,
) -> np.ndarray:
    """Index of the first signal, in the trade's bin or later, that `judge` accepts, or -1.

    `judge(rows, positions)` returns 1 to accept, 0 to try the following
    signal, and -1 to stop looking (past the horizon).
    """
    position = np.searchsorted(signal_bins, trade_bins, side="left")
    result = np.full(len(trade_bins), -1, dtype=np.int64)
    pending = np.arange(len(trade_bins))
    for _ in range(attempts):
        pending = pending[position[pending] < len(signal_bins)]
        if not len(pending):
            break
        verdict = judge(pending, position[pending])
        accepted = pending[verdict == 1]
        result[accepted] = position[accepted]
        pending = pending[verdict == 0]
        position[pending] += 1
    return result


class _Flow:
    """Dollar volume of one series (a whole event, or one market) on the event's time grid.

    A transaction is stored once per wallet that took part, so each one counts
    once, at the largest wallet-level cost in it.
    """

    def __init__(
        self,
        tx: np.ndarray,
        wallet: np.ndarray,
        dollars: np.ndarray,
        ts: np.ndarray,
        origin: int,
        bins: int,
        wallets: int,
        config: DetectorConfig,
    ) -> None:
        seconds = config.bin_seconds
        self.origin, self.bins, self.seconds, self.wallets = origin, bins, seconds, wallets
        self.tx_keys, self.tx_index = np.unique(tx, return_inverse=True)
        self.pair_codes, pair_index = np.unique(self.tx_index.astype(np.int64) * wallets + wallet, return_inverse=True)
        self.pair_cost = np.bincount(pair_index, weights=dollars, minlength=len(self.pair_codes))
        pair_tx = self.pair_codes // wallets
        self.tx_volume = np.maximum.reduceat(self.pair_cost, np.flatnonzero(np.r_[True, pair_tx[1:] != pair_tx[:-1]]))
        tx_time = np.full(len(self.tx_keys), np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(tx_time, self.tx_index, ts)
        tx_bin = (tx_time - origin) // seconds
        self.volume = np.bincount(tx_bin, weights=self.tx_volume, minlength=bins)
        self.signal = detect_volume_spikes(self.volume, config)
        self.own_codes, own_index = np.unique((self.pair_codes % wallets) * bins + tx_bin[pair_tx], return_inverse=True)
        self.own_volume = np.bincount(own_index, weights=self.tx_volume[pair_tx], minlength=len(self.own_codes))
        order = np.argsort(tx_time, kind="stable")
        self.times = tx_time[order]
        self.cumulative = np.concatenate(([0.0], np.cumsum(self.tx_volume[order])))
        self.cross = self._crossing_times()

    def _crossing_times(self) -> np.ndarray:
        """The trade at which each surge's window first passed its level."""
        signal = self.signal
        if not len(signal.start):
            return np.zeros(0, dtype=np.int64)
        opens = self.origin + signal.start * self.seconds
        low = np.searchsorted(self.times, opens, side="left")
        high = np.searchsorted(self.times, opens + self.seconds, side="left")
        needed = np.maximum(0.0, signal.level - (signal.rolling - self.volume[signal.start]))
        reached = np.searchsorted(self.cumulative, self.cumulative[low] + needed, side="left")
        reached = np.clip(reached, low + 1, np.maximum(high, low + 1))
        return self.times[np.minimum(reached - 1, len(self.times) - 1)]

    def own(self, wallet: np.ndarray, at_bins: np.ndarray) -> np.ndarray:
        """Volume of the transactions each wallet took part in, in one bin."""
        if not len(self.own_codes):
            return np.zeros(len(wallet))
        wanted = wallet.astype(np.int64) * self.bins + at_bins
        found = np.minimum(np.searchsorted(self.own_codes, wanted), len(self.own_codes) - 1)
        return np.where(self.own_codes[found] == wanted, self.own_volume[found], 0.0)

    def own_window(self, wallet: np.ndarray, end_bins: np.ndarray, widths: np.ndarray) -> np.ndarray:
        total = np.zeros(len(wallet))
        for back in range(int(widths.max()) if len(widths) else 0):
            valid = (back < widths) & (end_bins - back >= 0)
            total[valid] += self.own(wallet[valid], end_bins[valid] - back)
        return total

    def trailing(self, ts: np.ndarray, seconds_back: float) -> np.ndarray:
        """Volume in [ts - seconds_back, ts)."""
        return (
            self.cumulative[np.searchsorted(self.times, ts, side="left")]
            - self.cumulative[np.searchsorted(self.times, ts - seconds_back, side="left")]
        )

    def next_surge(
        self, wallet: np.ndarray, ts: np.ndarray, at_bin: np.ndarray, horizon: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Minutes from each purchase to the next surge that still qualifies without the buyer's own
        transactions, and that surge's volume (without them) over the level it had to beat."""
        signal = self.signal
        minutes = np.full(len(ts), np.nan)
        ratio = np.full(len(ts), np.nan)
        if not len(signal.start):
            return minutes, ratio

        def without_buyer(rows: np.ndarray, positions: np.ndarray) -> np.ndarray:
            mine = self.own_window(wallet[rows], signal.start[positions], signal.width[positions])
            return (signal.rolling[positions] - mine) / signal.level[positions]

        def judge(rows: np.ndarray, positions: np.ndarray) -> np.ndarray:
            lead = self.cross[positions] - ts[rows]
            accepted = (lead > 0) & (without_buyer(rows, positions) >= 1.0)
            return np.where(lead > horizon, -1, np.where(accepted, 1, 0))

        found = _next_signal(signal.start, at_bin, judge)
        hit = np.flatnonzero(found >= 0)
        if len(hit):
            minutes[hit] = (self.cross[found[hit]] - ts[hit]) / 60.0
            ratio[hit] = without_buyer(hit, found[hit])
        return minutes, ratio


# ---------------------------------------------------------------------------
# Features for one event
# ---------------------------------------------------------------------------


def event_features(data: EventTrades, config: DetectorConfig = DetectorConfig()) -> dict | None:
    """Turn one event's trade rows into purchase-level features.

    A purchase is every buy fill of one wallet in one transaction, market, and
    side. Returned arrays are ordered by time. "all" holds a compact record of
    every purchase (for wallet history); "featured" holds full features for
    purchases of at least `config.feature_floor_dollars`.
    """
    if len(data.ts) == 0 or not bool(data.buy.any()):
        return None
    seconds = config.bin_seconds
    lookback = config.lookback_bins
    horizon = int(config.signal_horizon_hours * 3600)
    origin = int(data.ts.min()) // seconds * seconds
    bins = int((int(data.ts.max()) - origin) // seconds) + 1
    dollars = data.quantity * data.price
    market_count = len(data.resolution)
    wallet_keys, wallet_index = np.unique(data.wallet, return_inverse=True)
    wallets = len(wallet_keys)
    event = _Flow(data.tx, wallet_index, dollars, data.ts, origin, bins, wallets, config)
    active_wallets = _trailing_distinct(event.own_codes // bins, event.own_codes % bins, bins, lookback)

    # Purchases.
    buy = data.buy
    codes, index = np.unique(
        ((event.tx_index[buy].astype(np.int64) * wallets + wallet_index[buy]) * market_count + data.market[buy]) * 2
        + data.yes[buy],
        return_inverse=True,
    )
    quantity = np.bincount(index, weights=data.quantity[buy], minlength=len(codes))
    cost = np.bincount(index, weights=dollars[buy], minlength=len(codes))
    ts = np.full(len(codes), np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(ts, index, data.ts[buy])
    order = np.lexsort((codes, ts))
    codes, quantity, cost, ts = codes[order], quantity[order], cost[order], ts[order]
    yes = (codes % 2).astype(np.bool_)
    rest = codes // 2
    market = rest % market_count
    pair = rest // market_count
    wallet = pair % wallets
    tx = pair // wallets
    total = len(codes)
    entry = np.clip(cost / quantity, 1e-6, 1.0)
    at_bin = (ts - origin) // seconds

    # Someone else in the same transaction spent more: this side was matched against them.
    found = np.minimum(np.searchsorted(event.pair_codes, pair), len(event.pair_codes) - 1)
    passive = event.pair_cost[found] < event.tx_volume[tx] - 1e-9

    # One wallet buying every outcome of an event, or both sides of one market, in one transaction.
    basket_codes, basket = np.unique(pair, return_inverse=True)
    yes_markets = np.unique(basket[yes].astype(np.int64) * market_count + market[yes])
    complete = (np.bincount(yes_markets // market_count, minlength=len(basket_codes)) >= market_count) & (market_count >= 2)
    sides = basket.astype(np.int64) * market_count + market
    complete[np.intersect1d(sides[yes], sides[~yes]) // market_count] = True
    complete_set = complete[basket]

    trailing_volume = event.trailing(ts, lookback * seconds)
    pre_volume_surge = event.trailing(ts, 3600) / np.maximum(event.signal.baseline_1h[at_bin], config.minimum_spike_volume)
    minutes_to_spike, spike_ratio = event.next_surge(wallet, ts, at_bin, horizon)

    # Per market: its own surges, price moves, markouts, and size history.
    minutes_to_market_spike = np.full(total, np.nan)
    market_spike_ratio = np.full(total, np.nan)
    in_market_spike = np.zeros(total, dtype=np.bool_)
    pre_price_move = np.zeros(total)
    market_ratio = np.ones(total)
    minutes_to_jump = np.full(total, np.nan)
    next_jump_move = np.full(total, np.nan)
    markouts = {name: np.full(total, np.nan) for name, _ in _MARKOUTS}
    age_hours = np.zeros(total)
    hours_to_end = np.zeros(total)
    jump_counts = [0] * market_count
    market_spike_counts = [0] * market_count
    row_bins = (data.ts - origin) // seconds
    row_yes_price = np.where(data.yes, data.price, 1.0 - data.price)
    row_order = np.argsort(data.market, kind="stable")
    row_edges = np.searchsorted(data.market[row_order], np.arange(market_count + 1))
    purchase_order = np.argsort(market, kind="stable")
    purchase_edges = np.searchsorted(market[purchase_order], np.arange(market_count + 1))
    for number in range(market_count):
        rows = row_order[row_edges[number]:row_edges[number + 1]]
        mine = purchase_order[purchase_edges[number]:purchase_edges[number + 1]]
        if not len(rows) or not len(mine):
            continue
        mine_bin, mine_ts, mine_yes, mine_wallet = at_bin[mine], ts[mine], yes[mine], wallet[mine]

        flow = event if market_count == 1 else _Flow(
            data.tx[rows], wallet_index[rows], dollars[rows], data.ts[rows], origin, bins, wallets, config
        )
        minutes_to_market_spike[mine], market_spike_ratio[mine] = (
            (minutes_to_spike[mine], spike_ratio[mine]) if flow is event
            else flow.next_surge(mine_wallet, mine_ts, mine_bin, horizon)
        )
        in_market_spike[mine] = flow.signal.surging[mine_bin]
        market_spike_counts[number] = int(len(flow.signal.start))

        priced_bins, priced_index = np.unique(row_bins[rows], return_inverse=True)
        weight = np.bincount(priced_index, weights=data.quantity[rows], minlength=len(priced_bins))
        price = np.bincount(priced_index, weights=row_yes_price[rows] * data.quantity[rows], minlength=len(priced_bins)) / weight
        first_ts = np.full(len(priced_bins), np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(first_ts, priced_index, data.ts[rows])

        now = np.searchsorted(priced_bins, mine_bin, side="left") - 1
        then = np.searchsorted(priced_bins, mine_bin - lookback, side="right") - 1
        known = (now >= 0) & (then >= 0)
        move = np.where(known, price[np.maximum(now, 0)] - price[np.maximum(then, 0)], 0.0)
        pre_price_move[mine] = np.where(mine_yes, move, -move)

        logged = np.log(np.maximum(cost[mine], 0.01))
        cumulative = np.concatenate(([0.0], np.cumsum(logged)))
        position = np.arange(len(mine))
        first = np.maximum(0, position - 200)
        typical = np.exp((cumulative[position] - cumulative[first]) / np.maximum(1, position - first))
        market_ratio[mine] = cost[mine] / np.maximum(_SIZE_FLOOR, np.where(position > 0, typical, cost[mine]))

        jumps = detect_price_jumps(priced_bins, price, config)
        jump_counts[number] = int(len(jumps.start))
        if len(jumps.start):
            jump_bins = priced_bins[jumps.start]
            jump_times = first_ts[jumps.start]

            def judge_price(rows_: np.ndarray, positions: np.ndarray) -> np.ndarray:
                lead = jump_times[positions] - mine_ts[rows_]
                took_part = flow.own(mine_wallet[rows_], jump_bins[positions]) > 0
                return np.where(lead > horizon, -1, np.where((lead > 0) & ~took_part, 1, 0))

            found = _next_signal(jump_bins, mine_bin, judge_price)
            hit = np.flatnonzero(found >= 0)
            if len(hit):
                minutes_to_jump[mine[hit]] = (jump_times[found[hit]] - mine_ts[hit]) / 60.0
                moved = jumps.move[found[hit]]
                next_jump_move[mine[hit]] = np.where(mine_yes[hit], moved, -moved)

        settled = float(data.resolution[number])
        for name, delay in _MARKOUTS:
            target = mine_ts + delay
            later = np.searchsorted(priced_bins, -((origin - target) // seconds), side="left")
            traded = later < len(priced_bins)
            future = np.where(traded, price[np.minimum(later, len(priced_bins) - 1)], np.nan)
            future = np.where(~traded & (target >= data.resolved_ts[number]), settled, future)
            markouts[name][mine] = np.where(mine_yes, future, 1.0 - future) - entry[mine]

        first_trade = int(data.ts[rows].min())
        start = first_trade if data.start_ts[number] < 0 else min(first_trade, int(data.start_ts[number]))
        end = int(data.resolved_ts[number]) if data.end_ts[number] < 0 else int(data.end_ts[number])
        age_hours[mine] = np.maximum(0.0, (mine_ts - start) / 3600.0)
        hours_to_end[mine] = np.maximum(0.0, (end - mine_ts) / 3600.0)

    resolution = data.resolution[market]
    featured = np.flatnonzero(cost >= config.feature_floor_dollars)
    values = {
        "tx_key": event.tx_keys[tx],
        "wallet_key": wallet_keys[wallet],
        "timestamp": ts,
        "yes": yes,
        "won": resolution == np.where(yes, 1, 0),
        "in_volume_spike": event.signal.surging[at_bin],
        "in_market_spike": in_market_spike,
        "passive": passive,
        "complete_set": complete_set,
        "quantity": quantity,
        "dollars": cost,
        "entry_price": entry,
        "hours_to_resolution": np.maximum(0.0, (data.resolved_ts[market] - ts) / 3600.0),
        "hours_to_scheduled_end": hours_to_end,
        "market_age_hours": age_hours,
        "event_age_hours": (ts - int(data.ts.min())) / 3600.0,
        "trailing_event_volume": trailing_volume,
        "pre_volume_surge": pre_volume_surge,
        "pre_price_move": pre_price_move,
        "trailing_active_wallets": active_wallets[at_bin],
        "market_amount_ratio": market_ratio,
        "minutes_to_volume_spike": minutes_to_spike,
        "next_volume_spike_ratio": spike_ratio,
        "minutes_to_market_spike": minutes_to_market_spike,
        "next_market_spike_ratio": market_spike_ratio,
        "minutes_to_price_jump": minutes_to_jump,
        "next_price_jump_move": next_jump_move,
        **markouts,
    }
    return {
        "all": {
            "a_wallet": wallet_keys[wallet],
            "a_ts": ts,
            "a_dollars": cost.astype(np.float32),
            "a_market": market.astype(np.int32),
        },
        "featured": {
            "f_row": featured.astype(np.int64),
            "f_market": market[featured].astype(np.int32),
            **{name: values[name][featured].astype(dtype) for name, dtype in _FEATURE_DTYPES.items()},
        },
        "bins": bins,
        "volume_spikes": int(len(event.signal.start)),
        "market_spikes": market_spike_counts,
        "price_jumps": jump_counts,
        "trade_rows": int(len(data.ts)),
    }


def extract_events(tasks: Sequence[tuple[str, Sequence[MarketRef]]], config: DetectorConfig) -> list[dict]:
    """Worker entry point: features for a batch of events."""
    results = []
    for key, refs in tasks:
        data, loaded = load_event_trades(refs)
        features = event_features(data, config) if loaded else None
        if features is None:
            continue
        features["key"] = key
        features["event"] = {
            "key": key,
            "title": next((ref.event_title for ref in loaded if ref.event_title), loaded[0].question),
            "market_count": len(refs),
            "mutually_exclusive": any(ref.mutually_exclusive for ref in loaded),
            "bins": features.pop("bins"),
            "volume_spikes": features.pop("volume_spikes"),
            "trade_rows": features.pop("trade_rows"),
        }
        jumps = features.pop("price_jumps")
        surges = features.pop("market_spikes")
        features["markets"] = [
            {
                "market_id": ref.market_id,
                "question": ref.question,
                "item_title": ref.item_title,
                "price_jumps": jumps[number],
                "market_spikes": surges[number],
                "has_schedule": ref.scheduled_end is not None,
            }
            for number, ref in enumerate(loaded)
        ]
        results.append(features)
    return results


# ---------------------------------------------------------------------------
# Feature cache: one file per category and resolution month
# ---------------------------------------------------------------------------


def build_feature_cache(
    root: Path,
    category: str,
    cache: Path,
    config: DetectorConfig = DetectorConfig(),
    max_markets: int | None = None,
    raw_directory: Path | None = None,
    pool: ProcessPoolExecutor | None = None,
    log: Callable[[str], None] = print,
) -> tuple[list[Path], dict]:
    """Make sure every resolution month of a category has current features on disk.

    Sealed market files never change, so a month's file stays valid until a
    market is added to (or regrouped within) that month. Returns the files to
    read and a few counts.
    """
    index = refresh_event_index(root, category, raw_directory, log)
    refs = list_market_refs(root, category, max_markets=max_markets, index=index)
    if not refs:
        raise ValueError(f"No sealed markets found for category: {category}")
    groups = group_market_refs(refs)
    months: dict[str, dict[str, list[MarketRef]]] = {}
    for key, members in groups.items():
        month = max(ref.resolved_at for ref in members).strftime("%Y-%m")
        months.setdefault(month, {})[key] = members
    folder = Path(cache) / (category if max_markets is None else f"{category}-first-{max_markets}")
    folder.mkdir(parents=True, exist_ok=True)
    shards: list[Path] = []
    rebuilt = 0
    for month in sorted(months):
        events = months[month]
        path = folder / f"{month}-{_signature(events, config)}.npz"
        shards.append(path)
        if path.exists():
            continue
        rebuilt += 1
        rows = sum(ref.trades for members in events.values() for ref in members)
        log(f"  {category} {month}: extracting {len(events)} events, {rows:,} stored trade rows.")
        results: list[dict] = []
        batches = _batches(events)
        if pool is None:
            for batch in batches:
                results.extend(extract_events(batch, config))
        else:
            for future in as_completed([pool.submit(extract_events, batch, config) for batch in batches]):
                results.extend(future.result())
        _write_shard(path, results, config)
        for stale in folder.glob(f"{month}-*.npz"):
            if stale != path:
                try:
                    stale.unlink()
                except OSError:
                    pass
    counts = {
        "listed_markets": len(refs),
        "event_groups": len(groups),
        "markets_in_multi_market_events": sum(len(members) for members in groups.values() if len(members) > 1),
        "markets_grouped_by_gamma_event": sum(ref.event_id.startswith("event:") for ref in refs),
        "months": len(months),
        "months_recomputed": rebuilt,
    }
    return shards, counts


def _signature(events: dict[str, list[MarketRef]], config: DetectorConfig) -> str:
    payload = [
        FEATURE_VERSION,
        asdict(config),
        [
            [
                key,
                [
                    [
                        ref.market_id,
                        ref.trades,
                        ref.mutually_exclusive,
                        ref.market_start.isoformat() if ref.market_start else None,
                        ref.scheduled_end.isoformat() if ref.scheduled_end else None,
                    ]
                    for ref in sorted(events[key], key=lambda item: item.market_id)
                ],
            ]
            for key in sorted(events)
        ],
    ]
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _batches(events: dict[str, list[MarketRef]], target_rows: int = 150_000) -> list[list[tuple[str, list[MarketRef]]]]:
    """Large events run alone; small ones share a task so process hand-offs stay cheap."""
    sized = sorted(
        ((sum(ref.trades for ref in members), key) for key, members in events.items()),
        reverse=True,
    )
    batches: list[list[tuple[str, list[MarketRef]]]] = []
    current: list[tuple[str, list[MarketRef]]] = []
    current_rows = 0
    for rows, key in sized:
        if current and (current_rows + rows > target_rows or len(current) >= 200):
            batches.append(current)
            current, current_rows = [], 0
        current.append((key, events[key]))
        current_rows += rows
    if current:
        batches.append(current)
    return batches


def _write_shard(path: Path, results: list[dict], config: DetectorConfig) -> None:
    results.sort(key=lambda item: item["key"])
    events: list[dict] = []
    markets: list[dict] = []
    parts: dict[str, list[np.ndarray]] = {
        name: [] for name in (*_ALL_DTYPES, "f_row", "f_market", "f_event", *_FEATURE_DTYPES)
    }
    purchases = 0
    for result in results:
        event_number = len(events)
        market_offset = len(markets)
        events.append(result["event"])
        markets.extend({**market, "event": event_number} for market in result["markets"])
        everything, featured = result["all"], result["featured"]
        parts["a_wallet"].append(everything["a_wallet"])
        parts["a_ts"].append(everything["a_ts"])
        parts["a_dollars"].append(everything["a_dollars"])
        parts["a_market"].append(everything["a_market"] + market_offset)
        parts["f_row"].append(featured["f_row"] + purchases)
        parts["f_market"].append(featured["f_market"] + market_offset)
        parts["f_event"].append(np.full(len(featured["f_row"]), event_number, dtype=np.int32))
        for name in _FEATURE_DTYPES:
            parts[name].append(featured[name])
        purchases += len(everything["a_ts"])
    dtypes = {**_ALL_DTYPES, "f_row": np.int64, "f_market": np.int32, "f_event": np.int32, **_FEATURE_DTYPES}
    arrays = {
        name: np.concatenate(chunks).astype(dtypes[name], copy=False) if chunks else np.zeros(0, dtype=dtypes[name])
        for name, chunks in parts.items()
    }
    meta = {"version": FEATURE_VERSION, "config": asdict(config), "events": events, "markets": markets}
    temporary = path.with_name(path.stem + ".partial.npz")
    np.savez(temporary, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(temporary, path)


def _read_meta(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as shard:
        return json.loads(str(shard["meta"]))


# ---------------------------------------------------------------------------
# Wallet history across categories
# ---------------------------------------------------------------------------


def wallet_history(
    shards: Sequence[Path],
    keep_markets: dict[Path, np.ndarray],
    partition_rows: int = 20_000_000,
) -> dict[Path, tuple[np.ndarray, np.ndarray]]:
    """Each featured purchase's earlier purchases by the same wallet, across every file given.

    Returns, per file, the number of strictly earlier purchases and the mean
    log dollar size of those purchases (NaN when there are none), aligned with
    the file's featured rows. `keep_markets` marks, per file, the markets that
    count (a market stored under two categories counts once).
    """
    wallets: list[np.ndarray] = []
    times: list[np.ndarray] = []
    sizes: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    spans: dict[Path, tuple[int, int]] = {}
    featured_total = 0
    for path in shards:
        with np.load(path, allow_pickle=False) as shard:
            keep = keep_markets[path][shard["a_market"]] if len(keep_markets[path]) else np.zeros(0, dtype=np.bool_)
            rows = shard["f_row"]
            target = np.full(len(keep), -1, dtype=np.int64)
            target[rows] = featured_total + np.arange(len(rows))
            wallets.append(shard["a_wallet"][keep])
            times.append(shard["a_ts"][keep])
            sizes.append(np.log(np.maximum(shard["a_dollars"][keep], 0.01)))
            targets.append(target[keep])
        spans[path] = (featured_total, featured_total + len(rows))
        featured_total += len(rows)
    prior_count = np.zeros(featured_total, dtype=np.int32)
    prior_mean = np.full(featured_total, np.nan, dtype=np.float32)
    if wallets:
        wallet = np.concatenate(wallets)
        time = np.concatenate(times)
        size = np.concatenate(sizes)
        target = np.concatenate(targets)
        del wallets, times, sizes, targets
        partitions = max(1, math.ceil(len(wallet) / max(1, partition_rows)))
        part = (wallet % np.uint64(partitions)).astype(np.int64) if partitions > 1 else None
        for number in range(partitions):
            rows = np.arange(len(wallet)) if part is None else np.flatnonzero(part == number)
            if not len(rows):
                continue
            rows = rows[np.lexsort((time[rows], wallet[rows]))]
            sorted_wallet, sorted_time = wallet[rows], time[rows]
            position = np.arange(len(rows))
            new_wallet = np.r_[True, sorted_wallet[1:] != sorted_wallet[:-1]]
            new_moment = new_wallet | np.r_[True, sorted_time[1:] != sorted_time[:-1]]
            wallet_start = np.maximum.accumulate(np.where(new_wallet, position, 0))
            moment_start = np.maximum.accumulate(np.where(new_moment, position, 0))
            cumulative = np.concatenate(([0.0], np.cumsum(size[rows], dtype=np.float64)))
            earlier = moment_start - wallet_start
            wanted = target[rows] >= 0
            destination = target[rows][wanted]
            prior_count[destination] = earlier[wanted]
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = (cumulative[moment_start] - cumulative[wallet_start]) / earlier
            prior_mean[destination] = np.where(earlier[wanted] > 0, mean[wanted], np.nan)
    return {path: (prior_count[start:stop], prior_mean[start:stop]) for path, (start, stop) in spans.items()}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class FittedModels:
    def __init__(self, scaler, isolation, mixture) -> None:
        self.scaler = scaler
        self.isolation = isolation
        self.mixture = mixture

    @property
    def components(self) -> int:
        return int(self.mixture.n_components)

    def score(self, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Higher means more unusual, for the Isolation Forest and the mixture in that order."""
        scaled = self.scaler.transform(matrix)
        return -self.isolation.score_samples(scaled), -self.mixture.score_samples(scaled)


def fit_anomaly_models(training: np.ndarray, random_state: int = 42, maximum_components: int = 6) -> FittedModels:
    """Fit the Isolation Forest and the Gaussian mixture on the same rows.

    The mixture needs comparable feature scales; the forest does not care, so
    both see the scaled matrix.
    """
    try:
        from sklearn.ensemble import IsolationForest
        from sklearn.mixture import GaussianMixture
        from sklearn.preprocessing import RobustScaler
    except ImportError as error:
        raise RuntimeError(
            "Trade anomaly models require numpy and scikit-learn. Install the project dependencies."
        ) from error
    training = np.asarray(training, dtype=np.float64)
    if len(training) < 20:
        raise ValueError("At least 20 training trades are required for anomaly models.")
    scaler = RobustScaler(quantile_range=(10.0, 90.0))
    scaled = scaler.fit_transform(training)
    isolation = IsolationForest(
        n_estimators=300,
        max_samples=min(4096, len(scaled)),
        contamination="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    isolation.fit(scaled)
    best = None
    best_bic = math.inf
    for components in range(1, max(1, min(maximum_components, len(scaled) // 10)) + 1):
        # The variance floor stops a component collapsing onto a point mass
        # such as "no earlier trades", which would make BIC meaningless.
        mixture = GaussianMixture(
            n_components=components,
            covariance_type="diag",
            reg_covar=1e-3,
            max_iter=300,
            n_init=2,
            random_state=random_state,
        )
        mixture.fit(scaled)
        bic = mixture.bic(scaled)
        if bic < best_bic:
            best_bic, best = bic, mixture
    return FittedModels(scaler, isolation, best)


def candidate_features(columns: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Every candidate model input, by name. Nothing here needs hindsight."""
    entry = np.clip(columns["entry_price"].astype(np.float64), 0.001, 0.999)
    age = columns["market_age_hours"].astype(np.float64)
    remaining = columns["hours_to_scheduled_end"].astype(np.float64)
    span = age + remaining
    values = {
        "log_dollars": np.log1p(columns["dollars"]),
        "log_payout": np.log1p(columns["quantity"]),
        "entry_price": entry,
        "longshotness": -np.log(entry),
        "log_relative_size": np.log1p(columns["relative_size"]),
        "log_trailing_event_volume": np.log1p(columns["trailing_event_volume"]),
        "log_hours_to_scheduled_end": np.log1p(remaining),
        "log_market_age_hours": np.log1p(age),
        "life_fraction": np.where(span > 0, age / np.where(span > 0, span, 1.0), 1.0),
        "log_pre_volume_surge": np.log1p(np.clip(columns["pre_volume_surge"], 0.0, 1000.0)),
        "pre_price_move": columns["pre_price_move"],
        "log_trailing_active_wallets": np.log1p(columns["trailing_active_wallets"]),
        "log_wallet_prior_trades": np.log1p(columns["wallet_prior_trades"]),
        # Higher = fewer earlier purchases by this wallet (fresh / thin history).
        "wallet_newness": -np.log1p(columns["wallet_prior_trades"].astype(np.float64)),
        "log_wallet_amount_ratio": np.log1p(columns["wallet_amount_ratio"]),
        "log_market_amount_ratio": np.log1p(columns["market_amount_ratio"]),
        "log_event_markets": np.log1p(columns["event_markets"]),
        # Higher = quieter trailing hour vs the market's usual spike floor (CNN-style lead).
        "book_quietness": -np.log1p(np.clip(columns["pre_volume_surge"], 0.0, 1000.0)),
        # Higher = closer to scheduled end / younger market (gold buys clustered here).
        "near_resolution": -np.log1p(remaining),
        "market_newness": -np.log1p(age),
    }
    return {
        name: np.nan_to_num(np.asarray(values[name], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        for name in CANDIDATE_FEATURES
    }


def statistical_anomaly_score(
    values: dict[str, np.ndarray],
    features: Sequence[str] = STATISTICAL_FEATURES,
    aggregation: str = STATISTICAL_AGGREGATION,
) -> np.ndarray:
    """Combine per-feature percentile ranks into one stats-only anomaly score.

    Default aggregation is max: a purchase that is extreme on any hallmark ranks
    high even if it is ordinary on the others (mean dilution was missing known
    public outliers that were longshot-ish but not size extremes).
    """
    if not features:
        raise ValueError("statistical features must be non-empty")
    ranks = np.column_stack([_percentile_ranks(values[name]) for name in features])
    if aggregation == "max":
        return ranks.max(axis=1)
    if aggregation == "mean":
        return ranks.mean(axis=1)
    raise ValueError(f"unknown statistical aggregation: {aggregation!r}")


def model_matrix(columns: dict[str, np.ndarray], features: Sequence[str] = MODEL_FEATURES) -> np.ndarray:
    values = candidate_features(columns)
    return np.column_stack([values[name] for name in features])


def derive_columns(columns: dict[str, np.ndarray], config: DetectorConfig = DetectorConfig()) -> None:
    """Add the report columns that follow from the stored ones.

    Relative size is the purchase against the event's previous day of volume;
    a day under `config.minimum_spike_volume` counts as that much, so the
    first trade in an empty market is not scored as thousands of times the flow.
    """
    dollars = columns["dollars"]
    entry = np.clip(columns["entry_price"].astype(np.float64), 0.001, 0.999)
    won = columns["won"]
    columns["relative_size"] = dollars / np.maximum(config.minimum_spike_volume, columns["trailing_event_volume"])
    prior_mean = columns["wallet_prior_log_mean"].astype(np.float64)
    usual = np.where(np.isfinite(prior_mean), np.exp(np.where(np.isfinite(prior_mean), prior_mean, 0.0)), dollars)
    columns["wallet_amount_ratio"] = dollars / np.maximum(_SIZE_FLOOR, usual)
    columns["profit_if_held"] = np.where(won, columns["quantity"], 0.0) - dollars
    columns["outcome_surprise"] = (won.astype(np.float64) - entry) / np.sqrt(entry * (1.0 - entry))
    spike = np.nan_to_num(columns["minutes_to_volume_spike"].astype(np.float64), nan=np.inf)
    market_spike = np.nan_to_num(columns["minutes_to_market_spike"].astype(np.float64), nan=np.inf)
    jump = np.nan_to_num(columns["minutes_to_price_jump"].astype(np.float64), nan=np.inf)
    favorable = np.nan_to_num(columns["next_price_jump_move"], nan=0.0) > 0
    columns["before_volume_spike_24h"] = spike <= 1440.0
    columns["before_market_spike_24h"] = market_spike <= 1440.0
    columns["before_price_jump_24h"] = (jump <= 1440.0) & favorable
    first = np.zeros(len(dollars), dtype=np.int8)
    close = config.bin_minutes
    first[np.isfinite(spike) & (spike <= jump - close)] = 1
    first[np.isfinite(jump) & (jump <= spike - close)] = 2
    both = np.isfinite(spike) & np.isfinite(jump)
    first[both & (np.abs(np.where(both, spike - np.where(both, jump, 0.0), np.inf)) < close)] = 3
    columns["first_signal"] = first
    # Bought into a quiet market, a surge followed within a day, and the purchase won.
    # Buying during a surge is following the crowd, not leading it.
    quiet = ~columns["in_volume_spike"] & ~columns["in_market_spike"]
    surge_followed = columns["before_volume_spike_24h"] | columns["before_market_spike_24h"]
    columns["won_before_surge"] = won & quiet & surge_followed
    near_certain = (columns["entry_price"] >= 0.97) & (columns["hours_to_scheduled_end"] <= 48.0)
    columns["benign_label"] = np.where(columns["complete_set"], 2, np.where(near_certain, 1, 0)).astype(np.int8)


BENIGN_LABELS = (None, "near-certain yield", "complete set")


def score_candidates(
    columns: dict[str, np.ndarray],
    features: Sequence[str] = MODEL_FEATURES,
    training_sample: int = 100_000,
    random_state: int = 42,
) -> tuple[dict, FittedModels, np.ndarray]:
    """Score every purchase with the three models and take a majority vote.

    Each model flags its top 1%: the Isolation Forest and the Gaussian mixture
    on the model features, and the statistics-only model on the combined
    percentile of STATISTICAL_FEATURES (max by default). The consensus flags a
    purchase when at least two of the three do.
    """
    matrix = model_matrix(columns, features)
    count = len(matrix)
    rng = np.random.default_rng(random_state)
    training = np.arange(count) if count <= training_sample else rng.choice(count, size=training_sample, replace=False)
    fitted = fit_anomaly_models(matrix[training], random_state=random_state)
    isolation, mixture = fitted.score(matrix)
    values = candidate_features(columns)
    statistical = statistical_anomaly_score(values)
    percentiles = {
        "isolation": _percentile_ranks(isolation),
        "gmm": _percentile_ranks(mixture),
        "statistical": _percentile_ranks(statistical),
    }
    columns["isolation_score"] = isolation
    columns["gmm_score"] = mixture
    columns["statistical_score"] = statistical
    for name in MODEL_NAMES:
        columns[f"{name}_percentile"] = percentiles[name]
        columns[f"{name}_flag"] = percentiles[name] >= FLAG_PERCENTILE
    columns["votes"] = sum(columns[f"{name}_flag"].astype(np.int8) for name in MODEL_NAMES).astype(np.int8)
    columns["consensus_flag"] = columns["votes"] >= 2
    columns["consensus_score"] = np.mean([percentiles[name] for name in MODEL_NAMES], axis=0)
    info = {
        "model_features": list(features),
        "statistical_features": list(STATISTICAL_FEATURES),
        "statistical_aggregation": STATISTICAL_AGGREGATION,
        "training_rows": int(len(training)),
        "scored_rows": int(count),
        "gmm_components": fitted.components,
        "flag_percentile": FLAG_PERCENTILE,
        "flagged": {name: int(columns[f"{name}_flag"].sum()) for name in MODEL_NAMES},
        "consensus_flagged": int(columns["consensus_flag"].sum()),
        "votes": {str(level): int((columns["votes"] == level).sum()) for level in range(4)},
    }
    return info, fitted, matrix


def drop_shared_surge_flags(
    columns: dict[str, np.ndarray],
    window_hours: float = 6.0,
) -> dict[str, int]:
    """Unflag purchases when two or more flagged purchases share one surge episode.

    A purchase is tied to a surge when it leads that episode (next surge within
    24 hours) or sits inside the surge window that another flagged leader points
    at. Per model: if an episode has more than one flag, every flag on that
    episode is cleared. Votes and the consensus are rebuilt from the survivors.
    """
    window = int(round(window_hours * 3600))
    before_consensus = columns["consensus_flag"].copy()
    dropped = {}
    for name in MODEL_NAMES:
        flag = columns[f"{name}_flag"]
        share = _shared_surge_rows(flag, columns, window)
        dropped[name] = int(share.sum())
        if share.any():
            flag[share] = False
    columns["votes"] = sum(columns[f"{name}_flag"].astype(np.int8) for name in MODEL_NAMES).astype(np.int8)
    columns["consensus_flag"] = columns["votes"] >= 2
    dropped["consensus"] = int((before_consensus & ~columns["consensus_flag"]).sum())
    return dropped


def _shared_surge_rows(flagged: np.ndarray, columns: dict[str, np.ndarray], window: int) -> np.ndarray:
    """Mask of flagged rows that share a surge episode with another flagged row."""
    drop = np.zeros(len(flagged), dtype=np.bool_)
    if int(flagged.sum()) < 2:
        return drop

    event = columns["event"].astype(np.int64)
    market = columns["market"].astype(np.int64)
    ts = columns["timestamp"].astype(np.int64)
    members: dict[tuple, list[int]] = {}

    def add(key: tuple, row: int) -> None:
        members.setdefault(key, []).append(row)

    lead_event = np.flatnonzero(flagged & columns["before_volume_spike_24h"])
    minutes_event = columns["minutes_to_volume_spike"]
    for row in lead_event:
        surge_ts = int(round(float(ts[row]) + float(minutes_event[row]) * 60.0))
        add(("e", int(event[row]), surge_ts), int(row))

    lead_market = np.flatnonzero(flagged & columns["before_market_spike_24h"])
    minutes_market = columns["minutes_to_market_spike"]
    for row in lead_market:
        surge_ts = int(round(float(ts[row]) + float(minutes_market[row]) * 60.0))
        add(("m", int(event[row]), int(market[row]), surge_ts), int(row))

    in_event = np.flatnonzero(flagged & columns["in_volume_spike"])
    in_market = np.flatnonzero(flagged & columns["in_market_spike"])
    for key, rows in members.items():
        if key[0] == "e":
            _, ev, surge_ts = key
            for row in in_event:
                if int(event[row]) == ev and surge_ts - window < int(ts[row]) <= surge_ts:
                    rows.append(int(row))
        else:
            _, ev, mk, surge_ts = key
            for row in in_market:
                if int(event[row]) == ev and int(market[row]) == mk and surge_ts - window < int(ts[row]) <= surge_ts:
                    rows.append(int(row))

    # Flagged trades that sit in a surge with no flagged leader: cluster by proximity.
    _cluster_in_spike(drop, in_event, event, ts, window)
    _cluster_in_spike(drop, in_market, event * 1_000_003 + market, ts, window)

    for rows in members.values():
        unique = np.unique(np.asarray(rows, dtype=np.int64))
        if len(unique) >= 2:
            drop[unique] = True
    return drop


def _cluster_in_spike(
    drop: np.ndarray,
    rows: np.ndarray,
    group: np.ndarray,
    ts: np.ndarray,
    window: int,
) -> None:
    """Mark in-spike flagged rows that fall within `window` seconds of another in the same group."""
    if len(rows) < 2:
        return
    order = rows[np.lexsort((ts[rows], group[rows]))]
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and group[order[end]] == group[order[start]]:
            end += 1
        block = order[start:end]
        left = 0
        for right in range(len(block)):
            while ts[block[right]] - ts[block[left]] > window:
                left += 1
            if right > left:
                drop[block[left : right + 1]] = True
        start = end


def feature_correlation(columns: dict[str, np.ndarray], sample: int = 200_000, random_state: int = 42) -> dict:
    """Spearman (rank) and Pearson correlation between every candidate feature."""
    values = candidate_features(columns)
    count = len(next(iter(values.values())))
    rows = np.arange(count)
    if count > sample:
        rows = np.random.default_rng(random_state).choice(count, size=sample, replace=False)
    matrix = np.column_stack([values[name][rows] for name in CANDIDATE_FEATURES])
    ranks = np.column_stack([_percentile_ranks(column) for column in matrix.T])
    with np.errstate(invalid="ignore", divide="ignore"):
        spearman = np.corrcoef(ranks, rowvar=False)
        pearson = np.corrcoef(matrix, rowvar=False)
    return {
        "features": list(CANDIDATE_FEATURES),
        "rows": int(len(rows)),
        "spearman": np.round(np.nan_to_num(spearman), 4).tolist(),
        "pearson": np.round(np.nan_to_num(pearson), 4).tolist(),
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


_TIME_EDGES = np.array([1.0, 6.0, 24.0, 72.0, 168.0, 720.0])


def validate_scores(
    columns: dict[str, np.ndarray],
    events: list[dict],
    matrix: np.ndarray,
    training_sample: int = 100_000,
    random_state: int = 42,
    draws: int = 2_000,
) -> dict:
    """Two checks: whether the ML models generalize to unseen events, and whether each model's flags
    come before market signals more often than matched purchases do."""
    rng = np.random.default_rng(random_state + 1)
    strata = matched_strata(columns)
    signals = {
        "event_volume_spike": columns["before_volume_spike_24h"],
        "market_volume_spike": columns["before_market_spike_24h"],
        "favorable_price_jump": columns["before_price_jump_24h"],
    }
    flags = {name: columns[f"{name}_flag"] for name in MODEL_NAMES}
    flags["consensus"] = columns["consensus_flag"]
    return {
        "event_holdout": _event_holdout(columns, events, matrix, training_sample, random_state),
        "lead_time_within_24h": {
            model: {signal: _lead_test(strata, flagged, before, rng, draws) for signal, before in signals.items()}
            for model, flagged in flags.items()
        },
        "lead_time_matching": (
            "same event, same half-decade of dollar size, same band of hours to the scheduled end "
            "(<1, 1-6, 6-24, 24-72, 72-168, 168-720, >720)"
        ),
    }


def matched_strata(columns: dict[str, np.ndarray]) -> np.ndarray:
    """Group purchases that are alike except for being flagged: same event, size, and time to the scheduled end."""
    size = np.floor(np.log10(np.maximum(columns["dollars"], 1.0)) * 2).astype(np.int64)
    time = np.searchsorted(_TIME_EDGES, columns["hours_to_scheduled_end"], side="right").astype(np.int64)
    key = (columns["event"].astype(np.int64) * 64 + size) * 8 + time
    return np.unique(key, return_inverse=True)[1]


def _event_holdout(
    columns: dict[str, np.ndarray],
    events: list[dict],
    matrix: np.ndarray,
    training_sample: int,
    random_state: int,
) -> dict:
    """Refit without one fifth of the events and score those unseen events.

    If the models describe trading in general rather than memorizing events,
    about 1% of unseen trades should pass the fitted 99th percentile, and the
    unseen trades should rank much as they do under the full model.
    """
    held = np.array(
        [hashlib.blake2b(str(event["key"]).encode("utf-8"), digest_size=2).digest()[0] % 5 == 0 for event in events],
        dtype=np.bool_,
    )
    test = held[columns["event"]] if len(held) else np.zeros(len(matrix), dtype=np.bool_)
    train_rows = np.flatnonzero(~test)
    test_rows = np.flatnonzero(test)
    if len(train_rows) < 500 or len(test_rows) < 200:
        return {"held_out_trades": int(len(test_rows)), "note": "Too few events to hold any out."}
    rng = np.random.default_rng(random_state + 2)
    if len(train_rows) > training_sample:
        train_rows = rng.choice(train_rows, size=training_sample, replace=False)
    fitted = fit_anomaly_models(matrix[train_rows], random_state=random_state)
    train_isolation, train_mixture = fitted.score(matrix[train_rows])
    test_isolation, test_mixture = fitted.score(matrix[test_rows])
    return {
        "held_out_events": int(held.sum()),
        "held_out_trades": int(len(test_rows)),
        "expected_flag_rate": 1.0 - FLAG_PERCENTILE,
        "isolation_flag_rate": float((test_isolation >= np.quantile(train_isolation, FLAG_PERCENTILE)).mean()),
        "gmm_flag_rate": float((test_mixture >= np.quantile(train_mixture, FLAG_PERCENTILE)).mean()),
        "isolation_rank_agreement": _spearman(test_isolation, columns["isolation_score"][test_rows]),
        "gmm_rank_agreement": _spearman(test_mixture, columns["gmm_score"][test_rows]),
    }


def _lead_test(strata: np.ndarray, flagged: np.ndarray, before: np.ndarray, rng: np.random.Generator, draws: int) -> dict:
    """Do flagged purchases come before a signal more often than matched unflagged ones?

    Within each group of matched purchases, the flags are shuffled. That keeps
    the event, size, and time to resolution of every flagged purchase and
    breaks only the link between being flagged and being early. The number of
    flagged purchases that come first is then a sum of hypergeometric draws,
    one per group, sampled directly. Groups where every purchase is flagged
    carry no information and are reported separately.
    """
    size = int(strata.max()) + 1 if len(strata) else 0
    trades = np.bincount(strata, minlength=size)
    early = np.bincount(strata, weights=before, minlength=size).astype(np.int64)
    marked = np.bincount(strata, weights=flagged, minlength=size).astype(np.int64)
    total = int(marked.sum())
    if not total:
        return {"flagged_trades": 0}
    informative = np.flatnonzero((marked > 0) & (marked < trades))
    usable = int(marked[informative].sum())
    result = {
        "flagged_trades": total,
        "flagged_without_a_match": total - usable,
        "all_trades_rate": float(before.mean()),
        "flagged_rate": float((flagged & before).sum() / total),
    }
    if not usable:
        return result
    in_groups = np.isin(strata, informative) & flagged
    observed = int((in_groups & before).sum())
    simulated = rng.hypergeometric(
        early[informative], trades[informative] - early[informative], marked[informative], size=(draws, len(informative))
    ).sum(axis=1)
    expected = float((marked[informative] * early[informative] / trades[informative]).sum())
    result.update(
        {
            "matched_flagged_rate": observed / usable,
            "matched_rate_expected": expected / usable,
            "p_value": float((1 + (simulated >= observed).sum()) / (1 + draws)),
            "draws": draws,
        }
    )
    return result


# ---------------------------------------------------------------------------
# Orchestration and report
# ---------------------------------------------------------------------------


def analyze_categories(
    root: Path,
    categories: Sequence[str],
    cache: Path = Path("analysis/features"),
    raw_directory: Path | None = None,
    config: DetectorConfig = DetectorConfig(),
    minimum_dollars: float = 500.0,
    max_markets: int | None = None,
    training_sample: int = 100_000,
    candidate_limit: int | None = None,
    random_state: int = 42,
    workers: int | None = None,
    log: Callable[[str], None] = print,
    features: Sequence[str] = MODEL_FEATURES,
) -> list[CategoryResult]:
    """Run the whole pipeline. Models are fitted per category; wallet history spans all of them."""
    root = Path(root)
    if minimum_dollars < config.feature_floor_dollars:
        raise ValueError(
            f"--minimum-dollars ({minimum_dollars:g}) is below the cached feature floor "
            f"({config.feature_floor_dollars:g}). Lower the floor to rank smaller purchases."
        )
    workers = default_workers() if workers is None else max(1, workers)
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    shards: dict[str, list[Path]] = {}
    counts: dict[str, dict] = {}
    try:
        for category in categories:
            log(f"{category}: checking cached features ({workers} worker processes).")
            shards[category], counts[category] = build_feature_cache(
                root, category, cache, config, max_markets=max_markets, raw_directory=raw_directory, pool=pool, log=log
            )
    finally:
        if pool is not None:
            pool.shutdown()

    # A market listed under two categories is stored twice. The first category named keeps it.
    metas = {path: _read_meta(path) for paths in shards.values() for path in paths}
    owner: dict[str, str] = {}
    keep_markets: dict[Path, np.ndarray] = {}
    duplicates: dict[str, int] = {}
    for category in categories:
        duplicates[category] = 0
        for path in shards[category]:
            keep = np.array(
                [owner.setdefault(market["market_id"], category) == category for market in metas[path]["markets"]],
                dtype=np.bool_,
            )
            duplicates[category] += int((~keep).sum())
            keep_markets[path] = keep
    log("Building wallet history across " + ", ".join(categories) + ".")
    history = wallet_history([path for category in categories for path in shards[category]], keep_markets)

    results: list[CategoryResult] = []
    for category in categories:
        columns, events, markets, left_out = _load_candidates(
            shards[category], metas, keep_markets, history, minimum_dollars, config
        )
        if candidate_limit is not None and len(columns["dollars"]) > candidate_limit:
            largest = np.sort(np.argpartition(columns["dollars"], -candidate_limit)[-candidate_limit:])
            columns = {name: values[largest] for name, values in columns.items()}
        scored = len(columns["dollars"])
        if scored < 20:
            raise ValueError(f"{category}: only {scored} purchases pass the scoring floor; nothing to model.")
        log(f"{category}: fitting models on {scored:,} purchases.")
        columns["event_markets"] = np.array([event["market_count"] for event in events], dtype=np.int32)[columns["event"]]
        derive_columns(columns, config)
        model_info, _, matrix = score_candidates(columns, features, training_sample, random_state)
        shared_dropped = drop_shared_surge_flags(columns, window_hours=max(config.surge_window_hours))
        model_info["shared_surge_dropped"] = shared_dropped
        model_info["flagged"] = {name: int(columns[f"{name}_flag"].sum()) for name in MODEL_NAMES}
        model_info["consensus_flagged"] = int(columns["consensus_flag"].sum())
        model_info["votes"] = {str(level): int((columns["votes"] == level).sum()) for level in range(4)}
        validation = validate_scores(columns, events, matrix, training_sample, random_state)
        correlation = feature_correlation(columns, random_state=random_state)
        benign = columns["benign_label"] > 0
        order = np.lexsort((columns["dollars"], columns["consensus_score"], columns["votes"], ~benign))[::-1]
        columns = {name: values[order] for name, values in columns.items()}
        summary = {
            "category": category,
            **counts[category],
            "markets_counted_under_an_earlier_category": duplicates[category],
            "markets_without_scheduled_end": sum(not market["has_schedule"] for market in markets),
            **left_out,
            "candidate_trades_scored": scored,
            "scoring_floor": (
                f"dollars >= {minimum_dollars:g}, or dollars >= {config.feature_floor_dollars:g} "
                f"with a payout of at least {config.minimum_payout:g}"
            ),
            "benign_labels": {
                label: int((columns["benign_label"] == number).sum())
                for number, label in enumerate(BENIGN_LABELS) if label
            },
            "flagged_won_before_surge": {
                name: int((columns[flag] & columns["won_before_surge"] & ~benign).sum())
                for name, flag in (*((model, f"{model}_flag") for model in MODEL_NAMES), ("consensus", "consensus_flag"))
            },
            "all_scored_won_before_surge": int((columns["won_before_surge"] & ~benign).sum()),
            "underdog_record": {
                name: _underdog_record(columns, columns[flag])
                for name, flag in (*((model, f"{model}_flag") for model in MODEL_NAMES), ("consensus", "consensus_flag"))
            },
            "all_scored_underdog_record": _underdog_record(columns, np.ones(scored, dtype=np.bool_)),
            "volume_spike_episodes": sum(event["volume_spikes"] for event in events),
            "market_spike_episodes": sum(market["market_spikes"] for market in markets),
            "price_jump_episodes": sum(market["price_jumps"] for market in markets),
            "detector_config": asdict(config),
            "wallet_history_categories": list(categories),
            "model": model_info,
            "validation": validation,
            "feature_correlation": correlation,
            "retrospective_fields_excluded_from_models": list(RETROSPECTIVE_FIELDS),
            "event_grouping": (
                "Gamma parent event from events/<category>.jsonl; city-day from the question for weather "
                "markets missing from it; otherwise the single market"
            ),
            "volume_definition": "largest wallet-level cost per transaction, summed per time bin, zeros for quiet bins",
            "data_root": str(root),
        }
        results.append(CategoryResult(category, columns, events, markets, summary))
    return results


def _underdog_record(columns: dict[str, np.ndarray], selected: np.ndarray) -> dict:
    """Wins among purchases bought under 50 cents, against the wins their prices implied."""
    rows = selected & (columns["entry_price"] < 0.5)
    return {
        "purchases": int(rows.sum()),
        "wins": int((rows & columns["won"]).sum()),
        "implied_wins": round(float(columns["entry_price"][rows].astype(np.float64).sum()), 2),
    }


def default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def _load_candidates(
    shards: Sequence[Path],
    metas: dict[Path, dict],
    keep_markets: dict[Path, np.ndarray],
    history: dict[Path, tuple[np.ndarray, np.ndarray]],
    minimum_dollars: float,
    config: DetectorConfig,
) -> tuple[dict[str, np.ndarray], list[dict], list[dict], dict[str, int]]:
    """Read the purchases to score.

    A purchase is scored when it costs at least `minimum_dollars`, or costs at
    least the feature floor and pays `config.minimum_payout` if it wins (a cheap
    long shot). Left out: the passive side of a matched transaction,
    purchases in an event's first `config.warmup_hours`, which has no baseline
    and is mostly market makers opening a book, and buys priced at or above
    `config.max_entry_price` (near-certain wave-riding; little upside left).
    """
    events: list[dict] = []
    markets: list[dict] = []
    parts: dict[str, list[np.ndarray]] = {}
    left_out = {
        "all_buy_executions_seen": 0,
        "left_out_as_passive_side": 0,
        "left_out_as_too_early_in_event": 0,
        "left_out_as_buy_price_at_or_above_max": 0,
        "left_out_as_sell_price_at_or_below_min": 0,
    }
    for path in shards:
        meta = metas[path]
        prior_count, prior_mean = history[path]
        with np.load(path, allow_pickle=False) as shard:
            market = shard["f_market"]
            keep = keep_markets[path]
            left_out["all_buy_executions_seen"] += int(keep[shard["a_market"]].sum()) if len(keep) else 0
            dollars = shard["dollars"]
            entry = shard["entry_price"].astype(np.float64)
            large = (dollars >= minimum_dollars) | (shard["quantity"] >= config.minimum_payout)
            large &= keep[market] if len(keep) else False
            settled = shard["event_age_hours"] >= config.warmup_hours
            passive = shard["passive"]
            left_out["left_out_as_too_early_in_event"] += int((large & ~settled).sum())
            left_out["left_out_as_passive_side"] += int((large & settled & passive).sum())
            # Wallet-side buys only today: drop near-certain prices (>= max).
            # If sell rows are ever scored, drop those at or below min the same way.
            too_rich = large & settled & ~passive & (entry >= config.max_entry_price)
            left_out["left_out_as_buy_price_at_or_above_max"] += int(too_rich.sum())
            price_ok = entry < config.max_entry_price
            rows = np.flatnonzero(large & settled & ~passive & price_ok)
            chunk = {name: shard[name][rows] for name in _FEATURE_DTYPES}
            chunk["event"] = shard["f_event"][rows] + len(events)
            chunk["market"] = market[rows] + len(markets)
        chunk["wallet_prior_trades"] = prior_count[rows]
        chunk["wallet_prior_log_mean"] = prior_mean[rows]
        for name, values in chunk.items():
            parts.setdefault(name, []).append(values)
        markets.extend({**item, "event": item["event"] + len(events)} for item in meta["markets"])
        events.extend(meta["events"])
    if not parts:
        empty = {name: np.array([], dtype=dtype) for name, dtype in _FEATURE_DTYPES.items()}
        empty["event"] = np.array([], dtype=np.int64)
        empty["market"] = np.array([], dtype=np.int64)
        empty["wallet_prior_trades"] = np.array([], dtype=np.int32)
        empty["wallet_prior_log_mean"] = np.array([], dtype=np.float32)
        return empty, events, markets, left_out
    columns = {name: np.concatenate(chunks) for name, chunks in parts.items()}
    return columns, events, markets, left_out


def write_anomaly_report(output: Path, result: CategoryResult, root: Path, top: int = 100) -> tuple[Path, Path]:
    """Write the highest-ranked purchases as JSON lines, and the run summary beside them."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = result.columns
    rows = min(top, len(columns["dollars"]))
    folder = Path(root) / result.category / "markets"
    with output.open("w", encoding="utf-8") as handle:
        for row in range(rows):
            market = result.markets[int(columns["market"][row])]
            event = result.events[market["event"]]
            wallet, user_name, transaction = _identity(
                folder / f"{market['market_id']}.sqlite3", int(columns["wallet_key"][row]), int(columns["tx_key"][row])
            )
            record = {
                "category": result.category,
                "event_id": event["key"],
                "event_title": event["title"],
                "event_markets": event["market_count"],
                "mutually_exclusive_event": event["mutually_exclusive"],
                "market_id": market["market_id"],
                "question": market["question"],
                "item_title": market["item_title"],
                "transaction_hash": transaction,
                "wallet": wallet,
                "user_name": user_name,
                "timestamp": datetime.fromtimestamp(int(columns["timestamp"][row]), tz=timezone.utc).isoformat(),
                "outcome": "yes" if columns["yes"][row] else "no",
                "benign_label": BENIGN_LABELS[int(columns["benign_label"][row])],
                "first_signal": (None, "volume", "price", "together")[int(columns["first_signal"][row])],
            }
            for name in _REPORT_COLUMNS:
                record[name] = _plain(columns[name][row])
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    summary_path = output.with_name(output.stem + "-summary.json")
    summary_path.write_text(
        json.dumps({**result.summary, "rows_written": rows}, indent=2, sort_keys=True), encoding="utf-8"
    )
    return output, summary_path


_REPORT_COLUMNS = (
    "quantity",
    "entry_price",
    "dollars",
    "hours_to_scheduled_end",
    "hours_to_resolution",
    "market_age_hours",
    "event_age_hours",
    "won",
    "profit_if_held",
    "outcome_surprise",
    "trailing_event_volume",
    "relative_size",
    "pre_volume_surge",
    "pre_price_move",
    "trailing_active_wallets",
    "wallet_prior_trades",
    "wallet_amount_ratio",
    "market_amount_ratio",
    "in_volume_spike",
    "in_market_spike",
    "before_volume_spike_24h",
    "minutes_to_volume_spike",
    "next_volume_spike_ratio",
    "before_market_spike_24h",
    "minutes_to_market_spike",
    "next_market_spike_ratio",
    "before_price_jump_24h",
    "minutes_to_price_jump",
    "next_price_jump_move",
    "won_before_surge",
    "markout_1h",
    "markout_24h",
    "isolation_score",
    "gmm_score",
    "statistical_score",
    "isolation_percentile",
    "gmm_percentile",
    "statistical_percentile",
    "isolation_flag",
    "gmm_flag",
    "statistical_flag",
    "votes",
    "consensus_flag",
    "consensus_score",
)


def _identity(path: Path, wallet_key: int, tx_key: int) -> tuple[str, str, str]:
    """Look up the full wallet address, user name, and transaction hash for one reported purchase."""
    wallet_prefix = f"0x{wallet_key:016x}"
    tx_prefix = f"0x{tx_key:016x}"
    select = (
        "SELECT t.wallet, coalesce(w.user_name, ''), t.trade_id FROM trades t "
        "LEFT JOIN wallets w ON w.wallet = t.wallet WHERE "
    )
    try:
        connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    except sqlite3.Error:
        return f"key:{wallet_key:016x}", "", f"key:{tx_key:016x}"
    try:
        row = connection.execute(
            select + "t.wallet >= ? AND t.wallet < ? AND substr(t.trade_id, 1, 18) = ? LIMIT 1",
            (wallet_prefix, wallet_prefix + "g", tx_prefix),
        ).fetchone()
        if row is None:
            row = connection.execute(
                select + "lower(substr(t.wallet, 1, 18)) = ? AND lower(substr(t.trade_id, 1, 18)) = ? LIMIT 1",
                (wallet_prefix, tx_prefix),
            ).fetchone()
    except sqlite3.Error:
        row = None
    finally:
        connection.close()
    if row is None:
        return f"key:{wallet_key:016x}", "", f"key:{tx_key:016x}"
    return str(row[0]), str(row[1]), str(row[2]).split(":", 1)[0]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _parse_time(value: object) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip().replace(" ", "T")
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    if re.search(r"[+-]\d\d$", text):
        text += ":00"
    try:
        result = datetime.fromisoformat(text)
    except ValueError:
        return None
    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)
    return result.astimezone(timezone.utc)


def _epoch(value: datetime) -> int:
    return int(value.timestamp())


def _percentile_ranks(values: np.ndarray) -> np.ndarray:
    """Rank from 0 (lowest) to 1 (highest); ties share the middle rank."""
    values = np.asarray(values, dtype=np.float64)
    count = len(values)
    if count == 0:
        return np.zeros(0)
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    ends = np.r_[starts[1:], count]
    middle = np.repeat((starts + ends - 1) / 2.0, ends - starts)
    ranks = np.empty(count)
    ranks[order] = middle / max(1, count - 1)
    return ranks


def _spearman(first: np.ndarray, second: np.ndarray) -> float:
    if len(first) < 2:
        return float("nan")
    a, b = _percentile_ranks(first), _percentile_ranks(second)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _weighted(pairs: list[tuple[int, float]]) -> float | None:
    usable = [(weight, value) for weight, value in pairs if math.isfinite(value)]
    total = sum(weight for weight, _ in usable)
    return sum(weight * value for weight, value in usable) / total if total else None


def _plain(value: object) -> object:
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    number = float(value)
    return number if math.isfinite(number) else None
