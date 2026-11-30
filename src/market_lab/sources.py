from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlencode
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .models import Market, Trade


@dataclass(frozen=True)
class KalshiPublicTrade:
    trade_id: str
    ticker: str
    timestamp: datetime
    quantity: Decimal
    yes_price: Decimal
    no_price: Decimal
    outcome_side: str
    book_side: str
    is_block_trade: bool


@dataclass(frozen=True)
class LeaderboardEntry:
    wallet: str
    pnl: Decimal
    volume: Decimal
    rank: int
    user_name: str = ""


class RawCapture:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def save(self, source: str, page: int, payload: Any) -> Path:
        path = self.directory / f"{source}_{page:06d}.json"
        text = json.dumps(payload, sort_keys=True)
        with self._lock:
            path.write_text(text, encoding="utf-8")
        return path

    def save_pages(self, source: str, pages: list[Any]) -> Path:
        """Write every page of one market as a single file."""
        path = self.directory / f"{source}.json"
        text = json.dumps(pages, sort_keys=True)
        with self._lock:
            path.write_text(text, encoding="utf-8")
        return path


class JsonClient:
    def __init__(self, user_agent: str = "prediction-market-lab/0.1", retries: int = 3, on_response=None) -> None:
        self.user_agent = user_agent
        self.retries = retries
        self.on_response = on_response

    def get(self, url: str, params: dict[str, Any] | None = None) -> Any:
        query = urlencode({key: value for key, value in (params or {}).items() if value is not None})
        request = Request(f"{url}?{query}" if query else url, headers={"User-Agent": self.user_agent, "Accept": "application/json"})
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with urlopen(request, timeout=30) as response:
                    if self.on_response:
                        self.on_response(200)
                    return json.loads(response.read().decode("utf-8"))
            except HTTPError as error:
                last_error = error
                if self.on_response:
                    self.on_response(error.code)
                if error.code not in {408, 429, 500, 502, 503, 504} or attempt == self.retries:
                    raise RuntimeError(f"Public API request failed ({error.code}): {url}") from error
                time.sleep(_retry_delay(error, attempt))
            except (URLError, TimeoutError) as error:
                last_error = error
                if attempt == self.retries:
                    raise RuntimeError(f"Could not reach public API: {url}") from error
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Public API request failed: {url}") from last_error


class PolymarketSource:
    gamma_url = "https://gamma-api.polymarket.com"
    data_url = "https://data-api.polymarket.com/v2"

    def __init__(self, client: JsonClient | None = None, capture: RawCapture | None = None, pause_seconds: float = 0.0) -> None:
        self.client = client or JsonClient()
        self.capture = capture
        self.pause_seconds = pause_seconds

    def list_markets(self, limit: int = 100, closed: bool = True) -> Iterator[Market]:
        cursor = None
        page = 0
        while True:
            payload = self.client.get(f"{self.gamma_url}/markets/keyset", {"limit": limit, "closed": str(closed).lower(), "after_cursor": cursor})
            if self.capture:
                self.capture.save("polymarket_markets", page, payload)
            rows = payload.get("markets", payload if isinstance(payload, list) else [])
            for row in rows:
                market = _polymarket_market(row)
                if market:
                    yield market
            cursor = payload.get("next_cursor") if isinstance(payload, dict) else None
            page += 1
            if not cursor or not rows:
                break
            time.sleep(self.pause_seconds)

    def list_wallet_trades(self, wallet: str, limit: int = 500, max_pages: int | None = None) -> Iterator[Trade]:
        cursor = None
        page = 0
        while True:
            payload = self.client.get(f"{self.data_url}/activity", {"user": wallet, "type": "TRADE", "limit": limit, "cursor": cursor})
            if self.capture:
                self.capture.save(f"polymarket_activity_{wallet.lower()}", page, payload)
            rows = payload.get("data", []) if isinstance(payload, dict) else []
            for row in rows:
                if row.get("type", "TRADE") != "TRADE":
                    continue
                trade = _polymarket_trade(row, wallet)
                if trade:
                    yield trade
            pagination = payload.get("pagination", {}) if isinstance(payload, dict) else {}
            cursor = pagination.get("next_cursor")
            page += 1
            if not cursor or not rows or (max_pages is not None and page >= max_pages):
                break
            time.sleep(self.pause_seconds)

    def get_market(self, market_id: str, market_slug: str | None = None) -> Market | None:
        if market_slug:
            payload = self.client.get(f"{self.gamma_url}/markets/slug/{market_slug}")
            if isinstance(payload, dict):
                return _polymarket_market(payload)
        payload = self.client.get(f"{self.gamma_url}/markets", {"condition_id": market_id, "limit": 1})
        if isinstance(payload, list) and payload:
            return _polymarket_market(payload[0])
        if isinstance(payload, dict):
            rows = payload.get("markets", payload.get("data", []))
            if rows:
                return _polymarket_market(rows[0])
        return None

    def list_leaderboard(self, time_period: str = "day", limit: int = 100) -> Iterator[LeaderboardEntry]:
        cursor = None
        page = 0
        while True:
            payload = self.client.get(f"{self.data_url}/leaderboard", {"time_period": time_period, "limit": limit, "cursor": cursor})
            if self.capture:
                self.capture.save(f"polymarket_leaderboard_{time_period}", page, payload)
            rows = payload.get("data", []) if isinstance(payload, dict) else []
            for row in rows:
                wallet = str(row.get("user_id") or row.get("wallet") or "")
                if wallet:
                    yield LeaderboardEntry(
                        wallet,
                        Decimal(str(row.get("pnl") or "0")),
                        Decimal(str(row.get("volume") or "0")),
                        int(row.get("rank") or 0),
                        str(row.get("user_name") or ""),
                    )
            pagination = payload.get("pagination", {}) if isinstance(payload, dict) else {}
            cursor = pagination.get("next_cursor")
            page += 1
            if not cursor or not rows:
                break
            time.sleep(self.pause_seconds)

    def get_tag(self, slug: str) -> tuple[int, str]:
        payload = self.client.get(f"{self.gamma_url}/tags/slug/{slug}")
        if not isinstance(payload, dict) or payload.get("id") is None:
            raise RuntimeError(f"No public tag named {slug}")
        return int(payload["id"]), str(payload.get("label") or slug)

    def list_resolved_markets(self, tag_slug: str, start: datetime, end: datetime, limit: int = 100) -> Iterator[Market]:
        """Closed markets in one tag whose recorded resolution time falls in [start, end]."""
        tag_id, label = self.get_tag(tag_slug)
        cursor = None
        page = 0
        while True:
            payload = self.client.get(
                f"{self.gamma_url}/markets/keyset",
                {
                    "tag_id": tag_id,
                    "closed": "true",
                    "limit": limit,
                    "end_date_min": _api_time(start),
                    "end_date_max": _api_time(end),
                    "after_cursor": cursor,
                },
            )
            if self.capture:
                self.capture.save(f"polymarket_markets_{tag_slug}", page, payload)
            rows = payload.get("markets", []) if isinstance(payload, dict) else []
            for row in rows:
                market = _polymarket_market(row)
                if market is None or market.resolution is None or market.resolved_at is None:
                    continue
                if not (start <= market.resolved_at <= end):
                    continue
                yield Market(market.market_id, market.question, market.outcome, market.resolution, market.resolved_at, label)
            cursor = payload.get("next_cursor") if isinstance(payload, dict) else None
            page += 1
            if not cursor or not rows:
                break
            time.sleep(self.pause_seconds)

    def list_market_trades(self, condition_id: str, limit: int = 500, max_pages: int | None = None, raw_pages: list[Any] | None = None) -> Iterator[Trade]:
        """Every fill in one market, taker and maker, so both wallets are kept.

        Pass raw_pages to keep each response in memory. The caller writes that
        list once after the market is sealed, instead of one file per page.
        """
        cursor = None
        page = 0
        seen: set[str] = set()
        while True:
            payload = self.client.get(
                f"{self.data_url}/trades",
                {"condition": condition_id, "limit": limit, "cursor": cursor, "taker_only": "false"},
            )
            if raw_pages is not None:
                raw_pages.append(payload)
            elif self.capture:
                self.capture.save(f"polymarket_trades_{condition_id.lower()}", page, payload)
            rows = payload.get("data", []) if isinstance(payload, dict) else []
            for row in rows:
                trade = _polymarket_trade(row, str(row.get("proxy_wallet") or ""))
                if trade is None:
                    continue
                trade_id = trade.trade_id
                suffix = 2
                while trade_id in seen:
                    trade_id = f"{trade.trade_id}:{suffix}"
                    suffix += 1
                seen.add(trade_id)
                yield trade if trade_id == trade.trade_id else Trade(
                    trade_id, trade.wallet, trade.market_id, trade.timestamp, trade.side, trade.outcome,
                    trade.quantity, trade.price, trade.fee, trade.market_slug, trade.user_name,
                )
            pagination = payload.get("pagination", {}) if isinstance(payload, dict) else {}
            cursor = pagination.get("next_cursor")
            page += 1
            if not cursor or not rows or (max_pages is not None and page >= max_pages):
                break
            time.sleep(self.pause_seconds)


class KalshiSource:
    base_url = "https://external-api.kalshi.com/trade-api/v2"

    def __init__(self, client: JsonClient | None = None, capture: RawCapture | None = None, pause_seconds: float = 0.0) -> None:
        self.client = client or JsonClient()
        self.capture = capture
        self.pause_seconds = pause_seconds

    def list_public_trades(self, historical: bool = True, limit: int = 1000) -> Iterator[KalshiPublicTrade]:
        endpoint = "/historical/trades" if historical else "/markets/trades"
        cursor = None
        page = 0
        while True:
            payload = self.client.get(f"{self.base_url}{endpoint}", {"limit": limit, "cursor": cursor})
            if self.capture:
                self.capture.save("kalshi_trades", page, payload)
            rows = payload.get("trades", []) if isinstance(payload, dict) else []
            for row in rows:
                yield _kalshi_trade(row)
            cursor = payload.get("cursor") if isinstance(payload, dict) else None
            page += 1
            if not cursor or not rows:
                break
            time.sleep(self.pause_seconds)


def _polymarket_market(row: dict[str, Any]) -> Market | None:
    market_id = str(row.get("conditionId") or row.get("condition_id") or row.get("id") or "")
    if not market_id:
        return None
    result = str(row.get("resolution") or row.get("resolvedOutcome") or row.get("outcome") or "").lower()
    resolution = 1 if result in {"yes", "1", "true"} else 0 if result in {"no", "0", "false"} else None
    prices = row.get("outcomePrices")
    if isinstance(prices, str):
        try:
            prices = json.loads(prices)
        except json.JSONDecodeError:
            prices = None
    if resolution is None and isinstance(prices, list) and row.get("closed"):
        winners = [index for index, price in enumerate(prices) if str(price) == "1"]
        if len(winners) == 1:
            resolution = 1 if winners[0] == 0 else 0
    resolved_at = _timestamp(row.get("resolvedAt") or row.get("resolutionDate") or row.get("closedTime")) if resolution is not None else None
    return Market(market_id, str(row.get("question") or row.get("title") or market_id), "yes", resolution, resolved_at)


def _polymarket_trade(row: dict[str, Any], wallet: str) -> Trade | None:
    wallet = str(row.get("proxy_wallet") or row.get("proxyWallet") or wallet or "")
    transaction = str(row.get("transactionHash") or row.get("transaction_hash") or "")
    market_id = str(row.get("conditionId") or row.get("condition_id") or "")
    timestamp = _timestamp(row.get("timestamp"))
    side = str(row.get("side") or "").lower()
    outcome_name = str(row.get("outcome") or "").lower()
    if not transaction or not wallet or not market_id or not timestamp or side not in {"buy", "sell"}:
        return None
    outcome_index = row.get("outcome_index", row.get("outcomeIndex"))
    outcome = "yes" if outcome_name in {"yes", "up", "over", "1", "true"} or outcome_index == 0 else "no"
    size = str(row.get("size") or row.get("shares") or "0")
    price = str(row.get("price") or "0")
    token = str(row.get("token_id") or row.get("tokenId") or "")
    trade_id = f"{transaction}:{wallet}:{token}:{side}:{size}:{price}"
    user_name = str(row.get("name") or row.get("user_name") or row.get("pseudonym") or "")
    return Trade(trade_id, wallet, market_id, timestamp, side, outcome, Decimal(size), Decimal(price), Decimal("0"), str(row.get("slug") or "") or None, user_name)


def _kalshi_trade(row: dict[str, Any]) -> KalshiPublicTrade:
    return KalshiPublicTrade(
        str(row["trade_id"]),
        str(row["ticker"]),
        _timestamp(row["created_time"]) or datetime.now(timezone.utc),
        Decimal(str(row["count_fp"])),
        Decimal(str(row["yes_price_dollars"])),
        Decimal(str(row["no_price_dollars"])),
        str(row.get("taker_outcome_side") or row.get("taker_side") or ""),
        str(row.get("taker_book_side") or ""),
        bool(row.get("is_block_trade", False)),
    )


def _timestamp(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        if value > 10_000_000_000:
            value /= 1000
        return datetime.fromtimestamp(value, tz=timezone.utc)
    text = str(value).strip().replace("Z", "+00:00")
    if text.endswith("+00"):
        text += ":00"
    return datetime.fromisoformat(text)


def _retry_delay(error: HTTPError, attempt: int) -> float:
    header = error.headers.get("Retry-After") if error.headers is not None else None
    if header:
        try:
            return max(float(header), 1.0)
        except ValueError:
            pass
    if error.code == 429:
        return float(2 ** (attempt + 1))
    return float(2 ** attempt)


def _api_time(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
