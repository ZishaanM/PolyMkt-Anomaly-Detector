import json
from decimal import Decimal

from market_lab.sources import KalshiSource, PolymarketSource, RawCapture


class FakeClient:
    def __init__(self, payloads):
        self.payloads = iter(payloads)

    def get(self, url, params=None):
        return next(self.payloads)


def test_polymarket_activity_normalizes_wallet_trade():
    source = PolymarketSource(FakeClient([{"data": [{"type": "TRADE", "transactionHash": "tx1", "conditionId": "c1", "timestamp": 1782752879, "side": "BUY", "outcome": "Yes", "size": 2, "price": 0.4}], "pagination": {}}]))
    [trade] = list(source.list_wallet_trades("0xabc"))
    assert trade.wallet == "0xabc"
    assert trade.market_id == "c1"
    assert trade.quantity == Decimal("2")
    assert trade.price == Decimal("0.4")


def test_kalshi_public_trades_do_not_invent_wallet_identity():
    source = KalshiSource(FakeClient([{"trades": [{"trade_id": "t1", "ticker": "MKT", "count_fp": "2.00", "yes_price_dollars": "0.40", "no_price_dollars": "0.60", "taker_outcome_side": "yes", "taker_book_side": "bid", "created_time": "2026-01-01T00:00:00Z", "is_block_trade": False}], "cursor": ""}]))
    [trade] = list(source.list_public_trades())
    assert trade.ticker == "MKT"
    assert trade.quantity == Decimal("2.00")
    assert not hasattr(trade, "wallet")


def test_polymarket_leaderboard_normalizes_wallets():
    source = PolymarketSource(FakeClient([{"data": [{"rank": 1, "user_id": "0xabc", "pnl": 10, "volume": 20}], "pagination": {}}]))
    [entry] = list(source.list_leaderboard())
    assert entry.wallet == "0xabc"
    assert entry.pnl == Decimal("10")


def test_polymarket_market_lookup_uses_condition_id():
    source = PolymarketSource(FakeClient([{"markets": [{"conditionId": "condition-1", "question": "Test"}]}]))
    market = source.get_market("condition-1")
    assert market is not None
    assert market.market_id == "condition-1"


def test_market_trade_pages_stay_in_memory_until_saved_as_one_file(tmp_path):
    pages = [
        {"data": [{"proxy_wallet": "0xabc", "transactionHash": "tx1", "conditionId": "c1", "timestamp": 1782752879, "side": "BUY", "outcome": "Yes", "size": 1, "price": 0.4}], "pagination": {"next_cursor": "more"}},
        {"data": [{"proxy_wallet": "0xdef", "transactionHash": "tx2", "conditionId": "c1", "timestamp": 1782752880, "side": "BUY", "outcome": "No", "size": 2, "price": 0.6}], "pagination": {}},
    ]
    source = PolymarketSource(FakeClient(pages), capture=RawCapture(tmp_path))
    raw_pages: list = []
    trades = list(source.list_market_trades("c1", raw_pages=raw_pages))
    assert [trade.wallet for trade in trades] == ["0xabc", "0xdef"]
    assert raw_pages == pages
    assert list(tmp_path.glob("*.json")) == []
    written = source.capture.save_pages("polymarket_trades_c1", raw_pages)
    assert written.name == "polymarket_trades_c1.json"
    assert json.loads(written.read_text(encoding="utf-8")) == pages
    assert list(tmp_path.glob("*.json")) == [written]


def test_wallet_trade_history_can_be_bounded_to_one_page():
    source = PolymarketSource(FakeClient([
        {"data": [{"type": "TRADE", "transactionHash": "tx1", "conditionId": "c1", "timestamp": 1782752879, "side": "BUY", "outcome": "Yes", "size": 1, "price": 0.4}], "pagination": {"next_cursor": "more"}},
        {"data": [{"type": "TRADE", "transactionHash": "tx2", "conditionId": "c2", "timestamp": 1782752879, "side": "BUY", "outcome": "Yes", "size": 1, "price": 0.5}], "pagination": {}},
    ]))
    trades = list(source.list_wallet_trades("0xabc", max_pages=1))
    assert [trade.trade_id for trade in trades] == ["tx1:0xabc::buy:1:0.4"]
