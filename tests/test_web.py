from datetime import datetime, timezone
from decimal import Decimal
import json

from market_lab.models import Market, Trade
from market_lab.storage import Repository
from market_lab.web import snapshot


def test_snapshot_contains_readable_dashboard_sections(tmp_path):
    database = tmp_path / "dashboard.sqlite3"
    repository = Repository(database)
    repository.upsert_markets([Market("m1", "Test", "yes", 1, datetime(2026, 1, 2, tzinfo=timezone.utc))])
    repository.insert_trades([Trade("t1", "alice", "m1", datetime(2026, 1, 1, tzinfo=timezone.utc), "buy", "yes", Decimal("1"), Decimal("0.40"))])
    repository.close()
    log = tmp_path / "trades.jsonl"
    log.write_text(json.dumps({"event": "NEW_TRADE", "wallet": "alice", "side": "buy", "outcome": "yes", "price": "0.40", "quantity": "1", "timestamp": "2026-01-01T00:00:00+00:00"}) + "\n", encoding="utf-8")
    data = snapshot(str(database), str(log))
    assert data["resolved_positions"] == 1
    assert data["trade_start"] == "2026-01-01T00:00:00+00:00"
    assert data["trade_end"] == "2026-01-01T00:00:00+00:00"
    assert data["resolved_markets"] == 1
    assert data["traders"][0]["wallet"] == "alice"
    assert data["traders"][0]["volume"] == 0.4
    assert data["events"][0]["event"] == "NEW_TRADE"
    assert set(data["paper"]) == {"count", "risked", "pnl", "return_on_risk"}
