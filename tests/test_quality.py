from datetime import datetime, timezone
from decimal import Decimal

from market_lab.models import Market, Trade
from market_lab.quality import audit_data


def test_quality_report_flags_missing_market_and_bad_price():
    trades = [Trade("t1", "alice", "missing", datetime.now(timezone.utc), "buy", "yes", Decimal("1"), Decimal("1.2"))]
    report = audit_data(trades, {})
    assert report.total_trades == 1
    assert report.missing_markets == 1
    assert report.invalid_prices == 1
    assert not report.ok
