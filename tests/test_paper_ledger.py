from datetime import datetime, timezone
from decimal import Decimal

from market_lab.models import Market, Trade
from market_lab.paper import create_paper_ledger_trade, settle_paper_trade
from market_lab.storage import Repository


def test_paper_purchase_settles_and_reports_return_on_risk():
    source = Trade("source-1", "alice", "m1", datetime(2026, 1, 1, tzinfo=timezone.utc), "buy", "yes", Decimal("1"), Decimal("0.40"))
    paper = create_paper_ledger_trade(source, Decimal("0.50"), Decimal("25"))
    settled = settle_paper_trade(paper, 1)
    assert paper.quantity == Decimal("50")
    assert settled.pnl == Decimal("25")
    assert settled.status == "SETTLED"


def test_paper_purchase_is_idempotent(tmp_path):
    repository = Repository(tmp_path / "paper.sqlite3")
    repository.upsert_markets([Market("m1", "Test", "yes", 1, datetime(2026, 1, 2, tzinfo=timezone.utc))])
    source = Trade("source-1", "alice", "m1", datetime(2026, 1, 1, tzinfo=timezone.utc), "buy", "yes", Decimal("1"), Decimal("0.40"))
    paper = create_paper_ledger_trade(source, Decimal("0.40"), Decimal("10"))
    assert repository.insert_paper_trade(paper)
    assert not repository.insert_paper_trade(paper)
    assert len(repository.load_paper_trades()) == 1
    repository.close()
