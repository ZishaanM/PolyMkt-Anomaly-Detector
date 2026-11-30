import json
from datetime import datetime, timezone
from types import SimpleNamespace

from market_lab.cli import _claim_market, _fetch_one_category
from market_lab.events import read_event_index


def test_claim_is_exclusive_and_skips_a_sealed_market(tmp_path):
    final = tmp_path / "markets" / "0xabc.sqlite3"
    first = _claim_market(final)
    second = _claim_market(final)
    assert first is not None and first.exists()
    assert second is None
    first.unlink()
    final.parent.mkdir(parents=True, exist_ok=True)
    final.write_text("", encoding="utf-8")
    assert _claim_market(final) is None


def test_listing_a_category_records_parent_events_without_touching_its_folder(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    root = tmp_path / "data"

    def list_resolved_markets(name, start, end):
        page = {"markets": [{"conditionId": "0xAB", "events": [{"id": "7", "title": "Race"}]}]}
        (raw / f"polymarket_markets_{name}_000000.json").write_text(json.dumps(page), encoding="utf-8")
        (raw / f"polymarket_markets_{name}_000001.json").write_text("{ half written", encoding="utf-8")
        return iter(())

    source = SimpleNamespace(
        get_tag=lambda name: {"id": 1},
        list_resolved_markets=list_resolved_markets,
        capture=SimpleNamespace(directory=raw),
    )
    moment = datetime(2026, 1, 1, tzinfo=timezone.utc)
    _fetch_one_category(source, root, "crypto", moment, moment, None, 4)
    assert read_event_index(root, "crypto")["0xab"].event_id == "7"
    assert not (root / "crypto").exists()

    # A capture folder that cannot be read never stops the download pass.
    source.capture = SimpleNamespace(directory=None)
    _fetch_one_category(source, root, "crypto", moment, moment, None, 4)

