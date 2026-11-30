"""Parent-event metadata for sealed markets.

Gamma lists every market with the event it belongs to (one election, one
city-day of temperature buckets, one "strike by date X" ladder). The sealed
SQLite files do not keep that link, and they are never rewritten. This module
reads the saved Gamma listing pages and keeps the link in a sidecar file,
``<database>/events/<category>.jsonl``, one line per market. Nothing inside a
category folder is created or changed.

The sidecar only grows. Listing pages reuse the same file names on every run,
so a later pull with a different date window overwrites them; entries already
in the sidecar are kept.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


EVENT_INDEX_FOLDER = "events"


def event_index_path(root: Path, category: str) -> Path:
    return Path(root) / EVENT_INDEX_FOLDER / f"{category}.jsonl"


@dataclass(frozen=True)
class EventInfo:
    market_id: str
    event_id: str
    event_slug: str
    event_title: str
    item_title: str
    mutually_exclusive: bool
    market_start: str | None
    scheduled_end: str | None


def event_info_from_row(row: dict[str, Any]) -> EventInfo | None:
    """Read the parent event from one Gamma market row. None when Gamma lists no event."""
    market_id = str(row.get("conditionId") or row.get("condition_id") or "").lower()
    events = row.get("events")
    if not market_id or not isinstance(events, list) or not events or not isinstance(events[0], dict):
        return None
    event = events[0]
    event_id = str(event.get("id") or "").strip()
    if not event_id:
        return None
    return EventInfo(
        market_id=market_id,
        event_id=event_id,
        event_slug=str(event.get("slug") or ""),
        event_title=str(event.get("title") or ""),
        item_title=str(row.get("groupItemTitle") or ""),
        mutually_exclusive=bool(event.get("enableNegRisk") or event.get("negRisk")),
        market_start=_text(row.get("startDate") or row.get("createdAt")),
        scheduled_end=_text(row.get("endDate")),
    )


def read_event_index(root: Path, category: str) -> dict[str, EventInfo]:
    path = event_index_path(root, category)
    index: dict[str, EventInfo] = {}
    if not path.exists():
        return index
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                info = EventInfo(**row)
            except (json.JSONDecodeError, TypeError):
                continue
            index[info.market_id] = info
    return index


def update_event_index(raw_directory: Path, root: Path, category: str) -> dict[str, int]:
    """Merge the saved Gamma listing pages for one category into its sidecar.

    Pages that cannot be read (for example one being written by a running
    fetch) are skipped and counted; a later call picks them up.
    """
    raw_directory = Path(raw_directory)
    path = event_index_path(root, category)
    index = read_event_index(root, category)
    known = len(index)
    pattern = re.compile(rf"polymarket_markets_{re.escape(category)}_\d{{6}}\.json", re.IGNORECASE)
    pages = unreadable = without_event = 0
    if raw_directory.is_dir():
        with os.scandir(raw_directory) as entries:
            names = sorted(entry.name for entry in entries if pattern.fullmatch(entry.name))
        for name in names:
            try:
                payload = json.loads((raw_directory / name).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                unreadable += 1
                continue
            rows = payload.get("markets") if isinstance(payload, dict) else payload
            if not isinstance(rows, list):
                unreadable += 1
                continue
            pages += 1
            for row in rows:
                if not isinstance(row, dict):
                    continue
                info = event_info_from_row(row)
                if info is None:
                    without_event += 1
                    continue
                index[info.market_id] = info
    if index and (len(index) != known or not path.exists()):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for market_id in sorted(index):
                handle.write(json.dumps(asdict(index[market_id]), sort_keys=True) + "\n")
        os.replace(temporary, path)
    return {
        "pages_read": pages,
        "pages_unreadable": unreadable,
        "markets_indexed": len(index),
        "markets_added": len(index) - known,
        "rows_without_event": without_event,
    }


def _text(value: Any) -> str | None:
    text = str(value).strip() if value is not None else ""
    return text or None
