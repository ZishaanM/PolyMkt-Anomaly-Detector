"""Enrich insider buy trades with market end times; rewrite summary JSON."""

from __future__ import annotations

import json
import math
import statistics
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRADES_PATH = ROOT / "analysis" / "insider-wallet-trades.json"
OUT_PATH = ROOT / "analysis" / "insider-wallet-metrics.json"

WALLETS = [
    ("Burdensome-Mix", "0x31a56e9e690c621ed21de08cb559e9524cdb8ed9", "charged"),
    ("ricosuave666/Rundeep", "0x0afc7ce56285bde1fbe3a75efaffdfc86d6530b2", "charged-linked"),
    ("nothingeverhappens911", "0xa4eb52229991c074bc560f825bf2776d77acd010", "suspect-cluster"),
    ("Bubblemaps-linked", "0x1fa1be3eab546e06e4290839bf4c1d7abfbf1fa9", "suspect-cluster"),
    ("Skoobidoobnj", "0xfe6eee00d36717359578ddb4d6e091d56bc9074e", "suspect-cluster"),
    ("SBet365", "0x6baf05d193692bb208d616709e27442c910a94c5", "suspect-maduro"),
    ("Fresh-Iran-0xEFD0", "0xEFD06D1A6cC221b747890DCe15F00bf05742BF24", "suspect-fresh"),
]


def get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as handle:
        return json.load(handle)


def all_trades(wallet: str) -> list[dict]:
    rows: list[dict] = []
    cursor = None
    while True:
        url = f"https://data-api.polymarket.com/v2/trades?user={wallet}&limit=500&start=1"
        if cursor:
            url += f"&cursor={urllib.parse.quote(cursor)}"
        page = get_json(url)
        data = page.get("data") or []
        rows.extend(data)
        pag = page.get("pagination") or {}
        if not pag.get("has_more"):
            break
        cursor = pag.get("next_cursor")
        if not cursor or len(rows) > 5000:
            break
    return rows


def parse_ts(value) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    text = str(value).replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def market_end(condition_id: str | None, slug: str | None) -> datetime | None:
    urls = []
    if condition_id:
        urls.append(f"https://gamma-api.polymarket.com/markets?condition_ids={condition_id}")
    if slug:
        urls.append(f"https://gamma-api.polymarket.com/markets?slug={urllib.parse.quote(slug)}")
        urls.append(f"https://gamma-api.polymarket.com/markets/{urllib.parse.quote(slug)}")
    for url in urls:
        try:
            data = get_json(url)
        except Exception:
            continue
        row = None
        if isinstance(data, list) and data:
            row = data[0]
        elif isinstance(data, dict) and (data.get("slug") or data.get("conditionId") or data.get("endDate")):
            row = data
        if not row:
            continue
        for key in ("closedTime", "umaEndDate", "endDate", "end_date_iso", "updatedAt"):
            end = parse_ts(row.get(key))
            if end is not None:
                return end
        events = row.get("events") or []
        if events and isinstance(events[0], dict):
            for key in ("closedTime", "endDate", "startTime"):
                end = parse_ts(events[0].get(key))
                if end is not None and key != "startTime":
                    return end
    return None


def stats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    return {
        "n": len(xs),
        "mean": round(statistics.mean(xs), 4),
        "std": round(statistics.pstdev(xs), 4),
        "median": round(statistics.median(xs), 4),
        "p10": round(sorted(xs)[max(0, int(0.1 * (len(xs) - 1)))], 4),
        "p90": round(sorted(xs)[min(len(xs) - 1, int(0.9 * (len(xs) - 1)))], 4),
        "min": round(min(xs), 4),
        "max": round(max(xs), 4),
    }


def main() -> None:
    # Prefer reusing stored buys if present; otherwise refetch.
    buys: list[dict] = []
    condition_by_slug: dict[str, str] = {}
    for name, wallet, kind in WALLETS:
        trades = all_trades(wallet)
        wallet_buys = [t for t in trades if str(t.get("side", "")).upper() == "BUY"]
        print(f"{name}: trades={len(trades)} buys={len(wallet_buys)}", flush=True)
        for trade in wallet_buys:
            slug = trade.get("slug")
            if slug and trade.get("condition_id"):
                condition_by_slug[slug] = trade["condition_id"]
            buys.append({**trade, "_name": name, "_wallet": wallet, "_kind": kind})

    ends: dict[str, str | None] = {}
    keys = sorted({(t.get("condition_id"), t.get("slug")) for t in buys})
    print(f"resolving {len(keys)} markets", flush=True)
    for i, (condition_id, slug) in enumerate(keys):
        end = market_end(condition_id, slug)
        key = slug or condition_id
        ends[key] = end.isoformat() if end else None
        if i % 25 == 0:
            print(f"  {i}/{len(keys)} resolved_so_far={sum(1 for v in ends.values() if v)}", flush=True)

    enriched = []
    for trade in buys:
        price = float(trade.get("price") or 0.0)
        size = float(trade.get("size") or 0.0)
        dollars = size * price
        ts = parse_ts(trade.get("timestamp"))
        key = trade.get("slug") or trade.get("condition_id")
        end = parse_ts(ends.get(key))
        hours = ((end - ts).total_seconds() / 3600.0) if ts and end else None
        contrarian = -math.log(max(min(price, 0.999), 0.001)) if price > 0 else None
        enriched.append(
            {
                "name": trade["_name"],
                "wallet": trade["_wallet"],
                "kind": trade["_kind"],
                "dollars": dollars,
                "price": price,
                "hours_to_end": hours,
                "contrarian": contrarian,
                "title": trade.get("title"),
                "slug": trade.get("slug"),
                "timestamp": trade.get("timestamp"),
                "end": ends.get(key),
                "outcome": trade.get("outcome"),
            }
        )

    by_name: dict[str, list[dict]] = defaultdict(list)
    for row in enriched:
        by_name[row["name"]].append(row)

    summary = {}
    for name, rows in by_name.items():
        summary[name] = {
            "wallet": rows[0]["wallet"],
            "kind": rows[0]["kind"],
            "buys": len(rows),
            "dollars": stats([r["dollars"] for r in rows]),
            "hours_to_end": stats([r["hours_to_end"] for r in rows if r["hours_to_end"] is not None]),
            "contrarian": stats([r["contrarian"] for r in rows if r["contrarian"] is not None]),
            "hours_coverage": round(
                sum(r["hours_to_end"] is not None for r in rows) / max(1, len(rows)), 3
            ),
        }
        print(name, summary[name], flush=True)

    payload = {"summary": summary, "trades": enriched}
    OUT_PATH.write_text(json.dumps(payload), encoding="utf-8")
    TRADES_PATH.write_text(json.dumps(enriched), encoding="utf-8")
    print("wrote", OUT_PATH, "rows", len(enriched), flush=True)


if __name__ == "__main__":
    main()
