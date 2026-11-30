"""Match insider wallets to sealed local trades; fall back to title date parsing."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "analysis" / "insider-wallet-metrics.json"
OUT = ROOT / "analysis" / "insider-wallet-histograms.json"

WALLETS = {
    "0x31a56e9e690c621ed21de08cb559e9524cdb8ed9": "Burdensome-Mix",
    "0x0afc7ce56285bde1fbe3a75efaffdfc86d6530b2": "ricosuave666/Rundeep",
    "0xa4eb52229991c074bc560f825bf2776d77acd010": "nothingeverhappens911",
    "0x1fa1be3eab546e06e4290839bf4c1d7abfbf1fa9": "Bubblemaps-linked",
    "0xfe6eee00d36717359578ddb4d6e091d56bc9074e": "Skoobidoobnj",
    "0x6baf05d193692bb208d616709e27442c910a94c5": "SBet365",
    "0xefd06d1a6cc221b747890dce15f00bf05742bf24": "Fresh-Iran-0xEFD0",
}

MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

DATE_IN_TITLE = re.compile(
    r"\b(?P<month>January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(?P<day>\d{1,2})(?:,\s*(?P<year>20\d{2}))?\b",
    re.I,
)
DAY_ONLY = re.compile(
    r"\bon\s+(?P<month>January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(?P<day>\d{1,2})\b",
    re.I,
)


def parse_title_end(title: str | None, trade_ts: int | None) -> datetime | None:
    if not title:
        return None
    match = DATE_IN_TITLE.search(title) or DAY_ONLY.search(title)
    if not match:
        return None
    month = MONTHS[match.group("month").lower()]
    day = int(match.group("day"))
    year = match.groupdict().get("year")
    if year:
        year = int(year)
    elif trade_ts:
        year = datetime.fromtimestamp(trade_ts, tz=timezone.utc).year
    else:
        year = 2026
    try:
        return datetime(year, month, day, 23, 59, 59, tzinfo=timezone.utc)
    except ValueError:
        return None


def stats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    ordered = sorted(xs)
    return {
        "n": len(xs),
        "mean": round(statistics.mean(xs), 4),
        "std": round(statistics.pstdev(xs), 4),
        "median": round(statistics.median(xs), 4),
        "p10": round(ordered[max(0, int(0.1 * (len(ordered) - 1)))], 4),
        "p90": round(ordered[min(len(ordered) - 1, int(0.9 * (len(ordered) - 1)))], 4),
        "min": round(min(xs), 4),
        "max": round(max(xs), 4),
    }


def local_hits() -> dict[str, list[dict]]:
    found: dict[str, list[dict]] = defaultdict(list)
    data = ROOT / "data"
    for category in sorted(p.name for p in data.iterdir() if p.is_dir() and (p / "markets").is_dir()):
        for market_dir in (data / category / "markets").iterdir():
            db = market_dir / "market.sqlite"
            if not db.exists():
                continue
            try:
                con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            except sqlite3.Error:
                continue
            try:
                market = con.execute("SELECT resolution, resolved_at FROM markets LIMIT 1").fetchone()
                if not market or market[1] is None:
                    continue
                resolved_at = market[1]
                # trades schema may vary; try common shapes
                cols = {row[1] for row in con.execute("PRAGMA table_info(trades)")}
                if not {"wallet", "timestamp", "side", "price", "quantity"} <= cols and not {
                    "wallet",
                    "ts",
                    "side",
                    "price",
                    "quantity",
                } <= cols:
                    # inspect once
                    continue
                ts_col = "timestamp" if "timestamp" in cols else "ts"
                sql = f"""
                    SELECT lower(wallet), {ts_col}, side, price, quantity, outcome
                    FROM trades
                    WHERE lower(substr(wallet,1,42)) IN ({",".join("?" * len(WALLETS))})
                      AND lower(side)='buy'
                """
                for row in con.execute(sql, list(WALLETS)):
                    wallet, ts, side, price, qty, outcome = row
                    wallet = wallet[:42]
                    name = WALLETS.get(wallet)
                    if not name:
                        continue
                    price = float(price)
                    qty = float(qty)
                    found[name].append(
                        {
                            "source": "local",
                            "category": category,
                            "market_id": market_dir.name,
                            "dollars": price * qty,
                            "price": price,
                            "contrarian": -math.log(max(min(price, 0.999), 0.001)),
                            "hours_to_end": max(0.0, (datetime.fromisoformat(str(resolved_at).replace("Z", "+00:00")).timestamp() - float(ts)) / 3600.0)
                            if isinstance(resolved_at, str)
                            else max(0.0, (float(resolved_at) - float(ts)) / 3600.0),
                            "outcome": outcome,
                        }
                    )
            except Exception:
                continue
            finally:
                con.close()
    return found


def main() -> None:
    payload = json.loads(METRICS.read_text(encoding="utf-8"))
    api_trades = payload["trades"]

    # Prefer title-date hours when gamma failed.
    for row in api_trades:
        if row.get("hours_to_end") is not None:
            row["hours_source"] = "gamma"
            continue
        end = parse_title_end(row.get("title"), row.get("timestamp"))
        ts = row.get("timestamp")
        if end is not None and ts is not None:
            row["hours_to_end"] = (end.timestamp() - float(ts)) / 3600.0
            row["hours_source"] = "title_date"
            row["end"] = end.isoformat()
        else:
            row["hours_source"] = None

    local = local_hits()
    print("local matches:", {k: len(v) for k, v in local.items()}, flush=True)

    by_name: dict[str, list[dict]] = defaultdict(list)
    for row in api_trades:
        by_name[row["name"]].append(row)

    # Focus histograms on BUY trades; include only finite metrics.
    charts = {}
    summary = {}
    for name, rows in by_name.items():
        dollars = [r["dollars"] for r in rows if r.get("dollars") is not None]
        hours = [r["hours_to_end"] for r in rows if r.get("hours_to_end") is not None]
        # Drop absurd negatives (trade after parsed end)
        hours = [h for h in hours if h >= 0]
        contrarian = [r["contrarian"] for r in rows if r.get("contrarian") is not None]
        summary[name] = {
            "wallet": rows[0]["wallet"],
            "kind": rows[0]["kind"],
            "buys": len(rows),
            "local_buys": len(local.get(name, [])),
            "dollars": stats(dollars),
            "hours_to_end": stats(hours),
            "contrarian": stats(contrarian),
            "hours_coverage": round(len(hours) / max(1, len(rows)), 3),
        }
        charts[name] = {
            "dollars": dollars,
            "hours_to_end": hours,
            "contrarian": contrarian,
        }
        print(name, summary[name], flush=True)

    OUT.write_text(
        json.dumps(
            {
                "contrarian_definition": "longshotness = -ln(clip(entry_price, 0.001, 0.999))",
                "hours_definition": "hours from buy to market endDate parsed from title when Gamma closedTime missing; else Gamma",
                "summary": summary,
                "samples": charts,
                "local_overlap": {k: len(v) for k, v in local.items()},
            }
        ),
        encoding="utf-8",
    )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
