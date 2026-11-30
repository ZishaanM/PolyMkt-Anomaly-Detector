"""Check whether Jan 2026 Maduro/Venezuela markets are sealed as sqlite3 files."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEO = ROOT / "data" / "geopolitics"
COMPLETED = GEO / "completed.jsonl"
MARKETS = GEO / "markets"

KEYWORDS = ("maduro", "venezuela")


def main() -> None:
    sealed = {path.stem.lower() for path in MARKETS.glob("*.sqlite3")}
    rows = []
    with COMPLETED.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            question = str(row.get("question") or row.get("title") or "").lower()
            if not any(word in question for word in KEYWORDS):
                continue
            market_id = str(row.get("market_id") or "").lower()
            resolved = str(row.get("resolved_at") or "")
            rows.append(
                {
                    "market_id": market_id,
                    "resolved_at": resolved,
                    "question": question[:100],
                    "sealed": market_id in sealed,
                }
            )
    jan = [row for row in rows if row["resolved_at"].startswith("2026-01")]
    print(f"maduro/venezuela listed={len(rows)} sealed={sum(r['sealed'] for r in rows)}")
    print(f"2026-01 listed={len(jan)} sealed={sum(r['sealed'] for r in jan)}")
    missing = [row for row in jan if not row["sealed"]]
    print(f"2026-01 missing sqlite3={len(missing)}")
    for row in missing[:20]:
        print("MISSING", row["resolved_at"], row["question"], row["market_id"][:18])
    present = [row for row in jan if row["sealed"]]
    for row in present[:10]:
        print("OK", row["resolved_at"], row["question"])


if __name__ == "__main__":
    main()
