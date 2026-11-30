import sqlite3
from pathlib import Path

root = Path(r"C:\Users\zisha\PolyMkt-Anamoly-Detector\data\geopolitics")
completed = root / "completed.jsonl"
hits = []
if completed.exists():
    import json

    for line in completed.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        q = str(row.get("question") or row.get("title") or "").lower()
        if "maduro" in q or "venezuela" in q or "iran" in q and "strike" in q:
            hits.append((row.get("resolved_at") or row.get("market_id"), q[:80], row.get("market_id")))
print("completed hits", len(hits))
for item in hits[:20]:
    print(item)

# schema peek
markets = root / "markets"
dbs = list(markets.glob("*/market.sqlite"))[:2]
print("sqlite count", len(list(markets.glob("*/market.sqlite"))))
for db in dbs:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    print(db.parent.name, con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall())
    print(con.execute("PRAGMA table_info(trades)").fetchall()[:12])
    con.close()
