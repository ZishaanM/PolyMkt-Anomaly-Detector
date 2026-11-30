import sqlite3
from pathlib import Path

root = Path(r"C:\Users\zisha\PolyMkt-Anamoly-Detector\data\geopolitics\markets")
for db in list(root.glob("*/market.sqlite"))[:3]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    print(db.parent.name)
    print(con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall())
    for table in ("trades", "fills", "executions"):
        try:
            print(table, con.execute(f"PRAGMA table_info({table})").fetchall())
        except Exception as error:
            print(table, error)
    con.close()
