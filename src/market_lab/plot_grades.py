"""Save scatter plots of the top saved trader grades.

Reads data/shadow/trader_grades.sqlite3. Does not rescan market files.
Score is the horizontal axis. Each other numeric column is the vertical axis.
Writes one PNG per column under data/shadow/plots/.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

SOURCE = Path("data/shadow/trader_grades.sqlite3")
OUTPUT = Path("data/shadow/plots")

GRADE_COLORS = {
    "A": "#9a3412",
    "A-": "#c2410c",
    "B+": "#ea580c",
    "B": "#fdba74",
    "B-": "#fed7aa",
    "C+": "#a8a29e",
}

# filename, axis title, column, log vertical axis
METRICS = (
    ("fills", "Fills", "fills", True),
    ("profit", "Held-to-resolution profit (USDC)", "profit_usd", True),
    ("return", "Profit ÷ dollars traded", "return_on_volume", True),
    ("volume", "Dollars traded", "volume_usd", True),
    ("avg_fill", "Dollars per fill", "avg_fill_usd", True),
    ("positions", "Positions held to resolution", "positions", False),
    ("markets", "Markets held to resolution", "markets_held", False),
    ("win_rate", "Win rate", "win_rate", False),
    ("last_trade", "Latest fill", "last_trade", False),
)


def load_top(limit: int = 100) -> list[dict]:
    connection = sqlite3.connect(SOURCE)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """SELECT CASE WHEN user_name != '' THEN user_name ELSE substr(wallet, 1, 10) END AS name,
                      grade, score, fills, volume_usd, avg_fill_usd, positions, markets_held,
                      win_rate, profit_usd, return_on_volume, last_trade
               FROM trader_grades
               ORDER BY score DESC, fills DESC
               LIMIT ?""",
            (limit,),
        ).fetchall()
    finally:
        connection.close()
    loaded = []
    for row in rows:
        item = dict(row)
        if item["last_trade"]:
            item["last_trade"] = datetime.fromisoformat(item["last_trade"])
        loaded.append(item)
    return loaded


def _scatter(rows: list[dict], column: str, ylabel: str, log_y: bool, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    seen: set[str] = set()
    for row in rows:
        value = row[column]
        if value is None or (log_y and value <= 0):
            continue
        grade = row["grade"]
        axis.scatter(
            row["score"],
            value,
            s=36,
            color=GRADE_COLORS.get(grade, "#78716c"),
            alpha=0.9,
            zorder=2,
            label=grade if grade not in seen else None,
        )
        seen.add(grade)
    axis.set_xlabel("Score")
    axis.set_ylabel(ylabel)
    axis.set_xlim(72, 94)
    if log_y:
        axis.set_yscale("log")
    if column == "last_trade":
        axis.yaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axis.axvline(78, color="#a3a3a3", linewidth=0.8, linestyle="--", zorder=1)
    axis.axvline(88, color="#d6d3d1", linewidth=0.8, linestyle="--", zorder=1)
    axis.grid(True, which="both", linewidth=0.4, alpha=0.4)
    axis.legend(title="Grade", frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def main() -> None:
    rows = load_top(100)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, label, column, log_y in METRICS:
        path = OUTPUT / f"{name}_vs_score.png"
        _scatter(rows, column, label, log_y, path)
        print(path.resolve())


if __name__ == "__main__":
    main()
