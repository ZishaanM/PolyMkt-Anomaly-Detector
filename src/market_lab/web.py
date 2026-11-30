from __future__ import annotations

import json
from collections import defaultdict
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .accounting import held_to_resolution
from .analytics import rank_traders
from .storage import Repository


HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Prediction Market Lab</title>
<style>
:root{--ink:#17221d;--muted:#66736b;--paper:#f5f1e8;--panel:#fffdf8;--line:#d8d8ca;--green:#236b4d;--coral:#c65c42;--yellow:#e9c46a}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 Georgia,serif}main{max-width:1180px;margin:auto;padding:34px 22px 60px}header{display:flex;justify-content:space-between;gap:24px;align-items:end;border-bottom:2px solid var(--ink);padding-bottom:22px;margin-bottom:28px}h1,h2,p{margin:0}h1{font-size:clamp(2rem,5vw,4.2rem);line-height:.95;letter-spacing:-.04em;max-width:600px}h2{font-size:1.35rem;margin-bottom:14px}.eyebrow{font:700 12px/1.2 Arial,sans-serif;letter-spacing:.13em;text-transform:uppercase;color:var(--green);margin-bottom:10px}.lede{max-width:510px;color:var(--muted);font-size:1.05rem}.actions{display:flex;gap:10px;flex-wrap:wrap}button{border:1px solid var(--ink);background:var(--ink);color:white;padding:10px 15px;border-radius:4px;font:700 13px Arial,sans-serif;cursor:pointer}button.secondary{background:transparent;color:var(--ink)}.status{margin:18px 0;color:var(--muted);font:12px Arial,sans-serif}.grid{display:grid;grid-template-columns:1.5fr 1fr;gap:22px}.panel{background:var(--panel);border:1px solid var(--line);padding:20px;box-shadow:4px 4px 0 rgba(23,34,29,.08)}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:1px;background:var(--line);border:1px solid var(--line);margin-bottom:22px}.stat{background:var(--panel);padding:16px}.stat strong{display:block;font:700 1.6rem Arial,sans-serif}.stat span{color:var(--muted);font:12px Arial,sans-serif}.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;font-family:Arial,sans-serif;font-size:13px}th{text-align:left;color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.06em}th,td{padding:11px 8px;border-bottom:1px solid var(--line);white-space:nowrap}td:first-child{font-weight:700}.wallet{max-width:180px;overflow:hidden;text-overflow:ellipsis}.positive{color:var(--green);font-weight:700}.negative{color:var(--coral);font-weight:700}.feed{display:grid;gap:10px}.event{border-left:4px solid var(--yellow);padding:9px 12px;background:#fffaf0;font:12px Arial,sans-serif}.event b{display:block;color:var(--ink);margin-bottom:3px}.empty{color:var(--muted);padding:14px 0}.note{color:var(--muted);font-size:.9rem;margin-top:10px}@media(max-width:800px){header{display:block}.actions{margin-top:18px}.grid{grid-template-columns:1fr}.stats{grid-template-columns:1fr 1fr}.stat:last-child{grid-column:span 2}}
</style></head>
<body><main>
<header><div><div class="eyebrow">Analysis only · no orders</div><h1>Prediction Market Lab</h1></div><div><p class="lede">A calm view of trader performance, observed activity, and paper results.</p><div class="actions"><button id="refresh">Refresh data</button><button class="secondary" id="demo">Load demo</button></div></div></header>
<div class="status" id="status">Loading local research database...</div>
<section class="panel" style="margin-bottom:22px"><h2>What this report covers</h2><p id="coverage" class="note">Loading data coverage...</p></section>
<section class="stats"><div class="stat"><strong id="traders">—</strong><span>ranked traders</span></div><div class="stat"><strong id="positions">—</strong><span>resolved positions</span></div><div class="stat"><strong id="pnl">—</strong><span>paper P/L</span></div></section>
<div class="grid"><section class="panel"><h2>Resolved-performance leaderboard</h2><div class="table-wrap"><table><thead><tr><th>Rank</th><th>Wallet</th><th>Positions</th><th>Correct</th><th>ROI</th><th>Volume</th><th>Profit / volume</th></tr></thead><tbody id="leaderboard"></tbody></table></div><p class="note">Each row counts shares still held when the market resolved. Buys sold before resolution stay in the trade log and are left out of this table. Volume is context, not proof of skill.</p></section>
<section class="panel"><h2>Recent observed trades</h2><div class="feed" id="events"></div><p class="note">These are recorded public events. A paper purchase is not a real order.</p></section></div>
<section class="panel" style="margin-top:22px"><h2>Paper portfolio</h2><div class="stats" style="margin:0"><div class="stat"><strong id="paperCount">—</strong><span>simulated purchases</span></div><div class="stat"><strong id="risked">—</strong><span>amount risked</span></div><div class="stat"><strong id="returnRisk">—</strong><span>return per dollar risked</span></div></div></section>
</main><script>
const money=x=>new Intl.NumberFormat('en-US',{style:'currency',currency:'USD',maximumFractionDigits:2}).format(Number(x||0));
const pct=x=>`${(Number(x||0)*100).toFixed(1)}%`;
const short=x=>x?`${x.slice(0,8)}...${x.slice(-6)}`:'—';
async function load(){const r=await fetch('/api/snapshot');if(!r.ok)throw Error(await r.text());const d=await r.json();
 document.querySelector('#status').textContent=`Dashboard refreshed ${new Date().toLocaleString()} · Database: ${d.database}`;
 document.querySelector('#coverage').innerHTML=`This page reads the entire local database, not only changes since the last refresh. Imported trades span <b>${d.trade_start||'unknown'}</b> through <b>${d.trade_end||'unknown'}</b>; the newest imported trade is <b>${d.trade_end||'unknown'}</b>. ${d.resolved_markets} of ${d.market_count} imported markets have an official resolution. Resolved-performance rows use only those official outcomes. Nothing in this table is simulated.`;
 document.querySelector('#traders').textContent=d.traders.length;document.querySelector('#positions').textContent=d.resolved_positions;document.querySelector('#pnl').textContent=money(d.paper.pnl);
 document.querySelector('#paperCount').textContent=d.paper.count;document.querySelector('#risked').textContent=money(d.paper.risked);document.querySelector('#returnRisk').textContent=pct(d.paper.return_on_risk);
 document.querySelector('#leaderboard').innerHTML=d.traders.length?d.traders.map((t,i)=>`<tr><td>${i+1}</td><td class="wallet" title="${t.wallet}">${t.user_name || short(t.wallet)}</td><td>${t.positions}</td><td>${pct(t.win_rate)}</td><td class="${t.roi>=0?'positive':'negative'}">${pct(t.roi)}</td><td>${money(t.volume)}</td><td class="${t.profit_per_volume>=0?'positive':'negative'}">${pct(t.profit_per_volume)}</td></tr>`).join(''):`<tr><td colspan="7" class="empty">No resolved-performance data yet.<br>Imported markets: ${d.market_count}; officially resolved: ${d.resolved_markets}. Run the real-data import again after the adapter update.</td></tr>`;
 document.querySelector('#events').innerHTML=d.events.length?d.events.map(e=>`<div class="event"><b>${e.wallet} · ${e.side.toUpperCase()} ${e.outcome.toUpperCase()}</b>${money(e.price)} per contract · ${e.quantity} contracts<br>${new Date(e.timestamp).toLocaleString()}</div>`).join(''):'<div class="empty">No notification log found yet.</div>';
}
document.querySelector('#refresh').onclick=()=>load().catch(e=>document.querySelector('#status').textContent=e.message);
document.querySelector('#demo').onclick=()=>{document.querySelector('#status').textContent='The dashboard reads the configured SQLite database. Run: python -m market_lab ingest data/demo_trades.csv data/demo_markets.csv --database research.sqlite3';};load().catch(e=>document.querySelector('#status').textContent=e.message);
</script></body></html>"""


def snapshot(database: str, log_path: str) -> dict:
    repository = Repository(database)
    markets = repository.load_markets()
    trades = repository.load_trades()
    positions = held_to_resolution(trades, markets)
    metrics = rank_traders(positions)
    names = repository.load_wallet_names()
    paper_trades = repository.load_paper_trades()
    repository.close()
    volumes: dict[str, Decimal] = defaultdict(Decimal)
    for trade in trades:
        volumes[trade.wallet] += trade.quantity * trade.price
    traders = []
    for metric in metrics:
        volume = volumes[metric.wallet]
        traders.append({"wallet": metric.wallet, "user_name": names.get(metric.wallet) or "", "positions": metric.resolved_positions, "win_rate": float(metric.win_rate), "roi": float(metric.return_on_capital), "volume": float(volume), "profit_per_volume": float(metric.net_profit / volume if volume else Decimal("0"))})
    events = []
    path = Path(log_path)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines()[-20:]:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    risked = sum((trade.risked for trade in paper_trades), Decimal("0"))
    pnl = sum((trade.pnl for trade in paper_trades if trade.status == "SETTLED"), Decimal("0"))
    timestamps = sorted(trade.timestamp for trade in trades)
    return {"database": database, "resolved_positions": len(positions), "market_count": len(markets), "resolved_markets": sum(market.resolution is not None for market in markets.values()), "trade_start": timestamps[0].isoformat() if timestamps else None, "trade_end": timestamps[-1].isoformat() if timestamps else None, "traders": traders, "events": list(reversed(events)), "paper": {"count": len(paper_trades), "risked": float(risked), "pnl": float(pnl), "return_on_risk": float(pnl / risked if risked else Decimal("0"))}}


def serve(database: str, log_path: str, host: str = "127.0.0.1", port: int = 8765) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                body = HTML.encode("utf-8")
                content_type = "text/html; charset=utf-8"
            elif path == "/api/snapshot":
                body = json.dumps(snapshot(database, log_path)).encode("utf-8")
                content_type = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    print(f"Dashboard: http://{host}:{port}")
    print("Press Ctrl+C to stop. This dashboard only reads local research data.")
    ThreadingHTTPServer((host, port), Handler).serve_forever()