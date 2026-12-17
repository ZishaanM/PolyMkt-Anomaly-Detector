from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from itertools import islice
from pathlib import Path
import re

from .accounting import held_to_resolution
from .analytics import rank_traders
from .evaluation import evaluate_holdout
from .io import load_markets, load_trades
from .paper import create_paper_ledger_trade, settle_paper_trade, simulate_delayed_copy
from .quality import audit_data
from .sources import JsonClient, PolymarketSource, RawCapture
from .storage import Repository
from .present import serve_presentation
from .web import serve


def analyze(trades_path: str, markets_path: str) -> None:
    markets = load_markets(markets_path)
    trades = load_trades(trades_path)
    positions = held_to_resolution(trades, markets)
    names = {trade.wallet: trade.user_name for trade in trades if trade.user_name}
    print("PREDICTION MARKET LAB - DEMO ANALYSIS")
    print("======================================")
    print(f"Resolved positions analyzed: {len(positions)}")
    print("Only shares still held when the market resolved are counted.\n")
    print("TRADER RANKING")
    print("--------------")
    for rank, metric in enumerate(rank_traders(positions), 1):
        print(f"{rank}. {names.get(metric.wallet) or metric.wallet}")
        print(f"   Resolved positions: {metric.resolved_positions}")
        print(f"   Correct outcomes:   {metric.win_rate:.1%}")
        print(f"   Net profit:         ${metric.net_profit:.2f}")
        print(f"   Return on capital:  {metric.return_on_capital:.1%}")
        print(f"   Average market edge: {metric.average_edge:+.3f}")
        print(f"   Confidence-adjusted win rate: {metric.conservative_win_rate:.1%}")
        print()
    copies = simulate_delayed_copy(trades)
    print(f"Paper-copy examples generated: {len(copies)}")
    print("These are simulated records only. No orders were sent.\n")


def ingest(trades_path: str, markets_path: str, database_path: str) -> None:
    markets = load_markets(markets_path)
    trades = load_trades(trades_path)
    repository = Repository(database_path)
    repository.upsert_markets(markets.values())
    inserted = repository.insert_trades(trades)
    repository.close()
    print(f"Markets stored: {len(markets)}")
    print(f"New trades stored: {inserted}")


def holdout(database_path: str, cutoff: str) -> None:
    repository = Repository(database_path)
    trades = repository.load_trades()
    markets = repository.load_markets()
    repository.close()
    result = evaluate_holdout(trades, markets, datetime.fromisoformat(cutoff))
    print(f"Training cutoff: {result.cutoff.isoformat()}")
    print(f"Eligible wallets: {', '.join(result.eligible_wallets) or 'none'}")
    print(f"Holdout positions: {len(result.test_positions)}")
    print(f"Holdout profit: {result.test_profit:.4f}")
    print(f"Holdout return on capital: {result.test_return_on_capital:.2%}")


def fetch_polymarket(wallets: str, database_path: str, raw_directory: str, pages_per_wallet: int = 1, max_markets: int = 100) -> None:
    source = PolymarketSource(capture=RawCapture(raw_directory), pause_seconds=0.1)
    wallet_list = _parse_wallets(wallets)
    trades = []
    for index, wallet in enumerate(wallet_list, 1):
        print(f"Fetching wallet {index}/{len(wallet_list)}: {wallet}", flush=True)
        try:
            wallet_trades = list(source.list_wallet_trades(wallet, max_pages=pages_per_wallet))
            trades.extend(wallet_trades)
            print(f"  Retrieved {len(wallet_trades)} trades.", flush=True)
        except RuntimeError as error:
            print(f"  Skipped temporarily unavailable wallet: {error}", flush=True)
    market_ids = sorted({trade.market_id for trade in trades})
    slugs = {trade.market_id: trade.market_slug for trade in trades}
    markets = []
    for market_id in market_ids[:max_markets]:
        try:
            if market := source.get_market(market_id, slugs.get(market_id)):
                markets.append(market)
        except RuntimeError as error:
            print(f"  Skipped market metadata {market_id}: {error}", flush=True)
    repository = Repository(database_path)
    repository.upsert_markets(markets)
    inserted = repository.insert_trades(trades)
    repository.close()
    print(f"Markets fetched: {len(markets)}")
    print(f"Trades fetched: {len(trades)}")
    print(f"New trades stored: {inserted}")


def run_all(top_wallets: int, database_path: str, raw_directory: str, risk_budget: str, slippage: str, pages_per_wallet: int, max_markets: int) -> None:
    """Run discovery, ingestion, audit, ranking, and paper accounting once."""
    source = PolymarketSource(capture=RawCapture(raw_directory), pause_seconds=0.1)
    entries = list(islice(source.list_leaderboard(time_period="month", limit=min(top_wallets, 100)), top_wallets))
    if not entries:
        raise RuntimeError("The public leaderboard returned no wallets.")
    wallets = [entry.wallet for entry in entries]
    wallet_text = ",".join(wallets)
    print(f"Selected {len(wallets)} wallets from the monthly public leaderboard.")
    for entry in entries:
        print(f"  #{entry.rank}: {entry.wallet} (monthly PnL ${entry.pnl:,.2f})")
    print()
    fetch_polymarket(wallet_text, database_path, raw_directory, pages_per_wallet, max_markets)
    quality(database_path)
    print()
    leaderboard(database_path, minimum_positions=1)
    print()
    paper_copy_from_database(database_path, wallets, risk_budget, slippage)
    paper_report(database_path)


def paper_copy_from_database(database_path: str, wallets: list[str], risk_budget: str, slippage: str) -> None:
    repository = Repository(database_path)
    created = 0
    displayed = 0
    selected = set(wallets)
    for trade in repository.load_trades():
        if trade.wallet not in selected or trade.side != "buy":
            continue
        simulated_price = max(Decimal("0"), min(Decimal("1"), trade.price + Decimal(slippage)))
        if repository.insert_paper_trade(create_paper_ledger_trade(trade, simulated_price, Decimal(risk_budget))):
            created += 1
            if displayed < 20:
                print(f"PAPER PURCHASE: {trade.wallet} | {trade.outcome.upper()} | market {trade.market_id} | risk ${Decimal(risk_budget):.2f} | price ${simulated_price:.2f}")
                displayed += 1
    repository.close()
    if created > displayed:
        print(f"... {created - displayed} additional paper purchases recorded without printing each line.")
    print(f"Paper purchases recorded this run: {created}")


def _parse_wallets(wallets: str) -> list[str]:
    values = [item.strip() for item in wallets.split(",") if item.strip()]
    invalid = [wallet for wallet in values if not re.fullmatch(r"0x[a-fA-F0-9]{40}", wallet)]
    if invalid:
        raise ValueError(f"Invalid wallet address(es): {', '.join(invalid)}. Use 40 hexadecimal characters after 0x.")
    return values


def _market_file(root: Path, category: str, market_id: str) -> Path:
    return root / category / "markets" / f"{market_id.lower()}.sqlite3"


def _partial_file(final: Path) -> Path:
    return final.with_name(final.name + ".partial")


def _failure_counts(path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not path.exists():
        return counts
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        market_id = str(row.get("market_id") or "")
        if market_id:
            counts[market_id] = counts.get(market_id, 0) + 1
    return counts


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _claim_market(final: Path) -> Path | None:
    """Create the partial file exclusively. None means the market is taken or already sealed."""
    if final.exists():
        return None
    partial = _partial_file(final)
    partial.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(partial, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    os.close(descriptor)
    return partial


def _seal_market(partial: Path, final: Path, market, trades: list, positions: list) -> bool:
    repository = Repository(partial)
    try:
        repository.connection.execute("PRAGMA synchronous=FULL")
        repository.upsert_markets([market])
        repository.insert_trades(trades)
        repository.replace_resolution_positions(market.market_id, positions)
        repository.connection.commit()
    except Exception:
        repository.close()
        raise
    repository.close()
    try:
        os.rename(partial, final)
    except FileExistsError:
        partial.unlink(missing_ok=True)
        return False
    return True


def _clear_partials_once(root: Path, categories: list[str]) -> None:
    for name in categories:
        if name.lower() == "weather":
            continue
        for partial in (root / name).glob("markets/*.partial"):
            partial.unlink()


class _RateGovernor:
    """Drop from the starting pool to 4 workers when recent responses are mostly 429s."""

    def __init__(self, workers: int) -> None:
        self._lock = threading.Lock()
        self._events: list[tuple[float, bool]] = []
        self.retire = 0
        self.workers = workers
        self._dropped = False

    def note(self, status: int) -> None:
        now = time.monotonic()
        with self._lock:
            self._events.append((now, status == 429))
            cutoff = now - 60
            self._events = [item for item in self._events if item[0] >= cutoff]
            if self._dropped or self.workers <= 4 or len(self._events) < 30:
                return
            limited = sum(1 for _, was_limited in self._events if was_limited)
            if limited / len(self._events) < 0.5:
                return
            self._dropped = True
            self.retire += self.workers - 4
            self.workers = 4
            print("HTTP 429 responses are taking over. Dropping to 4 workers.", flush=True)

    def retire_this_worker(self) -> bool:
        with self._lock:
            if self.retire <= 0:
                return False
            self.retire -= 1
            return True


def _format_hours(markets: int, per_minute: float) -> str:
    hours = markets / per_minute / 60 if per_minute else 0
    return f"{hours:.1f} hours"


def fetch_category(
    category: str,
    months: int,
    database_path: str,
    raw_directory: str,
    max_markets: int | None,
    resolved_after: str | None = None,
    resolved_before: str | None = None,
    workers: int = 6,
) -> None:
    """Save one category at a time. Several workers may download inside the current category."""
    requested = [item.strip() for item in category.split(",") if item.strip()]
    if any(item.lower() == "weather" for item in requested):
        print("Skipping weather. Sealed weather markets stay sealed.", flush=True)
    categories = [item for item in requested if item.lower() != "weather"]
    root = Path(database_path)
    worker_count = min(8, max(4, workers))
    client = JsonClient()
    source = PolymarketSource(client=client, capture=RawCapture(raw_directory), pause_seconds=0.1)
    if resolved_after and resolved_before:
        start = datetime.fromisoformat(resolved_after)
        end = datetime.fromisoformat(resolved_before)
    else:
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=months * 30)
    print(f"Sampling {', '.join(categories)} resolved from {start.isoformat()} through {end.isoformat()}.", flush=True)
    print(f"{worker_count} workers download inside one category. Pages inside one market stay sequential.", flush=True)
    _clear_partials_once(root, categories)
    for name in categories:
        _fetch_one_category(source, root, name, start, end, max_markets, worker_count)


def _fetch_one_category(source: PolymarketSource, root: Path, name: str, start: datetime, end: datetime, max_markets: int | None, workers: int) -> None:
    try:
        source.get_tag(name)
    except RuntimeError as error:
        message = str(error)
        if "(404)" in message or message.startswith("No public tag"):
            print(f"{name}: not a Gamma tag. {message}", flush=True)
            _append_jsonl(root / "missing-tags.jsonl", {"category": name, "error": message, "at": datetime.now(timezone.utc).isoformat()})
            return
        raise
    print(f"Category: {name}. Listing resolved markets in the weather window.", flush=True)
    markets: list = []
    seen: set[str] = set()
    for market in source.list_resolved_markets(name, start, end):
        market_id = market.market_id.lower()
        if market_id in seen:
            continue
        seen.add(market_id)
        markets.append(market)
    if source.capture is not None:
        # The listing pages just saved name each market's parent event. Record that link under
        # <database>/events now, because the next listing reuses the same page file names.
        try:
            from .events import update_event_index

            update_event_index(source.capture.directory, root, name)
        except Exception as error:
            print(f"{name}: event index not updated ({error}). The download continues.", flush=True)
    sealed = sum(1 for market in markets if _market_file(root, name, market.market_id).exists())
    print(
        f"{name}: Gamma has {len(markets)} resolved markets in the window, {sealed} already sealed. "
        f"About {_format_hours(len(markets), 45)} at 45 markets/minute, "
        f"or {_format_hours(len(markets), 45 * workers)} if {workers} workers each hold that pace. "
        f"{workers} workers is a ceiling.",
        flush=True,
    )
    failures = _failure_counts(root / name / "failed.jsonl")
    pending = []
    for market in markets:
        if _market_file(root, name, market.market_id).exists():
            continue
        if failures.get(market.market_id.lower(), 0) >= 3:
            continue
        pending.append(market)
        if max_markets is not None and len(pending) >= max_markets:
            break
    if not pending:
        print(f"{name}: nothing left to download.", flush=True)
        return
    governor = _RateGovernor(workers)
    source.client.on_response = governor.note
    work: queue.Queue = queue.Queue(maxsize=workers * 4)
    log_lock = threading.Lock()

    def worker() -> None:
        while True:
            market = work.get()
            try:
                if market is None:
                    return
                try:
                    _download_market(source, root, name, market, log_lock)
                except Exception as error:
                    print(f"  Worker error, sealed markets stay sealed: {error}", flush=True)
                if governor.retire_this_worker():
                    return
            finally:
                work.task_done()

    threads = [threading.Thread(target=worker, name=f"{name}-{index}", daemon=True) for index in range(workers)]
    for thread in threads:
        thread.start()
    try:
        for market in pending:
            work.put(market)
        for _ in threads:
            work.put(None)
        for thread in threads:
            thread.join()
    finally:
        source.client.on_response = None
    print(f"{name}: download pass finished. Sealed files were not reopened.", flush=True)


def _download_market(source: PolymarketSource, root: Path, category: str, market, log_lock: threading.Lock) -> None:
    final = _market_file(root, category, market.market_id)
    partial = _claim_market(final)
    if partial is None:
        return
    print(f"{category}: {market.question}", flush=True)
    try:
        raw_pages: list = []
        trades = list(source.list_market_trades(market.market_id, raw_pages=raw_pages))
        skipped: list[tuple[str, str, str]] = []
        positions = held_to_resolution(trades, {market.market_id: market}, skipped)
        if not _seal_market(partial, final, market, trades, positions):
            return
        if source.capture is not None and raw_pages:
            try:
                source.capture.save_pages(f"polymarket_trades_{market.market_id.lower()}", raw_pages)
            except OSError as error:
                print(f"  Sealed, but the raw pages were not written: {error}", flush=True)
    except (RuntimeError, ValueError, OSError) as error:
        partial.unlink(missing_ok=True)
        with log_lock:
            _append_jsonl(
                root / category / "failed.jsonl",
                {"market_id": market.market_id.lower(), "question": market.question, "error": str(error), "at": datetime.now(timezone.utc).isoformat()},
            )
        print(f"  Failed, sealed markets stay sealed: {error}", flush=True)
        return
    with log_lock:
        try:
            _append_jsonl(
                root / category / "completed.jsonl",
                {
                    "market_id": market.market_id.lower(),
                    "question": market.question,
                    "resolved_at": market.resolved_at.isoformat() if market.resolved_at else None,
                    "trades": len(trades),
                    "positions": len(positions),
                    "unscored_wallets": len({item[0] for item in skipped}),
                    "at": datetime.now(timezone.utc).isoformat(),
                },
            )
        except OSError as error:
            print(f"  Sealed, but the completion log was not written: {error}", flush=True)
            return
    print(f"  Saved {len(trades)} fills, {len(positions)} held positions, {len({item[0] for item in skipped})} unscored wallets.", flush=True)


def discover_wallets(time_period: str, limit: int, raw_directory: str) -> None:
    source = PolymarketSource(capture=RawCapture(raw_directory), pause_seconds=0.1)
    for entry in islice(source.list_leaderboard(time_period=time_period, limit=min(limit, 100)), limit):
        print(f"{entry.rank}: {entry.user_name or 'unnamed'} {entry.wallet} pnl={entry.pnl} volume={entry.volume}")


def quality(database_path: str) -> None:
    repository = Repository(database_path)
    report = audit_data(repository.load_trades(), repository.load_markets())
    repository.close()
    print(f"Quality status: {'OK' if report.ok else 'FAILED'}")
    print(f"Trades: {report.total_trades}")
    print(f"Duplicate trade IDs: {report.duplicate_trade_ids}")
    print(f"Missing markets: {report.missing_markets}")
    print(f"Invalid prices: {report.invalid_prices}")
    print(f"Invalid quantities: {report.invalid_quantities}")
    print(f"Unresolved markets: {report.unresolved_markets}")
    print(f"Inventory errors: {report.inventory_errors}")


def leaderboard(database_path: str, minimum_positions: int) -> None:
    repository = Repository(database_path)
    trades = repository.load_trades()
    markets = repository.load_markets()
    names = repository.load_wallet_names()
    repository.close()
    positions = held_to_resolution(trades, markets)
    print("TRADER LEADERBOARD")
    print("==================")
    noun = "position" if minimum_positions == 1 else "positions"
    print(f"Only shares still held at resolution are scored. Traders need at least {minimum_positions} such {noun}.")
    print("ROI means net profit divided by capital committed. Lower Brier score is better.\n")
    print("Rank  Wallet                                      Positions  Correct   ROI       Edge     Brier")
    print("----  ------------------------------------------  ---------  --------  --------  -------  ------")
    for rank, metric in enumerate((item for item in rank_traders(positions) if item.resolved_positions >= minimum_positions), 1):
        label = names.get(metric.wallet) or metric.wallet
        print(f"{rank:>4}  {label:<42}  {metric.resolved_positions:>9}  {metric.win_rate:>7.1%}  {metric.return_on_capital:>7.1%}  {metric.average_edge:>+7.3f}  {metric.brier_score:>6.3f}")


def watch(wallets: str, database_path: str, raw_directory: str, log_path: str) -> None:
    source = PolymarketSource(capture=RawCapture(raw_directory), pause_seconds=0.1)
    repository = Repository(database_path)
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    new_count = 0
    for wallet in (item.strip() for item in wallets.split(",")):
        if not wallet:
            continue
        for trade in source.list_wallet_trades(wallet):
            if repository.insert_trades([trade]):
                new_count += 1
                event = {"event": "NEW_TRADE", "trade_id": trade.trade_id, "wallet": trade.wallet, "market_id": trade.market_id, "side": trade.side, "outcome": trade.outcome, "price": str(trade.price), "quantity": str(trade.quantity), "timestamp": trade.timestamp.isoformat()}
                with log_file.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event, sort_keys=True) + "\n")
                print(f"NEW TRADE wallet={trade.wallet} market={trade.market_id} side={trade.side} outcome={trade.outcome} price={trade.price} quantity={trade.quantity} timestamp={trade.timestamp.isoformat()}")
    repository.close()
    print(f"New trades observed: {new_count}")
    print(f"Notification history: {log_file}")


def paper_copy(wallets: str, database_path: str, raw_directory: str, risk_budget: str, slippage: str) -> None:
    source = PolymarketSource(capture=RawCapture(raw_directory), pause_seconds=0.1)
    repository = Repository(database_path)
    repository.upsert_markets(source.list_markets())
    created = 0
    for wallet in (item.strip() for item in wallets.split(",")):
        if not wallet:
            continue
        for trade in source.list_wallet_trades(wallet):
            if trade.side != "buy":
                continue
            direction = Decimal("1")
            simulated_price = max(Decimal("0"), min(Decimal("1"), trade.price + direction * Decimal(slippage)))
            ledger_trade = create_paper_ledger_trade(trade, simulated_price, Decimal(risk_budget))
            if repository.insert_paper_trade(ledger_trade):
                created += 1
                print(f"PAPER PURCHASE: wallet {wallet} entered {trade.outcome.upper()} in market {trade.market_id}")
                print(f"  Simulated price: ${ledger_trade.simulated_price:.2f}")
                print(f"  Simulated quantity: {ledger_trade.quantity:.2f} contracts")
                print(f"  Maximum amount at risk: ${ledger_trade.risked:.2f}")
    repository.close()
    print(f"Paper purchases recorded: {created}")


def paper_report(database_path: str) -> None:
    repository = Repository(database_path)
    markets = repository.load_markets()
    for trade in repository.load_paper_trades():
        market = markets.get(trade.market_id)
        if trade.status == "OPEN" and market and market.resolution is not None:
            settled = settle_paper_trade(trade, market.resolution)
            repository.settle_paper_trade(trade.source_trade_id, settled.status, settled.pnl)
    paper_trades = repository.load_paper_trades()
    repository.close()
    total_risked = sum((trade.risked for trade in paper_trades), Decimal("0"))
    total_pnl = sum((trade.pnl for trade in paper_trades if trade.status == "SETTLED"), Decimal("0"))
    settled_count = sum(trade.status == "SETTLED" for trade in paper_trades)
    print("PAPER PORTFOLIO REPORT")
    print("======================")
    print(f"Simulated purchases:       {len(paper_trades)}")
    print(f"Markets officially settled:{settled_count}")
    print(f"Total amount at risk:      ${total_risked:.2f}")
    print(f"Profit or loss so far:     ${total_pnl:.2f}")
    print(f"Return per dollar risked:  {(total_pnl / total_risked if total_risked else Decimal('0')):.1%}")
    print("Open purchases are excluded from profit until their markets resolve.")


def anomaly_trades(
    categories: str,
    database_path: str,
    output_path: str,
    bin_minutes: int,
    minimum_dollars: float,
    max_markets: int | None,
    training_sample: int,
    candidate_limit: int | None,
    top: int,
    random_state: int,
    raw_directory: str = "data/raw",
    cache_path: str = "analysis/features",
    workers: int | None = None,
    warmup_hours: float = 24.0,
    spike_floor: float = 1000.0,
    price_move: float = 0.05,
    minimum_payout: float = 5000.0,
    max_entry_price: float = 0.95,
    min_entry_price: float = 0.05,
) -> None:
    """Rank unusual wallet-side purchases without using outcome data in ML features."""
    # Imported here so the fetch commands never depend on the analysis stack.
    from .anomaly import DetectorConfig, analyze_categories, list_categories, write_anomaly_report

    root = Path(database_path)
    names = [name.strip() for name in categories.split(",") if name.strip()]
    if [name.lower() for name in names] == ["all"]:
        names = list_categories(root)
    if not names:
        raise ValueError("Provide at least one category.")
    config = DetectorConfig(
        bin_minutes=bin_minutes,
        warmup_hours=warmup_hours,
        minimum_spike_volume=spike_floor,
        minimum_price_move=price_move,
        feature_floor_dollars=min(100.0, minimum_dollars),
        minimum_payout=minimum_payout,
        max_entry_price=max_entry_price,
        min_entry_price=min_entry_price,
    )
    results = analyze_categories(
        root,
        names,
        cache=Path(cache_path),
        raw_directory=Path(raw_directory) if raw_directory else None,
        config=config,
        minimum_dollars=minimum_dollars,
        max_markets=max_markets,
        training_sample=training_sample,
        candidate_limit=candidate_limit,
        random_state=random_state,
        workers=workers,
        log=lambda message: print(message, flush=True),
    )
    requested_output = Path(output_path)
    for result in results:
        output = (
            requested_output
            if len(results) == 1
            else requested_output.with_name(
                f"{requested_output.stem}-{result.category}{requested_output.suffix or '.jsonl'}"
            )
        )
        report, summary = write_anomaly_report(output, result, root, top=top)
        facts = result.summary
        flags = facts["model"]["flagged"]
        print(
            f"{result.category}: scored {facts['candidate_trades_scored']:,} purchases in "
            f"{facts['event_groups']:,} events; flagged by isolation forest {flags['isolation']:,}, "
            f"gaussian mixture {flags['gmm']:,}, statistics {flags['statistical']:,}, "
            f"majority vote {facts['model']['consensus_flagged']:,}.",
            flush=True,
        )
        print(f"  Ranked trades: {report}", flush=True)
        print(f"  Run metadata:  {summary}", flush=True)


def event_index(categories: str, database_path: str, raw_directory: str) -> None:
    """Record each sealed market's parent event from the saved Gamma listing pages."""
    from .anomaly import list_categories
    from .events import update_event_index

    root = Path(database_path)
    names = [name.strip() for name in categories.split(",") if name.strip()]
    if [name.lower() for name in names] == ["all"]:
        names = list_categories(root)
    for name in names:
        counts = update_event_index(Path(raw_directory), root, name)
        print(
            f"{name}: {counts['markets_indexed']:,} markets on record ({counts['markets_added']:,} new) from "
            f"{counts['pages_read']:,} pages; {counts['pages_unreadable']:,} pages unreadable, "
            f"{counts['rows_without_event']:,} listings without an event.",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analysis-only prediction-market research tool")
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo")
    demo.set_defaults(func=lambda _: analyze("data/demo_trades.csv", "data/demo_markets.csv"))
    analysis = subparsers.add_parser("analyze")
    analysis.add_argument("trades", type=Path)
    analysis.add_argument("markets", type=Path)
    analysis.set_defaults(func=lambda args: analyze(str(args.trades), str(args.markets)))
    ingestion = subparsers.add_parser("ingest", help="Store normalized CSV data in SQLite")
    ingestion.add_argument("trades", type=Path)
    ingestion.add_argument("markets", type=Path)
    ingestion.add_argument("--database", type=Path, default=Path("market_lab.sqlite3"))
    ingestion.set_defaults(func=lambda args: ingest(str(args.trades), str(args.markets), str(args.database)))
    holdout_command = subparsers.add_parser("holdout", help="Evaluate eligible wallets out of sample")
    holdout_command.add_argument("--database", type=Path, default=Path("market_lab.sqlite3"))
    holdout_command.add_argument("--cutoff", required=True, help="ISO-8601 market resolution cutoff")
    holdout_command.set_defaults(func=lambda args: holdout(str(args.database), args.cutoff))
    fetch_command = subparsers.add_parser("fetch-polymarket", help="Fetch public Polymarket data for wallets")
    fetch_command.add_argument("--wallets", required=True, help="Comma-separated wallet addresses")
    fetch_command.add_argument("--database", type=Path, default=Path("market_lab.sqlite3"))
    fetch_command.add_argument("--raw-directory", type=Path, default=Path("raw"))
    fetch_command.add_argument("--pages-per-wallet", type=int, default=1, help="Activity pages per wallet; 1 is a fast recent-data import")
    fetch_command.add_argument("--max-markets", type=int, default=100, help="Maximum market metadata records to fetch")
    fetch_command.set_defaults(func=lambda args: fetch_polymarket(args.wallets, str(args.database), str(args.raw_directory), args.pages_per_wallet, args.max_markets))
    category_command = subparsers.add_parser("fetch-category", help="Sample every wallet in resolved markets, one category at a time")
    category_command.add_argument("--category", default="geopolitics,finance,elections,economy,sports,crypto,politics,tech,culture,mentions", help="Comma-separated Gamma tag slugs, fetched in this order")
    category_command.add_argument("--months", type=int, default=12)
    category_command.add_argument("--resolved-after", default=None, help="Inclusive ISO-8601 start of the resolution window")
    category_command.add_argument("--resolved-before", default=None, help="Inclusive ISO-8601 end of the resolution window")
    category_command.add_argument("--workers", type=int, default=6, help="Parallel markets inside the current category, kept between 4 and 8")
    category_command.add_argument("--database", type=Path, default=Path("data"), help="Directory for one database file per finished market")
    category_command.add_argument("--raw-directory", type=Path, default=Path("raw"))
    category_command.add_argument("--max-markets", type=int, default=0, help="Stop after this many new markets in each category. 0 keeps the full window.")
    category_command.set_defaults(func=lambda args: fetch_category(args.category, args.months, str(args.database), str(args.raw_directory), args.max_markets or None, args.resolved_after, args.resolved_before, args.workers))
    run_command = subparsers.add_parser("run", help="Discover wallets, fetch data, rank, and paper-account once")
    run_command.add_argument("--top-wallets", type=int, default=5, help="Number of monthly leaderboard wallets to analyze")
    run_command.add_argument("--database", type=Path, default=Path("research.sqlite3"))
    run_command.add_argument("--raw-directory", type=Path, default=Path("raw"))
    run_command.add_argument("--risk-budget", default="25", help="Simulated dollars risked per copied purchase")
    run_command.add_argument("--slippage", default="0.01", help="Simulated adverse price movement")
    run_command.add_argument("--pages-per-wallet", type=int, default=1, help="Activity pages per wallet; 1 is a fast recent-data import")
    run_command.add_argument("--max-markets", type=int, default=100, help="Maximum market metadata records to fetch")
    run_command.set_defaults(func=lambda args: run_all(args.top_wallets, str(args.database), str(args.raw_directory), args.risk_budget, args.slippage, args.pages_per_wallet, args.max_markets))
    discover_command = subparsers.add_parser("discover-wallets", help="List public Polymarket leaderboard wallets")
    discover_command.add_argument("--time-period", default="day", choices=("day", "week", "month", "all"))
    discover_command.add_argument("--limit", type=int, default=25)
    discover_command.add_argument("--raw-directory", type=Path, default=Path("raw"))
    discover_command.set_defaults(func=lambda args: discover_wallets(args.time_period, args.limit, str(args.raw_directory)))
    quality_command = subparsers.add_parser("quality", help="Audit normalized data in SQLite")
    quality_command.add_argument("--database", type=Path, default=Path("market_lab.sqlite3"))
    quality_command.set_defaults(func=lambda args: quality(str(args.database)))
    leaderboard_command = subparsers.add_parser("leaderboard", help="Print the resolved-position trader leaderboard")
    leaderboard_command.add_argument("--database", type=Path, default=Path("market_lab.sqlite3"))
    leaderboard_command.add_argument("--minimum-positions", type=int, default=50)
    leaderboard_command.set_defaults(func=lambda args: leaderboard(str(args.database), args.minimum_positions))
    watch_command = subparsers.add_parser("watch", help="Poll selected wallets once and print new trades")
    watch_command.add_argument("--wallets", required=True)
    watch_command.add_argument("--database", type=Path, default=Path("market_lab.sqlite3"))
    watch_command.add_argument("--raw-directory", type=Path, default=Path("raw"))
    watch_command.add_argument("--log", type=Path, default=Path("logs/trades.jsonl"))
    watch_command.set_defaults(func=lambda args: watch(args.wallets, str(args.database), str(args.raw_directory), str(args.log)))
    paper_command = subparsers.add_parser("paper-copy", help="Record simulated purchases for selected wallets")
    paper_command.add_argument("--wallets", required=True)
    paper_command.add_argument("--risk-budget", default="25", help="Maximum simulated loss budget per source purchase")
    paper_command.add_argument("--slippage", default="0.01")
    paper_command.add_argument("--database", type=Path, default=Path("market_lab.sqlite3"))
    paper_command.add_argument("--raw-directory", type=Path, default=Path("raw"))
    paper_command.set_defaults(func=lambda args: paper_copy(args.wallets, str(args.database), str(args.raw_directory), args.risk_budget, args.slippage))
    paper_report_command = subparsers.add_parser("paper-report", help="Settle and report paper purchases")
    paper_report_command.add_argument("--database", type=Path, default=Path("market_lab.sqlite3"))
    paper_report_command.set_defaults(func=lambda args: paper_report(str(args.database)))
    dashboard_command = subparsers.add_parser("dashboard", help="Open a local read-only research dashboard")
    dashboard_command.add_argument("--database", type=Path, default=Path("research.sqlite3"))
    dashboard_command.add_argument("--log", type=Path, default=Path("logs/trades.jsonl"))
    dashboard_command.add_argument("--host", default="127.0.0.1")
    dashboard_command.add_argument("--port", type=int, default=8765)
    dashboard_command.set_defaults(func=lambda args: serve(str(args.database), str(args.log), args.host, args.port))
    present_command = subparsers.add_parser("present", help="Open the local experiment demo in a browser")
    present_command.add_argument("--host", default="127.0.0.1")
    present_command.add_argument("--port", type=int, default=8766)
    present_command.set_defaults(func=lambda args: serve_presentation(args.host, args.port))
    anomaly_command = subparsers.add_parser(
        "anomaly-trades",
        help="Rank unusual purchases with an Isolation Forest, a Gaussian mixture, a statistics-only score, and a majority vote",
    )
    anomaly_command.add_argument(
        "--category",
        default="geopolitics",
        help=(
            "One category, comma-separated categories, or 'all' for every category folder. "
            "Models are fitted per category; wallet history spans every category named"
        ),
    )
    anomaly_command.add_argument(
        "--database",
        type=Path,
        default=Path("data"),
        help="Root containing <category>/markets/*.sqlite3",
    )
    anomaly_command.add_argument(
        "--raw-directory",
        type=Path,
        default=Path("data/raw"),
        help="Saved Gamma listing pages, read to link markets to their parent event",
    )
    anomaly_command.add_argument(
        "--cache",
        type=Path,
        default=Path("analysis/features"),
        help="Per-month feature files; only months whose markets changed are recomputed",
    )
    anomaly_command.add_argument(
        "--output",
        type=Path,
        default=Path("analysis/trade-anomalies.jsonl"),
    )
    anomaly_command.add_argument("--bin-minutes", type=int, default=15)
    anomaly_command.add_argument(
        "--minimum-dollars",
        type=float,
        default=500.0,
        help="Purchases at or above this cost are scored (cheap ones also are when --minimum-payout is met)",
    )
    anomaly_command.add_argument(
        "--minimum-payout",
        type=float,
        default=5000.0,
        help="Also score purchases of at least $100 that would pay at least this much if they win",
    )
    anomaly_command.add_argument(
        "--spike-floor",
        type=float,
        default=1000.0,
        help="A volume surge must hold at least this many dollars in its 1- or 6-hour window",
    )
    anomaly_command.add_argument(
        "--price-move",
        type=float,
        default=0.05,
        help="Smallest price move (in dollars per share) that counts as a price jump",
    )
    anomaly_command.add_argument(
        "--max-entry-price",
        type=float,
        default=0.95,
        help="Do not score buys at or above this price (near-certain wave-riding)",
    )
    anomaly_command.add_argument(
        "--min-entry-price",
        type=float,
        default=0.05,
        help="Sell-side floor when sells are scored (symmetric to --max-entry-price)",
    )
    anomaly_command.add_argument(
        "--max-markets",
        type=int,
        default=0,
        help="Bound a test run; 0 analyzes every sealed market",
    )
    anomaly_command.add_argument(
        "--warmup-hours",
        "--minimum-event-age-hours",
        dest="warmup_hours",
        type=float,
        default=24.0,
        help="No surges are detected, and no purchases scored, in an event's first hours of trading",
    )
    anomaly_command.add_argument("--training-sample", type=int, default=100_000)
    anomaly_command.add_argument(
        "--candidate-limit",
        type=int,
        default=0,
        help="Keep only this many of the largest purchases per category; 0 keeps all",
    )
    anomaly_command.add_argument("--top", type=int, default=100)
    anomaly_command.add_argument("--random-state", type=int, default=42)
    anomaly_command.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Worker processes for feature extraction; 0 uses half the cores, at most 8",
    )
    anomaly_command.set_defaults(
        func=lambda args: anomaly_trades(
            args.category,
            str(args.database),
            str(args.output),
            args.bin_minutes,
            args.minimum_dollars,
            args.max_markets or None,
            args.training_sample,
            args.candidate_limit or None,
            args.top,
            args.random_state,
            raw_directory=str(args.raw_directory),
            cache_path=str(args.cache),
            workers=args.workers or None,
            warmup_hours=args.warmup_hours,
            spike_floor=args.spike_floor,
            price_move=args.price_move,
            minimum_payout=args.minimum_payout,
            max_entry_price=args.max_entry_price,
            min_entry_price=args.min_entry_price,
        )
    )
    index_command = subparsers.add_parser(
        "event-index",
        help="Record each sealed market's parent event from saved Gamma listing pages",
    )
    index_command.add_argument("--category", default="all", help="Comma-separated categories, or 'all'")
    index_command.add_argument("--database", type=Path, default=Path("data"))
    index_command.add_argument("--raw-directory", type=Path, default=Path("data/raw"))
    index_command.set_defaults(
        func=lambda args: event_index(args.category, str(args.database), str(args.raw_directory))
    )
    args = parser.parse_args()
    try:
        args.func(args)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
