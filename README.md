# Prediction Market Lab

A local, analysis-only proof of concept for ranking prediction-market wallets and simulating delayed paper copies. It never stores trading credentials and has no order-placement code.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m pytest
market-lab demo
market-lab analyze data\demo_trades.csv data\demo_markets.csv
market-lab ingest data\demo_trades.csv data\demo_markets.csv --database research.sqlite3
market-lab holdout --database research.sqlite3 --cutoff 2026-01-11T00:00:00+00:00
```

The demo uses normalized CSV files so the accounting can be inspected and tested without relying on a live API. The live adapters use Polymarket's public market, activity, and leaderboard APIs and capture every response under `raw/`. Kalshi public trades are supported as market-flow data; the public feed does not identify individual participants.

## End-to-end methodology

1. Sample every wallet that traded a resolved market in one category and time window. The public leaderboard only lists winners, so it cannot define normal performance or a luck test.
2. Fetch closed markets and wallet activity. Preserve raw JSON before normalization and use cursor pagination until complete.
3. Normalize market IDs, wallet addresses, timestamps, outcome, side, quantity, price, and transaction IDs into SQLite.
4. Run the quality audit. Stop analysis when there are missing markets, duplicate IDs, invalid prices, negative quantities, or inventory violations.
5. Reconstruct positions with FIFO lot matching. Separate realized sale proceeds, remaining settlement payout, fees, and net profit.
6. Rank only resolved positions. Use profit, return on capital, market-implied edge, Brier score, Bayesian-smoothed win rate, and consistency together.
7. Split by market resolution time. Select wallets using the training period and evaluate them only on later markets.
8. Generate paper copies using an observation delay, slippage, fees, and exposure limits. Never call an order-placement API.
9. Re-run the quality report and holdout after every data refresh. Keep dated leaderboard snapshots so rankings cannot use future information.

### Live command sequence

```powershell
$env:PYTHONPATH="src"
python -m market_lab fetch-category --category geopolitics,finance,elections,economy,sports,crypto,politics,tech,culture,mentions --resolved-after 2025-12-02T09:05:04+00:00 --resolved-before 2026-10-02T13:55:09+00:00 --workers 6 --database data --raw-directory data/raw
python -m market_lab fetch-polymarket --wallets "0xWALLET1,0xWALLET2" --database research.sqlite3 --raw-directory raw
python -m market_lab quality --database research.sqlite3
python -m market_lab holdout --database research.sqlite3 --cutoff 2026-06-01T00:00:00+00:00
python -m market_lab leaderboard --database research.sqlite3 --minimum-positions 50
python -m market_lab watch --wallets "0xWALLET1,0xWALLET2" --database research.sqlite3 --log logs\trades.jsonl
python -m market_lab paper-copy --wallets "0xWALLET1,0xWALLET2" --database research.sqlite3 --risk-budget 25 --slippage 0.01
python -m market_lab paper-report --database research.sqlite3
python -m market_lab run --top-wallets 5 --database research.sqlite3 --risk-budget 25
python -m market_lab dashboard --database research.sqlite3 --log logs\trades.jsonl
python -m market_lab anomaly-trades --category geopolitics --database data --output analysis\geopolitics-trade-anomalies.jsonl
python -m market_lab event-index --category all --database data --raw-directory data\raw
```

Use at least 50 resolved positions and three active months before treating a wallet as eligible. Use a later untouched test period for the final claim. A high leaderboard PnL or win rate by itself is not a sufficient selection rule.

The `watch` command is a one-shot poll designed to be run repeatedly by Windows Task Scheduler or another scheduler. New source trades are deduplicated in SQLite, printed to the terminal, and appended to the JSONL log. `paper-copy` records a simulated purchase with a fixed dollar risk budget; `paper-report` settles resolved markets and reports total PnL divided by total dollars risked.

`anomaly-trades` ranks unusual purchases with four models: an Isolation
Forest, a Gaussian mixture, a statistics-only score (the average percentile of
size against the event's last day, against the wallet's usual size, against
the market's usual size, and how long a shot it is), and a majority vote of
the three. Each model flags its top 1%; the vote flags a purchase two of them
flag. The models use only values known when the purchase happened. Who won,
profit, later prices, later surges, and the actual resolution time are kept as
hindsight evidence and stay out of the model inputs.

A purchase is scored if it costs at least `--minimum-dollars` (default $500),
or costs at least $100 and pays at least `--minimum-payout` (default $5,000)
if it wins. The passive side of a matched transaction and purchases in an
event's first `--warmup-hours` (default 24) are left out. Purchases at 97 cents
or more within 48 hours of the scheduled end, and complete sets (every outcome,
or both sides, in one transaction), are kept but labelled and ranked last.

Hindsight evidence for each purchase:

- Volume surge: the event's (or the market's) dollar volume over 1 or 6 hours
  beats every 1- or 6-hour window of the previous week and holds at least
  `--spike-floor` dollars (default $1,000). Lead time runs to the exact trade
  that crossed that bar, and the surge must still qualify without the buyer.
- Price jump: the market moves at least `--price-move` (default 5 cents) over
  1 or 6 hours, and at least half the move still stands an hour later.
- Markouts: the price 1 hour and 24 hours after the purchase.

```powershell
python -m market_lab anomaly-trades `
  --category geopolitics,elections,finance,economy,weather `
  --database data `
  --minimum-dollars 500 `
  --top 200 `
  --output analysis\trade-anomalies.jsonl
```

Use `--category all` for every category folder under `--database`. Each
category gets its own models and its own `trade-anomalies-<category>.jsonl`,
with a `-summary.json` beside it that records sample sizes, definitions, the
correlation between every candidate model feature, and two validation checks:
held-out events, and whether each model's flags come before a surge or price
jump more often than matched purchases (same event, size, and time to the
scheduled end).
Wallet history spans every category named in the run, so name them together.

Related markets are grouped by their Gamma parent event (one election, one
city-day of temperature buckets, one "by date X" ladder). The link is read from
the saved Gamma listing pages into `data\events\<category>.jsonl`; sealed market
files are not reopened for writing. `fetch-category` records it after each
listing, and this command fills any gap on its own:

```powershell
python -m market_lab event-index --category all
```

Run that before listing a category again with a different date window, because
a new listing overwrites the saved pages of the old one.

Features are cached per category and resolution month under
`analysis\features`. A month is recomputed only when its markets change, so
pulling more months or more categories adds work only for the new data.
Extraction runs in worker processes (`--workers`, default half the cores, at
most 8).

For the simplest complete run, use `run`. It automatically selects the top monthly leaderboard wallets, downloads only their activity and referenced markets, audits the data, prints the trader leaderboard, creates paper purchases, and prints the paper portfolio report. It does not place real orders.

The real-data run is intentionally bounded so PowerShell returns to its prompt: it imports one recent `TRADE` activity page per wallet and at most 100 market metadata records. Increase these only when needed with `--pages-per-wallet 3` or `--max-markets 300`. The activity filter excludes non-trade events such as redemptions.

## Local dashboard

After ingesting data, start the read-only dashboard:

```powershell
$env:PYTHONPATH="src"
python -m market_lab dashboard --database research.sqlite3 --log logs\trades.jsonl
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765) in a browser. It shows the ranked traders, total resolved positions, volume and profit-per-volume context, recorded trade notifications, and paper return per dollar risked. The dashboard reads the entire database each time; it does not calculate “since last dashboard visit.” Its coverage panel shows the oldest and newest imported trade timestamps and how many imported markets have official resolutions. Use **Refresh data** after running another batch command. The dashboard does not poll venues, place orders, or require cloud deployment.

The saved experiment results have a separate page. From the repo root:

```powershell
python -m market_lab present
```

Open [http://127.0.0.1:8766](http://127.0.0.1:8766). It reads `analysis/*.json` only. It does not open market databases or fit a new model.

## Normalized input

Trades require `trade_id`, `wallet`, `market_id`, `timestamp`, `side`, `outcome`, `quantity`, and `price`; `fee` is optional. Markets require `market_id`, `question`, `outcome`, `resolution`, and `resolved_at`. Timestamps must be ISO-8601. `resolution` is `1` for YES and `0` for NO.

The `ingest` command stores this normalized data idempotently in SQLite. The `holdout` command ranks wallets using markets resolved on or before the cutoff and evaluates only eligible wallets on later-resolved markets.

## Data

A clone has the code, the analysis reports, the two demo CSVs, and `data/events/`. The event files are one row per sealed market: Gamma parent, title, market id, start, and scheduled end. That index is about 33 MB. The demo CSVs are what the quick start reads.

The sealed databases are one SQLite file per market, and they are not in git. On the machine that fetched them they come to about 92 GB:

- geopolitics, 35 GB
- weather, 24 GB
- finance, 13 GB
- economy, 11 GB
- elections, 9 GB

GitHub rejects a file over 100 MB, and a repository of this size will not clone. Geopolitics is release `geopolitics-data-v1` (18 assets, about 29 GB packed, each under 2 GB). Databases inside that bundle that were themselves over 100 MB are split into `*.sqlite3.partNNN` and reassembled after download. `gh` has to be authenticated.

```powershell
python scripts/download_geopolitics_release.py
```

Or by hand: `gh release download geopolitics-data-v1 --repo ZishaanM/PolyMkt-Anomaly-Detector --dir dist/geopolitics-download`, extract each `geopolitics-data.tar.*` at the repo root, then `python scripts/assemble_geopolitics_parts.py`.

Weather, finance, economy, and elections are the same kind of bundle, about 57 GB more. They belong in their own releases, packed the same way, not in the git history. `scripts/pack_geopolitics_release.py` is the packer; the paths in it are geopolitics-only today.

`data/raw` is about 94 GB of saved API pages. `fetch-category` already folds those pages into the sealed databases, so publishing raw as well would store the trades twice. It stays on the fetching machine. So does `analysis/features/` (about 2.2 GB, rebuilt by `anomaly-trades`) and `data/shadow/`.

Git LFS is a poor shelf for this. The free allowance is 1 GB of files and 1 GB of downloads a month, and every fresh clone spends the download allowance again. A release is fetched on purpose.

Rebuild or extend a category with:

```powershell
$env:PYTHONPATH="src"
python -m market_lab fetch-category --category geopolitics --resolved-after 2025-06-01T00:00:00+00:00 --resolved-before 2025-11-30T23:59:59+00:00 --workers 6 --database data --raw-directory data/raw
python -m market_lab anomaly-trades --category geopolitics --database data --minimum-dollars 100 --max-entry-price 0.95
```

Maintainers: `python scripts/split_geopolitics_for_github.py`, then `python scripts/pack_geopolitics_release.py`, then upload `dist/geopolitics-release/*` to the release. The packed tarballs stay out of git.

## Safety boundary

This project is for research and paper simulation. Do not add private keys, API secrets, order placement, or automated execution to this repository.
