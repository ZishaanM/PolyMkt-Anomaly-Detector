"""Local demo of the saved experiment results.

The page reads the JSON files under analysis/. It does not recompute models
and it does not open market databases.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

CATEGORIES = ("geopolitics", "elections", "finance", "economy", "weather")
LEAD_MODELS = ("consensus", "isolation", "gmm", "statistical")
LEAD_KINDS = ("favorable_price_jump", "event_volume_spike", "market_volume_spike")


def _fisher_greater(tp: int, fn: int, fp: int, tn: int) -> dict:
    """One-sided Fisher exact test from a saved confusion table. Greater means more hits than chance."""
    from scipy.stats import fisher_exact

    odds, p_value = fisher_exact([[tp, fn], [fp, tn]], alternative="greater")
    return {"odds_ratio": float(odds), "one_sided_p": float(p_value)}


def _read(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _lead(block: dict) -> dict:
    return {
        "flagged_rate": block["flagged_rate"],
        "matched_rate": block["matched_rate_expected"],
        "p_value": block["p_value"],
        "flagged_trades": block["flagged_trades"],
        "draws": block["draws"],
    }


def load_report(root: Path) -> dict:
    """Assemble the demo payload from the saved analysis files."""
    analysis = root / "analysis"
    categories = []
    for name in CATEGORIES:
        summary = _read(analysis / f"trade-anomalies-{name}-summary.json")
        lead = summary["validation"]["lead_time_within_24h"]
        holdout = summary["validation"]["event_holdout"]
        categories.append(
            {
                "category": name,
                "source": f"analysis/trade-anomalies-{name}-summary.json",
                "listed_markets": summary["listed_markets"],
                "event_groups": summary["event_groups"],
                "buy_fills": summary["all_buy_executions_seen"],
                "scored_purchases": summary["candidate_trades_scored"],
                "consensus_flags": summary["model"]["consensus_flagged"],
                "model_flags": summary["model"]["flagged"],
                "flag_percentile": summary["model"]["flag_percentile"],
                "training_rows": summary["model"]["training_rows"],
                "scoring_floor": summary["scoring_floor"],
                "held_out_events": holdout["held_out_events"],
                "held_out_trades": holdout["held_out_trades"],
                "expected_flag_rate": holdout["expected_flag_rate"],
                "isolation_flag_rate": holdout["isolation_flag_rate"],
                "gmm_flag_rate": holdout["gmm_flag_rate"],
                "underdog_consensus": summary["underdog_record"]["consensus"],
                "underdog_all_scored": summary["all_scored_underdog_record"],
                "lead": {model: {kind: _lead(lead[model][kind]) for kind in LEAD_KINDS} for model in LEAD_MODELS},
            }
        )

    holdout = _read(analysis / "insider-logit-holdout-result.json")
    compare = _read(analysis / "insider-model-compare.json")
    improve = _read(analysis / "insider-logit-improve.json")
    why = _read(analysis / "insider-logit-fp-why.json")
    ranking = _read(analysis / "insider-stats-ranking-metrics.json")
    logistic = _read(analysis / "insider-logistic-report.json")

    purchases = []
    for row in why["false_positive_purchases"]:
        driver = row["top_contributions"][0]
        purchases.append(
            {
                "score": row["score"],
                "entry_price": row["entry_price"],
                "dollars": row["dollars"],
                "won": row["won"],
                "user_name": row["user_name"],
                "wallet": row["wallet"],
                "question": row["question"],
                "driver": driver["feature"],
                "driver_contribution": driver["contribution"],
            }
        )

    return {
        "note": "Every figure on this page is copied from the analysis JSON files named beside it. The page does not fit a new model.",
        "categories": categories,
        "named_wallets": {
            "population": {
                "source": "analysis/insider-logistic-report.json",
                "category": logistic["category"],
                "scored_purchases": logistic["scored_purchases"],
                "positives": logistic["positives"],
                "positive_rate": logistic["positive_rate"],
                "positives_by_wallet": logistic["positives_by_wallet"],
                "features": logistic["features"],
            },
            "holdout": {
                "source": "analysis/insider-logit-holdout-result.json",
                "signed_off": holdout["signed_off"],
                "protocol": holdout["protocol"],
                "train": holdout["train"],
                "test": holdout["test"],
                "test_fisher_greater": _fisher_greater(
                    holdout["test"]["metrics"]["tp"],
                    holdout["test"]["metrics"]["fn"],
                    holdout["test"]["metrics"]["fp"],
                    holdout["test"]["metrics"]["tn"],
                ),
                "coefficients": holdout["coefficients"],
            },
            "model_compare": {
                "source": "analysis/insider-model-compare.json",
                "signed_off": compare["signed_off"],
                "leakage_controls": compare["leakage_controls"],
                "imbalance": compare["imbalance"],
                "models": {
                    name: {
                        "test_at_0.5": model["test_at_0.5"],
                        "test_at_tuned_threshold": model["test_at_tuned_threshold"],
                        "threshold_max_balanced_acc_on_train_val": model["threshold_max_balanced_acc_on_train_val"],
                        "train_raw_roc_auc": model["train_raw_at_0.5"]["roc_auc"],
                    }
                    for name, model in compare["models"].items()
                },
            },
            "improve": {
                "source": "analysis/insider-logit-improve.json",
                "selection": improve["selection"],
                "frozen_rows_dropped": improve["frozen_rows_dropped"],
                "training_wallets": improve["training_wallets"],
                "selected": improve["selected"],
            },
            "false_positives": {
                "source": "analysis/insider-logit-fp-why.json",
                "model": why["model"],
                "threshold": why["threshold"],
                "coefficients": why["coefficients"],
                "group_means": why["group_means_of_raw_features"],
                "purchases": purchases,
                "wallet_count": len(why["false_positive_wallets"]),
            },
        },
        "unsupervised_gold_check": {
            "source": "analysis/insider-stats-ranking-metrics.json",
            "n_scored": ranking["n_scored"],
            "n_gold": ranking["n_gold"],
            "prevalence": ranking["prevalence"],
            "models": {
                name: {
                    "roc_auc": model["roc_auc"],
                    "pr_auc": model["pr_auc"],
                    "precision_at_1000": model["precision_at_k"]["1000"],
                    "precision_at_9543": model["precision_at_k"]["9543"],
                }
                for name, model in ranking["models"].items()
            },
        },
    }


def _presentation_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "presentation"


class _Handler(BaseHTTPRequestHandler):
    root: Path = Path(".")

    def do_GET(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        if path == "/api/report":
            body = json.dumps(load_report(self.root)).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", body)
            return
        relative = "index.html" if path in {"", "/"} else path.lstrip("/")
        file_path = (_presentation_dir() / relative).resolve()
        presentation = _presentation_dir().resolve()
        if presentation not in file_path.parents and file_path != presentation:
            self._send(404, "text/plain; charset=utf-8", b"Not found")
            return
        if not file_path.is_file():
            self._send(404, "text/plain; charset=utf-8", b"Not found")
            return
        kind = "text/html; charset=utf-8"
        if file_path.suffix == ".css":
            kind = "text/css; charset=utf-8"
        elif file_path.suffix == ".js":
            kind = "text/javascript; charset=utf-8"
        self._send(200, kind, file_path.read_bytes())

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        return


def serve_presentation(host: str = "127.0.0.1", port: int = 8766, root: Path | None = None) -> None:
    handler = type("PresentationHandler", (_Handler,), {"root": root or Path.cwd()})
    server = ThreadingHTTPServer((host, port), handler)
    print(f"Experiment demo at http://{host}:{port}", flush=True)
    print("Figures are read from analysis/*.json in the current directory.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDemo stopped.", flush=True)
    finally:
        server.server_close()
