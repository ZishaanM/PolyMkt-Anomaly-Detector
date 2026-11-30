"""Precision@k, PR-AUC (AP), ROC-AUC for unsupervised detectors on gold labels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "insider-stats-ranking-metrics.json"

sys.path.insert(0, str(ROOT / "analysis"))
from insider_logistic import GOLD_WALLETS, load_geopolitics_columns, wallet_keys

from market_lab.anomaly import MODEL_NAMES, drop_shared_surge_flags, score_candidates


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true]
    neg = scores[~y_true]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[y_true].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    y_ord = y_true[order]
    cum = np.cumsum(y_ord)
    prec_at = cum / np.arange(1, len(y_ord) + 1)
    return float(prec_at[y_ord].sum() / max(1, int(y_ord.sum())))


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> tuple[float, int]:
    order = np.argsort(-scores, kind="mergesort")[:k]
    hits = int(y_true[order].sum())
    return float(y_true[order].mean()), hits


def main() -> None:
    print("Loading + scoring...", flush=True)
    columns = load_geopolitics_columns(100.0)
    score_candidates(columns, training_sample=100_000, random_state=42)
    drop_shared_surge_flags(columns)

    y = np.isin(
        columns["wallet_key"].astype(np.uint64),
        np.array(list(wallet_keys(GOLD_WALLETS).keys()), dtype=np.uint64),
    )
    n_pos = int(y.sum())
    ks = sorted(
        {
            10,
            50,
            100,
            500,
            1000,
            5000,
            max(1, int(round(0.001 * len(y)))),
            max(1, int(round(0.01 * len(y)))),
        }
    )

    out = {
        "n_scored": int(len(y)),
        "n_gold": n_pos,
        "prevalence": round(float(y.mean()), 8),
        "ks": ks,
        "models": {},
    }

    header = f"{'model':<12} {'ROC-AUC':>8} {'PR-AUC':>10} " + " ".join(f"{'P@'+str(k):>8}" for k in ks)
    print(header, flush=True)
    for name in (*MODEL_NAMES, "consensus"):
        if name == "consensus":
            scores = columns["consensus_score"].astype(np.float64)
        else:
            scores = columns[f"{name}_percentile"].astype(np.float64)
        ra = roc_auc(y, scores)
        pa = average_precision(y, scores)
        p_at = {}
        cells = []
        for k in ks:
            p, hits = precision_at_k(y, scores, k)
            p_at[str(k)] = {"precision": round(p, 6), "hits": hits, "recall": round(hits / max(1, n_pos), 6)}
            cells.append(f"{p:8.4f}")
        out["models"][name] = {
            "roc_auc": round(ra, 6),
            "pr_auc": round(pa, 6),
            "precision_at_k": p_at,
        }
        print(f"{name:<12} {ra:8.4f} {pa:10.6f} " + " ".join(cells), flush=True)

    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT}", flush=True)
    print(f"Prevalence (random precision) = {y.mean():.6f}", flush=True)


if __name__ == "__main__":
    main()
