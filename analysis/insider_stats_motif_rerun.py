"""Rerun statistical (+ IF/GMM/consensus) after gold-informed stats feature rewrite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "insider-stats-motif-rerun.json"

sys.path.insert(0, str(ROOT / "analysis"))
from insider_logistic import GOLD_WALLETS, load_geopolitics_columns, wallet_keys

from market_lab.anomaly import (
    FLAG_PERCENTILE,
    MODEL_NAMES,
    STATISTICAL_AGGREGATION,
    STATISTICAL_FEATURES,
    drop_shared_surge_flags,
    score_candidates,
)


def main() -> None:
    print("Loading geopolitics (buys < 0.95)...", flush=True)
    columns = load_geopolitics_columns(100.0)
    print(f"Scoring {len(columns['dollars']):,}...", flush=True)
    info, _, _ = score_candidates(columns, training_sample=100_000, random_state=42)
    shared = drop_shared_surge_flags(columns)

    gold = wallet_keys(GOLD_WALLETS)
    wallet_id = columns["wallet_key"].astype(np.uint64)
    y = np.isin(wallet_id, np.array(list(gold.keys()), dtype=np.uint64))
    key_to_name = {k: m["name"] for k, m in gold.items()}

    report = {
        "setup": {
            "n_scored": int(len(y)),
            "n_gold": int(y.sum()),
            "statistical_features": list(STATISTICAL_FEATURES),
            "statistical_aggregation": STATISTICAL_AGGREGATION,
            "flag_percentile": FLAG_PERCENTILE,
            "price_band_buys": "< 0.95",
            "shared_surge_dropped": shared,
            "model_info": {
                "statistical_aggregation": info.get("statistical_aggregation"),
                "statistical_features": info.get("statistical_features"),
            },
        },
        "models": {},
        "by_wallet_statistical": {},
    }

    print(
        f"\n{'detector':<12} {'acc':>8} {'bal_acc':>8} {'prec':>8} {'rec':>8} "
        f"{'spec':>8} {'lift@1%':>8} {'gold':>8}",
        flush=True,
    )
    for name in (*MODEL_NAMES, "consensus"):
        pred = columns[f"{name}_flag"]
        scores = columns[f"{name}_percentile"] if f"{name}_percentile" in columns else columns[f"{name}_score"]
        # For consensus, use consensus_score which is already mean of percentiles.
        if name == "consensus":
            scores = columns["consensus_score"]
            rank = scores  # already ~percentile-like average
        else:
            rank = columns[f"{name}_percentile"]

        tp = int((pred & y).sum())
        fn = int((~pred & y).sum())
        tn = int((~pred & ~y).sum())
        fp = int((pred & ~y).sum())
        tpr = tp / (tp + fn) if tp + fn else 0.0
        tnr = tn / (tn + fp) if tn + fp else 0.0
        prec = tp / (tp + fp) if tp + fp else 0.0
        acc = (tp + tn) / max(1, tp + tn + fp + fn)
        bal = 0.5 * (tpr + tnr)
        base = float(pred.mean())
        gold_rate = float(pred[y].mean()) if y.any() else 0.0
        lift = gold_rate / base if base else None
        # lift at top 1% by score rank
        order = np.argsort(-np.asarray(rank, dtype=np.float64))
        k = max(1, int(round(0.01 * len(y))))
        top_rate = float(y[order[:k]].mean())
        lift_at = top_rate / max(float(y.mean()), 1e-12)

        report["models"][name] = {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "accuracy": round(acc, 6),
            "balanced_accuracy": round(bal, 6),
            "precision": round(prec, 6),
            "recall": round(tpr, 6),
            "specificity": round(tnr, 6),
            "baseline_flag_rate": round(base, 6),
            "gold_flag_rate": round(gold_rate, 6),
            "lift": None if lift is None else round(lift, 3),
            "lift_at_top_1pct": round(lift_at, 3),
        }
        print(
            f"{name:<12} {acc:8.4f} {bal:8.4f} {prec:8.4f} {tpr:8.4f} "
            f"{tnr:8.4f} {lift_at:8.2f}x {tp:3}/{int(y.sum())}",
            flush=True,
        )

    print("\nPer-wallet statistical flag rates:", flush=True)
    for key in sorted(gold.keys(), key=lambda k: key_to_name[k]):
        name = key_to_name[key]
        m = wallet_id == key
        n = int(m.sum())
        if not n:
            report["by_wallet_statistical"][name] = {"n": 0}
            print(f"  {name}: n=0", flush=True)
            continue
        rate = float(columns["statistical_flag"][m].mean())
        flagged = int(columns["statistical_flag"][m].sum())
        report["by_wallet_statistical"][name] = {"n": n, "flagged": flagged, "flag_rate": round(rate, 4)}
        print(f"  {name}: n={n} flagged={flagged} ({rate:.1%})", flush=True)

    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
