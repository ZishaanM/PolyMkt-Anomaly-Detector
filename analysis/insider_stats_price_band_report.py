"""Gold-capture table after entry-price band (buys must be priced < 0.95)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "insider-stats-price-band.json"

sys.path.insert(0, str(ROOT / "analysis"))
from insider_logistic import GOLD_WALLETS, load_geopolitics_columns, wallet_keys

from market_lab.anomaly import (
    MODEL_NAMES,
    drop_shared_surge_flags,
    score_candidates,
)


def capture(mask: np.ndarray, columns: dict, label: str) -> dict:
    n = int(mask.sum())
    if not n:
        return {"label": label, "n": 0}
    out = {"label": label, "n": n}
    for name in (*MODEL_NAMES, "consensus"):
        flag = columns[f"{name}_flag"][mask]
        out[f"{name}_flagged"] = int(flag.sum())
        out[f"{name}_flag_rate"] = round(float(flag.mean()), 4)
    return out


def main() -> None:
    print("Loading geopolitics with price band (buys < 0.95)...", flush=True)
    columns = load_geopolitics_columns(minimum_dollars=100.0)
    entry = columns["entry_price"].astype(np.float64)
    assert float(entry.max()) < 0.95, f"price band leaked: max entry={entry.max()}"
    print(f"Scoring {len(entry):,} purchases...", flush=True)
    model_info, _, _ = score_candidates(columns, training_sample=100_000, random_state=42)
    shared = drop_shared_surge_flags(columns)

    gold = wallet_keys(GOLD_WALLETS)
    wallet_id = columns["wallet_key"].astype(np.uint64)
    is_gold = np.isin(wallet_id, np.array(list(gold.keys()), dtype=np.uint64))
    key_to_name = {key: meta["name"] for key, meta in gold.items()}

    baseline = {name: round(float(columns[f"{name}_flag"].mean()), 4) for name in (*MODEL_NAMES, "consensus")}
    all_gold = capture(is_gold, columns, "all_gold")
    lift = {}
    for name in (*MODEL_NAMES, "consensus"):
        rate = all_gold.get(f"{name}_flag_rate", 0.0)
        base = baseline[name]
        lift[name] = {
            "baseline_flag_rate": base,
            "gold_flag_rate": rate,
            "gold_flagged": all_gold.get(f"{name}_flagged", 0),
            "n_gold": all_gold["n"],
            "lift": round(rate / base, 2) if base else None,
        }

    by_wallet = []
    for key in sorted(gold.keys(), key=lambda k: key_to_name[k]):
        by_wallet.append(capture(wallet_id == key, columns, key_to_name[key]))

    report = {
        "price_band": {"min_entry_price_sells": 0.05, "max_entry_price_buys": 0.95},
        "n_scored": int(len(entry)),
        "entry_price_max_observed": round(float(entry.max()), 4),
        "shared_surge_dropped": shared,
        "model_info": {
            "statistical_features": model_info.get("statistical_features"),
            "statistical_aggregation": model_info.get("statistical_aggregation"),
            "flagged": {name: int(columns[f"{name}_flag"].sum()) for name in MODEL_NAMES},
            "consensus_flagged": int(columns["consensus_flag"].sum()),
        },
        "baseline_flag_rate": baseline,
        "all_gold": all_gold,
        "lift_vs_baseline": lift,
        "by_wallet": by_wallet,
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT}", flush=True)
    print("\n=== Gold capture (buys priced < 0.95) ===", flush=True)
    print(f"{'detector':<12} {'baseline':>10} {'gold_rate':>10} {'gold_n':>8} {'lift':>8}", flush=True)
    for name in (*MODEL_NAMES, "consensus"):
        row = lift[name]
        print(
            f"{name:<12} {row['baseline_flag_rate']:10.4f} {row['gold_flag_rate']:10.4f} "
            f"{row['gold_flagged']:5}/{row['n_gold']:<4} {row['lift'] or 0:8.2f}x",
            flush=True,
        )
    print("\nPer wallet (statistical / consensus flag rates):", flush=True)
    for row in by_wallet:
        if not row["n"]:
            print(f"  {row['label']}: n=0", flush=True)
            continue
        print(
            f"  {row['label']}: n={row['n']} stats={row['statistical_flag_rate']:.1%} "
            f"cons={row['consensus_flag_rate']:.1%}",
            flush=True,
        )


if __name__ == "__main__":
    main()
