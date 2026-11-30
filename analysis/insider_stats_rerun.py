"""Rerun unsupervised anomaly scoring (stats / IF / GMM / consensus) on geopolitics.

Reports how well the known gold-wallet purchases are flagged after the mid-2025
backfill. Uses the same $100 scoring floor as the supervised insider scripts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "insider-stats-rerun.json"

sys.path.insert(0, str(ROOT / "analysis"))
from insider_logistic import GOLD_WALLETS, load_geopolitics_columns, wallet_keys  # noqa: E402

from market_lab.anomaly import (  # noqa: E402
    MODEL_NAMES,
    STATISTICAL_FEATURES,
    drop_shared_surge_flags,
    score_candidates,
)


def capture_block(mask: np.ndarray, columns: dict, label: str) -> dict:
    n = int(mask.sum())
    if not n:
        return {"label": label, "n": 0}
    out = {"label": label, "n": n}
    for name in (*MODEL_NAMES, "consensus"):
        flag = columns[f"{name}_flag"][mask]
        out[f"{name}_flagged"] = int(flag.sum())
        out[f"{name}_flag_rate"] = round(float(flag.mean()), 4)
        out[f"{name}_score_mean"] = round(float(columns[f"{name}_score"][mask].mean()), 4)
        pct_key = f"{name}_percentile"
        if pct_key in columns:
            out[f"{name}_percentile_mean"] = round(float(columns[pct_key][mask].mean()), 4)
    out["votes_mean"] = round(float(columns["votes"][mask].mean()), 4)
    return out


def main() -> None:
    print("Loading geopolitics candidates ($100 floor)...", flush=True)
    columns = load_geopolitics_columns(minimum_dollars=100.0)
    n = len(columns["dollars"])
    print(f"Scoring {n:,} purchases with IF + GMM + statistical...", flush=True)
    model_info, _, _matrix = score_candidates(columns, training_sample=100_000, random_state=42)
    shared = drop_shared_surge_flags(columns)
    model_info["shared_surge_dropped"] = shared
    model_info["flagged"] = {name: int(columns[f"{name}_flag"].sum()) for name in MODEL_NAMES}
    model_info["consensus_flagged"] = int(columns["consensus_flag"].sum())

    gold = wallet_keys(GOLD_WALLETS)
    wallet_id = columns["wallet_key"].astype(np.uint64)
    gold_keys = np.array(list(gold.keys()), dtype=np.uint64)
    is_gold = np.isin(wallet_id, gold_keys)
    key_to_name = {key: meta["name"] for key, meta in gold.items()}

    baseline_rate = {name: round(float(columns[f"{name}_flag"].mean()), 4) for name in (*MODEL_NAMES, "consensus")}

    by_wallet = []
    for key in sorted(gold.keys(), key=lambda k: key_to_name[k]):
        name = key_to_name[key]
        mask = wallet_id == key
        by_wallet.append(capture_block(mask, columns, name))

    report = {
        "n_scored": n,
        "minimum_dollars": 100.0,
        "statistical_features": list(STATISTICAL_FEATURES),
        "flag_rule": "top 1% of each model score; consensus = majority (>=2 of 3); then drop shared-surge flags",
        "model_info": {
            "flagged": model_info["flagged"],
            "consensus_flagged": model_info["consensus_flagged"],
            "shared_surge_dropped": shared,
            "gmm_components": model_info.get("gmm_components"),
        },
        "baseline_flag_rate": baseline_rate,
        "all_gold": capture_block(is_gold, columns, "all_gold_wallets"),
        "non_gold": capture_block(~is_gold, columns, "non_gold"),
        "by_wallet": by_wallet,
        "lift_vs_baseline": {},
    }
    if report["all_gold"]["n"]:
        for name in (*MODEL_NAMES, "consensus"):
            rate = report["all_gold"][f"{name}_flag_rate"]
            base = baseline_rate[name]
            report["lift_vs_baseline"][name] = {
                "gold_flag_rate": rate,
                "baseline_flag_rate": base,
                "lift": round(rate / base, 2) if base else None,
            }

    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT}", flush=True)
    print("\n=== Baseline flag rates (all scored purchases) ===", flush=True)
    for name, rate in baseline_rate.items():
        print(f"  {name:12} {rate:.4f}  flagged={int(columns[f'{name}_flag'].sum()):,}", flush=True)
    print("\n=== Gold wallets (known outliers) ===", flush=True)
    g = report["all_gold"]
    print(
        f"  n={g['n']}  stats_flag={g['statistical_flagged']} ({g['statistical_flag_rate']:.1%})  "
        f"IF={g['isolation_flagged']} ({g['isolation_flag_rate']:.1%})  "
        f"GMM={g['gmm_flagged']} ({g['gmm_flag_rate']:.1%})  "
        f"consensus={g['consensus_flagged']} ({g['consensus_flag_rate']:.1%})",
        flush=True,
    )
    print("\n=== Per wallet (stats / consensus flag rates) ===", flush=True)
    print(f"{'wallet':<28} {'n':>5} {'stats':>8} {'IF':>8} {'GMM':>8} {'cons':>8}", flush=True)
    for row in by_wallet:
        if not row["n"]:
            print(f"{row['label']:<28} {0:5}", flush=True)
            continue
        print(
            f"{row['label']:<28} {row['n']:5} "
            f"{row['statistical_flag_rate']:8.1%} "
            f"{row['isolation_flag_rate']:8.1%} "
            f"{row['gmm_flag_rate']:8.1%} "
            f"{row['consensus_flag_rate']:8.1%}",
            flush=True,
        )
    print("\n=== Lift (gold flag rate / baseline) ===", flush=True)
    for name, lift in report["lift_vs_baseline"].items():
        print(f"  {name:12} lift={lift['lift']}x  (gold {lift['gold_flag_rate']:.1%} vs base {lift['baseline_flag_rate']:.1%})", flush=True)


if __name__ == "__main__":
    main()
