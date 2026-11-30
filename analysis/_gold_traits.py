import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from insider_logistic import GOLD_WALLETS, load_geopolitics_columns, wallet_keys
from market_lab.anomaly import STATISTICAL_FEATURES, _percentile_ranks, candidate_features


def main() -> None:
    cols = load_geopolitics_columns(100.0)
    vals = candidate_features(cols)
    gold = wallet_keys(GOLD_WALLETS)
    wid = cols["wallet_key"].astype(np.uint64)
    key_to_name = {k: m["name"] for k, m in gold.items()}
    is_gold = np.isin(wid, np.array(list(gold.keys()), dtype=np.uint64))

    print("=== COUNTS ===", flush=True)
    print("scored", len(wid), "gold", int(is_gold.sum()), flush=True)
    for k, name in sorted(key_to_name.items(), key=lambda x: x[1]):
        m = wid == k
        n = int(m.sum())
        if not n:
            print(f"{name}: 0", flush=True)
            continue
        e = cols["entry_price"][m]
        d = cols["dollars"][m]
        print(
            f"{name}: n={n} median$={np.median(d):.0f} p50_price={np.median(e):.3f} "
            f"mean_price={e.mean():.3f} pct<0.2={(e < 0.2).mean():.1%} "
            f"pct0.2-0.5={((e >= 0.2) & (e < 0.5)).mean():.1%} "
            f"won={cols['won'][m].mean():.1%} wbs={cols['won_before_surge'][m].mean():.1%} "
            f"prior_med={np.median(cols['wallet_prior_trades'][m]):.0f}",
            flush=True,
        )

    print("\n=== GOLD vs NON-GOLD medians ===", flush=True)
    feats = [
        "entry_price",
        "dollars",
        "relative_size",
        "wallet_amount_ratio",
        "market_amount_ratio",
        "pre_volume_surge",
        "trailing_active_wallets",
        "wallet_prior_trades",
        "hours_to_scheduled_end",
        "market_age_hours",
    ]
    for f in feats:
        g = cols[f][is_gold].astype(float)
        n = cols[f][~is_gold].astype(float)
        pct = _percentile_ranks(cols[f].astype(float))[is_gold].mean()
        print(
            f"{f}: gold_p50={np.nanmedian(g):.4g} nongold_p50={np.nanmedian(n):.4g} gold_mean_pct={pct:.3f}",
            flush=True,
        )

    print("\n=== STAT FEATURE PCT (gold) ===", flush=True)
    for name in STATISTICAL_FEATURES:
        r = _percentile_ranks(vals[name])
        print(
            f"{name}: gold_mean={r[is_gold].mean():.3f} gold_p50={np.median(r[is_gold]):.3f} "
            f"nongold_mean={r[~is_gold].mean():.3f}",
            flush=True,
        )

    h = cols["hours_to_scheduled_end"][is_gold]
    print("\nhours_to_end gold p25/p50/p75", np.percentile(h, [25, 50, 75]), flush=True)
    print("in_volume_spike gold", float(cols["in_volume_spike"][is_gold].mean()), flush=True)
    print("yes-side gold", float(cols["yes"][is_gold].mean()), flush=True)


if __name__ == "__main__":
    main()
