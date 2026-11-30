import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from insider_false_positives import enrich_row, load_geopolitics_full
from insider_logistic import GOLD_WALLETS, wallet_keys
from market_lab.anomaly import (
    FLAG_PERCENTILE,
    STATISTICAL_AGGREGATION,
    STATISTICAL_FEATURES,
    _percentile_ranks,
    candidate_features,
    statistical_anomaly_score,
)


def main() -> None:
    columns, events, markets = load_geopolitics_full(100.0)
    vals = candidate_features(columns)
    score = statistical_anomaly_score(vals)
    pct = _percentile_ranks(score)
    flag = pct >= FLAG_PERCENTILE

    gold = wallet_keys(GOLD_WALLETS)
    wid = columns["wallet_key"].astype(np.uint64)
    is_gold = np.isin(wid, np.array(list(gold.keys()), dtype=np.uint64))
    key_to_name = {k: m["name"] for k, m in gold.items()}

    feature_ranks = {name: _percentile_ranks(vals[name]) for name in STATISTICAL_FEATURES}

    fp = np.flatnonzero(flag & ~is_gold)
    tp = np.flatnonzero(flag & is_gold)
    order_fp = fp[np.argsort(-pct[fp])[:10]]
    order_tp = tp[np.argsort(-pct[tp])]

    def rows(idxs, labeled: bool = False):
        out = []
        for rank, i in enumerate(idxs, 1):
            i = int(i)
            r = enrich_row(i, columns, events, markets, float(score[i]), float(pct[i]))
            r["rank"] = rank
            if labeled:
                r["gold_wallet"] = key_to_name.get(np.uint64(wid[i]), "?")
            hallmark_pcts = {n: float(feature_ranks[n][i]) for n in STATISTICAL_FEATURES}
            top = max(hallmark_pcts, key=hallmark_pcts.get)
            r["top_hallmark"] = top
            r["top_hallmark_pct"] = round(hallmark_pcts[top], 4)
            out.append(r)
        return out

    report = {
        "aggregation": STATISTICAL_AGGREGATION,
        "features": list(STATISTICAL_FEATURES),
        "flag_rate": round(float(flag.mean()), 4),
        "flagged_total": int(flag.sum()),
        "flagged_gold": int(len(tp)),
        "flagged_nongold": int(len(fp)),
        "gold_hits": rows(order_tp, labeled=True),
        "top10_nongold": rows(order_fp),
    }
    out = ROOT / "analysis" / "insider-stats-relaxed-flags.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}", flush=True)
    print(
        f"flagged={report['flagged_total']} gold={report['flagged_gold']} "
        f"nongold={report['flagged_nongold']}",
        flush=True,
    )
    print("\nGOLD HITS:", flush=True)
    for r in report["gold_hits"]:
        print(
            f"  {r['gold_wallet']}: ${r['dollars']:,.0f} @{r['entry_price']:.3f} "
            f"via {r['top_hallmark']} | {r['event_title'][:55]}",
            flush=True,
        )
    print("\nTOP 10 NON-GOLD:", flush=True)
    for r in report["top10_nongold"]:
        who = r["user_name"] or r["wallet"][:12]
        print(
            f"  #{r['rank']} {who} ${r['dollars']:,.0f} @{r['entry_price']:.3f} "
            f"won={r['won']} via {r['top_hallmark']} | {r['question'][:55]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
