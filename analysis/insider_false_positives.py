"""Export top flagged non-gold purchases (candidate false positives) per model.

'False positive' here means: flagged / high-scoring AND not in the known gold-wallet
set. These may be true unknowns — the point is human review.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "insider-false-positives.json"
TOP_N = 5

sys.path.insert(0, str(ROOT / "analysis"))
from insider_logistic import GOLD_WALLETS, wallet_keys  # noqa: E402
from insider_model_compare import (  # noqa: E402
    TEST_POSITIVE_NAMES,
    fit_with_safe_smote,
    leak_free_train_mask,
    resolve_indices,
)

from market_lab.anomaly import (  # noqa: E402
    MODEL_FEATURES,
    MODEL_NAMES,
    DetectorConfig,
    _identity,
    _load_candidates,
    _read_meta,
    build_feature_cache,
    candidate_features,
    default_workers,
    derive_columns,
    drop_shared_surge_flags,
    score_candidates,
    wallet_history,
)


def load_geopolitics_full(minimum_dollars: float = 100.0):
    from concurrent.futures import ProcessPoolExecutor

    root = ROOT / "data"
    cache = ROOT / "analysis" / "features"
    config = DetectorConfig()
    workers = min(4, default_workers())
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        print(f"geopolitics: checking cached features ({workers} worker processes).", flush=True)
        shards, _counts = build_feature_cache(
            root, "geopolitics", cache, config, raw_directory=root / "raw", pool=pool, log=print
        )
    finally:
        if pool is not None:
            pool.shutdown()
    metas = {path: _read_meta(path) for path in shards}
    keep_markets = {path: np.ones(len(metas[path]["markets"]), dtype=np.bool_) for path in shards}
    print("Building wallet history for geopolitics.", flush=True)
    history = wallet_history(shards, keep_markets)
    columns, events, markets, left_out = _load_candidates(
        shards, metas, keep_markets, history, minimum_dollars, config
    )
    print(f"Loaded candidates: {len(columns['dollars']):,} ({left_out})", flush=True)
    columns["event_markets"] = np.array([e["market_count"] for e in events], dtype=np.int32)[columns["event"]]
    derive_columns(columns, config)
    return columns, events, markets


def enrich_row(i: int, columns: dict, events: list, markets: list, score: float, percentile: float | None) -> dict:
    market = markets[int(columns["market"][i])]
    event = events[int(market["event"])]
    folder = ROOT / "data" / "geopolitics" / "markets"
    wallet, user_name, tx = _identity(
        folder / f"{market['market_id']}.sqlite3",
        int(columns["wallet_key"][i]),
        int(columns["tx_key"][i]),
    )
    return {
        "rank": 0,
        "dollars": round(float(columns["dollars"][i]), 2),
        "entry_price": round(float(columns["entry_price"][i]), 4),
        "won": bool(columns["won"][i]),
        "won_before_surge": bool(columns["won_before_surge"][i]),
        "score": round(float(score), 6),
        "percentile": None if percentile is None else round(float(percentile), 6),
        "timestamp": datetime.fromtimestamp(int(columns["timestamp"][i]), tz=timezone.utc).isoformat(),
        "event_title": event.get("title") or "",
        "question": market.get("question") or market.get("item_title") or "",
        "market_id": market.get("market_id"),
        "event_id": event.get("key"),
        "wallet": wallet,
        "user_name": user_name or "",
        "transaction": tx,
        "relative_size": round(float(columns["relative_size"][i]), 4),
        "longshotness": round(float(-np.log(np.clip(columns["entry_price"][i], 0.001, 0.999))), 4),
        "polymarket_event_url": f"https://polymarket.com/event/{event.get('key')}" if event.get("key") else None,
    }


def top_flagged_nongold(
    flag: np.ndarray,
    score: np.ndarray,
    percentile: np.ndarray | None,
    is_gold: np.ndarray,
    columns: dict,
    events: list,
    markets: list,
    n: int = TOP_N,
) -> list[dict]:
    pool = np.flatnonzero(flag & ~is_gold)
    if not len(pool):
        return []
    # Highest percentile first, then score.
    key = percentile if percentile is not None else score
    order = pool[np.argsort(-key[pool], kind="mergesort")[:n]]
    rows = []
    for rank, i in enumerate(order, start=1):
        row = enrich_row(
            int(i),
            columns,
            events,
            markets,
            float(score[i]),
            None if percentile is None else float(percentile[i]),
        )
        row["rank"] = rank
        rows.append(row)
    return rows


def supervised_models():
    return {
        "logistic": ImbPipeline(
            [
                ("balance", SMOTE(random_state=42, k_neighbors=5)),
                ("scale", RobustScaler(quantile_range=(10.0, 90.0))),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0, class_weight="balanced", max_iter=3000, solver="lbfgs", random_state=42
                    ),
                ),
            ]
        ),
        "random_forest": ImbPipeline(
            [
                ("balance", SMOTE(random_state=42, k_neighbors=5)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=400,
                        max_depth=8,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "xgboost": ImbPipeline(
            [
                ("balance", SMOTE(random_state=42, k_neighbors=5)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=400,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        reg_lambda=1.0,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        scale_pos_weight=1.0,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def main() -> None:
    freeze_path = ROOT / "analysis" / "insider-logit-test-set.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8")) if freeze_path.exists() else None

    columns, events, markets = load_geopolitics_full(100.0)
    print("Scoring unsupervised models...", flush=True)
    score_candidates(columns, training_sample=100_000, random_state=42)
    shared = drop_shared_surge_flags(columns)

    gold = wallet_keys(GOLD_WALLETS)
    wallet_id = columns["wallet_key"].astype(np.uint64)
    is_gold = np.isin(wallet_id, np.array(list(gold.keys()), dtype=np.uint64))

    report = {
        "definition": (
            "Candidate false positives = flagged (or predicted positive) purchases whose wallet "
            "is not in the known gold/public-outlier set. They may be undetected true anomalies."
        ),
        "n_scored": int(len(columns["dollars"])),
        "n_gold": int(is_gold.sum()),
        "shared_surge_dropped": shared,
        "unsupervised": {},
        "supervised": {},
        "flag_counts": {},
    }

    for name in (*MODEL_NAMES, "consensus"):
        flag = columns[f"{name}_flag"]
        score = columns[f"{name}_score"]
        pct = columns.get(f"{name}_percentile")
        fp_mask = flag & ~is_gold
        tp_mask = flag & is_gold
        report["flag_counts"][name] = {
            "flagged_total": int(flag.sum()),
            "flagged_gold": int(tp_mask.sum()),
            "flagged_nongold": int(fp_mask.sum()),
        }
        report["unsupervised"][name] = top_flagged_nongold(
            flag, score, pct, is_gold, columns, events, markets
        )
        print(
            f"  {name}: flagged_nongold={int(fp_mask.sum()):,}  top5_exported={len(report['unsupervised'][name])}",
            flush=True,
        )

    # Supervised: leak-free train, then score a large non-gold pool; FPs = pred>=0.5 & not gold.
    print("Fitting supervised models (leak-free) for FP export...", flush=True)
    values = candidate_features(columns)
    x_all = np.column_stack([values[name] for name in MODEL_FEATURES])
    y_all = is_gold
    name_to_key = {meta["name"]: key for key, meta in gold.items()}
    test_pos_keys = np.array([name_to_key[n] for n in TEST_POSITIVE_NAMES], dtype=np.uint64)

    if freeze:
        test_pos_idx = resolve_indices(columns, freeze["positive_rows"])
        test_neg_idx = resolve_indices(columns, freeze["negative_rows"])
        test_idx = np.sort(np.concatenate([test_pos_idx, test_neg_idx]))
    else:
        test_pos_idx = np.flatnonzero(np.isin(wallet_id, test_pos_keys))
        test_idx = test_pos_idx

    eligible, _audit = leak_free_train_mask(
        wallet_id, columns["event"], columns["market"], y_all, test_idx, test_pos_idx, test_pos_keys
    )
    train_pos = eligible & y_all
    neg_pool = np.flatnonzero(eligible & ~y_all)
    rng = np.random.default_rng(43)
    n_pos = int(train_pos.sum())
    n_neg = min(len(neg_pool), 50 * max(1, n_pos))
    train_neg = rng.choice(neg_pool, size=n_neg, replace=False)
    train_idx = np.sort(np.concatenate([np.flatnonzero(train_pos), train_neg]))

    # Score a manageable non-gold review pool (random 200k) + all gold for TP counts.
    review_neg = rng.choice(np.flatnonzero(~y_all), size=min(200_000, int((~y_all).sum())), replace=False)
    review_idx = np.sort(np.concatenate([review_neg, np.flatnonzero(y_all)]))

    for name, template in supervised_models().items():
        model = clone(template)
        fit_with_safe_smote(model, x_all[train_idx], y_all[train_idx])
        scores = model.predict_proba(x_all[review_idx])[:, 1]
        pred = scores >= 0.5
        gold_review = y_all[review_idx]
        fp_local = np.flatnonzero(pred & ~gold_review)
        report["flag_counts"][name] = {
            "review_pool": int(len(review_idx)),
            "predicted_positive": int(pred.sum()),
            "predicted_gold": int((pred & gold_review).sum()),
            "predicted_nongold": int(len(fp_local)),
            "threshold": 0.5,
        }
        # Rank FPs by score; if none at 0.5, still export top-5 highest-scoring non-gold for review.
        if len(fp_local):
            order = fp_local[np.argsort(-scores[fp_local])[:TOP_N]]
            source = "predicted_positive_nongold"
        else:
            nongold_local = np.flatnonzero(~gold_review)
            order = nongold_local[np.argsort(-scores[nongold_local])[:TOP_N]]
            source = "top_scoring_nongold_below_threshold"
        rows = []
        for rank, local_i in enumerate(order, start=1):
            global_i = int(review_idx[local_i])
            row = enrich_row(global_i, columns, events, markets, float(scores[local_i]), None)
            row["rank"] = rank
            row["source"] = source
            rows.append(row)
        report["supervised"][name] = rows
        print(
            f"  {name}: pred_nongold={report['flag_counts'][name]['predicted_nongold']:,}  "
            f"exported={len(rows)} ({source})",
            flush=True,
        )

    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT}", flush=True)

    # Compact top-5 dump
    print("\n=== TOP 5 CANDIDATE FPs (flagged non-gold) ===", flush=True)
    for family, block in (("UNSUPERVISED", report["unsupervised"]), ("SUPERVISED", report["supervised"])):
        print(f"\n-- {family} --", flush=True)
        for model, rows in block.items():
            print(f"\n{model}:", flush=True)
            for row in rows:
                print(
                    f"  #{row['rank']} ${row['dollars']:,.0f} @ {row['entry_price']:.3f} "
                    f"won={row['won']} score={row['score']:.4f} "
                    f"| {row['user_name'] or row['wallet'][:12]} "
                    f"| {row['event_title'][:60]}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
