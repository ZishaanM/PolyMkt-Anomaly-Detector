"""Supervised logistic regression for insider-like purchases.

Positives are buys from publicly identified insider/suspect wallets.
Negatives are other scored geopolitics purchases. Class imbalance is handled by
random undersampling of the majority class (with a balanced class_weight fit as
a comparison). Evaluation is leave-one-positive-wallet-out so a wallet's own
trades never train the model that scores them.

Only pre-outcome features are used (same set as MODEL_FEATURES).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from market_lab.anomaly import (
    MODEL_FEATURES,
    DetectorConfig,
    build_feature_cache,
    candidate_features,
    default_workers,
    derive_columns,
    key64,
    wallet_history,
    _load_candidates,
    _read_meta,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "insider-logistic-report.json"

# Charged / press-linked wallets. Keys are full Polymarket proxy addresses.
GOLD_WALLETS = {
    "0x31a56e9e690c621ed21de08cb559e9524cdb8ed9": {"name": "Burdensome-Mix", "tier": "charged"},
    "0x0afc7ce56285bde1fbe3a75efaffdfc86d6530b2": {"name": "ricosuave666/Rundeep", "tier": "charged-linked"},
    "0xa4eb52229991c074bc560f825bf2776d77acd010": {"name": "nothingeverhappens911", "tier": "suspect"},
    "0x1fa1be3eab546e06e4290839bf4c1d7abfbf1fa9": {"name": "Bubblemaps-linked", "tier": "suspect"},
    "0xfe6eee00d36717359578ddb4d6e091d56bc9074e": {"name": "Skoobidoobnj", "tier": "suspect"},
    "0x6baf05d193692bb208d616709e27442c910a94c5": {"name": "SBet365", "tier": "suspect"},
    "0xefd06d1a6cc221b747890dce15f00bf05742bf24": {"name": "Fresh-Iran-0xEFD0", "tier": "suspect"},
}

# Majority:minority after undersampling. 10 keeps rare positives informative without
# drowning the fit in ordinary flow.
NEG_PER_POS = 10
RANDOM_STATE = 42


def wallet_keys(addresses: dict[str, dict]) -> dict[np.uint64, dict]:
    prefixes = [address.lower()[:18] for address in addresses]
    keys = key64(prefixes)
    return {np.uint64(key): meta for key, meta in zip(keys, addresses.values())}


def _metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict:
    pred = scores >= threshold
    tp = int((pred & y_true).sum())
    fp = int((pred & ~y_true).sum())
    tn = int((~pred & ~y_true).sum())
    fn = int((~pred & y_true).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # ROC AUC via Mann-Whitney on scores
    pos = scores[y_true]
    neg = scores[~y_true]
    if len(pos) and len(neg):
        # P(score_pos > score_neg) + 0.5 P(tie)
        order = np.argsort(scores, kind="mergesort")
        ranks = np.empty(len(scores), dtype=np.float64)
        ranks[order] = np.arange(1, len(scores) + 1)
        auc = (ranks[y_true].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    else:
        auc = float("nan")
    return {
        "n_pos": int(y_true.sum()),
        "n_neg": int((~y_true).sum()),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(float(auc), 4) if auc == auc else None,
        "score_pos_mean": round(float(pos.mean()), 4) if len(pos) else None,
        "score_neg_mean": round(float(neg.mean()), 4) if len(neg) else None,
    }


def _undersample(y: np.ndarray, rng: np.random.Generator, neg_per_pos: int) -> np.ndarray:
    pos = np.flatnonzero(y)
    neg = np.flatnonzero(~y)
    if not len(pos):
        raise ValueError("No positive trades found for the gold wallets in this sample.")
    take_neg = min(len(neg), neg_per_pos * len(pos))
    chosen_neg = rng.choice(neg, size=take_neg, replace=False) if take_neg else np.zeros(0, dtype=np.int64)
    return np.sort(np.concatenate([pos, chosen_neg]))


def _fit_logit(x: np.ndarray, y: np.ndarray, class_weight):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import RobustScaler

    model = Pipeline(
        [
            ("scale", RobustScaler(quantile_range=(10.0, 90.0))),
            (
                "logit",
                LogisticRegression(
                    C=1.0,
                    class_weight=class_weight,
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    model.fit(x, y.astype(np.int32))
    return model


def _coefficients(model, feature_names: list[str]) -> list[dict]:
    logit = model.named_steps["logit"]
    coef = logit.coef_.ravel()
    order = np.argsort(-np.abs(coef))
    return [
        {"feature": feature_names[i], "coef": round(float(coef[i]), 4), "odds_mult_per_scaled_unit": round(float(math.exp(coef[i])), 4)}
        for i in order
    ]


def leave_one_wallet_out(
    x: np.ndarray,
    y: np.ndarray,
    wallet_id: np.ndarray,
    positive_wallets: list[np.uint64],
    feature_names: list[str],
    neg_per_pos: int,
    class_weight,
) -> dict:
    rng = np.random.default_rng(RANDOM_STATE)
    folds = []
    all_scores = np.full(len(y), np.nan)
    all_in_test = np.zeros(len(y), dtype=np.bool_)

    for held in positive_wallets:
        test_pos = y & (wallet_id == held)
        if not test_pos.any():
            continue
        # Train pool: all other positives + negatives (no held-wallet rows).
        train_pool = (~(wallet_id == held))
        train_y = y[train_pool]
        if not train_y.any() or not (~train_y).any():
            continue
        # Map back to global indices for undersample then fit.
        pool_idx = np.flatnonzero(train_pool)
        local_y = y[pool_idx]
        keep_local = _undersample(local_y, rng, neg_per_pos)
        train_idx = pool_idx[keep_local]

        # Test: held positives + a fresh negative sample (same ratio), excluding train negatives overlap preference.
        test_neg_pool = np.flatnonzero((~y) & (wallet_id != held))
        n_test_neg = min(len(test_neg_pool), neg_per_pos * int(test_pos.sum()))
        test_neg = rng.choice(test_neg_pool, size=n_test_neg, replace=False) if n_test_neg else np.zeros(0, dtype=np.int64)
        test_idx = np.sort(np.concatenate([np.flatnonzero(test_pos), test_neg]))

        model = _fit_logit(x[train_idx], y[train_idx], class_weight)
        scores = model.predict_proba(x[test_idx])[:, 1]
        all_scores[test_idx] = scores
        all_in_test[test_idx] = True
        fold_metrics = _metrics(y[test_idx], scores)
        fold_metrics["held_wallet"] = int(held)
        fold_metrics["train_rows"] = int(len(train_idx))
        fold_metrics["train_pos"] = int(y[train_idx].sum())
        folds.append(fold_metrics)

    # Aggregate only rows that appeared in some test fold (positives once; negatives may repeat across folds — use last score).
    covered = all_in_test & np.isfinite(all_scores)
    # For aggregate, score each positive once; for negatives take rows that were tested at least once.
    agg = _metrics(y[covered], all_scores[covered]) if covered.any() else {}
    return {"folds": folds, "aggregate_tested_rows": agg, "n_folds": len(folds)}


def load_geopolitics_columns(minimum_dollars: float = 100.0) -> dict[str, np.ndarray]:
    """Feature-cache geopolitics and return scored purchase columns (no anomaly models)."""
    from concurrent.futures import ProcessPoolExecutor

    root = ROOT / "data"
    cache = ROOT / "analysis" / "features"
    config = DetectorConfig()
    if minimum_dollars < config.feature_floor_dollars:
        raise ValueError("minimum_dollars below feature floor")
    workers = min(4, default_workers())
    log = lambda message: print(message, flush=True)
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        log(f"geopolitics: checking cached features ({workers} worker processes).")
        shards, _counts = build_feature_cache(
            root,
            "geopolitics",
            cache,
            config,
            raw_directory=root / "raw",
            pool=pool,
            log=log,
        )
    finally:
        if pool is not None:
            pool.shutdown()
    metas = {path: _read_meta(path) for path in shards}
    keep_markets = {path: np.ones(len(metas[path]["markets"]), dtype=np.bool_) for path in shards}
    log("Building wallet history for geopolitics.")
    history = wallet_history(shards, keep_markets)
    columns, _events, _markets, left_out = _load_candidates(
        shards, metas, keep_markets, history, minimum_dollars, config
    )
    log(f"Loaded candidates: {len(columns['dollars']):,} ({left_out})")
    columns["event_markets"] = np.array(
        [event["market_count"] for event in _events], dtype=np.int32
    )[columns["event"]]
    derive_columns(columns, config)
    return columns


def main() -> None:
    from sklearn.linear_model import LogisticRegression  # noqa: F401 — fail fast if missing

    gold = wallet_keys(GOLD_WALLETS)
    print(f"Gold wallets keyed: {len(gold)}", flush=True)

    print("Loading geopolitics candidates (feature cache rebuilds new months only)...", flush=True)
    columns = load_geopolitics_columns(minimum_dollars=100.0)
    values = candidate_features(columns)
    feature_names = list(MODEL_FEATURES)
    x = np.column_stack([values[name] for name in feature_names])
    wallet_id = columns["wallet_key"].astype(np.uint64)
    y = np.isin(wallet_id, np.array(list(gold.keys()), dtype=np.uint64))

    # Attach names for reporting.
    key_to_name = {key: meta["name"] for key, meta in gold.items()}
    pos_wallets = sorted({np.uint64(w) for w in wallet_id[y]}, key=int)
    print(
        f"Scored purchases={len(y):,} positives={int(y.sum()):,} "
        f"({100 * y.mean():.4f}%) across {len(pos_wallets)} gold wallets present",
        flush=True,
    )
    per_wallet = []
    for key in pos_wallets:
        n = int((wallet_id == key).sum())
        per_wallet.append({"wallet_key": int(key), "name": key_to_name.get(key, "unknown"), "purchases": n})
        print(f"  {key_to_name.get(key, key)}: {n} scored purchases", flush=True)

    if not y.any():
        raise SystemExit("No gold-wallet purchases in the scored set; cannot fit.")

    rng = np.random.default_rng(RANDOM_STATE)
    balanced_idx = _undersample(y, rng, NEG_PER_POS)
    print(
        f"Undersampled training slice: {len(balanced_idx):,} rows "
        f"({int(y[balanced_idx].sum())} pos / {int((~y[balanced_idx]).sum())} neg)",
        flush=True,
    )

    report = {
        "unit": "purchase (buy fill aggregated to wallet×tx×market×side)",
        "category": "geopolitics",
        "features": feature_names,
        "neg_per_pos": NEG_PER_POS,
        "scored_purchases": int(len(y)),
        "positives": int(y.sum()),
        "positive_rate": round(float(y.mean()), 6),
        "positives_by_wallet": per_wallet,
        "gold_wallets": {meta["name"]: {"address_prefix": addr[:18], "tier": meta["tier"]} for addr, meta in GOLD_WALLETS.items()},
    }

    for label, weight in (("undersample_only", None), ("undersample_plus_balanced_weights", "balanced")):
        print(f"\n=== Fit: {label} ===", flush=True)
        model = _fit_logit(x[balanced_idx], y[balanced_idx], weight)
        train_scores = model.predict_proba(x[balanced_idx])[:, 1]
        in_sample = _metrics(y[balanced_idx], train_scores)
        # Score full population for ranking diagnostics (not a fair accuracy).
        full_scores = model.predict_proba(x)[:, 1]
        # How many true positives sit in the top 1% of all scores?
        top = full_scores >= np.quantile(full_scores, 0.99)
        enrichment = {
            "top1pct_rows": int(top.sum()),
            "top1pct_positives": int((top & y).sum()),
            "top1pct_precision": round(float((top & y).sum() / max(1, top.sum())), 4),
            "baseline_positive_rate": round(float(y.mean()), 6),
        }
        loo = leave_one_wallet_out(x, y, wallet_id, pos_wallets, feature_names, NEG_PER_POS, weight)
        coefs = _coefficients(model, feature_names)
        print("in-sample", in_sample, flush=True)
        print("top1% enrichment", enrichment, flush=True)
        print("LOO aggregate", loo.get("aggregate_tested_rows"), flush=True)
        print("top coefficients", coefs[:5], flush=True)
        report[label] = {
            "in_sample_undersampled": in_sample,
            "population_top1pct_enrichment": enrichment,
            "leave_one_wallet_out": loo,
            "coefficients": coefs,
            "intercept": round(float(model.named_steps["logit"].intercept_[0]), 4),
        }

    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
