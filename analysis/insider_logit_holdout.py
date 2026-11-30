"""Freeze a signed-off holdout test set, train logistic regression, report test accuracy.

Test protocol (do not change once freeze file exists):
  - Positive test = every scored purchase from these wallets (held out entirely):
      ricosuave666/Rundeep, Fresh-Iran-0xEFD0
  - Negative test = NEG_PER_POS × (# test positives) random non-gold purchases,
      drawn once with RANDOM_STATE and stored by fingerprint.
  - Train = remaining gold-wallet purchases + undersampled non-test negatives.
  - Model = RobustScaler + LogisticRegression(class_weight='balanced').

Re-running this script reuses analysis/insider-logit-test-set.json if present.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from market_lab.anomaly import MODEL_FEATURES, candidate_features

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "analysis" / "insider-logit-test-set.json"
RESULT = ROOT / "analysis" / "insider-logit-holdout-result.json"

NEG_PER_POS = 10
RANDOM_STATE = 42

# Held out for final test — not used in training.
TEST_POSITIVE_NAMES = ("ricosuave666/Rundeep", "Fresh-Iran-0xEFD0")


def _metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict:
    pred = scores >= threshold
    tp = int((pred & y_true).sum())
    fp = int((pred & ~y_true).sum())
    tn = int((~pred & ~y_true).sum())
    fn = int((~pred & y_true).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    acc = float((pred == y_true).mean()) if len(y_true) else 0.0
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    pos = scores[y_true]
    neg = scores[~y_true]
    if len(pos) and len(neg):
        order = np.argsort(scores, kind="mergesort")
        ranks = np.empty(len(scores), dtype=np.float64)
        ranks[order] = np.arange(1, len(scores) + 1)
        auc = (ranks[y_true].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    else:
        auc = float("nan")
    return {
        "n": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "n_neg": int((~y_true).sum()),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(0.5 * (sens + spec), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(float(auc), 4) if auc == auc else None,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "threshold": threshold,
        "score_pos_mean": round(float(pos.mean()), 4) if len(pos) else None,
        "score_neg_mean": round(float(neg.mean()), 4) if len(neg) else None,
    }


def fingerprints(columns: dict, idx: np.ndarray) -> list[dict]:
    rows = []
    for i in idx.tolist():
        rows.append(
            {
                "i": int(i),
                "wallet_key": int(columns["wallet_key"][i]),
                "timestamp": int(columns["timestamp"][i]),
                "dollars": round(float(columns["dollars"][i]), 6),
                "entry_price": round(float(columns["entry_price"][i]), 6),
                "event": int(columns["event"][i]),
                "market": int(columns["market"][i]),
            }
        )
    return rows


def resolve_indices(columns: dict, frozen_rows: list[dict]) -> np.ndarray:
    """Map frozen fingerprints back to current column indices."""
    index = {}
    for i in range(len(columns["dollars"])):
        key = (
            int(columns["wallet_key"][i]),
            int(columns["timestamp"][i]),
            round(float(columns["dollars"][i]), 6),
            round(float(columns["entry_price"][i]), 6),
            int(columns["event"][i]),
            int(columns["market"][i]),
        )
        index.setdefault(key, []).append(i)
    found = []
    missing = 0
    for row in frozen_rows:
        key = (
            row["wallet_key"],
            row["timestamp"],
            row["dollars"],
            row["entry_price"],
            row["event"],
            row["market"],
        )
        matches = index.get(key) or []
        if not matches:
            missing += 1
            continue
        found.append(matches[0])
    if missing:
        raise RuntimeError(f"{missing} frozen test rows no longer match the feature table; rebuild freeze.")
    return np.array(found, dtype=np.int64)


def main() -> None:
    import sys

    sys.path.insert(0, str(ROOT / "analysis"))
    from insider_logistic import GOLD_WALLETS, load_geopolitics_columns, wallet_keys

    print("Loading geopolitics scored purchases...", flush=True)
    columns = load_geopolitics_columns(minimum_dollars=100.0)
    values = candidate_features(columns)
    feature_names = list(MODEL_FEATURES)
    x = np.column_stack([values[name] for name in feature_names])
    wallet_id = columns["wallet_key"].astype(np.uint64)

    gold = wallet_keys(GOLD_WALLETS)
    name_to_key = {meta["name"]: key for key, meta in gold.items()}
    key_to_name = {key: meta["name"] for key, meta in gold.items()}
    y = np.isin(wallet_id, np.array(list(gold.keys()), dtype=np.uint64))

    test_pos_keys = []
    for name in TEST_POSITIVE_NAMES:
        if name not in name_to_key:
            raise SystemExit(f"Test wallet {name} not in gold map")
        test_pos_keys.append(name_to_key[name])
    test_pos_keys_arr = np.array(test_pos_keys, dtype=np.uint64)

    present = [name for name in TEST_POSITIVE_NAMES if (wallet_id == name_to_key[name]).any()]
    print(f"Test-positive wallets present in data: {present}", flush=True)

    if FREEZE.exists():
        freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
        print(f"Reusing frozen test set from {FREEZE}", flush=True)
        test_pos_idx = resolve_indices(columns, freeze["positive_rows"])
        test_neg_idx = resolve_indices(columns, freeze["negative_rows"])
    else:
        rng = np.random.default_rng(RANDOM_STATE)
        test_pos_idx = np.flatnonzero(np.isin(wallet_id, test_pos_keys_arr))
        if not len(test_pos_idx):
            raise SystemExit("No purchases for the designated test-positive wallets.")
        neg_pool = np.flatnonzero(~y)
        n_neg = min(len(neg_pool), NEG_PER_POS * len(test_pos_idx))
        test_neg_idx = np.sort(rng.choice(neg_pool, size=n_neg, replace=False))
        freeze = {
            "protocol": {
                "description": (
                    "Final holdout: all scored purchases from ricosuave666/Rundeep and "
                    "Fresh-Iran-0xEFD0, plus 10 non-gold negatives per test positive, "
                    "sampled once with seed 42. Training never sees these rows."
                ),
                "test_positive_wallets": list(TEST_POSITIVE_NAMES),
                "neg_per_pos": NEG_PER_POS,
                "random_state": RANDOM_STATE,
                "category": "geopolitics",
                "minimum_dollars": 100.0,
                "features": feature_names,
                "model": "RobustScaler(10-90) + LogisticRegression(C=1, class_weight=balanced, lbfgs)",
            },
            "positive_rows": fingerprints(columns, test_pos_idx),
            "negative_rows": fingerprints(columns, test_neg_idx),
            "counts": {
                "n_pos": int(len(test_pos_idx)),
                "n_neg": int(len(test_neg_idx)),
                "positives_by_wallet": {
                    key_to_name[np.uint64(k)]: int((wallet_id[test_pos_idx] == k).sum())
                    for k in test_pos_keys
                    if (wallet_id[test_pos_idx] == k).any()
                },
            },
            "signed_off": False,
            "sign_off_note": "Set signed_off=true in this file after human review of protocol + counts.",
        }
        FREEZE.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
        print(f"Froze test set → {FREEZE}", flush=True)

    test_idx = np.sort(np.concatenate([test_pos_idx, test_neg_idx]))
    test_mask = np.zeros(len(y), dtype=bool)
    test_mask[test_idx] = True

    # Train positives: gold wallets not in the test-positive list.
    train_pos = y & ~np.isin(wallet_id, test_pos_keys_arr) & ~test_mask
    train_neg_pool = (~y) & ~test_mask
    rng = np.random.default_rng(RANDOM_STATE + 1)
    n_train_pos = int(train_pos.sum())
    neg_candidates = np.flatnonzero(train_neg_pool)
    n_train_neg = min(len(neg_candidates), NEG_PER_POS * max(1, n_train_pos))
    train_neg = rng.choice(neg_candidates, size=n_train_neg, replace=False)
    train_idx = np.sort(np.concatenate([np.flatnonzero(train_pos), train_neg]))

    print(
        f"Train {len(train_idx)} (pos={n_train_pos}, neg={n_train_neg}); "
        f"Test {len(test_idx)} (pos={int(y[test_idx].sum())}, neg={int((~y[test_idx]).sum())})",
        flush=True,
    )

    model = Pipeline(
        [
            ("scale", RobustScaler(quantile_range=(10.0, 90.0))),
            (
                "logit",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    model.fit(x[train_idx], y[train_idx].astype(np.int32))
    train_scores = model.predict_proba(x[train_idx])[:, 1]
    test_scores = model.predict_proba(x[test_idx])[:, 1]

    train_metrics = _metrics(y[train_idx], train_scores)
    test_metrics = _metrics(y[test_idx], test_scores)

    # Per test-positive wallet breakdown on the test positives only (plus shared negatives).
    by_wallet = []
    for key in test_pos_keys:
        name = key_to_name[np.uint64(key)]
        pos_i = test_idx[wallet_id[test_idx] == key]
        if not len(pos_i):
            continue
        # Score this wallet's positives against the frozen test negatives.
        combo = np.concatenate([pos_i, test_neg_idx])
        by_wallet.append(
            {
                "wallet": name,
                "metrics": _metrics(y[combo], model.predict_proba(x[combo])[:, 1]),
            }
        )

    coef = model.named_steps["logit"].coef_.ravel()
    order = np.argsort(-np.abs(coef))
    coefficients = [
        {"feature": feature_names[i], "coef": round(float(coef[i]), 4)} for i in order
    ]

    result = {
        "freeze_file": str(FREEZE),
        "signed_off": bool(freeze.get("signed_off")),
        "protocol": freeze["protocol"],
        "train": {
            "n": int(len(train_idx)),
            "positives_by_wallet": {
                key_to_name[np.uint64(k)]: int((wallet_id[train_idx] == k).sum())
                for k in sorted({np.uint64(w) for w in wallet_id[train_idx][y[train_idx]]})
            },
            "metrics": train_metrics,
        },
        "test": {
            "n": int(len(test_idx)),
            "positives_by_wallet": freeze["counts"]["positives_by_wallet"],
            "metrics": test_metrics,
            "by_wallet_vs_shared_negatives": by_wallet,
        },
        "coefficients": coefficients,
    }
    RESULT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\n=== TRAIN ===", json.dumps(train_metrics, indent=2), flush=True)
    print("\n=== TEST (signed-off holdout) ===", json.dumps(test_metrics, indent=2), flush=True)
    print(f"\nWrote {RESULT}", flush=True)
    if not freeze.get("signed_off"):
        print(
            "\nSign-off: review analysis/insider-logit-test-set.json, then set "
            '"signed_off": true when you accept this freeze.',
            flush=True,
        )


if __name__ == "__main__":
    main()
