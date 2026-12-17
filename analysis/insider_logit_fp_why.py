"""Explain test-set false positives of the strongly regularized logistic model.

A false positive is a frozen-test purchase that is not from a gold wallet and
whose score is at least 0.5. Contributions are scaled-feature times coefficient,
so they add up to the log-odds before the intercept.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "insider-logit-fp-why.json"
sys.path.insert(0, str(ROOT / "analysis"))

from insider_false_positives import enrich_row, load_geopolitics_full  # noqa: E402
from insider_logistic import GOLD_WALLETS, wallet_keys  # noqa: E402
from insider_logit_improve import NEG_PER_POS, RANDOM_STATE, resolve_indices  # noqa: E402
from market_lab.anomaly import MODEL_FEATURES, candidate_features  # noqa: E402

FREEZE = ROOT / "analysis" / "insider-logit-test-set.json"


def main() -> None:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    columns, events, markets = load_geopolitics_full(minimum_dollars=100.0)
    values = candidate_features(columns)
    names = list(MODEL_FEATURES)
    matrix = np.column_stack([values[name] for name in names])
    wallet_id = columns["wallet_key"].astype(np.uint64)
    gold = wallet_keys(GOLD_WALLETS)
    name_to_key = {meta["name"]: key for key, meta in gold.items()}
    y = np.isin(wallet_id, np.array(list(gold), dtype=np.uint64))

    test_pos_idx, _missing_pos = resolve_indices(columns, freeze["positive_rows"])
    test_neg_idx, _missing_neg = resolve_indices(columns, freeze["negative_rows"])
    test_idx = np.sort(np.concatenate([test_pos_idx, test_neg_idx]))
    blocked = np.zeros(len(y), dtype=bool)
    blocked[test_idx] = True
    train_names = [name for name in name_to_key if name not in freeze["protocol"]["test_positive_wallets"]]
    train_keys = np.array([name_to_key[name] for name in train_names if (wallet_id == name_to_key[name]).any()], dtype=np.uint64)

    rng = np.random.default_rng(RANDOM_STATE + 1)
    train_pos = np.flatnonzero(y & ~blocked & np.isin(wallet_id, train_keys))
    train_neg_pool = np.flatnonzero((~y) & ~blocked)
    train_idx = np.sort(np.concatenate([
        train_pos,
        rng.choice(train_neg_pool, size=min(len(train_neg_pool), NEG_PER_POS * len(train_pos)), replace=False),
    ]))

    model = Pipeline([
        ("scale", RobustScaler(quantile_range=(10.0, 90.0))),
        ("logit", LogisticRegression(C=0.001, l1_ratio=0.0, class_weight="balanced", max_iter=4000, solver="lbfgs", random_state=RANDOM_STATE)),
    ])
    model.fit(matrix[train_idx], y[train_idx].astype(np.int32))
    scaled = model.named_steps["scale"].transform(matrix[test_idx])
    coef = model.named_steps["logit"].coef_.ravel()
    intercept = float(model.named_steps["logit"].intercept_[0])
    scores = model.predict_proba(matrix[test_idx])[:, 1]
    contribution = scaled * coef

    order = np.argsort(-np.abs(coef))
    coefficients = [{"feature": names[i], "coef": round(float(coef[i]), 4)} for i in order]

    is_pos = y[test_idx]
    called = scores >= 0.5
    groups = {
        "true_positive": is_pos & called,
        "false_positive": ~is_pos & called,
        "true_negative": ~is_pos & ~called,
        "false_negative": is_pos & ~called,
    }
    group_means = {}
    for label, mask in groups.items():
        group_means[label] = {"n": int(mask.sum())}
        if mask.any():
            for j, name in enumerate(names):
                group_means[label][name] = round(float(np.mean(matrix[test_idx][mask, j])), 4)

    fp_local = np.flatnonzero(~is_pos & called)
    rows = []
    for local in fp_local:
        i = int(test_idx[local])
        detail = enrich_row(i, columns, events, markets, float(scores[local]), None)
        contrib = contribution[local]
        top = np.argsort(-contrib)[:4]
        detail["top_contributions"] = [
            {"feature": names[j], "contribution": round(float(contrib[j]), 3), "raw": round(float(matrix[i, j]), 3)}
            for j in top
        ]
        detail["log_odds"] = round(float(contrib.sum() + intercept), 3)
        rows.append(detail)
    rows.sort(key=lambda row: -row["score"])

    by_wallet: dict[str, dict] = {}
    for row in rows:
        key = row["wallet"]
        slot = by_wallet.setdefault(key, {
            "wallet": key,
            "user_name": row["user_name"],
            "calls": 0,
            "dollars": 0.0,
            "wins": 0,
            "questions": [],
            "scores": [],
        })
        slot["calls"] += 1
        slot["dollars"] += row["dollars"]
        slot["wins"] += int(row["won"])
        slot["scores"].append(row["score"])
        if row["question"] not in slot["questions"]:
            slot["questions"].append(row["question"])
    wallets = sorted(by_wallet.values(), key=lambda slot: -slot["calls"])
    for slot in wallets:
        slot["dollars"] = round(slot["dollars"], 2)
        slot["mean_score"] = round(float(np.mean(slot["scores"])), 4)
        del slot["scores"]

    payload = {
        "model": "RobustScaler + LogisticRegression L2 C=0.001, class_weight=balanced",
        "threshold": 0.5,
        "intercept": round(intercept, 4),
        "coefficients": coefficients,
        "group_means_of_raw_features": group_means,
        "false_positive_purchases": rows,
        "false_positive_wallets": wallets,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"False positives: {len(rows)} purchases, {len(wallets)} wallets", flush=True)
    print("Coefficients:", json.dumps(coefficients[:6]), flush=True)
    for slot in wallets:
        print(f"  {slot['calls']:2}  {slot['user_name'] or slot['wallet'][:10]}  ${slot['dollars']:,.0f}  wins {slot['wins']}", flush=True)
    print(f"Wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
