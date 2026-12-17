"""Try L2/L1 regularization and pre-trade feature products on the existing logit.

Selection uses leave-one-training-wallet-out ROC-AUC. The frozen test wallets
(ricosuave666/Rundeep, Fresh-Iran-0xEFD0) and their frozen negatives are not
used to choose C, the penalty, or the feature set. The chosen fits are scored
on that holdout once.

Products and squares are of values known at the fill. Future surges, wins, and
markouts are not inputs.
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
OUT = ROOT / "analysis" / "insider-logit-improve.json"

NEG_PER_POS = 10
RANDOM_STATE = 42
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
L1_C_GRID = (0.01, 0.1, 1.0)


def metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict:
    pred = scores >= threshold
    tp = int((pred & y_true).sum())
    fp = int((pred & ~y_true).sum())
    tn = int((~pred & ~y_true).sum())
    fn = int((~pred & y_true).sum())
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    pos, neg = scores[y_true], scores[~y_true]
    if len(pos) and len(neg):
        order = np.argsort(scores, kind="mergesort")
        ranks = np.empty(len(scores), dtype=np.float64)
        ranks[order] = np.arange(1, len(scores) + 1)
        auc = (ranks[y_true].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    else:
        auc = float("nan")
    return {
        "balanced_accuracy": round(0.5 * (sens + spec), 4),
        "roc_auc": round(float(auc), 4) if auc == auc else None,
        "recall": round(sens, 4),
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n_pos": int(y_true.sum()),
        "n_neg": int((~y_true).sum()),
    }


def resolve_indices(columns: dict, frozen_rows: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """Map freeze fingerprints onto the current table. Rows dropped by a later price gate are returned aside."""
    index: dict[tuple, list[int]] = {}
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
    missing = []
    for row in frozen_rows:
        key = (row["wallet_key"], row["timestamp"], row["dollars"], row["entry_price"], row["event"], row["market"])
        matches = index.get(key) or []
        if not matches:
            missing.append(row)
            continue
        found.append(matches[0])
    return np.array(found, dtype=np.int64), missing


def designs(values: dict[str, np.ndarray]) -> dict[str, tuple[list[str], np.ndarray]]:
    """Baseline columns plus products and squares. All inputs are pre-trade."""
    names = list(MODEL_FEATURES)
    base = np.column_stack([values[name] for name in names])
    products = {
        "longshot_x_wallet_ratio": values["longshotness"] * values["log_wallet_amount_ratio"],
        "longshot_x_relative_size": values["longshotness"] * values["log_relative_size"],
        "wallet_ratio_x_prior": values["log_wallet_amount_ratio"] * values["log_wallet_prior_trades"],
        "longshot_x_time_left": values["longshotness"] * values["log_hours_to_scheduled_end"],
        "surge_x_pre_move": values["log_pre_volume_surge"] * values["pre_price_move"],
    }
    squares = {f"{name}_sq": values[name] ** 2 for name in ("longshotness", "log_wallet_amount_ratio", "log_relative_size", "pre_price_move")}
    product_names, product_cols = list(products), np.column_stack(list(products.values()))
    square_names, square_cols = list(squares), np.column_stack(list(squares.values()))
    return {
        "baseline": (names, base),
        "interactions": (names + product_names, np.column_stack([base, product_cols])),
        "squares": (names + square_names, np.column_stack([base, square_cols])),
        "combined": (names + product_names + square_names, np.column_stack([base, product_cols, square_cols])),
    }


def fit_predict(x_train, y_train, x_score, penalty: str, C: float) -> np.ndarray:
    solver = "saga" if penalty == "l1" else "lbfgs"
    model = Pipeline(
        [
            ("scale", RobustScaler(quantile_range=(10.0, 90.0))),
            (
                "logit",
                LogisticRegression(
                    C=C,
                    penalty=penalty,
                    class_weight="balanced",
                    max_iter=4000,
                    solver=solver,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train.astype(np.int32))
    return model.predict_proba(x_score)[:, 1]


def undersample(y: np.ndarray, pool: np.ndarray, n_pos: int, rng: np.random.Generator) -> np.ndarray:
    neg = pool[~y[pool]]
    take = min(len(neg), NEG_PER_POS * max(1, n_pos))
    chosen = rng.choice(neg, size=take, replace=False)
    pos = pool[y[pool]]
    return np.sort(np.concatenate([pos, chosen]))


def main() -> None:
    import sys

    sys.path.insert(0, str(ROOT / "analysis"))
    from insider_logistic import GOLD_WALLETS, load_geopolitics_columns, wallet_keys

    if not FREEZE.exists():
        raise SystemExit(f"Missing frozen test set: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))

    print("Loading geopolitics scored purchases...", flush=True)
    columns = load_geopolitics_columns(minimum_dollars=100.0)
    values = candidate_features(columns)
    built = designs(values)
    wallet_id = columns["wallet_key"].astype(np.uint64)
    gold = wallet_keys(GOLD_WALLETS)
    name_to_key = {meta["name"]: key for key, meta in gold.items()}
    key_to_name = {key: meta["name"] for key, meta in gold.items()}
    y = np.isin(wallet_id, np.array(list(gold), dtype=np.uint64))

    test_pos_idx, missing_pos = resolve_indices(columns, freeze["positive_rows"])
    test_neg_idx, missing_neg = resolve_indices(columns, freeze["negative_rows"])
    if len(missing_pos) or len(missing_neg):
        print(
            f"Frozen rows no longer in the scored table: {len(missing_pos)} positives, {len(missing_neg)} negatives. "
            "They stay out of this run. The entry-price gate now drops buys at 0.95 or above.",
            flush=True,
        )
    if not len(test_pos_idx) or not len(test_neg_idx):
        raise SystemExit("Frozen test set did not match any current rows.")
    test_idx = np.sort(np.concatenate([test_pos_idx, test_neg_idx]))
    blocked = np.zeros(len(y), dtype=bool)
    blocked[test_idx] = True

    train_pos_keys = [key for name, key in name_to_key.items() if name not in freeze["protocol"]["test_positive_wallets"] and (wallet_id == key).any()]
    if len(train_pos_keys) < 2:
        raise SystemExit("Need at least two training wallets for leave-one-wallet validation.")

    rng = np.random.default_rng(RANDOM_STATE + 7)
    val_neg_pool = np.flatnonzero((~y) & ~blocked)
    n_val_neg = min(len(val_neg_pool), NEG_PER_POS * int((y & ~blocked).sum()))
    val_neg = rng.choice(val_neg_pool, size=n_val_neg, replace=False)
    val_blocked = blocked.copy()
    val_blocked[val_neg] = True

    specs: list[tuple[str, str, float]] = []
    for feature_set in built:
        for C in C_GRID:
            specs.append((feature_set, "l2", C))
        if feature_set == "baseline":
            for C in L1_C_GRID:
                specs.append((feature_set, "l1", C))

    print(f"Validating {len(specs)} settings on {len(train_pos_keys)} training wallets.", flush=True)
    rows = []
    for feature_set, penalty, C in specs:
        _names, matrix = built[feature_set]
        fold_aucs = []
        fold_bas = []
        for held in train_pos_keys:
            fold_rng = np.random.default_rng(RANDOM_STATE + int(held % 10_000))
            train_pool = np.flatnonzero(~val_blocked & (wallet_id != held) & (y | ~y))
            train_pool = train_pool[(y[train_pool] & np.isin(wallet_id[train_pool], np.array(train_pos_keys, dtype=np.uint64))) | ~y[train_pool]]
            n_pos = int((y[train_pool]).sum())
            if n_pos < 5:
                continue
            train_idx = undersample(y, train_pool, n_pos, fold_rng)
            score_idx = np.sort(np.concatenate([np.flatnonzero(y & (wallet_id == held)), val_neg]))
            scores = fit_predict(matrix[train_idx], y[train_idx], matrix[score_idx], penalty, C)
            fold = metrics(y[score_idx], scores)
            fold_aucs.append(fold["roc_auc"])
            fold_bas.append(fold["balanced_accuracy"])
        record = {
            "features": feature_set,
            "penalty": penalty,
            "C": C,
            "val_roc_auc": round(float(np.mean(fold_aucs)), 4) if fold_aucs else None,
            "val_balanced_accuracy": round(float(np.mean(fold_bas)), 4) if fold_bas else None,
            "folds": len(fold_aucs),
        }
        rows.append(record)
        print(f"  {feature_set:14} {penalty} C={C:<7} val AUC {record['val_roc_auc']}  val BA {record['val_balanced_accuracy']}", flush=True)

    def better(candidate: dict, incumbent: dict | None) -> bool:
        if incumbent is None or candidate["val_roc_auc"] is None:
            return incumbent is None and candidate["val_roc_auc"] is not None
        return candidate["val_roc_auc"] > incumbent["val_roc_auc"]

    default = next(row for row in rows if row["features"] == "baseline" and row["penalty"] == "l2" and row["C"] == 1.0)
    reg_choice = None
    feat_choice = None
    combo_choice = None
    for row in rows:
        if row["features"] == "baseline":
            if better(row, reg_choice):
                reg_choice = row
        if row["penalty"] == "l2" and row["C"] == 1.0:
            if better(row, feat_choice):
                feat_choice = row
        if row["features"] != "baseline" and not (row["penalty"] == "l2" and row["C"] == 1.0):
            if better(row, combo_choice):
                combo_choice = row

    # Final refit matches the original holdout recipe, then scores the frozen test once.
    final_rng = np.random.default_rng(RANDOM_STATE + 1)
    train_pos = np.flatnonzero(y & ~blocked & np.isin(wallet_id, np.array(train_pos_keys, dtype=np.uint64)))
    train_neg_pool = np.flatnonzero((~y) & ~blocked)
    n_train_neg = min(len(train_neg_pool), NEG_PER_POS * len(train_pos))
    train_idx = np.sort(np.concatenate([train_pos, final_rng.choice(train_neg_pool, size=n_train_neg, replace=False)]))

    chosen = {
        "default": default,
        "regularization": reg_choice,
        "feature_engineering": feat_choice,
        "combination": combo_choice,
    }
    test_report = {}
    for label, choice in chosen.items():
        names, matrix = built[choice["features"]]
        scores = fit_predict(matrix[train_idx], y[train_idx], matrix[test_idx], choice["penalty"], choice["C"])
        test_report[label] = {**choice, "test": metrics(y[test_idx], scores), "n_features": len(names)}
        print(
            f"TEST {label}: {choice['features']} {choice['penalty']} C={choice['C']} "
            f"AUC {test_report[label]['test']['roc_auc']} BA {test_report[label]['test']['balanced_accuracy']}",
            flush=True,
        )

    payload = {
        "selection": "Highest mean leave-one-training-wallet-out ROC-AUC. Frozen test rows were not used to choose.",
        "frozen_rows_dropped": {"positives": len(missing_pos), "negatives": len(missing_neg)},
        "validation_negatives": int(len(val_neg)),
        "training_wallets": [key_to_name[np.uint64(key)] for key in train_pos_keys],
        "grid": rows,
        "selected": test_report,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
