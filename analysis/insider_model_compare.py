"""Compare logistic / Random Forest / XGBoost on the frozen insider holdout.

Leakage controls (training never sees test identity or shared news context):
  - No row whose wallet appears in the frozen test set.
  - No row in an event (or market) that contains a test-positive purchase.
  - Frozen test rows themselves are excluded.
  - SMOTE / RobustScaler fit on train only (imblearn Pipeline).
  - Threshold tuning uses a train-internal validation split, never the test set.

Imbalance handling (train only):
  - Broader negative pool (NEG_POOL_PER_POS) then SMOTE to ~1:1.
  - class_weight / balanced_subsample as a second lever.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from market_lab.anomaly import MODEL_FEATURES, candidate_features

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "analysis" / "insider-logit-test-set.json"
OUT = ROOT / "analysis" / "insider-model-compare.json"

NEG_POOL_PER_POS = 50
RANDOM_STATE = 42
TEST_POSITIVE_NAMES = ("ricosuave666/Rundeep", "Fresh-Iran-0xEFD0")


def metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict:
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
    pos, neg = scores[y_true], scores[~y_true]
    if len(pos) and len(neg):
        order = np.argsort(scores, kind="mergesort")
        ranks = np.empty(len(scores), dtype=np.float64)
        ranks[order] = np.arange(1, len(scores) + 1)
        auc = (ranks[y_true].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    else:
        auc = float("nan")
    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(0.5 * (sens + spec), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(float(auc), 4) if auc == auc else None,
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n_pos": int(y_true.sum()),
        "n_neg": int((~y_true).sum()),
    }


def best_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    best_t, best_v = 0.5, -1.0
    for thr in np.linspace(0.05, 0.95, 37):
        pred = scores >= thr
        tp = (pred & y_true).sum()
        fn = (~pred & y_true).sum()
        tn = (~pred & ~y_true).sum()
        fp = (pred & ~y_true).sum()
        sens = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        value = 0.5 * (sens + spec)
        if value > best_v:
            best_v, best_t = value, float(thr)
    return best_t


def resolve_indices(columns: dict, frozen_rows: list[dict]) -> np.ndarray:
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
        raise RuntimeError(f"{missing} frozen test rows missing from feature table")
    return np.array(found, dtype=np.int64)


def make_sampler(n_pos: int):
    if n_pos < 2:
        return None
    k = min(5, n_pos - 1)
    return SMOTE(random_state=RANDOM_STATE, k_neighbors=k)


def make_models() -> dict:
    smote_k_note = "SMOTE inside ImbPipeline (fit only)"
    return {
        "logistic": (
            ImbPipeline(
                [
                    ("balance", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
                    ("scale", RobustScaler(quantile_range=(10.0, 90.0))),
                    (
                        "clf",
                        LogisticRegression(
                            C=1.0,
                            class_weight="balanced",
                            max_iter=3000,
                            solver="lbfgs",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            smote_k_note,
        ),
        "random_forest": (
            ImbPipeline(
                [
                    ("balance", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=400,
                            max_depth=8,
                            min_samples_leaf=2,
                            class_weight="balanced_subsample",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            smote_k_note,
        ),
        "xgboost": (
            ImbPipeline(
                [
                    ("balance", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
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
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            smote_k_note,
        ),
    }


def score_model(model, x: np.ndarray) -> np.ndarray:
    return model.predict_proba(x)[:, 1]


def fit_with_safe_smote(pipeline: ImbPipeline, x: np.ndarray, y: np.ndarray) -> str:
    """Fit pipeline; fall back to RandomOverSampler if SMOTE cannot run."""
    n_pos = int(y.sum())
    k = min(5, max(1, n_pos - 1))
    balancer = pipeline.named_steps["balance"]
    if isinstance(balancer, SMOTE):
        balancer.set_params(k_neighbors=k)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline.fit(x, y.astype(np.int32))
        return f"SMOTE(k_neighbors={k})"
    except ValueError:
        steps = [("balance", RandomOverSampler(random_state=RANDOM_STATE))] + [
            (name, step) for name, step in pipeline.steps[1:]
        ]
        alt = ImbPipeline(steps)
        alt.fit(x, y.astype(np.int32))
        # Mutate caller's pipeline to the fitted fallback by copying steps.
        pipeline.steps = alt.steps
        return "RandomOverSampler"


def tune_threshold_on_train(model_factory, x: np.ndarray, y: np.ndarray) -> float:
    """Hold out 20% of raw train (stratified) for threshold only; never touches test."""
    if y.sum() < 5 or (~y).sum() < 5:
        return 0.5
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    fit_idx, val_idx = next(splitter.split(x, y.astype(np.int32)))
    model = model_factory()
    fit_with_safe_smote(model, x[fit_idx], y[fit_idx])
    val_scores = score_model(model, x[val_idx])
    return best_threshold(y[val_idx], val_scores)


def leak_free_train_mask(
    wallet_id: np.ndarray,
    event: np.ndarray,
    market: np.ndarray,
    y: np.ndarray,
    test_idx: np.ndarray,
    test_pos_idx: np.ndarray,
    test_pos_keys: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Rows allowed in training under wallet + event/market isolation from the holdout."""
    test_mask = np.zeros(len(y), dtype=bool)
    test_mask[test_idx] = True

    test_wallets = np.unique(wallet_id[test_idx])
    test_pos_events = np.unique(event[test_pos_idx])
    test_pos_markets = np.unique(market[test_pos_idx])

    blocked_wallet = np.isin(wallet_id, test_wallets)
    blocked_event = np.isin(event, test_pos_events)
    blocked_market = np.isin(market, test_pos_markets)
    # Also drop any remaining trades from the held-out positive wallets (belt + suspenders).
    blocked_test_pos_wallet = np.isin(wallet_id, test_pos_keys)

    eligible = ~(test_mask | blocked_wallet | blocked_event | blocked_market | blocked_test_pos_wallet)
    audit = {
        "n_rows_total": int(len(y)),
        "n_test_rows": int(test_mask.sum()),
        "n_test_wallets": int(len(test_wallets)),
        "n_test_pos_events": int(len(test_pos_events)),
        "n_test_pos_markets": int(len(test_pos_markets)),
        "blocked_by_test_row": int(test_mask.sum()),
        "blocked_by_test_wallet": int(blocked_wallet.sum()),
        "blocked_by_test_pos_event": int(blocked_event.sum()),
        "blocked_by_test_pos_market": int(blocked_market.sum()),
        "eligible_train_rows": int(eligible.sum()),
        "eligible_train_pos": int((eligible & y).sum()),
        "eligible_train_neg": int((eligible & ~y).sum()),
        "rules": [
            "exclude frozen test rows",
            "exclude any wallet that appears in the frozen test set",
            "exclude any event that contains a test-positive purchase",
            "exclude any market that contains a test-positive purchase",
            "exclude held-out positive wallets entirely",
            "SMOTE and scalers fit on train only",
            "threshold tuned on stratified 20% train holdout only",
        ],
    }
    return eligible, audit


def main() -> None:
    import sys

    sys.path.insert(0, str(ROOT / "analysis"))
    from insider_logistic import GOLD_WALLETS, load_geopolitics_columns, wallet_keys

    if not FREEZE.exists():
        raise SystemExit(f"Missing freeze file {FREEZE}; run insider_logit_holdout.py first.")

    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    print("Loading features...", flush=True)
    columns = load_geopolitics_columns(minimum_dollars=100.0)
    values = candidate_features(columns)
    feature_names = list(MODEL_FEATURES)
    x_all = np.column_stack([values[name] for name in feature_names])
    wallet_id = columns["wallet_key"].astype(np.uint64)
    event = columns["event"]
    market = columns["market"]

    gold = wallet_keys(GOLD_WALLETS)
    name_to_key = {meta["name"]: key for key, meta in gold.items()}
    key_to_name = {key: meta["name"] for key, meta in gold.items()}
    y_all = np.isin(wallet_id, np.array(list(gold.keys()), dtype=np.uint64))

    test_pos_keys = np.array([name_to_key[n] for n in TEST_POSITIVE_NAMES], dtype=np.uint64)
    test_pos_idx = resolve_indices(columns, freeze["positive_rows"])
    test_neg_idx = resolve_indices(columns, freeze["negative_rows"])
    test_idx = np.sort(np.concatenate([test_pos_idx, test_neg_idx]))

    eligible, audit = leak_free_train_mask(
        wallet_id, event, market, y_all, test_idx, test_pos_idx, test_pos_keys
    )
    print("Leakage audit:", json.dumps(audit, indent=2), flush=True)

    # Verify no leakage slipped through.
    assert not np.intersect1d(wallet_id[eligible], wallet_id[test_idx]).size
    assert not np.intersect1d(event[eligible], event[test_pos_idx]).size
    assert not np.intersect1d(market[eligible], market[test_pos_idx]).size
    assert not np.isin(wallet_id[eligible], test_pos_keys).any()

    train_pos = eligible & y_all
    neg_pool = np.flatnonzero(eligible & ~y_all)
    rng = np.random.default_rng(RANDOM_STATE + 1)
    n_train_pos = int(train_pos.sum())
    if n_train_pos < 2:
        raise SystemExit(
            f"Only {n_train_pos} leak-free train positives left after event/market purge; "
            "cannot fit SMOTE models."
        )
    n_neg = min(len(neg_pool), NEG_POOL_PER_POS * max(1, n_train_pos))
    train_neg = rng.choice(neg_pool, size=n_neg, replace=False)
    train_idx = np.sort(np.concatenate([np.flatnonzero(train_pos), train_neg]))

    x_train, y_train = x_all[train_idx], y_all[train_idx]
    x_test, y_test = x_all[test_idx], y_all[test_idx]
    print(
        f"Leak-free train pos={int(y_train.sum())} neg={int((~y_train).sum())}; "
        f"test pos={int(y_test.sum())} neg={int((~y_test).sum())}",
        flush=True,
    )

    report = {
        "freeze_file": str(FREEZE),
        "signed_off": bool(freeze.get("signed_off")),
        "leakage_controls": audit,
        "imbalance": {
            "negative_pool_per_positive_before_smote": NEG_POOL_PER_POS,
            "raw_train_pos": int(y_train.sum()),
            "raw_train_neg": int((~y_train).sum()),
            "test_pos": int(y_test.sum()),
            "test_neg": int((~y_test).sum()),
            "train_positives_by_wallet": {
                key_to_name[np.uint64(k)]: int((wallet_id[train_idx] == k).sum())
                for k in sorted({np.uint64(w) for w in wallet_id[train_idx][y_all[train_idx]]})
            },
            "test_positives_by_wallet": freeze["counts"]["positives_by_wallet"],
        },
        "models": {},
    }

    model_specs = make_models()
    for name, (template, _note) in model_specs.items():
        print(f"Fitting {name}...", flush=True)

        def factory(tmpl=template):
            # Fresh clone of the imblearn pipeline template.
            from sklearn.base import clone

            return clone(tmpl)

        thr = tune_threshold_on_train(factory, x_train, y_train)
        model = factory()
        balancer = fit_with_safe_smote(model, x_train, y_train)
        train_scores = score_model(model, x_train)
        test_scores = score_model(model, x_test)
        entry = {
            "balancer": balancer,
            "train_raw_at_0.5": metrics(y_train, train_scores, 0.5),
            "test_at_0.5": metrics(y_test, test_scores, 0.5),
            "threshold_max_balanced_acc_on_train_val": round(thr, 4),
            "test_at_tuned_threshold": metrics(y_test, test_scores, thr),
        }
        report["models"][name] = entry
        t = entry["test_at_0.5"]
        print(
            f"  test@0.5  acc={t['accuracy']} bal={t['balanced_accuracy']} "
            f"prec={t['precision']} rec={t['recall']} auc={t['roc_auc']}",
            flush=True,
        )
        t2 = entry["test_at_tuned_threshold"]
        print(
            f"  test@{thr:.2f} acc={t2['accuracy']} bal={t2['balanced_accuracy']} "
            f"prec={t2['precision']} rec={t2['recall']}",
            flush=True,
        )

    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT}", flush=True)

    print("\n=== Frozen test set @ threshold 0.5 (leak-free train) ===", flush=True)
    print(f"{'model':<15} {'acc':>8} {'bal_acc':>8} {'prec':>8} {'rec':>8} {'auc':>8}", flush=True)
    for name, entry in report["models"].items():
        t = entry["test_at_0.5"]
        print(
            f"{name:<15} {t['accuracy']:8.4f} {t['balanced_accuracy']:8.4f} "
            f"{t['precision']:8.4f} {t['recall']:8.4f} {t['roc_auc'] or 0:8.4f}",
            flush=True,
        )
    print("\n=== Frozen test @ train-val-tuned threshold ===", flush=True)
    print(f"{'model':<15} {'thr':>6} {'acc':>8} {'bal_acc':>8} {'prec':>8} {'rec':>8}", flush=True)
    for name, entry in report["models"].items():
        t = entry["test_at_tuned_threshold"]
        print(
            f"{name:<15} {t['threshold']:6.2f} {t['accuracy']:8.4f} {t['balanced_accuracy']:8.4f} "
            f"{t['precision']:8.4f} {t['recall']:8.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
