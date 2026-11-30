"""Build ROC + solver-iteration curves for the insider logistic model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from market_lab.anomaly import MODEL_FEATURES, candidate_features, key64

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "analysis" / "insider-logistic-report.json"
OUT = ROOT / "analysis" / "insider-logistic-curves.json"

GOLD = {
    "0x31a56e9e690c621ed21de08cb559e9524cdb8ed9": "Burdensome-Mix",
    "0x0afc7ce56285bde1fbe3a75efaffdfc86d6530b2": "ricosuave666/Rundeep",
    "0xa4eb52229991c074bc560f825bf2776d77acd010": "nothingeverhappens911",
    "0x1fa1be3eab546e06e4290839bf4c1d7abfbf1fa9": "Bubblemaps-linked",
    "0xfe6eee00d36717359578ddb4d6e091d56bc9074e": "Skoobidoobnj",
    "0x6baf05d193692bb208d616709e27442c910a94c5": "SBet365",
    "0xefd06d1a6cc221b747890dce15f00bf05742bf24": "Fresh-Iran-0xEFD0",
}
NEG_PER_POS = 10
RANDOM_STATE = 42
NAMES = {
    791644959152651745: "Rico/Rundeep",
    2279312062797868550: "Bubblemaps-linked",
    11883682350306017396: "nothing911",
    17280431730481832375: "Fresh-EFD0",
    18333852820386027317: "Skoobidoobnj",
}


def load_xy():
    # Import here so feature cache path matches the training script.
    import sys

    sys.path.insert(0, str(ROOT / "analysis"))
    from insider_logistic import load_geopolitics_columns, wallet_keys

    columns = load_geopolitics_columns(minimum_dollars=100.0)
    values = candidate_features(columns)
    names = list(MODEL_FEATURES)
    x = np.column_stack([values[name] for name in names])
    wallet_id = columns["wallet_key"].astype(np.uint64)
    gold = wallet_keys({addr: {"name": name, "tier": "x"} for addr, name in GOLD.items()})
    y = np.isin(wallet_id, np.array(list(gold.keys()), dtype=np.uint64))
    return x, y, wallet_id, names


def undersample(y, rng):
    pos = np.flatnonzero(y)
    neg = np.flatnonzero(~y)
    take = min(len(neg), NEG_PER_POS * len(pos))
    chosen = rng.choice(neg, size=take, replace=False)
    return np.sort(np.concatenate([pos, chosen]))


def roc_curve(y_true, scores, points=101):
    thresholds = np.linspace(1.0, 0.0, points)
    tpr, fpr = [], []
    n_pos = max(1, int(y_true.sum()))
    n_neg = max(1, int((~y_true).sum()))
    for thr in thresholds:
        pred = scores >= thr
        tpr.append(float((pred & y_true).sum() / n_pos))
        fpr.append(float((pred & ~y_true).sum() / n_neg))
    return {"fpr": fpr, "tpr": tpr, "thresholds": thresholds.tolist()}


def iteration_history(x, y):
    """One LBFGS step at a time via warm_start — closest thing to epoch curves for logit."""
    scaler = RobustScaler(quantile_range=(10.0, 90.0))
    xs = scaler.fit_transform(x)
    clf = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=1,
        warm_start=True,
        solver="lbfgs",
        random_state=RANDOM_STATE,
    )
    history = []
    for step in range(1, 61):
        clf.max_iter = step
        clf.fit(xs, y.astype(np.int32))
        proba = clf.predict_proba(xs)[:, 1]
        pred = proba >= 0.5
        acc = float((pred == y).mean())
        # Balanced accuracy on the undersampled slice
        sens = float((pred & y).sum() / max(1, y.sum()))
        spec = float((~pred & ~y).sum() / max(1, (~y).sum()))
        bal_acc = 0.5 * (sens + spec)
        loss = float(log_loss(y, proba, labels=[0, 1]))
        history.append(
            {
                "iteration": step,
                "accuracy": round(acc, 4),
                "balanced_accuracy": round(bal_acc, 4),
                "log_loss": round(loss, 4),
                "n_iter_reported": int(np.max(clf.n_iter_)),
            }
        )
        if step >= 5 and abs(history[-1]["log_loss"] - history[-2]["log_loss"]) < 1e-5:
            # continue a few more flat steps then stop
            if step >= 8 and abs(history[-1]["log_loss"] - history[-4]["log_loss"]) < 1e-5:
                break
    return history


def loo_scores(x, y, wallet_id):
    rng = np.random.default_rng(RANDOM_STATE)
    pos_wallets = sorted({np.uint64(w) for w in wallet_id[y]}, key=int)
    scores = np.full(len(y), np.nan)
    tested = np.zeros(len(y), dtype=bool)
    fold_acc = []
    for held in pos_wallets:
        test_pos = y & (wallet_id == held)
        train_pool = wallet_id != held
        pool_idx = np.flatnonzero(train_pool)
        keep = undersample(y[pool_idx], rng)
        train_idx = pool_idx[keep]
        test_neg_pool = np.flatnonzero((~y) & (wallet_id != held))
        n_test_neg = min(len(test_neg_pool), NEG_PER_POS * int(test_pos.sum()))
        test_neg = rng.choice(test_neg_pool, size=n_test_neg, replace=False)
        test_idx = np.sort(np.concatenate([np.flatnonzero(test_pos), test_neg]))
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
        proba = model.predict_proba(x[test_idx])[:, 1]
        scores[test_idx] = proba
        tested[test_idx] = True
        pred = proba >= 0.5
        yt = y[test_idx]
        acc = float((pred == yt).mean())
        sens = float((pred & yt).sum() / max(1, yt.sum()))
        spec = float((~pred & ~yt).sum() / max(1, (~yt).sum()))
        fold_acc.append(
            {
                "wallet": NAMES.get(int(held), str(held)),
                "accuracy": round(acc, 4),
                "balanced_accuracy": round(0.5 * (sens + spec), 4),
                "roc_auc": None,
                "n_pos": int(yt.sum()),
                "n_neg": int((~yt).sum()),
            }
        )
    # attach auc from saved report folds by order
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    folds = report["undersample_plus_balanced_weights"]["leave_one_wallet_out"]["folds"]
    for i, fold in enumerate(folds):
        if i < len(fold_acc):
            fold_acc[i]["roc_auc"] = fold["roc_auc"]
            fold_acc[i]["precision"] = fold["precision"]
            fold_acc[i]["recall"] = fold["recall"]
    covered = tested & np.isfinite(scores)
    return scores[covered], y[covered], fold_acc


def main():
    print("Loading features...", flush=True)
    x, y, wallet_id, _ = load_xy()
    rng = np.random.default_rng(RANDOM_STATE)
    idx = undersample(y, rng)
    print(f"Undersampled fit slice {len(idx)} (pos={int(y[idx].sum())})", flush=True)
    history = iteration_history(x[idx], y[idx])
    print(f"Iteration history length={len(history)} final_loss={history[-1]['log_loss']}", flush=True)
    scores, y_test, fold_acc = loo_scores(x, y, wallet_id)
    roc = roc_curve(y_test, scores)
    # overall LOO accuracy at 0.5
    pred = scores >= 0.5
    overall = {
        "accuracy": round(float((pred == y_test).mean()), 4),
        "balanced_accuracy": round(
            0.5
            * (
                float((pred & y_test).sum() / max(1, y_test.sum()))
                + float((~pred & ~y_test).sum() / max(1, (~y_test).sum()))
            ),
            4,
        ),
        "roc_auc": report_auc(),
    }
    payload = {
        "note": "Logistic regression has no neural-net epochs; iteration curve is LBFGS steps on the undersampled balanced-weight fit.",
        "overall_loo": overall,
        "fold_accuracy": fold_acc,
        "iteration_history": history,
        "roc": roc,
    }
    OUT.write_text(json.dumps(payload), encoding="utf-8")
    print("Wrote", OUT, flush=True)


def report_auc():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    return report["undersample_plus_balanced_weights"]["leave_one_wallet_out"]["aggregate_tested_rows"]["roc_auc"]


if __name__ == "__main__":
    main()
