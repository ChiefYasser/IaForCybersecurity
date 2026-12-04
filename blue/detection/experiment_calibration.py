"""Experiment 8: which thresholding strategy survives a change of capture?

This is the one question four previous experiments identified and none tested.

The problem, measured
---------------------
Experiment 1: benign rows in the test file score 0.12 to 0.15 higher than benign rows
from the training file, at an unchanged threshold, which roughly doubles the false
positive rate. Experiment 4: a threshold calibrated for FPR <= 0.15 on validation
delivered 0.342 on test. The ranking is fine (ROC-AUC holds at 0.959); only the
threshold fails to transfer.

The hypothesis
--------------
A threshold expressed as a SCORE is a statement about the training distribution, so it
cannot survive a shift in that distribution. A threshold expressed as a RATE ("alert on
the noisiest 8% of traffic") is a statement about the operator's capacity, and it
re-anchors itself to whatever distribution it meets.

Five strategies compared
------------------------
    A  score_max_f1        the current practice: score threshold maximising F1
    B  score_at_fpr        score threshold meeting an FPR budget on calibration
    C  platt_at_fpr        Platt scaling (sigmoid) fitted on calibration, then B
    D  isotonic_at_fpr     isotonic regression fitted on calibration, then B
    E  rate_quantile       flag the top q% of scores, q chosen on calibration

Why E is not cheating
---------------------
E reads the SHAPE of the deployment score distribution to place its cut point, but never
touches a deployment label. That is unsupervised test-time adaptation, which is standard
and deployable: a live sensor knows its own score distribution without knowing ground
truth. A and B, by contrast, carry a number learned from a different distribution and
apply it blind. The distinction is stated here so the comparison cannot be mistaken for
label leakage.

Judging criterion
-----------------
Not F1. The question is whether the FPR an operator ASKED for is the FPR they GET:

    transfer_error = | realised FPR on the other capture - the requested budget |

Protocol
--------
Models are fitted on a group-disjoint partition of the training file. Calibrators and
thresholds come from a disjoint calibration partition of the same file. The official
test file is then scored ONCE per strategy. No test label is used to fit, calibrate or
threshold anything. Test results remain EXPLORATORY because earlier experiments
inspected that file.

    python blue/detection/experiment_calibration.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

HERE = Path(__file__).resolve().parent
if str(HERE.parent / "data") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "data"))

import preprocess as pp  # noqa: E402
import preprocess_grouped as pg  # noqa: E402

from sklearn.ensemble import IsolationForest, RandomForestClassifier  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

REPORTS_DIR = Path("blue/detection/reports")
NUM, CAT = pp.SURICATA_NUM_COLS, pp.SURICATA_CAT_COLS
TUNED_RF = {"n_estimators": 200, "max_depth": 18, "min_samples_leaf": 2, "max_features": 0.3}
TUNED_ISO = {"n_estimators": 200, "max_samples": 32768, "max_features": 0.6}
TUNED_MLP = {"units": (256, 128, 64), "dropout": (0.15, 0.10, 0.05), "lr": 1e-3}
BUDGETS = (0.05, 0.10, 0.15)


def fpr_of(y, pred) -> float:
    neg = y == 0
    return float((pred[neg] == 1).sum() / max(neg.sum(), 1))


def score_threshold_for_fpr(y, s, budget) -> float:
    """Highest-recall score threshold whose FPR stays inside the budget."""
    best, best_recall = float(np.max(s)) + 1e-9, -1.0
    for t in np.unique(np.quantile(s, np.linspace(0.0, 1.0, 600))):
        pred = (s >= t).astype(int)
        if fpr_of(y, pred) > budget:
            continue
        r = recall_score(y, pred, zero_division=0)
        if r > best_recall:
            best_recall, best = r, float(t)
    return best


def score_threshold_max_f1(y, s) -> float:
    best, best_f1 = 0.5, -1.0
    for t in np.unique(np.quantile(s, np.linspace(0.02, 0.98, 300))):
        f1 = f1_score(y, (s >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best = f1, float(t)
    return best


def alert_rate_for_fpr(y, s, budget) -> float:
    """The SHARE of traffic that must be flagged to sit at the budget.

    This is the quantity strategy E transfers, instead of a score.
    """
    t = score_threshold_for_fpr(y, s, budget)
    return float((s >= t).mean())


def summarise(y, pred, s) -> dict:
    return {
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "fpr": round(fpr_of(y, pred), 4),
        "alert_rate": round(float(pred.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y, s)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 8: threshold transfer under distribution shift.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--out-report", default=str(REPORTS_DIR / "c4_calibration_transfer.json"))
    args = parser.parse_args()

    # ---- development data: the training file, group-disjoint -----------------------
    dev_raw = pd.read_csv(pp.TRAIN_FILE, low_memory=False)
    dev = pp.clean_structure(dev_raw).reset_index(drop=True)
    num_all, _ = pp.split_column_kinds(dev)
    medians = pp.fit_medians(dev, num_all)
    dev, _ = pp.apply_medians(dev, medians)
    built = pg.build_partitions(dev, seed=args.seed)
    parts = built["indices"]

    # ---- deployment data: the other capture, cleaned the same way -------------------
    dep_raw = pd.read_csv(pp.TEST_FILE, low_memory=False)
    dep = pp.clean_structure(dep_raw).reset_index(drop=True)
    dep, _ = pp.apply_medians(dep, medians)  # training medians, never deployment ones

    tr = dev.iloc[parts["train"]].reset_index(drop=True)
    cal = dev.iloc[parts["calibration"]].reset_index(drop=True)
    hold = dev.iloc[parts["final_eval"]].reset_index(drop=True)

    scaler, ohe = StandardScaler(), OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    enc = lambda f, fit=False: np.hstack([  # noqa: E731
        (scaler.fit_transform if fit else scaler.transform)(f[NUM].astype(np.float64)),
        (ohe.fit_transform if fit else ohe.transform)(f[CAT]),
    ]).astype(np.float32)
    Xtr = enc(tr, fit=True)
    Xcal, Xhold, Xdep = enc(cal), enc(hold), enc(dep)
    ytr = tr[pp.TARGET_BINARY].to_numpy(int)
    ycal = cal[pp.TARGET_BINARY].to_numpy(int)
    yhold = hold[pp.TARGET_BINARY].to_numpy(int)
    ydep = dep[pp.TARGET_BINARY].to_numpy(int)

    print(f"[data] train={len(ytr)} calibration={len(ycal)} same-capture holdout={len(yhold)} "
          f"other-capture={len(ydep)}")
    print(f"[data] attack rate: dev {ytr.mean():.3f} / deployment {ydep.mean():.3f}")

    from tensorflow import keras
    from tensorflow.keras import layers

    models = {}
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=args.seed).fit(Xtr, ytr)
    models["logistic_regression"] = lambda X, m=lr: m.predict_proba(X)[:, 1]
    rf = RandomForestClassifier(**TUNED_RF, class_weight="balanced_subsample", n_jobs=-1, random_state=args.seed).fit(Xtr, ytr)
    models["random_forest"] = lambda X, m=rf: m.predict_proba(X)[:, 1]
    iso = IsolationForest(**TUNED_ISO, contamination="auto", n_jobs=-1, random_state=args.seed).fit(Xtr[ytr == 0])
    models["isolation_forest"] = lambda X, m=iso: -m.score_samples(X)

    keras.utils.set_random_seed(args.seed)
    inp = keras.Input(shape=(Xtr.shape[1],)); h = inp
    for u, d in zip(TUNED_MLP["units"], TUNED_MLP["dropout"]):
        h = layers.Dense(u, activation="relu")(h); h = layers.Dropout(d)(h)
    mlp = keras.Model(inp, layers.Dense(1, activation="sigmoid")(h))
    mlp.compile(optimizer=keras.optimizers.Adam(TUNED_MLP["lr"]), loss="binary_crossentropy")
    mlp.fit(Xtr, ytr.astype(np.float32), epochs=args.epochs, batch_size=512, verbose=0,
            validation_data=(Xcal, ycal.astype(np.float32)),
            class_weight={0: 1.0, 1: float((ytr == 0).sum() / max((ytr == 1).sum(), 1))},
            callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
    models["keras_mlp"] = lambda X, m=mlp: m.predict(X, batch_size=4096, verbose=0).ravel()

    report: dict = {
        "experiment": "Experiment 8, threshold transfer across captures",
        "question": "which thresholding strategy delivers the false positive rate the operator asked for",
        "result_status": {
            "status": "EXPLORATORY on the deployment capture",
            "reason": (
                "Models, calibrators and thresholds are fitted only on the training file, "
                "group-disjoint. No deployment label is used anywhere. The deployment file "
                "has nevertheless been inspected in earlier experiments, so its numbers are "
                "not an untouched benchmark."
            ),
        },
        "random_seed": args.seed,
        "strategies": {
            "A_score_max_f1": "score threshold maximising F1 on calibration (current practice)",
            "B_score_at_fpr": "score threshold meeting the FPR budget on calibration",
            "C_platt_at_fpr": "Platt scaling fitted on calibration, then threshold at budget",
            "D_isotonic_at_fpr": "isotonic regression fitted on calibration, then threshold at budget",
            "E_rate_quantile": "flag the top q% of scores, q chosen on calibration; reads the "
                               "deployment score distribution but never a deployment label",
        },
        "judging_criterion": "transfer_error = |realised FPR on deployment - requested budget|",
        "models": {},
    }

    for name, score_fn in models.items():
        s_cal, s_hold, s_dep = score_fn(Xcal), score_fn(Xhold), score_fn(Xdep)
        entry = {
            "calibration_quality": {
                "brier_raw_on_calibration": round(float(brier_score_loss(ycal, np.clip(s_cal, 0, 1))), 5)
                if name != "isolation_forest" else "n/a, not a probability",
            },
            "same_capture_holdout": {},
            "other_capture_deployment": {},
            "transfer_error": {},
        }

        # Calibrators are fitted on the calibration partition only.
        platt = LogisticRegression(max_iter=1000).fit(s_cal.reshape(-1, 1), ycal)
        iso_cal = IsotonicRegression(out_of_bounds="clip").fit(s_cal, ycal)
        p_cal, p_dep, p_hold = (platt.predict_proba(x.reshape(-1, 1))[:, 1] for x in (s_cal, s_dep, s_hold))
        i_cal, i_dep, i_hold = (iso_cal.predict(x) for x in (s_cal, s_dep, s_hold))
        entry["calibration_quality"]["brier_platt_on_calibration"] = round(float(brier_score_loss(ycal, p_cal)), 5)
        entry["calibration_quality"]["brier_isotonic_on_calibration"] = round(float(brier_score_loss(ycal, i_cal)), 5)

        for budget in BUDGETS:
            tag = f"{budget:.2f}"
            th_f1 = score_threshold_max_f1(ycal, s_cal)
            th_b = score_threshold_for_fpr(ycal, s_cal, budget)
            th_p = score_threshold_for_fpr(ycal, p_cal, budget)
            th_i = score_threshold_for_fpr(ycal, i_cal, budget)
            q = alert_rate_for_fpr(ycal, s_cal, budget)  # a RATE, not a score

            strategies = {
                "A_score_max_f1": ((s_hold >= th_f1).astype(int), (s_dep >= th_f1).astype(int), s_hold, s_dep),
                "B_score_at_fpr": ((s_hold >= th_b).astype(int), (s_dep >= th_b).astype(int), s_hold, s_dep),
                "C_platt_at_fpr": ((p_hold >= th_p).astype(int), (p_dep >= th_p).astype(int), p_hold, p_dep),
                "D_isotonic_at_fpr": ((i_hold >= th_i).astype(int), (i_dep >= th_i).astype(int), i_hold, i_dep),
                # E re-anchors on each capture's own score distribution.
                "E_rate_quantile": (
                    (s_hold >= np.quantile(s_hold, 1 - q)).astype(int),
                    (s_dep >= np.quantile(s_dep, 1 - q)).astype(int),
                    s_hold, s_dep,
                ),
            }
            for label, (pred_hold, pred_dep, sh, sd) in strategies.items():
                entry["same_capture_holdout"].setdefault(tag, {})[label] = summarise(yhold, pred_hold, sh)
                dep_block = summarise(ydep, pred_dep, sd)
                entry["other_capture_deployment"].setdefault(tag, {})[label] = dep_block
                if label != "A_score_max_f1":
                    entry["transfer_error"].setdefault(tag, {})[label] = round(abs(dep_block["fpr"] - budget), 4)

        report["models"][name] = entry
        best = {t: min(v, key=v.get) for t, v in entry["transfer_error"].items()}
        print(f"  {name:22} best transfer at each budget: {best}")
        for tag in entry["transfer_error"]:
            errs = entry["transfer_error"][tag]
            print(f"      budget {tag}: " + "  ".join(f"{k.split('_')[0]}={v:.3f}" for k, v in errs.items()))

    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Report: {args.out_report}")


if __name__ == "__main__":
    main()
