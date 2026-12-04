"""Experiment 7: is deduplication throwing away useful frequency information?

Experiment 6 measured that the existing cleaning removes attack rows at 7x the benign
rate: 53.2% of attacks against 7.3% of benign, 76% of INT, 89.5% of Generic. Repetition
is the signature of automated attack traffic, so deduplicating it may be discarding the
very thing that makes it detectable.

Five training policies, one evaluation set
------------------------------------------
The policies change the TRAINING data only. Partitions are built once, group-disjoint on
the raw predictor fingerprint, and every policy is scored on exactly the same final
evaluation rows. Changing both the training data and the evaluation set would make the
comparison meaningless, which is the mistake that made Experiment 4's numbers
incomparable with everything before it.

    A  dedup        the current policy: drop_duplicates over all columns
    B  keep_all     every original row retained
    C  inverse_freq every row retained, weighted 1 / fingerprint frequency
    D3 cap_3        at most 3 rows per fingerprint
    D5 cap_5        at most 5 rows per fingerprint

Weighting support, honestly handled
-----------------------------------
Logistic Regression, Random Forest and the Keras MLP all accept sample weights, so
policy C is applied directly. Isolation Forest does not support sample weights at all.
Rather than pretend otherwise, its unsupervised analogue is used: for policy C it is
fitted on one row per benign fingerprint, which is what equalising frequency means for a
density estimator, and for the cap policies on the capped benign rows.

Two readings of every result
----------------------------
    row-weighted          every evaluation row counts once; frequent traffic dominates,
                          which is what a deployed sensor actually sees
    fingerprint-weighted  each row weighted by 1 / its fingerprint frequency, so every
                          distinct flow pattern contributes equally and repetition
                          cannot inflate the score. All labels are preserved.

    python blue/detection/experiment_duplicate_policy.py
"""

import argparse
import json
import os
import sys
import time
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
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

REPORTS_DIR = Path("blue/detection/reports")
NUM, CAT = pp.SURICATA_NUM_COLS, pp.SURICATA_CAT_COLS
TUNED_RF = {"n_estimators": 200, "max_depth": 18, "min_samples_leaf": 2, "max_features": 0.3}
TUNED_ISO = {"n_estimators": 200, "max_samples": 32768, "max_features": 0.6}
TUNED_MLP = {"units": (256, 128, 64), "dropout": (0.15, 0.10, 0.05), "lr": 1e-3}
FPR_BUDGETS = (0.05, 0.10, 0.15)


def weighted_metrics(y, score, threshold, weight=None) -> dict:
    pred = (score >= threshold).astype(int)
    neg = y == 0
    w = np.ones(len(y)) if weight is None else weight
    fp = float(w[neg & (pred == 1)].sum())
    tn = float(w[neg & (pred == 0)].sum())
    return {
        "recall": round(float(recall_score(y, pred, sample_weight=w, zero_division=0)), 4),
        "precision": round(float(precision_score(y, pred, sample_weight=w, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, sample_weight=w, zero_division=0)), 4),
        "fpr": round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0,
        "roc_auc": round(float(roc_auc_score(y, score, sample_weight=w)), 4),
        "pr_auc": round(float(average_precision_score(y, score, sample_weight=w)), 4),
    }


def threshold_max_f1(y, s, w=None):
    best, best_f1 = 0.5, -1.0
    for t in np.unique(np.quantile(s, np.linspace(0.02, 0.98, 200))):
        f1 = f1_score(y, (s >= t).astype(int), sample_weight=w, zero_division=0)
        if f1 > best_f1:
            best_f1, best = f1, float(t)
    return best


def threshold_at_fpr(y, s, budget):
    neg = y == 0
    best, best_recall = None, -1.0
    for t in np.unique(np.quantile(s, np.linspace(0.0, 1.0, 400))):
        pred = (s >= t).astype(int)
        if float((pred[neg] == 1).sum() / max(neg.sum(), 1)) > budget:
            continue
        r = recall_score(y, pred, zero_division=0)
        if r > best_recall:
            best_recall, best = r, float(t)
    return best


def build_policies(train_df: pd.DataFrame, fp_train: pd.Series, seed: int) -> dict:
    """Each policy returns the training row indices to use and their sample weights."""
    freq = fp_train.map(fp_train.value_counts())
    rng = np.random.default_rng(seed)
    policies = {}

    # A: the current policy, drop_duplicates over all columns including the label.
    kept = train_df.drop_duplicates().index.to_numpy()
    policies["A_dedup_current"] = (kept, None)

    # B: everything.
    policies["B_keep_all"] = (train_df.index.to_numpy(), None)

    # C: everything, each fingerprint contributing one unit of total weight.
    policies["C_inverse_frequency"] = (train_df.index.to_numpy(), (1.0 / freq).to_numpy(dtype=float))

    # D: at most N rows per fingerprint, chosen at random so no label is preferred.
    for cap in (3, 5):
        keep = []
        for _, group in train_df.groupby(fp_train.to_numpy(), sort=False).indices.items():
            keep.extend(group if len(group) <= cap else rng.choice(group, cap, replace=False))
        policies[f"D{cap}_cap_{cap}"] = (train_df.index.to_numpy()[np.sort(np.array(keep))], None)

    return policies


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 7: duplicate frequency policy ablation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--cross-file", action="store_true", help="Also score frozen configs on the official test file.")
    parser.add_argument("--out-report", default=str(REPORTS_DIR / "c4_duplicate_policy.json"))
    args = parser.parse_args()

    raw = pd.read_csv(pp.TRAIN_FILE, low_memory=False)
    df = pp.clean_structure(raw).reset_index(drop=True)
    num_all, _ = pp.split_column_kinds(df)
    medians = pp.fit_medians(df, num_all)
    df, _ = pp.apply_medians(df, medians)

    built = pg.build_partitions(df, seed=args.seed)
    fp, parts = built["fingerprint"], built["indices"]
    y_all = df[pp.TARGET_BINARY].to_numpy(int)

    train_df = df.iloc[parts["train"]]
    fp_train = fp.iloc[parts["train"]]
    frames = {n: df.iloc[parts[n]].reset_index(drop=True) for n in ("selection", "calibration", "final_eval")}
    ys = {n: y_all[parts[n]] for n in ("selection", "calibration", "final_eval")}

    # Fingerprint-weighted evaluation weights: every distinct pattern contributes equally.
    fp_final = fp.iloc[parts["final_eval"]]
    eval_weight = (1.0 / fp_final.map(fp_final.value_counts())).to_numpy(dtype=float)

    conflict = pg.conflicting_label_report(df, fp)
    print(f"[setup] train={len(train_df)} selection={len(frames['selection'])} "
          f"calibration={len(frames['calibration'])} final_eval={len(frames['final_eval'])}")
    print(f"[setup] group separation: {built['integrity']['group_separation_verified']}, "
          f"conflicting-label rows: {conflict['rows_involved']}")

    report: dict = {
        "experiment": "Experiment 7, duplicate frequency and sample weighting",
        "changes_adopted": "none; preprocess.py untouched",
        "random_seed": args.seed,
        "result_status": {
            "status": "GROUP-DISJOINT development measurement",
            "reason": (
                "All partitions come from the training file, group-disjoint on the raw "
                "predictor fingerprint. The official test file has been inspected in "
                "earlier experiments and is used here only after configurations are frozen."
            ),
        },
        "design": {
            "what_varies": "training data only",
            "evaluation_set": "identical final_eval rows for every policy",
            "isolation_forest_note": (
                "IsolationForest does not accept sample_weight. Its unsupervised analogue is "
                "used: policy C fits it on one benign row per fingerprint, cap policies on "
                "the capped benign rows."
            ),
        },
        "partitions": built["integrity"],
        "contradictory_labels": conflict,
        "policies": {},
    }

    policies = build_policies(train_df, fp_train, args.seed)
    from tensorflow import keras
    from tensorflow.keras import layers

    for policy_name, (row_index, weights) in policies.items():
        sub = df.loc[row_index]
        y_tr = sub[pp.TARGET_BINARY].to_numpy(int)
        w_tr = weights if weights is None else np.asarray(weights)[np.isin(train_df.index.to_numpy(), row_index)] \
            if len(row_index) != len(train_df) else weights
        print(f"\n=== {policy_name}: {len(sub)} training rows "
              f"({sub[pp.TARGET_BINARY].mean():.3f} attack rate) ===")

        scaler, ohe = StandardScaler(), OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        enc = lambda f, fit=False: np.hstack([  # noqa: E731
            (scaler.fit_transform if fit else scaler.transform)(f[NUM].astype(np.float64)),
            (ohe.fit_transform if fit else ohe.transform)(f[CAT]),
        ]).astype(np.float32)
        Xtr = enc(sub, fit=True)
        X = {n: enc(frames[n]) for n in frames}

        entry = {
            "training_rows": int(len(sub)),
            "training_attack_rate": round(float(y_tr.mean()), 4),
            "unique_training_fingerprints": int(fp.loc[row_index].nunique()),
            "models": {},
        }

        def finish(label, s_cal, s_fin, train_sec, infer_ms):
            th = threshold_max_f1(ys["calibration"], s_cal)
            block = weighted_metrics(ys["final_eval"], s_fin, th)
            block["threshold_from_calibration"] = round(th, 4)
            block["train_seconds"] = round(train_sec, 1)
            block["inference_ms_per_row"] = round(infer_ms, 5)
            block["fingerprint_weighted"] = weighted_metrics(ys["final_eval"], s_fin, th, eval_weight)
            block["recall_at_fpr_budget"] = {}
            for b in FPR_BUDGETS:
                tb = threshold_at_fpr(ys["calibration"], s_cal, b)
                if tb is None:
                    block["recall_at_fpr_budget"][f"{b:.2f}"] = "unreachable"
                else:
                    pred = (s_fin >= tb).astype(int)
                    neg = ys["final_eval"] == 0
                    block["recall_at_fpr_budget"][f"{b:.2f}"] = {
                        "recall": round(float(recall_score(ys["final_eval"], pred, zero_division=0)), 4),
                        "fpr": round(float((pred[neg] == 1).sum() / neg.sum()), 4),
                    }
            # Phase 5: which traffic actually benefits.
            pred = (s_fin >= th).astype(int)
            per_group = {}
            for column, keys in (("attack_cat", ("Generic", "DoS", "Reconnaissance", "Exploits", "Fuzzers")),
                                 ("state", ("INT", "FIN", "CON", "REQ"))):
                for key in keys:
                    mask = (frames["final_eval"][column].astype(str) == key).to_numpy()
                    if mask.sum() < 30:
                        continue
                    yy, pp_ = ys["final_eval"][mask], pred[mask]
                    if key == "Normal":
                        continue
                    per_group[f"{column}={key}"] = {
                        "rows": int(mask.sum()),
                        "recall": round(float(recall_score(yy, pp_, zero_division=0)), 4) if (yy == 1).any() else None,
                        "fpr": round(float((pp_[yy == 0] == 1).mean()), 4) if (yy == 0).any() else None,
                    }
            block["by_group"] = per_group
            entry["models"][label] = block
            print(f"  {label:22} PR-AUC={block['pr_auc']} F1={block['f1']} FPR={block['fpr']} "
                  f"| fp-weighted F1={block['fingerprint_weighted']['f1']} FPR={block['fingerprint_weighted']['fpr']}")

        t0 = time.perf_counter()
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=args.seed)
        lr.fit(Xtr, y_tr, sample_weight=w_tr)
        tt = time.perf_counter() - t0
        t1 = time.perf_counter(); sf = lr.predict_proba(X["final_eval"])[:, 1]
        finish("logistic_regression", lr.predict_proba(X["calibration"])[:, 1], sf, tt,
               (time.perf_counter() - t1) / len(sf) * 1000)

        t0 = time.perf_counter()
        rf = RandomForestClassifier(**TUNED_RF, class_weight="balanced_subsample", n_jobs=-1, random_state=args.seed)
        rf.fit(Xtr, y_tr, sample_weight=w_tr)
        tt = time.perf_counter() - t0
        t1 = time.perf_counter(); sf = rf.predict_proba(X["final_eval"])[:, 1]
        finish("random_forest", rf.predict_proba(X["calibration"])[:, 1], sf, tt,
               (time.perf_counter() - t1) / len(sf) * 1000)

        # Isolation Forest: no sample_weight, so frequency is handled by what it is fitted on.
        benign = Xtr[y_tr == 0]
        if policy_name == "C_inverse_frequency":
            benign_fp = fp.loc[row_index].to_numpy()[y_tr == 0]
            _, first = np.unique(benign_fp, return_index=True)
            benign = benign[np.sort(first)]
        t0 = time.perf_counter()
        iso = IsolationForest(**TUNED_ISO, contamination="auto", n_jobs=-1, random_state=args.seed).fit(benign)
        tt = time.perf_counter() - t0
        t1 = time.perf_counter(); iso_fin = -iso.score_samples(X["final_eval"])
        finish("isolation_forest", -iso.score_samples(X["calibration"]), iso_fin, tt,
               (time.perf_counter() - t1) / len(iso_fin) * 1000)
        entry["models"]["isolation_forest"]["benign_rows_fitted_on"] = int(len(benign))
        order = np.argsort(iso_fin)[::-1]
        entry["models"]["isolation_forest"]["anomaly_ranking"] = {
            f"precision_at_{k}": round(float(ys["final_eval"][order[:k]].mean()), 4) for k in (25, 100, 500, 1000)
        }

        keras.utils.set_random_seed(args.seed)
        inp = keras.Input(shape=(Xtr.shape[1],)); h = inp
        for u, dr in zip(TUNED_MLP["units"], TUNED_MLP["dropout"]):
            h = layers.Dense(u, activation="relu")(h); h = layers.Dropout(dr)(h)
        mlp = keras.Model(inp, layers.Dense(1, activation="sigmoid")(h))
        mlp.compile(optimizer=keras.optimizers.Adam(TUNED_MLP["lr"]), loss="binary_crossentropy")
        class_w = {0: 1.0, 1: float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))}
        fit_kw = {"sample_weight": w_tr} if w_tr is not None else {"class_weight": class_w}
        t0 = time.perf_counter()
        mlp.fit(Xtr, y_tr.astype(np.float32),
                validation_data=(X["selection"], ys["selection"].astype(np.float32)),
                epochs=args.epochs, batch_size=512, verbose=0, **fit_kw,
                callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
        tt = time.perf_counter() - t0
        t1 = time.perf_counter(); sf = mlp.predict(X["final_eval"], batch_size=4096, verbose=0).ravel()
        finish("keras_mlp", mlp.predict(X["calibration"], batch_size=4096, verbose=0).ravel(), sf, tt,
               (time.perf_counter() - t1) / len(sf) * 1000)

        report["policies"][policy_name] = entry

    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Report: {args.out_report}")


if __name__ == "__main__":
    main()
