"""Experiment 6: does the cleaning policy or feature redundancy limit the models?

Three questions, answered by measurement rather than assumption:

    P2  Why does the existing pipeline remove 38.55% of training rows but only 34.52%
        of test rows, and does it remove particular kinds of traffic preferentially?
    P2b Row-weighted against fingerprint-weighted evaluation, reported separately.
    P3  Three of the ten numeric features are exactly computable from the others.
        Does that redundancy hurt the linear model, and does removing it help anyone?

Nothing is adopted here. blue/data/preprocess.py and all existing artifacts are
untouched; this uses the separate grouped pipeline in blue/data/preprocess_grouped.py.

Protocol
--------
All partitions come from the training file, group-disjoint on the raw predictor
fingerprint, so no feature vector crosses a boundary. The official test file is NOT
used for any decision here: it has been inspected repeatedly in earlier experiments and
cannot serve as a clean benchmark. It is read only for the P2 removal tracing, which
counts rows and does not look at model performance.

    python blue/detection/experiment_cleaning_redundancy.py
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
# Exactly computable from other columns, per the dataset audit.
DERIVED = ["smean", "dmean", "rate"]
TUNED_RF = {"n_estimators": 200, "max_depth": 18, "min_samples_leaf": 2, "max_features": 0.3}
TUNED_ISO = {"n_estimators": 200, "max_samples": 32768, "max_features": 0.6}
TUNED_MLP = {"units": (256, 128, 64), "dropout": (0.15, 0.10, 0.05), "lr": 1e-3}
FPR_BUDGETS = (0.05, 0.10, 0.15)


# --------------------------------------------------------------------------- P2
def trace_removals(raw: pd.DataFrame, label: str) -> dict:
    """Which rows does the existing drop_duplicates discard, and what were they?"""
    cleaned_structure = pp.clean_structure(raw)
    kept = cleaned_structure.drop_duplicates()
    removed_mask = ~cleaned_structure.index.isin(kept.index)
    removed = cleaned_structure[removed_mask]

    def breakdown(column: str) -> dict:
        before = cleaned_structure[column].astype(str).value_counts()
        gone = removed[column].astype(str).value_counts()
        rows = {}
        for key in before.index[:8]:
            n_before = int(before[key])
            n_gone = int(gone.get(key, 0))
            rows[key] = {
                "rows_before": n_before,
                "rows_removed": n_gone,
                "removal_rate": round(n_gone / n_before, 4) if n_before else 0.0,
            }
        return rows

    return {
        "rows_before": int(len(cleaned_structure)),
        "rows_after": int(len(kept)),
        "removal_rate_overall": round(float(removed_mask.mean()), 4),
        "by_label": breakdown(pp.TARGET_BINARY),
        "by_attack_category": breakdown(pp.TARGET_MULTICLASS),
        "by_state": breakdown("state"),
        "by_proto": breakdown("proto"),
        "by_service": breakdown("service"),
    }


# --------------------------------------------------------------------------- P3
def verify_dependencies(raw: pd.DataFrame) -> dict:
    """Do the documented formulas hold, and what breaks them?"""
    d = raw.copy()
    for c in NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    out = {}
    checks = {
        "smean == sbytes/spkts": (d["smean"], d["sbytes"] / d["spkts"].replace(0, np.nan), d["spkts"] == 0),
        "dmean == dbytes/dpkts": (d["dmean"], d["dbytes"] / d["dpkts"].replace(0, np.nan), d["dpkts"] == 0),
        "rate == (spkts+dpkts-1)/dur": (d["rate"], (d["spkts"] + d["dpkts"] - 1) / d["dur"].replace(0, np.nan), d["dur"] == 0),
        "sload == sbytes*8/dur": (d["sload"], d["sbytes"] * 8 / d["dur"].replace(0, np.nan), d["dur"] == 0),
        "dload == dbytes*8/dur": (d["dload"], d["dbytes"] * 8 / d["dur"].replace(0, np.nan), d["dur"] == 0),
    }
    for name, (actual, expected, zero_denominator) in checks.items():
        usable = actual.notna() & expected.notna() & np.isfinite(expected)
        tol = np.maximum(0.01 * expected.abs(), 1.0)
        agree = ((actual - expected).abs() <= tol) & usable
        out[name] = {
            "agreement_where_denominator_nonzero": round(float(agree[usable].mean()), 4) if usable.sum() else None,
            "rows_with_zero_denominator": int(zero_denominator.sum()),
            "zero_denominator_share": round(float(zero_denominator.mean()), 4),
        }

    # sload disagrees badly; test whether a different duration basis explains it.
    dur = d["dur"].replace(0, np.nan)
    alternatives = {
        "sbytes*8/dur": d["sbytes"] * 8 / dur,
        "spkts*smean*8/dur": d["spkts"] * d["smean"] * 8 / dur,
        "sbytes/dur": d["sbytes"] / dur,
    }
    sload_probe = {}
    for name, expected in alternatives.items():
        usable = d["sload"].notna() & expected.notna() & np.isfinite(expected)
        tol = np.maximum(0.01 * expected.abs(), 1.0)
        sload_probe[name] = round(float((((d["sload"] - expected).abs() <= tol) & usable)[usable].mean()), 4) if usable.sum() else None
    out["sload_alternative_formulas"] = sload_probe
    return out


def multicollinearity(X: np.ndarray, names: list[str]) -> dict:
    """Condition number and VIF on the numeric block only."""
    Z = (X - X.mean(axis=0)) / np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
    singular = np.linalg.svd(Z, compute_uv=False)
    cond = float(singular[0] / singular[-1]) if singular[-1] > 1e-12 else float("inf")
    vif = {}
    for i, name in enumerate(names):
        others = np.delete(Z, i, axis=1)
        coef, *_ = np.linalg.lstsq(others, Z[:, i], rcond=None)
        resid = Z[:, i] - others @ coef
        ss_tot = float(np.sum(Z[:, i] ** 2))
        r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 0.0
        vif[name] = round(float(1.0 / max(1.0 - r2, 1e-9)), 2)
    return {
        "condition_number": round(cond, 1),
        "variance_inflation_factors": dict(sorted(vif.items(), key=lambda kv: -kv[1])),
        "reading": "VIF above 10 is the usual flag for multicollinearity; condition number above 30 likewise.",
    }


def metrics(y, score, threshold) -> dict:
    pred = (score >= threshold).astype(int)
    neg = y == 0
    return {
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "fpr": round(float((pred[neg] == 1).sum() / max(neg.sum(), 1)), 4),
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "pr_auc": round(float(average_precision_score(y, score)), 4),
    }


def threshold_max_f1(y, s):
    best, best_f1 = 0.5, -1.0
    for t in np.unique(np.quantile(s, np.linspace(0.02, 0.98, 200))):
        f1 = f1_score(y, (s >= t).astype(int), zero_division=0)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 6: cleaning policy and feature redundancy.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--out-report", default=str(REPORTS_DIR / "c4_cleaning_redundancy.json"))
    args = parser.parse_args()

    raw_train = pd.read_csv(pp.TRAIN_FILE, low_memory=False)
    raw_test = pd.read_csv(pp.TEST_FILE, low_memory=False)

    report: dict = {
        "experiment": "Experiment 6, cleaning policy, duplicate leakage and feature redundancy",
        "changes_adopted": "none; production preprocess.py untouched",
        "random_seed": args.seed,
        "result_status": {
            "status": "GROUP-DISJOINT development measurement",
            "reason": (
                "All partitions come from the training file, group-disjoint on the raw "
                "predictor fingerprint. The official test file is used only to count rows "
                "for the removal tracing, never to measure model performance, because "
                "earlier experiments inspected it repeatedly."
            ),
        },
    }

    # ---------------------------------------------------------------- P2 removal tracing
    print("[P2] tracing which rows the existing cleaning removes ...")
    report["p2_removal_tracing"] = {
        "training": trace_removals(raw_train, "training"),
        "testing": trace_removals(raw_test, "testing"),
        "question": "does drop_duplicates remove particular traffic preferentially",
    }

    # ---------------------------------------------------------------- group-aware split
    df = pp.clean_structure(raw_train).reset_index(drop=True)
    num_all, _ = pp.split_column_kinds(df)
    df, _ = pp.apply_medians(df, pp.fit_medians(df, num_all))
    built = pg.build_partitions(df, seed=args.seed)
    fp, parts = built["fingerprint"], built["indices"]
    report["p1_group_aware_partitions"] = built["integrity"]
    report["p1_conflicting_labels"] = pg.conflicting_label_report(df, fp)
    print(f"[P1] group separation verified: {built['integrity']['group_separation_verified']}")

    y_all = df[pp.TARGET_BINARY].to_numpy(int)
    frames = {n: df.iloc[parts[n]].reset_index(drop=True) for n in parts}
    ys = {n: y_all[parts[n]] for n in parts}
    uniq_final = pg.unique_fingerprint_mask(fp, parts["final_eval"])

    # ---------------------------------------------------------------- P3 dependencies
    print("[P3] verifying functional dependencies in both files ...")
    report["p3_functional_dependencies"] = {
        "training_file": verify_dependencies(raw_train),
        "testing_file": verify_dependencies(raw_test),
    }

    # ---------------------------------------------------------------- P3 ablation
    from tensorflow import keras
    from tensorflow.keras import layers

    configurations = {
        "full_10_numeric": NUM,
        "drop_derived_7_numeric": [c for c in NUM if c not in DERIVED],
    }
    ablation: dict = {}

    for config_name, num_cols in configurations.items():
        print(f"\n=== {config_name} ({len(num_cols)} numeric) ===")
        scaler, ohe = StandardScaler(), OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        enc = lambda f, fit=False: np.hstack([  # noqa: E731
            (scaler.fit_transform if fit else scaler.transform)(f[num_cols].astype(np.float64)),
            (ohe.fit_transform if fit else ohe.transform)(f[CAT]),
        ]).astype(np.float32)
        X = {"train": enc(frames["train"], fit=True)}
        for n in ("selection", "calibration", "final_eval"):
            X[n] = enc(frames[n])

        entry = {"numeric_features": num_cols, "total_features": int(X["train"].shape[1])}
        entry["multicollinearity_numeric_block"] = multicollinearity(
            frames["train"][num_cols].astype(np.float64).to_numpy(), num_cols
        )
        entry["models"] = {}

        def finish(label, s_cal, s_fin, train_sec, infer_ms):
            th = threshold_max_f1(ys["calibration"], s_cal)
            block = metrics(ys["final_eval"], s_fin, th)
            block["threshold_from_calibration"] = round(th, 4)
            block["train_seconds"] = round(train_sec, 1)
            block["inference_ms_per_row"] = round(infer_ms, 5)
            # Row-weighted above; fingerprint-weighted below, reported separately.
            block["fingerprint_weighted"] = metrics(ys["final_eval"][uniq_final], s_fin[uniq_final], th)
            block["fingerprint_weighted"]["rows"] = int(uniq_final.sum())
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
            entry["models"][label] = block
            print(f"  {label:22} PR-AUC={block['pr_auc']} F1={block['f1']} FPR={block['fpr']} "
                  f"| fp-weighted F1={block['fingerprint_weighted']['f1']}")

        t0 = time.perf_counter()
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=args.seed).fit(X["train"], ys["train"])
        tt = time.perf_counter() - t0
        t1 = time.perf_counter(); sf = lr.predict_proba(X["final_eval"])[:, 1]
        finish("logistic_regression", lr.predict_proba(X["calibration"])[:, 1], sf, tt,
               (time.perf_counter() - t1) / len(sf) * 1000)

        t0 = time.perf_counter()
        rf = RandomForestClassifier(**TUNED_RF, class_weight="balanced_subsample", n_jobs=-1, random_state=args.seed).fit(X["train"], ys["train"])
        tt = time.perf_counter() - t0
        t1 = time.perf_counter(); sf = rf.predict_proba(X["final_eval"])[:, 1]
        finish("random_forest", rf.predict_proba(X["calibration"])[:, 1], sf, tt,
               (time.perf_counter() - t1) / len(sf) * 1000)

        t0 = time.perf_counter()
        iso = IsolationForest(**TUNED_ISO, contamination="auto", n_jobs=-1, random_state=args.seed).fit(X["train"][ys["train"] == 0])
        tt = time.perf_counter() - t0
        t1 = time.perf_counter(); iso_fin = -iso.score_samples(X["final_eval"])
        finish("isolation_forest", -iso.score_samples(X["calibration"]), iso_fin, tt,
               (time.perf_counter() - t1) / len(iso_fin) * 1000)
        base = float(ys["final_eval"].mean())
        order = np.argsort(iso_fin)[::-1]
        entry["models"]["isolation_forest"]["anomaly_ranking"] = {
            f"precision_at_{k}": round(float(ys["final_eval"][order[:k]].mean()), 4) for k in (25, 100, 500, 1000)
        }
        entry["models"]["isolation_forest"]["base_rate"] = round(base, 4)

        keras.utils.set_random_seed(args.seed)
        inp = keras.Input(shape=(X["train"].shape[1],)); h = inp
        for u, dr in zip(TUNED_MLP["units"], TUNED_MLP["dropout"]):
            h = layers.Dense(u, activation="relu")(h); h = layers.Dropout(dr)(h)
        mlp = keras.Model(inp, layers.Dense(1, activation="sigmoid")(h))
        mlp.compile(optimizer=keras.optimizers.Adam(TUNED_MLP["lr"]), loss="binary_crossentropy")
        t0 = time.perf_counter()
        mlp.fit(X["train"], ys["train"].astype(np.float32),
                validation_data=(X["selection"], ys["selection"].astype(np.float32)),
                epochs=args.epochs, batch_size=512, verbose=0,
                class_weight={0: 1.0, 1: float((ys["train"] == 0).sum() / max((ys["train"] == 1).sum(), 1))},
                callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
        tt = time.perf_counter() - t0
        t1 = time.perf_counter(); sf = mlp.predict(X["final_eval"], batch_size=4096, verbose=0).ravel()
        finish("keras_mlp", mlp.predict(X["calibration"], batch_size=4096, verbose=0).ravel(), sf, tt,
               (time.perf_counter() - t1) / len(sf) * 1000)

        ablation[config_name] = entry

    report["p3_feature_ablation"] = ablation
    report["p4_cross_file_differences"] = {
        "policy": "preserved deliberately; no attempt made to align the two files",
        "finding": (
            "Benign medians differ sharply (dload 513866 against 12477, rate 1508 against "
            "133) and the attack mix differs (Fuzzers 14.99% against 8.58%). These are "
            "genuine population differences, not cleaning artefacts."
        ),
        "recommendation": (
            "Confirmation needs a dataset neither file has seen. The Red Team lab traces "
            "(SC1, SC2) are the only such source currently in the project. CIC-IDS2017, "
            "named in the cahier, would be the external option."
        ),
    }

    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Report: {args.out_report}")


if __name__ == "__main__":
    main()
