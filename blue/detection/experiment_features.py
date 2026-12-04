"""Experiment 2: can better features reduce false positives without losing recall?

Controlled ablation. Nothing in the original pipeline is modified. This script rebuilds
the dataset from the raw CSVs using the exact cleaning, splitting and seed of
blue/data/preprocess.py, adds derived features BEFORE scaling, and trains the four
required algorithms with their already-optimised hyperparameters held fixed, so the only
thing varying is the feature set.

Why these features
------------------
Experiment 1 found that false positives are short, one-sided, high-rate flows: the
source sends fast and the destination barely answers. It also found that `INT`, an
interrupted connection with no reply, is 46.9% of training rows but only 5.4% of benign
validation rows. The models learned "no reply means attack", which is true in training
and false for a legitimate unanswered connection.

The current feature set expresses one-sidedness only indirectly, through absolute
counts (spkts, dpkts, sbytes, dbytes) whose scale varies by orders of magnitude. A
ratio states it directly and is scale-free.

    A   dst_pkt_ratio   = dpkts / (spkts + dpkts)
        dst_byte_ratio  = dbytes / (sbytes + dbytes)
        empty_flow      = 1 when a flow carried no packets at all

    B   state_<S>_x_dst_pkt_ratio for every state with at least 1% training frequency

B deliberately covers every common state (INT, FIN, CON, REQ) rather than only the one
the diagnostic flagged. Singling out INT would hardcode a finding instead of giving the
models a representation they can learn from, and it would not survive a different
dataset.

Zero-denominator handling
-------------------------
A flow with no packets at all has no meaningful direction ratio. Setting it to 0 would
claim "all traffic came from the source", which is false and is the kind of silent lie
that produces a confident wrong prediction. Those rows get a neutral 0.5 plus an
explicit `empty_flow` flag, so the distinction between "balanced" and "no traffic" is
preserved rather than collapsed.

Integrity
---------
Ratios are computed from raw values before any scaling. The scaler and encoder are fitted
on training rows only. Thresholds come from validation. No label is used to build a
feature. The test set is scored once per configuration for reporting.

Disclosure: the hypothesis behind these features came from a diagnostic that inspected
test rows, so these validation results guide development but are not independent
confirmation. That requires the Red Team traces.

    python blue/detection/experiment_features.py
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

import preprocess as pp  # noqa: E402  the original pipeline, imported not copied

from sklearn.ensemble import IsolationForest, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

REPORTS_DIR = Path("blue/detection/reports")

# Winners from optimize_models.py, held fixed so only the feature set varies.
TUNED = {
    "logistic_regression": {"C": 1.0},
    "random_forest": {"n_estimators": 200, "max_depth": 18, "min_samples_leaf": 2, "max_features": 0.3},
    "isolation_forest": {"n_estimators": 200, "max_samples": 32768, "max_features": 0.6},
    "keras_mlp": {"units": (256, 128, 64), "dropout": (0.15, 0.10, 0.05), "lr": 1e-3},
}
FPR_BUDGETS = (0.05, 0.10, 0.15)
MIN_STATE_FREQUENCY = 0.01


def add_reply_ratios(df: pd.DataFrame) -> list[str]:
    """Experiment A. Computed from raw counts, before any scaling."""
    spkts = pd.to_numeric(df["spkts"], errors="coerce").fillna(0.0)
    dpkts = pd.to_numeric(df["dpkts"], errors="coerce").fillna(0.0)
    sbytes = pd.to_numeric(df["sbytes"], errors="coerce").fillna(0.0)
    dbytes = pd.to_numeric(df["dbytes"], errors="coerce").fillna(0.0)

    pkt_total, byte_total = spkts + dpkts, sbytes + dbytes
    # 0.5 means "no information about direction", not "balanced". The flag disambiguates.
    df["dst_pkt_ratio"] = np.where(pkt_total > 0, dpkts / pkt_total.replace(0, np.nan), 0.5)
    df["dst_byte_ratio"] = np.where(byte_total > 0, dbytes / byte_total.replace(0, np.nan), 0.5)
    df["empty_flow"] = (pkt_total == 0).astype(float)

    for col in ("dst_pkt_ratio", "dst_byte_ratio"):
        df[col] = df[col].replace([np.inf, -np.inf], 0.5).fillna(0.5).clip(0.0, 1.0)
    return ["dst_pkt_ratio", "dst_byte_ratio", "empty_flow"]


def add_state_interactions(df: pd.DataFrame, states: list[str]) -> list[str]:
    """Experiment B. One directionality interaction per common state, not just INT."""
    created = []
    for state in states:
        name = f"state_{state}_x_dst_pkt_ratio"
        df[name] = (df["state"].astype(str) == state).astype(float) * df["dst_pkt_ratio"]
        created.append(name)
    return created


def build_configurations(seed: int) -> dict:
    """Rebuild the dataset from raw CSVs, reproducing preprocess.py exactly."""
    raw_train = pd.read_csv(pp.TRAIN_FILE, low_memory=False)
    raw_test = pd.read_csv(pp.TEST_FILE, low_memory=False)

    clean_train = pp.clean_structure(raw_train).drop_duplicates().reset_index(drop=True)
    clean_test = pp.clean_structure(raw_test).drop_duplicates().reset_index(drop=True)
    clean_test, removed = pp.drop_cross_partition_duplicates(clean_train, clean_test)

    train_df, val_df = train_test_split(
        clean_train, test_size=0.15, random_state=42, stratify=clean_train[pp.TARGET_BINARY]
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    # Imputation statistics from training only (B4).
    all_num, _ = pp.split_column_kinds(train_df)
    medians = pp.fit_medians(train_df, all_num)
    train_df, _ = pp.apply_medians(train_df, medians)
    val_df, _ = pp.apply_medians(val_df, medians)
    clean_test, _ = pp.apply_medians(clean_test, medians)

    # Which states are common enough to deserve an interaction. Frequency only, no labels.
    freq = train_df["state"].astype(str).value_counts(normalize=True)
    common_states = sorted(freq[freq >= MIN_STATE_FREQUENCY].index.tolist())

    ratio_cols, interaction_cols = [], []
    for frame in (train_df, val_df, clean_test):
        ratio_cols = add_reply_ratios(frame)
        interaction_cols = add_state_interactions(frame, common_states)

    print(f"[data] train={len(train_df)} val={len(val_df)} test={len(clean_test)} "
          f"(cross-partition duplicates removed from test: {removed})")
    print(f"[features] A adds {ratio_cols}")
    print(f"[features] B adds {len(interaction_cols)} interactions for states {common_states}")

    return {
        "frames": (train_df, val_df, clean_test),
        "states": common_states,
        "configurations": {
            "baseline": pp.SURICATA_NUM_COLS,
            "A_reply_ratios": pp.SURICATA_NUM_COLS + ratio_cols,
            "B_state_interactions": pp.SURICATA_NUM_COLS + interaction_cols,
            "C_ratios_and_interactions": pp.SURICATA_NUM_COLS + ratio_cols + interaction_cols,
        },
    }


def encode(train_df, val_df, test_df, num_cols: list[str]):
    """Scaler and encoder fitted on training rows only."""
    scaler, ohe = StandardScaler(), OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    cat = pp.SURICATA_CAT_COLS
    Xtr = np.hstack([scaler.fit_transform(train_df[num_cols].astype(np.float64)), ohe.fit_transform(train_df[cat])]).astype(np.float32)
    Xva = np.hstack([scaler.transform(val_df[num_cols].astype(np.float64)), ohe.transform(val_df[cat])]).astype(np.float32)
    Xte = np.hstack([scaler.transform(test_df[num_cols].astype(np.float64)), ohe.transform(test_df[cat])]).astype(np.float32)
    names = list(num_cols) + list(ohe.get_feature_names_out(cat))
    return Xtr, Xva, Xte, names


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
        if float((pred[neg] == 1).sum() / neg.sum()) > budget:
            continue
        r = recall_score(y, pred, zero_division=0)
        if r > best_recall:
            best_recall, best = r, float(t)
    return best


def metrics(y, s, th):
    pred = (s >= th).astype(int)
    neg = y == 0
    return {
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "fpr": round(float((pred[neg] == 1).sum() / neg.sum()), 4),
        "pr_auc": round(float(average_precision_score(y, s)), 4),
        "roc_auc": round(float(roc_auc_score(y, s)), 4),
    }


def ranking_metrics(y, s, base_rate):
    out = {}
    order = np.argsort(s)[::-1]
    for k in (25, 100, 500, 1000):
        hits = int(y[order[:k]].sum())
        out[f"precision_at_{k}"] = round(hits / k, 4)
        out[f"lift_at_{k}"] = round((hits / k) / base_rate, 3) if base_rate else None
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 2: feature engineering ablation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--out-report", default=str(REPORTS_DIR / "c4_feature_engineering.json"))
    args = parser.parse_args()

    built = build_configurations(args.seed)
    train_df, val_df, test_df = built["frames"]
    y_tr = train_df[pp.TARGET_BINARY].to_numpy(int)
    y_va = val_df[pp.TARGET_BINARY].to_numpy(int)
    y_te = test_df[pp.TARGET_BINARY].to_numpy(int)
    base_rate = float(y_te.mean())

    # Benign INT rows: the population Experiment 1 identified as the error source.
    int_benign_test = (test_df["state"].astype(str) == "INT").to_numpy() & (y_te == 0)
    print(f"[focus] benign INT rows in test: {int(int_benign_test.sum())}")

    report = {
        "experiment": "Experiment 2, feature engineering to reduce false positives",
        "result_status": {
            "status": "EXPLORATORY",
            "reason": (
                "The feature hypothesis came from a diagnostic that inspected test rows, so "
                "these results guide development but are not independent confirmation. The "
                "Red Team traces are the uncontaminated set."
            ),
        },
        "random_seed": args.seed,
        "hyperparameters_held_fixed": {k: {kk: str(vv) for kk, vv in v.items()} for k, v in TUNED.items()},
        "zero_denominator_policy": (
            "A flow with no packets gets ratio 0.5 plus empty_flow=1, so 'no traffic' is "
            "distinguishable from 'balanced traffic' instead of being silently encoded as 0."
        ),
        "states_given_interactions": built["states"],
        "configurations": {},
    }

    from tensorflow import keras
    from tensorflow.keras import layers

    for config_name, num_cols in built["configurations"].items():
        print(f"\n=== {config_name}  ({len(num_cols)} numeric features) ===")
        Xtr, Xva, Xte, names = encode(train_df, val_df, test_df, num_cols)
        entry = {"numeric_features": num_cols, "total_features": len(names), "models": {}}

        def finish(label, s_va, s_te, train_sec, infer_ms):
            th = threshold_max_f1(y_va, s_va)
            m = metrics(y_te, s_te, th)
            m["threshold_from_validation"] = round(th, 4)
            m["train_seconds"] = round(train_sec, 1)
            m["inference_ms_per_row"] = round(infer_ms, 5)
            m["recall_at_fpr_budget"] = {}
            for budget in FPR_BUDGETS:
                tb = threshold_at_fpr(y_va, s_va, budget)
                if tb is None:
                    m["recall_at_fpr_budget"][f"{budget:.2f}"] = "budget unreachable on validation"
                else:
                    pred = (s_te >= tb).astype(int)
                    neg = y_te == 0
                    m["recall_at_fpr_budget"][f"{budget:.2f}"] = {
                        "test_recall": round(float(recall_score(y_te, pred, zero_division=0)), 4),
                        "test_fpr": round(float((pred[neg] == 1).sum() / neg.sum()), 4),
                    }
            # Does it fix the population Experiment 1 blamed?
            flagged = (s_te >= th).astype(int)
            m["fpr_on_benign_INT_rows"] = round(float(flagged[int_benign_test].mean()), 4) if int_benign_test.sum() else None
            entry["models"][label] = m
            print(f"  {label:22} PR-AUC={m['pr_auc']:.4f} F1={m['f1']:.4f} recall={m['recall']:.4f} "
                  f"FPR={m['fpr']:.4f} FPR@INT={m['fpr_on_benign_INT_rows']}")

        t0 = time.perf_counter()
        lr = LogisticRegression(C=TUNED["logistic_regression"]["C"], class_weight="balanced",
                                max_iter=2000, n_jobs=-1, random_state=args.seed).fit(Xtr, y_tr)
        tt = time.perf_counter() - t0
        t1 = time.perf_counter(); s_te = lr.predict_proba(Xte)[:, 1]
        finish("logistic_regression", lr.predict_proba(Xva)[:, 1], s_te, tt, (time.perf_counter() - t1) / len(y_te) * 1000)

        t0 = time.perf_counter()
        rf = RandomForestClassifier(**TUNED["random_forest"], class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=args.seed).fit(Xtr, y_tr)
        tt = time.perf_counter() - t0
        t1 = time.perf_counter(); s_te = rf.predict_proba(Xte)[:, 1]
        finish("random_forest", rf.predict_proba(Xva)[:, 1], s_te, tt, (time.perf_counter() - t1) / len(y_te) * 1000)
        entry["random_forest_top_features"] = [
            {"feature": names[i], "importance": round(float(rf.feature_importances_[i]), 5)}
            for i in np.argsort(rf.feature_importances_)[::-1][:10]
        ]

        t0 = time.perf_counter()
        iso = IsolationForest(**TUNED["isolation_forest"], contamination="auto",
                              n_jobs=-1, random_state=args.seed).fit(Xtr[y_tr == 0])
        tt = time.perf_counter() - t0
        t1 = time.perf_counter(); iso_te = -iso.score_samples(Xte)
        finish("isolation_forest", -iso.score_samples(Xva), iso_te, tt, (time.perf_counter() - t1) / len(y_te) * 1000)
        entry["models"]["isolation_forest"]["ranking"] = ranking_metrics(y_te, iso_te, base_rate)

        keras.utils.set_random_seed(args.seed)
        inputs = keras.Input(shape=(Xtr.shape[1],)); x = inputs
        for units, rate in zip(TUNED["keras_mlp"]["units"], TUNED["keras_mlp"]["dropout"]):
            x = layers.Dense(units, activation="relu")(x); x = layers.Dropout(rate)(x)
        mlp = keras.Model(inputs, layers.Dense(1, activation="sigmoid")(x))
        mlp.compile(optimizer=keras.optimizers.Adam(TUNED["keras_mlp"]["lr"]), loss="binary_crossentropy")
        t0 = time.perf_counter()
        mlp.fit(Xtr, y_tr.astype(np.float32), validation_data=(Xva, y_va.astype(np.float32)),
                epochs=args.epochs, batch_size=512, verbose=0,
                class_weight={0: 1.0, 1: float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))},
                callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
        tt = time.perf_counter() - t0
        t1 = time.perf_counter(); s_te = mlp.predict(Xte, batch_size=4096, verbose=0).ravel()
        finish("keras_mlp", mlp.predict(Xva, batch_size=4096, verbose=0).ravel(), s_te, tt,
               (time.perf_counter() - t1) / len(y_te) * 1000)

        report["configurations"][config_name] = entry

    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Report: {args.out_report}")


if __name__ == "__main__":
    main()
