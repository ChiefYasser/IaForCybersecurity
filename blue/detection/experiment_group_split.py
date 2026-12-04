"""Experiment 4: was the INT result real, or was it memorisation?

Experiment 3 reported an INT-only Random Forest at ROC-AUC 0.9229 and 83.2% recall at
15% FPR. It also reported that 7.6% of validation rows have a feature-identical twin in
training, and that benign INT rows sit at median distance 0.000 from attack INT rows.
Those two findings are in tension: a model can score well on rows it has memorised.

This script re-measures everything under a split where memorisation is impossible, then
asks whether an INT specialist still beats the global model.

Phases implemented here
-----------------------
1. SHA-256 fingerprinting of the raw predictor vector, and a contradictory-label report.
2. A four-way GROUP-DISJOINT split keyed on the fingerprint.
3. Fresh baselines for all four required algorithms on the new partitions.
4. Global Random Forest against an INT specialist, on exactly the same INT rows.

Phases 5 and 6 (sample weighting, hybrid routing) are deliberately NOT run here. The
brief gates them on phase 4 showing a credible opportunity, and running them before
that would be deciding the answer in advance.

Why the final partition comes from the training file
----------------------------------------------------
The official test file has been inspected repeatedly in earlier experiments and cannot
serve as an untouched benchmark. All four partitions are therefore carved from
UNSW_NB15_training-set.csv, group-disjoint, and the final partition is scored exactly
once at the end.

Fingerprint definition
----------------------
Labels, attack categories and the row id are excluded. Categoricals are stripped and
lowercased. Missing values get one fixed token. Floats are serialised with '.17g',
which round-trips float64 exactly, so no artificial differences are introduced and no
real ones are lost. Identical predictor vectors therefore always hash identically,
whatever their labels say.

    python blue/detection/experiment_group_split.py
"""

import argparse
import hashlib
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

from sklearn.ensemble import IsolationForest, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

REPORTS_DIR = Path("blue/detection/reports")
NUM, CAT = pp.SURICATA_NUM_COLS, pp.SURICATA_CAT_COLS
LABEL_DERIVED = {pp.TARGET_BINARY, pp.TARGET_MULTICLASS, "id"}
MISSING_TOKEN = "<NA>"

TUNED_RF = {"n_estimators": 200, "max_depth": 18, "min_samples_leaf": 2, "max_features": 0.3}
TUNED_ISO = {"n_estimators": 200, "max_samples": 32768, "max_features": 0.6}
TUNED_MLP = {"units": (256, 128, 64), "dropout": (0.15, 0.10, 0.05), "lr": 1e-3}
FPR_BUDGETS = (0.05, 0.10, 0.15)


def fingerprint_frame(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Stable SHA-256 over the ordered raw predictor values."""
    parts = []
    for col in columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            # '.17g' round-trips float64 exactly: no artificial differences, none lost.
            text = s.map(lambda v: MISSING_TOKEN if pd.isna(v) else format(float(v), ".17g"))
        else:
            text = s.astype("string").str.strip().str.lower().fillna(MISSING_TOKEN)
        parts.append(text.astype(str))
    joined = parts[0].str.cat(parts[1:], sep="\x1f")
    return joined.map(lambda v: hashlib.sha256(v.encode("utf-8")).hexdigest())


def metrics_block(y, score, threshold) -> dict:
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "fpr": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
        "roc_auc": round(float(roc_auc_score(y, score)), 4) if len(np.unique(y)) == 2 else None,
        "pr_auc": round(float(average_precision_score(y, score)), 4) if len(np.unique(y)) == 2 else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def threshold_at_fpr(y, score, budget):
    neg = y == 0
    best, best_recall = None, -1.0
    for t in np.unique(np.quantile(score, np.linspace(0.0, 1.0, 400))):
        pred = (score >= t).astype(int)
        if float((pred[neg] == 1).sum() / max(neg.sum(), 1)) > budget:
            continue
        r = recall_score(y, pred, zero_division=0)
        if r > best_recall:
            best_recall, best = r, float(t)
    return best


def threshold_max_f1(y, score):
    best, best_f1 = 0.5, -1.0
    for t in np.unique(np.quantile(score, np.linspace(0.02, 0.98, 200))):
        f1 = f1_score(y, (score >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best = f1, float(t)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Group-disjoint re-evaluation and INT specialist test.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--out-report", default=str(REPORTS_DIR / "c4_group_split_experiment.json"))
    args = parser.parse_args()

    # ------------------------------------------------ PHASE 1: fingerprint + conflicts
    raw = pd.read_csv(pp.TRAIN_FILE, low_memory=False)
    df = pp.clean_structure(raw).reset_index(drop=True)  # no drop_duplicates: we group instead
    num_all, _ = pp.split_column_kinds(df)
    df, _ = pp.apply_medians(df, pp.fit_medians(df, num_all))

    predictors = [c for c in df.columns if c not in LABEL_DERIVED]
    df["_fp"] = fingerprint_frame(df, predictors)
    y_all = df[pp.TARGET_BINARY].to_numpy(int)
    is_int = (df["state"].astype(str) == "INT").to_numpy()

    grp = df.groupby("_fp")[pp.TARGET_BINARY].agg(["nunique", "count", "sum"])
    conflict_fp = set(grp.index[grp["nunique"] > 1])
    conflict_rows = df["_fp"].isin(conflict_fp)

    report: dict = {
        "experiment": "Experiment 4, leakage-resistant re-evaluation and INT specialist test",
        "question": "was the INT-only ROC-AUC of 0.9229 genuine, or memorisation of duplicated rows",
        "result_status": {
            "status": "GROUP-DISJOINT, the strongest evaluation available in this project",
            "reason": (
                "All four partitions are carved from the training file and keyed on a raw "
                "feature fingerprint, so no predictor vector appears in more than one "
                "partition. The official test file is excluded entirely because earlier "
                "experiments inspected it repeatedly."
            ),
        },
        "random_seed": args.seed,
        "phase_1_fingerprinting": {
            "predictor_columns": len(predictors),
            "excluded_as_label_derived_or_identifier": sorted(LABEL_DERIVED),
            "rows": int(len(df)),
            "unique_fingerprints": int(df["_fp"].nunique()),
            "duplication_factor": round(float(len(df) / df["_fp"].nunique()), 3),
        },
        "phase_1_contradictory_labels": {
            "fingerprints_with_multiple_labels": int(len(conflict_fp)),
            "rows_involved": int(conflict_rows.sum()),
            "share_of_rows": round(float(conflict_rows.mean()), 5),
            "benign_rows_in_conflicting_groups": int(((y_all == 0) & conflict_rows.to_numpy()).sum()),
            "attack_rows_in_conflicting_groups": int(((y_all == 1) & conflict_rows.to_numpy()).sum()),
            "by_state": df[conflict_rows].groupby(df["state"].astype(str)).size().sort_values(ascending=False).head(6).to_dict(),
            "impact": (
                "A deterministic model cannot give two different answers to one identical "
                "input, so every conflicting group contributes an irreducible error equal "
                "to its minority share. This is a floor on achievable accuracy, not a "
                "modelling failure."
            ),
            "classification": (
                "CONFIRMED INCONSISTENCY at the row level. Whether it is mislabelling or "
                "genuine ambiguity cannot be decided from flow features alone, because the "
                "dataset carries no payload or session context to break the tie."
            ),
        },
    }
    print(f"[phase1] rows={len(df)} unique fingerprints={df['_fp'].nunique()} "
          f"conflicting groups={len(conflict_fp)} rows involved={int(conflict_rows.sum())}")

    # ------------------------------------------------ PHASE 2: group-disjoint 4-way split
    # Stratify on label and INT jointly so both survive the grouping.
    strat = (y_all * 2 + is_int.astype(int))
    folds = np.full(len(df), -1)
    sgk = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=args.seed)
    for k, (_, idx) in enumerate(sgk.split(df, strat, groups=df["_fp"])):
        folds[idx] = k

    assign = {**{k: "train" for k in range(6)}, 6: "selection", 7: "calibration", 8: "final_eval", 9: "final_eval"}
    part = np.array([assign[f] for f in folds])

    parts = {name: np.where(part == name)[0] for name in ("train", "selection", "calibration", "final_eval")}
    fps = {name: set(df["_fp"].iloc[idx]) for name, idx in parts.items()}
    crossings = {
        f"{a} & {b}": len(fps[a] & fps[b])
        for i, a in enumerate(parts) for b in list(parts)[i + 1:]
    }
    report["phase_2_split"] = {
        "strategy": "StratifiedGroupKFold(10) on fingerprint groups, stratified on label x INT",
        "partitions": {
            name: {
                "rows": int(len(idx)),
                "unique_fingerprints": int(df['_fp'].iloc[idx].nunique()),
                "attack_rate": round(float(y_all[idx].mean()), 4),
                "int_share": round(float(is_int[idx].mean()), 4),
                "benign_int_rows": int(((y_all[idx] == 0) & is_int[idx]).sum()),
                "conflicting_groups_present": int(df["_fp"].iloc[idx].isin(conflict_fp).sum()),
            }
            for name, idx in parts.items()
        },
        "fingerprints_shared_between_partitions": crossings,
        "group_separation_verified": all(v == 0 for v in crossings.values()),
    }
    print(f"[phase2] " + " ".join(f"{n}={len(i)}" for n, i in parts.items()) +
          f" | group separation clean: {all(v == 0 for v in crossings.values())}")

    # ------------------------------------------------ encoding, fitted on train only
    tr, sel, cal, fin = (df.iloc[parts[n]].reset_index(drop=True) for n in ("train", "selection", "calibration", "final_eval"))
    scaler, ohe = StandardScaler(), OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    enc = lambda f, fit=False: np.hstack([  # noqa: E731
        (scaler.fit_transform if fit else scaler.transform)(f[NUM].astype(np.float64)),
        (ohe.fit_transform if fit else ohe.transform)(f[CAT]),
    ]).astype(np.float32)
    Xtr, ytr = enc(tr, fit=True), tr[pp.TARGET_BINARY].to_numpy(int)
    Xsel, ysel = enc(sel), sel[pp.TARGET_BINARY].to_numpy(int)
    Xcal, ycal = enc(cal), cal[pp.TARGET_BINARY].to_numpy(int)
    Xfin, yfin = enc(fin), fin[pp.TARGET_BINARY].to_numpy(int)
    int_fin = (fin["state"].astype(str) == "INT").to_numpy()

    # ------------------------------------------------ PHASE 3: fresh baselines
    from tensorflow import keras
    from tensorflow.keras import layers

    baselines = {}

    def evaluate_model(label, s_cal, s_fin, train_sec, infer_ms, extra=None):
        th = threshold_max_f1(ycal, s_cal)
        block = metrics_block(yfin, s_fin, th)
        block["threshold_from_calibration"] = round(th, 4)
        block["train_seconds"] = round(train_sec, 1)
        block["inference_ms_per_row"] = round(infer_ms, 5)
        block["recall_at_fpr_budget"] = {}
        for b in FPR_BUDGETS:
            tb = threshold_at_fpr(ycal, s_cal, b)
            if tb is None:
                block["recall_at_fpr_budget"][f"{b:.2f}"] = "unreachable on calibration"
            else:
                pred = (s_fin >= tb).astype(int)
                neg = yfin == 0
                block["recall_at_fpr_budget"][f"{b:.2f}"] = {
                    "recall": round(float(recall_score(yfin, pred, zero_division=0)), 4),
                    "fpr": round(float((pred[neg] == 1).sum() / neg.sum()), 4),
                }
        # Unique-fingerprint view: duplicated rows inside a partition can skew row metrics.
        _, uniq = np.unique(fin["_fp"].to_numpy(), return_index=True)
        block["unique_fingerprint_view"] = metrics_block(yfin[uniq], s_fin[uniq], th)
        block["unique_fingerprint_rows"] = int(len(uniq))
        if extra:
            block.update(extra)
        baselines[label] = block
        print(f"  {label:22} PR-AUC={block['pr_auc']} F1={block['f1']} recall={block['recall']} FPR={block['fpr']}")

    print("[phase3] fresh baselines on group-disjoint partitions")
    t0 = time.perf_counter()
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=args.seed).fit(Xtr, ytr)
    tt = time.perf_counter() - t0
    t1 = time.perf_counter(); sf = lr.predict_proba(Xfin)[:, 1]
    evaluate_model("logistic_regression", lr.predict_proba(Xcal)[:, 1], sf, tt, (time.perf_counter() - t1) / len(yfin) * 1000)

    t0 = time.perf_counter()
    rf = RandomForestClassifier(**TUNED_RF, class_weight="balanced_subsample", n_jobs=-1, random_state=args.seed).fit(Xtr, ytr)
    tt = time.perf_counter() - t0
    t1 = time.perf_counter(); sf = rf.predict_proba(Xfin)[:, 1]
    evaluate_model("random_forest", rf.predict_proba(Xcal)[:, 1], sf, tt, (time.perf_counter() - t1) / len(yfin) * 1000)

    t0 = time.perf_counter()
    iso = IsolationForest(**TUNED_ISO, contamination="auto", n_jobs=-1, random_state=args.seed).fit(Xtr[ytr == 0])
    tt = time.perf_counter() - t0
    t1 = time.perf_counter(); iso_fin = -iso.score_samples(Xfin)
    base_rate = float(yfin.mean())
    order = np.argsort(iso_fin)[::-1]
    ranking = {}
    for k in (25, 100, 500, 1000):
        hits = int(yfin[order[:k]].sum())
        ranking[f"precision_at_{k}"] = round(hits / k, 4)
        ranking[f"lift_at_{k}"] = round((hits / k) / base_rate, 3)
    evaluate_model("isolation_forest", -iso.score_samples(Xcal), iso_fin, tt,
                   (time.perf_counter() - t1) / len(yfin) * 1000,
                   extra={"anomaly_ranking": ranking, "base_rate": round(base_rate, 4)})

    keras.utils.set_random_seed(args.seed)
    inp = keras.Input(shape=(Xtr.shape[1],)); x = inp
    for u, d_ in zip(TUNED_MLP["units"], TUNED_MLP["dropout"]):
        x = layers.Dense(u, activation="relu")(x); x = layers.Dropout(d_)(x)
    mlp = keras.Model(inp, layers.Dense(1, activation="sigmoid")(x))
    mlp.compile(optimizer=keras.optimizers.Adam(TUNED_MLP["lr"]), loss="binary_crossentropy")
    t0 = time.perf_counter()
    mlp.fit(Xtr, ytr.astype(np.float32), validation_data=(Xsel, ysel.astype(np.float32)),
            epochs=args.epochs, batch_size=512, verbose=0,
            class_weight={0: 1.0, 1: float((ytr == 0).sum() / max((ytr == 1).sum(), 1))},
            callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
    tt = time.perf_counter() - t0
    t1 = time.perf_counter(); sf = mlp.predict(Xfin, batch_size=4096, verbose=0).ravel()
    evaluate_model("keras_mlp", mlp.predict(Xcal, batch_size=4096, verbose=0).ravel(), sf, tt,
                   (time.perf_counter() - t1) / len(yfin) * 1000)
    report["phase_3_baselines"] = baselines

    # ------------------------------------------------ PHASE 4: global vs INT specialist
    print("[phase4] global Random Forest against an INT specialist, same INT rows")
    int_tr = (tr["state"].astype(str) == "INT").to_numpy()
    int_cal = (cal["state"].astype(str) == "INT").to_numpy()

    specialist = RandomForestClassifier(**TUNED_RF, class_weight="balanced_subsample",
                                        n_jobs=-1, random_state=args.seed).fit(Xtr[int_tr], ytr[int_tr])

    y_int_fin = yfin[int_fin]
    comparison = {}
    for label, s_cal_int, s_fin_int in (
        ("A_global_random_forest", rf.predict_proba(Xcal[int_cal])[:, 1], rf.predict_proba(Xfin[int_fin])[:, 1]),
        ("B_int_specialist", specialist.predict_proba(Xcal[int_cal])[:, 1], specialist.predict_proba(Xfin[int_fin])[:, 1]),
    ):
        th = threshold_max_f1(ycal[int_cal], s_cal_int)
        block = metrics_block(y_int_fin, s_fin_int, th)
        block["threshold_from_calibration"] = round(th, 4)
        tb = threshold_at_fpr(ycal[int_cal], s_cal_int, 0.15)
        if tb is not None:
            pred = (s_fin_int >= tb).astype(int)
            neg = y_int_fin == 0
            block["at_fpr_budget_0.15"] = {
                "recall": round(float(recall_score(y_int_fin, pred, zero_division=0)), 4),
                "fpr": round(float((pred[neg] == 1).sum() / max(neg.sum(), 1)), 4),
            }
        comparison[label] = block
        print(f"  {label:26} ROC-AUC={block['roc_auc']} recall={block['recall']} FPR={block['fpr']} "
              f"@0.15={block.get('at_fpr_budget_0.15')}")

    report["phase_4_int_comparison"] = {
        "evaluated_on": f"the same {int(int_fin.sum())} group-disjoint INT rows for both models",
        "int_rows_in_final_eval": int(int_fin.sum()),
        "benign_int_rows_in_final_eval": int(((y_int_fin == 0)).sum()),
        "previous_leaky_result": {
            "int_only_random_forest_roc_auc": 0.9229,
            "recall_at_fpr_0.15": 0.832,
            "caveat": "measured on a split where 7.6% of validation rows had a training twin",
        },
        "results": comparison,
    }
    report["phases_5_and_6"] = (
        "Not run. The brief gates sample weighting and hybrid routing on phase 4 showing a "
        "credible opportunity. Running them first would presuppose the answer."
    )

    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Report: {args.out_report}")


if __name__ == "__main__":
    main()
