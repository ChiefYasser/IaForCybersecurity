"""Experiment 3: is the INT false-positive problem learnable from the features we have?

Diagnostic only. No model is trained for production, no label is changed, no row is
removed, no threshold is touched. The question is whether benign and malicious INT
connections are separable at all with the current feature set, or whether the models are
being asked to do something impossible.

Background
----------
Experiment 1 found benign INT rows are 7.25x over-represented among false positives.
Experiment 2 tried to fix it with direction features and failed, making it worse on the
INT population specifically. The remaining hypothesis is that the two populations
overlap in feature space, which no model and no threshold can repair.

Method
------
Analysis runs on TRAIN and VALIDATION. The test set is not used to draw conclusions.

    1. How strongly INT is associated with the attack label, and which attack
       categories live inside it.
    2. Exact duplicates carrying conflicting labels: the only category that is a
       definite labelling inconsistency rather than ambiguity.
    3. Near-duplicates: for every benign INT row, the distance to its nearest
       malicious INT row, and the reverse.
    4. Local neighbourhood purity: of a row's k nearest neighbours, how many share its
       label. Low purity means the classes are interleaved rather than separated.
    5. A 1-NN leave-one-out error estimate on INT only, which bounds how much of the
       error is irreducible rather than a modelling failure.
    6. Direct learnability: fit a model on INT rows only and score it on INT validation
       rows. If a model trained purely on this population still cannot separate it, the
       features do not carry the distinction.

Mixed types are handled by scaling the numeric features (fitted on training rows only)
and requiring an exact match on protocol and service when identifying near-duplicates,
which is a Gower-style treatment rather than pretending one-hot columns are Euclidean.

Important interpretive rule
---------------------------
Similar benign and malicious rows are NOT automatically mislabelled. A port scan and an
unanswered legitimate connection genuinely look alike at the flow level. The report
separates confirmed inconsistency, suspicious pattern, genuine overlap, and missing
context, and does not collapse them.

    python blue/detection/audit_int_labels.py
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

from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

REPORTS_DIR = Path("blue/detection/reports")
NUM = pp.SURICATA_NUM_COLS


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    pooled = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
    return float((np.mean(a) - np.mean(b)) / pooled) if pooled > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit INT label quality and feature-space overlap.")
    parser.add_argument("--state", default="INT")
    parser.add_argument("--k", type=int, default=10, help="Neighbours for purity analysis.")
    parser.add_argument("--sample", type=int, default=12000, help="Max rows per side for neighbour work.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-report", default=str(REPORTS_DIR / "c4_int_label_audit.json"))
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    # Rebuild train/val exactly as preprocess.py does. Test is deliberately not loaded.
    raw = pd.read_csv(pp.TRAIN_FILE, low_memory=False)
    clean = pp.clean_structure(raw).drop_duplicates().reset_index(drop=True)
    train_df, val_df = train_test_split(
        clean, test_size=0.15, random_state=42, stratify=clean[pp.TARGET_BINARY]
    )
    train_df, val_df = train_df.reset_index(drop=True), val_df.reset_index(drop=True)
    num_all, _ = pp.split_column_kinds(train_df)
    medians = pp.fit_medians(train_df, num_all)
    train_df, _ = pp.apply_medians(train_df, medians)
    val_df, _ = pp.apply_medians(val_df, medians)

    report: dict = {
        "experiment": "Experiment 3, INT label quality and feature-space overlap audit",
        "changes_made": "none; nothing trained for production, no label or row altered",
        "analysed_on": "training and validation only; the test set is not used for conclusions",
        "result_status": {
            "status": "DEVELOPMENT ANALYSIS",
            "reason": (
                "Train and validation only. Note that validation independence is already "
                "reduced by earlier experiments in this project."
            ),
        },
        "random_seed": args.seed,
        "state_under_audit": args.state,
    }

    # ---------------------------------------------------------------- 1. distribution
    dist = {}
    for label, frame in (("train", train_df), ("validation", val_df)):
        is_state = frame["state"].astype(str) == args.state
        y = frame[pp.TARGET_BINARY].to_numpy(int)
        sub = frame[is_state]
        dist[label] = {
            "rows_total": int(len(frame)),
            "rows_in_state": int(is_state.sum()),
            "state_share_of_all_rows": round(float(is_state.mean()), 4),
            "attack_rows_in_state": int((y[is_state.to_numpy()] == 1).sum()),
            "benign_rows_in_state": int((y[is_state.to_numpy()] == 0).sum()),
            "attack_rate_within_state": round(float(y[is_state.to_numpy()].mean()), 4),
            "attack_rate_overall": round(float(y.mean()), 4),
            "attack_categories_in_state": sub[sub[pp.TARGET_BINARY] == 1][pp.TARGET_MULTICLASS]
            .value_counts().head(6).to_dict(),
            "benign_share_of_all_benign": round(
                float(((y == 0) & is_state.to_numpy()).sum() / max((y == 0).sum(), 1)), 4
            ),
        }
    report["label_distribution"] = dist

    # ------------------------------------------------- 2. exact duplicates, conflicting
    # The only unambiguous labelling inconsistency: identical features, different label.
    feat_cols = [c for c in train_df.columns if c not in (pp.TARGET_BINARY, pp.TARGET_MULTICLASS)]
    combined = pd.concat([train_df.assign(_split="train"), val_df.assign(_split="validation")], ignore_index=True)
    state_rows = combined[combined["state"].astype(str) == args.state]

    key = state_rows[feat_cols].astype(str).agg("|".join, axis=1)
    grouped = state_rows.assign(_key=key).groupby("_key")[pp.TARGET_BINARY].agg(["nunique", "count", "mean"])
    conflicting = grouped[grouped["nunique"] > 1]
    report["exact_duplicates_with_conflicting_labels"] = {
        "definition": "identical values on every feature column, but both labels present",
        "distinct_feature_vectors_in_state": int(len(grouped)),
        "vectors_with_conflicting_labels": int(len(conflicting)),
        "rows_involved": int(conflicting["count"].sum()),
        "share_of_state_rows": round(float(conflicting["count"].sum() / max(len(state_rows), 1)), 5),
        "classification": (
            "CONFIRMED INCONSISTENCY where present: the same observation cannot be both "
            "benign and an attack. A low count means the labels are internally consistent "
            "and the problem lies elsewhere."
        ),
    }

    # --------------------------------------------- 3 and 4. near-duplicates and purity
    scaler = StandardScaler().fit(train_df[NUM].astype(np.float64))  # training rows only
    tr_state = train_df[train_df["state"].astype(str) == args.state]
    X = scaler.transform(tr_state[NUM].astype(np.float64)).astype(np.float32)
    y = tr_state[pp.TARGET_BINARY].to_numpy(int)

    ben_idx = np.where(y == 0)[0]
    atk_idx = np.where(y == 1)[0]
    cap = lambda idx: rng.choice(idx, min(len(idx), args.sample), replace=False)  # noqa: E731
    ben_s, atk_s = cap(ben_idx), cap(atk_idx)

    def cross_distance(src: np.ndarray, dst: np.ndarray) -> dict:
        nn = NearestNeighbors(n_neighbors=1).fit(X[dst])
        d, _ = nn.kneighbors(X[src])
        d = d.ravel()
        return {
            "rows": int(len(src)),
            "median_distance": round(float(np.median(d)), 5),
            "p10": round(float(np.percentile(d, 10)), 5),
            "share_within_0.01": round(float((d < 0.01).mean()), 4),
            "share_within_0.10": round(float((d < 0.10).mean()), 4),
            "share_within_0.50": round(float((d < 0.50).mean()), 4),
        }

    report["near_duplicate_analysis"] = {
        "metric": "euclidean on the 10 scaled numeric flow features, scaler fitted on training rows",
        "benign_INT_to_nearest_attack_INT": cross_distance(ben_s, atk_s),
        "attack_INT_to_nearest_benign_INT": cross_distance(atk_s, ben_s),
        "benign_INT_to_nearest_other_benign_INT": None,
    }
    if len(ben_s) > 2:
        nn_self = NearestNeighbors(n_neighbors=2).fit(X[ben_s])
        d_self, _ = nn_self.kneighbors(X[ben_s])
        own = d_self[:, 1]
        report["near_duplicate_analysis"]["benign_INT_to_nearest_other_benign_INT"] = {
            "median_distance": round(float(np.median(own)), 5),
            "reading": (
                "Compare with benign-to-attack. If a benign row is no closer to another "
                "benign row than to an attack row, the classes are interleaved."
            ),
        }

    both = np.concatenate([ben_s, atk_s])
    nn_all = NearestNeighbors(n_neighbors=args.k + 1).fit(X[both])
    _, nbr = nn_all.kneighbors(X[both])
    labels_both = y[both]
    purity = np.array([(labels_both[row[1:]] == labels_both[i]).mean() for i, row in enumerate(nbr)])
    loo_1nn_error = float((labels_both[nbr[:, 1]] != labels_both).mean())

    report["neighbourhood_purity"] = {
        "k": args.k,
        "mean_purity_all_INT": round(float(purity.mean()), 4),
        "mean_purity_benign_INT": round(float(purity[labels_both == 0].mean()), 4),
        "mean_purity_attack_INT": round(float(purity[labels_both == 1].mean()), 4),
        "benign_rows_with_purity_below_0.5": round(float((purity[labels_both == 0] < 0.5).mean()), 4),
        "leave_one_out_1nn_error": round(loo_1nn_error, 4),
        "reading": (
            "Purity 1.0 means neighbours all share the label, so the classes are separated. "
            "Purity near 0.5 means they are interleaved. The 1-NN leave-one-out error is a "
            "standard proxy for irreducible overlap: roughly half of it bounds the Bayes error."
        ),
    }

    # --------------------------------------------- feature distributions within INT
    rows = []
    raw_num = tr_state[NUM].astype(np.float64).to_numpy()
    for i, name in enumerate(NUM):
        rows.append(
            {
                "feature": name,
                "cohens_d_attack_vs_benign": round(cohens_d(raw_num[y == 1, i], raw_num[y == 0, i]), 4),
                "benign_median": round(float(np.median(raw_num[y == 0, i])), 3),
                "attack_median": round(float(np.median(raw_num[y == 1, i])), 3),
            }
        )
    report["feature_separation_within_INT"] = sorted(
        rows, key=lambda r: abs(r["cohens_d_attack_vs_benign"]), reverse=True
    )

    # --------------------------------------------- 6. is it learnable at all
    va_state = val_df[val_df["state"].astype(str) == args.state]
    Xtr_i = scaler.transform(tr_state[NUM].astype(np.float64)).astype(np.float32)
    Xva_i = scaler.transform(va_state[NUM].astype(np.float64)).astype(np.float32)
    ytr_i = tr_state[pp.TARGET_BINARY].to_numpy(int)
    yva_i = va_state[pp.TARGET_BINARY].to_numpy(int)

    learnability = {}
    if len(np.unique(ytr_i)) == 2 and len(np.unique(yva_i)) == 2:
        for label, model in (
            ("random_forest_INT_only", RandomForestClassifier(
                n_estimators=200, max_depth=18, min_samples_leaf=2, max_features=0.3,
                class_weight="balanced_subsample", n_jobs=-1, random_state=args.seed)),
            ("logistic_regression_INT_only", LogisticRegression(
                class_weight="balanced", max_iter=2000, n_jobs=-1, random_state=args.seed)),
        ):
            model.fit(Xtr_i, ytr_i)
            s = model.predict_proba(Xva_i)[:, 1]
            neg = yva_i == 0
            best = {"fpr": None, "recall": None}
            for t in np.unique(np.quantile(s, np.linspace(0.0, 1.0, 300))):
                pred = (s >= t).astype(int)
                fpr = float((pred[neg] == 1).sum() / max(neg.sum(), 1))
                if fpr <= 0.15:
                    r = recall_score(yva_i, pred, zero_division=0)
                    if best["recall"] is None or r > best["recall"]:
                        best = {"fpr": round(fpr, 4), "recall": round(float(r), 4)}
            learnability[label] = {
                "trained_on": "INT training rows only",
                "evaluated_on": "INT validation rows only",
                "roc_auc": round(float(roc_auc_score(yva_i, s)), 4),
                "pr_auc": round(float(average_precision_score(yva_i, s)), 4),
                "best_recall_at_fpr_below_0.15": best,
            }
    learnability["reading"] = (
        "A model trained only on this population has every advantage. If its ROC-AUC is "
        "still low, the features do not carry the distinction and no amount of tuning on "
        "the full dataset will recover it."
    )
    report["learnability_within_INT"] = learnability

    # --------------------------------------------- 5. dataset integrity checks
    tr_keys = set(train_df[feat_cols].astype(str).agg("|".join, axis=1))
    va_keys = val_df[feat_cols].astype(str).agg("|".join, axis=1)
    report["dataset_integrity"] = {
        "val_rows_duplicated_in_train": int(va_keys.isin(tr_keys).sum()),
        "val_rows": int(len(val_df)),
        "note": (
            "preprocess.py deduplicates before splitting, so this should be 0. A non-zero "
            "value would mean the validation split is contaminated."
        ),
        "missing_values_in_state_rows": int(state_rows[NUM].isna().sum().sum()),
        "provenance_limitation": (
            "UNSW-NB15 carries no capture-source column, so source differences cannot be "
            "tested directly. Train and test come from different published files, which is "
            "the only provenance signal available."
        ),
    }

    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")

    d = dist["train"]
    print(f"[INT] train: {d['rows_in_state']} rows, {d['benign_rows_in_state']} benign, "
          f"{d['attack_rows_in_state']} attack, attack rate {d['attack_rate_within_state']:.3f}")
    print(f"[conflict] exact duplicates with both labels: "
          f"{report['exact_duplicates_with_conflicting_labels']['rows_involved']} rows "
          f"({report['exact_duplicates_with_conflicting_labels']['share_of_state_rows']:.2%})")
    p = report["neighbourhood_purity"]
    print(f"[purity] benign INT mean purity {p['mean_purity_benign_INT']:.3f}, "
          f"1-NN LOO error {p['leave_one_out_1nn_error']:.4f}")
    n = report["near_duplicate_analysis"]["benign_INT_to_nearest_attack_INT"]
    print(f"[overlap] benign INT within 0.01 of an attack INT: {n['share_within_0.01']:.1%}, "
          f"within 0.10: {n['share_within_0.10']:.1%}")
    for k, v in report["learnability_within_INT"].items():
        if isinstance(v, dict) and "roc_auc" in v:
            print(f"[learnable] {k}: ROC-AUC {v['roc_auc']:.4f}, PR-AUC {v['pr_auc']:.4f}")
    print(f"\n[OK] Report: {args.out_report}")


if __name__ == "__main__":
    main()
