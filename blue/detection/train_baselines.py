import argparse
import json
import os
import time
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder

PROCESSED_DIR = os.path.join("data", "processed")
ARTIFACTS_DIR = os.path.join("blue", "detection", "artifacts")
REPORTS_DIR = os.path.join("blue", "detection", "reports")

DATASETS = ["unsw_full", "unsw_suricata"]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "false_positive_rate": fpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def find_best_threshold(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
    max_fpr: float | None = None,
) -> float:
    """Choose the decision threshold on the validation split.

    Maximising F1 alone pushes hard towards recall on this class balance and lands the
    Suricata profile around a 43 percent false positive rate, which is a lot of analyst
    time. Passing max_fpr restricts the search to thresholds that stay inside a false
    positive budget and picks the best F1 within it, which is the operating point an
    analyst team would actually choose. The default keeps the original behaviour so
    previously reported numbers stay reproducible.
    """
    grid = np.linspace(0.2, 0.8, 61)
    negatives = y_val == 0
    num_neg = int(np.sum(negatives))

    def search(enforce_budget: bool) -> tuple[float, float]:
        best_th, best_f1 = 0.5, -1.0
        for th in grid:
            preds = (y_val_prob >= th).astype(int)
            if enforce_budget and max_fpr is not None and num_neg > 0:
                fpr = float(np.sum(preds[negatives] == 1) / num_neg)
                if fpr > max_fpr:
                    continue
            score = f1_score(y_val, preds, zero_division=0)
            if score > best_f1:
                best_f1, best_th = score, float(th)
        return best_th, best_f1

    if max_fpr is not None:
        th, f1 = search(enforce_budget=True)
        if f1 >= 0.0:
            return th
        # No threshold meets the budget, so fall back and let the caller see the real FPR.
        print(f"[WARN] No threshold keeps FPR <= {max_fpr:.2f}; falling back to best F1.")

    return search(enforce_budget=False)[0]


def run_for_dataset(prefix: str, max_fpr: float | None = None) -> dict:
    npz_path = os.path.join(PROCESSED_DIR, f"{prefix}_dataset.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Missing {npz_path}. Run blue/data/preprocess.py first.")

    data = np.load(npz_path, allow_pickle=True)
    X_train = data["X_train"]
    y_train_bin = data["y_train_bin"]
    y_train_multi = data["y_train_multi"].astype(str)

    X_val = data["X_val"]
    y_val_bin = data["y_val_bin"]

    X_test = data["X_test"]
    y_test_bin = data["y_test_bin"]
    y_test_multi = data["y_test_multi"].astype(str)

    results = {}

    # 1. Logistic Regression (Binary)
    t0 = time.perf_counter()
    # n_jobs is not accepted by LogisticRegression from scikit-learn 1.10 onwards, and
    # it never did anything here: it only applies to the liblinear and saga one-vs-rest
    # paths, not to the default lbfgs solver. Removing it changes no result.
    lr = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    lr.fit(X_train, y_train_bin)
    lr_train_sec = time.perf_counter() - t0

    lr_val_prob = lr.predict_proba(X_val)[:, 1]
    lr_th = find_best_threshold(y_val_bin, lr_val_prob, max_fpr)

    t1 = time.perf_counter()
    lr_test_prob = lr.predict_proba(X_test)[:, 1]
    lr_infer_ms = ((time.perf_counter() - t1) / max(len(X_test), 1)) * 1000.0
    lr_test_pred = (lr_test_prob >= lr_th).astype(int)

    lr_metrics = compute_metrics(y_test_bin, lr_test_pred, lr_test_prob)
    lr_metrics["threshold"] = lr_th
    lr_metrics["train_time_sec"] = round(lr_train_sec, 3)
    lr_metrics["avg_infer_ms_per_sample"] = round(lr_infer_ms, 5)
    results["logistic_regression"] = lr_metrics

    joblib.dump(
        {"model": lr, "threshold": lr_th, "prefix": prefix},
        os.path.join(ARTIFACTS_DIR, f"{prefix}_logreg.joblib"),
    )

    # 2. Random Forest (Binary + Multi-class)
    t0 = time.perf_counter()
    rf_bin = RandomForestClassifier(
        n_estimators=200,
        max_depth=24,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    rf_bin.fit(X_train, y_train_bin)
    rf_train_sec = time.perf_counter() - t0

    rf_val_prob = rf_bin.predict_proba(X_val)[:, 1]
    rf_th = find_best_threshold(y_val_bin, rf_val_prob, max_fpr)

    t1 = time.perf_counter()
    rf_test_prob = rf_bin.predict_proba(X_test)[:, 1]
    rf_infer_ms = ((time.perf_counter() - t1) / max(len(X_test), 1)) * 1000.0
    rf_test_pred = (rf_test_prob >= rf_th).astype(int)

    rf_metrics = compute_metrics(y_test_bin, rf_test_pred, rf_test_prob)
    rf_metrics["threshold"] = rf_th
    rf_metrics["train_time_sec"] = round(rf_train_sec, 3)
    rf_metrics["avg_infer_ms_per_sample"] = round(rf_infer_ms, 5)

    # Multi-class Random Forest for attack_cat visibility
    le = LabelEncoder()
    y_train_mc_enc = le.fit_transform(y_train_multi)
    rf_multi = RandomForestClassifier(
        n_estimators=150,
        max_depth=24,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    rf_multi.fit(X_train, y_train_mc_enc)
    mc_preds_enc = rf_multi.predict(X_test)
    mc_preds = le.inverse_transform(mc_preds_enc)
    rf_metrics["multiclass_accuracy"] = float(accuracy_score(y_test_multi, mc_preds))
    rf_metrics["multiclass_macro_f1"] = float(
        f1_score(y_test_multi, mc_preds, average="macro", zero_division=0)
    )

    results["random_forest"] = rf_metrics

    joblib.dump(
        {
            "binary_model": rf_bin,
            "multiclass_model": rf_multi,
            "label_encoder": le,
            "threshold": rf_th,
            "prefix": prefix,
        },
        os.path.join(ARTIFACTS_DIR, f"{prefix}_rf.joblib"),
    )

    return results


def main():
    parser = argparse.ArgumentParser(description="Train the S3 baseline detectors.")
    parser.add_argument(
        "--max-fpr",
        type=float,
        default=None,
        help=(
            "Optional false positive budget for threshold selection, for example 0.15. "
            "Without it the threshold maximises F1, which on this data gives a high "
            "false positive rate. The chosen operating point is always reported."
        ),
    )
    args = parser.parse_args()

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    summary = {}
    for prefix in DATASETS:
        print(f"[TRAIN] Running baseline models on '{prefix}'...")
        res = run_for_dataset(prefix, max_fpr=args.max_fpr)
        summary[prefix] = res
        for model_name, m in res.items():
            print(
                f"  -> {model_name:20s} | F1={m['f1']:.4f} | ROC-AUC={m['roc_auc']:.4f} | "
                f"FPR={m['false_positive_rate']:.4f} | {m['avg_infer_ms_per_sample']:.4f} ms/row"
            )

    out_path = os.path.join(REPORTS_DIR, "s3_baselines_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved baseline metrics to {out_path}")


if __name__ == "__main__":
    main()