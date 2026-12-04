"""Stacked ensemble: a meta logistic regression that learns how to combine the detectors.

Covers requirement C4 ("essayer d'autres algorithmes ou architectures au-dela du minimum
et comparer les resultats").

Why this exists
---------------
The shipped ensemble in predict_alerts.py decides with a hand-written rule:

    is_attack = votes >= 2 or max_prob >= 0.85

Two problems with it, both measurable. First, it votes on thresholded yes/no outputs, so
a model scoring 0.84 and one scoring 0.51 are both just "no" and the difference is
thrown away. Second, the Red Team evasion report measured the rule performing worse than
its own best member: F1 0.830 against the Random Forest's 0.861, at a false positive
rate of 0.407 against 0.277. The rule is costing recall-adjusted quality rather than
adding it.

A meta-model is given the raw probabilities instead and learns when to trust whom.

Leakage protocol
----------------
The meta-model's training data is the base models' output, so it has to come from rows
the base models never fitted on, and the threshold has to come from rows the meta-model
never fitted on. Three disjoint stages:

    X_train        base models were fitted here (by train_baselines / train_deep_anomaly)
    X_val part 1   fit the StandardScaler and the meta logistic regression
    X_val part 2   choose the decision threshold targeting FPR <= 0.15
    X_test         evaluated once, at the end, nothing tuned on it

Comparing at a fixed false positive budget
------------------------------------------
Comparing F1 across models that sit at different false positive rates compares
different operating points, which is close to meaningless. Every configuration that has
a tunable threshold gets it chosen the same way, on the calibration subset, targeting
FPR <= 0.15. The headline metric is then recall at that budget, plus PR-AUC, which is
threshold-free. The realised test FPR is always reported, including when it overshoots
the target, because a budget set on validation does not transfer exactly.

    python blue/detection/train_stacking.py
"""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

PROCESSED = Path("data/processed/unsw_suricata_dataset.npz")
ARTIFACTS = Path("blue/detection/artifacts")
REPORTS_DIR = Path("blue/detection/reports")

# The meta-model never sees a raw flow feature, only what the detectors said about it.
# Keeping it to model outputs is what makes the coefficients readable.
META_FEATURES_FULL = ["lr_prob", "rf_prob", "mlp_prob", "iso_score", "spread"]
META_FEATURES_NO_ISO = ["lr_prob", "rf_prob", "mlp_prob", "spread"]

TARGET_FPR = 0.15


def load_base_models(tuned: bool) -> dict:
    """Load either the shipped detectors or the ones optimize_models.py selected.

    Both sets were fitted on X_train only, so the validation and test rows below are
    unseen either way. Loading rather than refitting keeps that guarantee visible.
    """
    from tensorflow import keras  # imported late so the module loads without TF

    if tuned:
        lr = joblib.load(ARTIFACTS / "unsw_suricata_tuned_logreg.joblib")["model"]
        rf = joblib.load(ARTIFACTS / "unsw_suricata_tuned_rf.joblib")["model"]
        iso = joblib.load(ARTIFACTS / "unsw_suricata_tuned_isoforest.joblib")["model"]
        mlp_path = ARTIFACTS / "unsw_suricata_tuned_mlp.keras"
        if not mlp_path.exists():
            raise FileNotFoundError(
                f"{mlp_path} missing. Run blue/detection/optimize_models.py first so the "
                "tuned MLP is saved alongside the other tuned models."
            )
        mlp = keras.models.load_model(mlp_path)
        thresholds = {"lr": 0.5, "rf": 0.5, "mlp": 0.5, "iso": 0.0}
    else:
        lr_bundle = joblib.load(ARTIFACTS / "unsw_suricata_logreg.joblib")
        rf_bundle = joblib.load(ARTIFACTS / "unsw_suricata_rf.joblib")
        iso_bundle = joblib.load(ARTIFACTS / "unsw_suricata_isoforest.joblib")
        mlp_meta = joblib.load(ARTIFACTS / "unsw_suricata_mlp_meta.joblib")
        lr, rf = lr_bundle["model"], rf_bundle["binary_model"]
        iso, mlp = iso_bundle["model"], keras.models.load_model(mlp_meta["keras_path"])
        thresholds = {
            "lr": float(lr_bundle.get("threshold", 0.5)),
            "rf": float(rf_bundle.get("threshold", 0.5)),
            "mlp": float(mlp_meta.get("threshold", 0.5)),
            "iso": float(iso_bundle.get("threshold", 0.0)),
        }
    return {"lr": lr, "rf": rf, "iso": iso, "mlp": mlp, "thresholds": thresholds}


def base_model_scores(X: np.ndarray, models: dict) -> dict:
    """Collect the raw outputs of the four detectors on one split."""
    lr_prob = models["lr"].predict_proba(X)[:, 1]
    rf_prob = models["rf"].predict_proba(X)[:, 1]
    mlp_prob = models["mlp"].predict(X, batch_size=4096, verbose=0).ravel()
    # Higher means more anomalous, matching predict_alerts.py.
    iso_score = -models["iso"].score_samples(X)

    supervised = np.vstack([lr_prob, rf_prob, mlp_prob])
    return {
        "lr_prob": lr_prob,
        "rf_prob": rf_prob,
        "mlp_prob": mlp_prob,
        "iso_score": iso_score,
        # Disagreement between the supervised models. Measured earlier while fitting the
        # RL priors: "critical" alerts are 87% real when the models agree and 49% when
        # they do not, so the spread carries information none of the three carries alone.
        "spread": supervised.max(axis=0) - supervised.min(axis=0),
        "thresholds": models["thresholds"],
    }


def stack_features(scores: dict, names: list[str]) -> np.ndarray:
    return np.column_stack([scores[name] for name in names])


def hand_written_rule(scores: dict) -> np.ndarray:
    """The shipped ensemble from predict_alerts.py, reproduced exactly for comparison."""
    th = scores["thresholds"]
    votes = (
        (scores["lr_prob"] >= th["lr"]).astype(int)
        + (scores["rf_prob"] >= th["rf"]).astype(int)
        + (scores["mlp_prob"] >= th["mlp"]).astype(int)
    )
    max_prob = np.maximum.reduce([scores["lr_prob"], scores["rf_prob"], scores["mlp_prob"]])
    return ((votes >= 2) | (max_prob >= 0.85)).astype(int)


def threshold_for_fpr(y_true: np.ndarray, score: np.ndarray, target_fpr: float) -> tuple[float, bool]:
    """Highest-recall threshold whose false positive rate stays inside the budget.

    Returns the threshold and whether the budget was met at all. Searching the observed
    score values rather than a fixed grid keeps this valid for the Isolation Forest,
    whose scores are not probabilities.
    """
    negatives = y_true == 0
    num_neg = int(np.sum(negatives))
    if num_neg == 0:
        return float(np.median(score)), False

    candidates = np.unique(np.quantile(score, np.linspace(0.0, 1.0, 400)))
    best_threshold, best_recall, met = None, -1.0, False

    for threshold in candidates:
        predicted = (score >= threshold).astype(int)
        fpr = float(np.sum(predicted[negatives] == 1) / num_neg)
        if fpr > target_fpr:
            continue
        met = True
        recall = recall_score(y_true, predicted, zero_division=0)
        if recall > best_recall:
            best_recall, best_threshold = recall, float(threshold)

    if best_threshold is None:
        # Nothing meets the budget. Fall back to best F1 so the row is still comparable,
        # and say so in the report rather than silently pretending the budget held.
        best_f1 = -1.0
        for threshold in candidates:
            f1 = f1_score(y_true, (score >= threshold).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_threshold = f1, float(threshold)

    return float(best_threshold), met


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray | None = None) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    out = {
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }
    if score is not None:
        out["pr_auc"] = float(average_precision_score(y_true, score))
        out["roc_auc"] = float(roc_auc_score(y_true, score))
    return out


def fit_meta_model(
    scores_meta: dict,
    y_meta: np.ndarray,
    names: list[str],
    seed: int,
) -> tuple[StandardScaler, LogisticRegression]:
    """Scaler and meta-model are fitted on the meta subset only.

    Standardising matters for more than conditioning: probabilities live on 0 to 1 and
    the Isolation Forest score does not, so without it the coefficients would not be
    comparable and the "does the anomaly detector contribute" readout would be noise.
    """
    scaler = StandardScaler().fit(stack_features(scores_meta, names))
    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    model.fit(scaler.transform(stack_features(scores_meta, names)), y_meta)
    return scaler, model


def main() -> None:
    parser = argparse.ArgumentParser(description="Stacked ensemble comparison (cahier C4).")
    parser.add_argument("--dataset", default=str(PROCESSED))
    parser.add_argument("--target-fpr", type=float, default=TARGET_FPR)
    parser.add_argument(
        "--meta-fraction",
        type=float,
        default=0.5,
        help="Share of the validation split used to fit the meta-model; the rest calibrates.",
    )
    parser.add_argument(
        "--tuned",
        action="store_true",
        help="Use the optimised base models instead of the shipped ones.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-report", default=None)
    args = parser.parse_args()
    if args.out_report is None:
        suffix = "_tuned" if args.tuned else ""
        args.out_report = str(REPORTS_DIR / f"c4_stacking_comparison{suffix}.json")

    dataset = Path(args.dataset)
    if not dataset.exists():
        raise FileNotFoundError(f"{dataset} not found. Run blue/data/preprocess.py first.")

    data = np.load(dataset, allow_pickle=True)
    X_val, y_val = data["X_val"].astype(np.float32), data["y_val_bin"].astype(int)
    X_test, y_test = data["X_test"].astype(np.float32), data["y_test_bin"].astype(int)

    # Split the validation rows so the meta-model and the threshold never share data.
    idx_meta, idx_cal = train_test_split(
        np.arange(len(y_val)),
        train_size=args.meta_fraction,
        random_state=args.seed,
        stratify=y_val,
    )
    print(
        f"[split] val={len(y_val)} -> meta={len(idx_meta)} (fit) + cal={len(idx_cal)} "
        f"(threshold) | test={len(y_test)} (untouched)"
    )

    models = load_base_models(args.tuned)
    which = "tuned (optimize_models.py)" if args.tuned else "shipped (train_baselines / train_deep_anomaly)"
    print(f"[models] base detectors: {which}")
    scores_val = base_model_scores(X_val, models)
    scores_test = base_model_scores(X_test, models)

    def subset(scores: dict, idx: np.ndarray) -> dict:
        return {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in scores.items()}

    scores_meta, scores_cal = subset(scores_val, idx_meta), subset(scores_val, idx_cal)
    y_meta, y_cal = y_val[idx_meta], y_val[idx_cal]

    configurations: dict[str, dict] = {}

    # --- single detectors, each given the same false positive budget -----------------
    singles = [
        ("logistic_regression_alone", "lr_prob"),
        ("random_forest_alone", "rf_prob"),
        ("keras_mlp_alone", "mlp_prob"),
        ("isolation_forest_alone", "iso_score"),
    ]
    for label, key in singles:
        threshold, met = threshold_for_fpr(y_cal, scores_cal[key], args.target_fpr)
        result = evaluate(y_test, (scores_test[key] >= threshold).astype(int), scores_test[key])
        result.update({"threshold": round(threshold, 4), "budget_met_on_calibration": met})
        configurations[label] = result

    # --- the shipped hand-written rule, which has no threshold to tune ----------------
    rule_pred = hand_written_rule(scores_test)
    rule_result = evaluate(y_test, rule_pred)
    rule_result.update(
        {
            "threshold": "fixed rule: votes >= 2 or max_prob >= 0.85",
            "budget_met_on_calibration": None,
            "note": "no tunable threshold, so it cannot be held to the false positive budget",
        }
    )
    configurations["current_hand_written_rule"] = rule_result

    # --- stacking, with and without the anomaly detector ------------------------------
    coefficients: dict[str, dict] = {}
    for label, names in (
        ("stacking_without_isolation_forest", META_FEATURES_NO_ISO),
        ("stacking_with_isolation_forest", META_FEATURES_FULL),
    ):
        scaler, meta = fit_meta_model(scores_meta, y_meta, names, args.seed)

        cal_score = meta.predict_proba(scaler.transform(stack_features(scores_cal, names)))[:, 1]
        threshold, met = threshold_for_fpr(y_cal, cal_score, args.target_fpr)

        test_score = meta.predict_proba(scaler.transform(stack_features(scores_test, names)))[:, 1]
        result = evaluate(y_test, (test_score >= threshold).astype(int), test_score)
        result.update({"threshold": round(threshold, 4), "budget_met_on_calibration": met})
        configurations[label] = result

        weights = {name: round(float(w), 4) for name, w in zip(names, meta.coef_[0])}
        coefficients[label] = {
            "standardized_coefficients": weights,
            "intercept": round(float(meta.intercept_[0]), 4),
            "ranked_by_influence": sorted(weights, key=lambda n: abs(weights[n]), reverse=True),
        }

    iso_weight = coefficients["stacking_with_isolation_forest"]["standardized_coefficients"]["iso_score"]
    supervised_weights = [
        abs(v)
        for k, v in coefficients["stacking_with_isolation_forest"]["standardized_coefficients"].items()
        if k != "iso_score"
    ]
    iso_verdict = (
        "negligible" if abs(iso_weight) < 0.1 * max(supervised_weights) else "non-trivial"
    )

    report = {
        "result_status": {
            "status": "EXPLORATORY, not a clean held-out measurement",
            "reason": (
                "Selection happens on validation only, but the experimenter inspected test "
                "metrics during development and chose later experiments accordingly. Treat "
                "test numbers as optimistic; the Red Team traces are the uncontaminated set."
            ),
        },
        "random_seed": args.seed,
        "requirement": "C4, comparison of an additional architecture beyond the minimum",
        "question": (
            "can a learned combiner beat the hand-written ensemble rule, and does the "
            "unsupervised detector contribute anything once its weight is learned"
        ),
        "protocol": {
            "base_models": which,
            "base_models_fitted_on": "X_train (loaded from artifacts, never refitted here)",
            "meta_model_fitted_on": f"{len(idx_meta)} validation rows",
            "threshold_calibrated_on": f"{len(idx_cal)} disjoint validation rows",
            "evaluated_on": f"X_test, {len(y_test)} rows, untouched until final evaluation",
            "target_fpr": args.target_fpr,
            "meta_features": META_FEATURES_FULL,
            "note": (
                "Every tunable configuration gets its threshold chosen the same way, so "
                "the comparison is at one operating point rather than across several."
            ),
        },
        "results": configurations,
        "meta_model": coefficients,
        "isolation_forest_contribution": {
            "standardized_weight": iso_weight,
            "verdict": iso_verdict,
            "f1_with": configurations["stacking_with_isolation_forest"]["f1"],
            "f1_without": configurations["stacking_without_isolation_forest"]["f1"],
            "pr_auc_with": configurations["stacking_with_isolation_forest"]["pr_auc"],
            "pr_auc_without": configurations["stacking_without_isolation_forest"]["pr_auc"],
        },
    }

    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")

    header = f"  {'configuration':36}{'recall':>9}{'precision':>11}{'F1':>8}{'PR-AUC':>9}{'test FPR':>10}"
    print(f"\n[OK] Seven configurations, threshold targeting FPR <= {args.target_fpr:.0%} on calibration.\n")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for label, m in configurations.items():
        pr = f"{m['pr_auc']:>9.3f}" if "pr_auc" in m else f"{'n/a':>9}"
        flag = "" if m.get("budget_met_on_calibration") is not False else "  (budget unmet)"
        print(
            f"  {label:36}{m['recall']:>9.3f}{m['precision']:>11.3f}"
            f"{m['f1']:>8.3f}{pr}{m['fpr']:>10.3f}{flag}"
        )

    print("\n  Standardized meta-model coefficients (larger magnitude = more influence):")
    for label, info in coefficients.items():
        pretty = ", ".join(f"{k}={v:+.3f}" for k, v in info["standardized_coefficients"].items())
        print(f"    {label:36} {pretty}")
    print(f"\n  Isolation Forest contribution: weight {iso_weight:+.3f}, judged {iso_verdict}.")
    print(f"  Report: {args.out_report}")


if __name__ == "__main__":
    main()
