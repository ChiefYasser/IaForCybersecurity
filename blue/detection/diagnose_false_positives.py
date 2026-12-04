"""Diagnostic: why is legitimate traffic being classified as malicious?

Experiment 1 of the optimisation phase. This script CHANGES NOTHING. It only measures.
No model is retrained, no threshold is retuned, no feature is engineered. The point is
to establish the cause before proposing a fix.

The question it has to answer
-----------------------------
The supervised detectors sit at a 23% to 37% false positive rate on test. An earlier
explanation of mine blamed the different attack prevalence between validation (51.8%)
and test (37.6%). That explanation is wrong: FPR is conditional on benign rows, so
class balance cannot move it. Something about the benign traffic itself, or about the
scores the models assign to it, must differ.

What is measured
----------------
1. False positives per model on validation and on test, at a threshold fixed on
   validation and never touched afterwards.
2. The distribution of model scores on BENIGN rows, validation against test. If benign
   test rows are scored higher, that is the direct mechanism.
3. False positives against correctly classified benign rows, feature by feature, in
   real units rather than standardised ones.
4. Benign validation against benign test, feature by feature, to see which shifts.
5. Categorical breakdown: which protocols, services and connection states produce
   false positives.
6. Whether the three supervised models fail on the SAME rows or different ones, which
   decides whether an architecture change could help at all.
7. Which features drive the errors, via permutation importance, a directly
   interpretable false-positive discriminator, and SHAP on a sample.

Integrity
---------
The threshold comes from validation. Test is inspected here as EXPLORATORY diagnostics,
not as independent confirmation, and it has already been examined in earlier
experiments. Nothing in this file selects a model, a feature or a threshold.

    python blue/detection/diagnose_false_positives.py
"""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from scipy import stats as scipy_stats  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, export_text  # noqa: E402

PROCESSED = Path("data/processed/unsw_suricata_dataset.npz")
ARTIFACTS = Path("blue/detection/artifacts")
REPORTS_DIR = Path("blue/detection/reports")


def load_models() -> dict:
    """The tuned detectors. Logistic Regression is unchanged from the shipped one."""
    from tensorflow import keras

    return {
        "random_forest": joblib.load(ARTIFACTS / "unsw_suricata_tuned_rf.joblib")["model"],
        "keras_mlp": keras.models.load_model(ARTIFACTS / "unsw_suricata_tuned_mlp.keras"),
        "logistic_regression": joblib.load(ARTIFACTS / "unsw_suricata_tuned_logreg.joblib")["model"],
    }


def score(model, name: str, X: np.ndarray) -> np.ndarray:
    if name == "keras_mlp":
        return model.predict(X, batch_size=4096, verbose=0).ravel()
    return model.predict_proba(X)[:, 1]


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Chosen on VALIDATION only, matching train_baselines.py, then frozen."""
    best, best_f1 = 0.5, -1.0
    for t in np.unique(np.quantile(s, np.linspace(0.02, 0.98, 200))):
        f1 = f1_score(y, (s >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best = f1, float(t)
    return best


def describe(values: np.ndarray) -> dict:
    return {
        "mean": round(float(np.mean(values)), 4),
        "std": round(float(np.std(values)), 4),
        "p25": round(float(np.percentile(values, 25)), 4),
        "median": round(float(np.median(values)), 4),
        "p75": round(float(np.percentile(values, 75)), 4),
        "p90": round(float(np.percentile(values, 90)), 4),
    }


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Standardised mean difference, so features on different scales stay comparable."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    pooled = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / pooled) if pooled > 0 else 0.0


def compare_groups(A: np.ndarray, B: np.ndarray, names: list[str], label_a: str, label_b: str, top: int = 8) -> list[dict]:
    """Rank features by how strongly they separate two groups of rows."""
    rows = []
    for i, name in enumerate(names):
        a, b = A[:, i], B[:, i]
        d = cohens_d(a, b)
        if abs(d) < 1e-9:
            continue
        rows.append(
            {
                "feature": name,
                "cohens_d": round(d, 4),
                f"mean_{label_a}": round(float(a.mean()), 4),
                f"mean_{label_b}": round(float(b.mean()), 4),
                "ks_statistic": round(float(scipy_stats.ks_2samp(a, b).statistic), 4),
            }
        )
    return sorted(rows, key=lambda r: abs(r["cohens_d"]), reverse=True)[:top]


def categorical_breakdown(X: np.ndarray, names: list[str], mask_fp: np.ndarray, mask_tn: np.ndarray, prefix: str, top: int = 6) -> list[dict]:
    """Which categories are over-represented among false positives."""
    members = [(i, n[len(prefix):]) for i, n in enumerate(names) if n.startswith(prefix)]
    rows = []
    for i, label in members:
        fp_share = float(X[mask_fp, i].mean()) if mask_fp.sum() else 0.0
        tn_share = float(X[mask_tn, i].mean()) if mask_tn.sum() else 0.0
        if fp_share < 0.005 and tn_share < 0.005:
            continue
        rows.append(
            {
                "category": label,
                "share_of_false_positives": round(fp_share, 4),
                "share_of_correct_benign": round(tn_share, 4),
                "over_representation": round(fp_share / tn_share, 2) if tn_share > 1e-6 else None,
            }
        )
    return sorted(rows, key=lambda r: r["share_of_false_positives"], reverse=True)[:top]


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose why benign traffic is flagged as attack.")
    parser.add_argument("--dataset", default=str(PROCESSED))
    parser.add_argument("--shap-sample", type=int, default=800, help="Rows per group for SHAP (0 disables).")
    parser.add_argument("--perm-sample", type=int, default=6000, help="Rows for permutation importance.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-report", default=str(REPORTS_DIR / "c4_false_positive_diagnosis.json"))
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    data = np.load(args.dataset, allow_pickle=True)
    Xv, yv = data["X_val"].astype(np.float32), data["y_val_bin"].astype(int)
    Xt, yt = data["X_test"].astype(np.float32), data["y_test_bin"].astype(int)
    names = [str(v) for v in data["feature_names"]]
    num_cols = [str(v) for v in data["num_cols"]]
    n_num = len(num_cols)

    # Real units make the findings explainable as network behaviour rather than z-scores.
    scaler = joblib.load(ARTIFACTS / "unsw_suricata_preprocessor.joblib")["scaler"]
    raw = lambda X: scaler.inverse_transform(X[:, :n_num])  # noqa: E731

    models = load_models()
    report: dict = {
        "experiment": "Experiment 1, false positive diagnosis",
        "changes_made": "none; this script only measures",
        "result_status": {
            "status": "EXPLORATORY",
            "reason": (
                "Thresholds come from validation and nothing here selects a model, feature "
                "or threshold. Test rows are inspected as diagnostics only, and the test set "
                "has already been examined in earlier experiments."
            ),
        },
        "random_seed": args.seed,
        "corrected_hypothesis": (
            "An earlier claim blamed the attack-prevalence difference between validation "
            "(51.8%) and test (37.6%). That is wrong: FPR is conditional on benign rows, so "
            "prevalence cannot move it. This script tests the benign population instead."
        ),
        "models": {},
    }

    fp_masks_test: dict[str, np.ndarray] = {}

    for name, model in models.items():
        sv, st = score(model, name, Xv), score(model, name, Xt)
        threshold = best_f1_threshold(yv, sv)  # validation only, then frozen

        ben_v, ben_t = yv == 0, yt == 0
        fp_v, fp_t = ben_v & (sv >= threshold), ben_t & (st >= threshold)
        tn_t = ben_t & (st < threshold)
        fp_masks_test[name] = fp_t

        entry = {
            "threshold_from_validation": round(threshold, 4),
            "false_positives": {
                "validation": {"count": int(fp_v.sum()), "benign_rows": int(ben_v.sum()),
                               "fpr": round(float(fp_v.sum() / ben_v.sum()), 4)},
                "test": {"count": int(fp_t.sum()), "benign_rows": int(ben_t.sum()),
                         "fpr": round(float(fp_t.sum() / ben_t.sum()), 4)},
            },
            # The direct mechanism: are benign test rows simply scored higher?
            "benign_score_distribution": {
                "validation": describe(sv[ben_v]),
                "test": describe(st[ben_t]),
                "mean_shift": round(float(st[ben_t].mean() - sv[ben_v].mean()), 4),
                "ks_statistic": round(float(scipy_stats.ks_2samp(sv[ben_v], st[ben_t]).statistic), 4),
            },
            "false_positive_confidence_on_test": describe(st[fp_t]) if fp_t.sum() else None,
            "correct_benign_confidence_on_test": describe(st[tn_t]) if tn_t.sum() else None,
        }

        if fp_t.sum() > 10 and tn_t.sum() > 10:
            entry["features_separating_false_positives_from_correct_benign"] = compare_groups(
                raw(Xt[fp_t]), raw(Xt[tn_t]), num_cols, "false_positive", "correct_benign"
            )
            for prefix in ("proto_", "service_", "state_"):
                entry[f"{prefix}breakdown"] = categorical_breakdown(Xt, names, fp_t, tn_t, prefix)

        report["models"][name] = entry
        print(f"[{name}] thr={threshold:.4f}  FPR val={entry['false_positives']['validation']['fpr']:.3f} "
              f"test={entry['false_positives']['test']['fpr']:.3f}  "
              f"benign score shift={entry['benign_score_distribution']['mean_shift']:+.4f}")

    # ---- benign validation against benign test, independent of any model ----------
    report["benign_population_shift"] = {
        "question": "does the benign traffic itself differ between validation and test",
        "numeric_features": compare_groups(
            raw(Xv[yv == 0]), raw(Xt[yt == 0]), num_cols, "benign_val", "benign_test", top=10
        ),
        "categorical": {
            prefix.rstrip("_"): categorical_breakdown(
                np.vstack([Xv[yv == 0], Xt[yt == 0]]), names,
                np.r_[np.zeros(int((yv == 0).sum()), bool), np.ones(int((yt == 0).sum()), bool)],
                np.r_[np.ones(int((yv == 0).sum()), bool), np.zeros(int((yt == 0).sum()), bool)],
                prefix,
            )
            for prefix in ("proto_", "service_", "state_")
        },
    }

    # ---- do the models fail on the same rows -------------------------------------
    keys = list(fp_masks_test)
    overlap = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            inter = int((fp_masks_test[a] & fp_masks_test[b]).sum())
            union = int((fp_masks_test[a] | fp_masks_test[b]).sum())
            overlap[f"{a} & {b}"] = {
                "both": inter,
                f"only_{a}": int((fp_masks_test[a] & ~fp_masks_test[b]).sum()),
                f"only_{b}": int((fp_masks_test[b] & ~fp_masks_test[a]).sum()),
                "jaccard": round(inter / union, 4) if union else 0.0,
            }
    all_three = int(np.logical_and.reduce([fp_masks_test[k] for k in keys]).sum())
    any_one = int(np.logical_or.reduce([fp_masks_test[k] for k in keys]).sum())
    report["model_agreement_on_false_positives"] = {
        "pairwise": overlap,
        "flagged_by_all_three": all_three,
        "flagged_by_at_least_one": any_one,
        "share_of_errors_shared_by_all": round(all_three / any_one, 4) if any_one else 0.0,
        "interpretation": (
            "A high shared share means the models fail on the same traffic, so combining "
            "them cannot fix it and the problem is in the data or the features. A low "
            "shared share means the errors are complementary and an architecture change "
            "could help."
        ),
    }

    # ---- what distinguishes a false positive, stated as rules --------------------
    rf = models["random_forest"]
    fp_t, ben_t = fp_masks_test["random_forest"], yt == 0
    tn_t = ben_t & ~fp_t
    n = min(int(fp_t.sum()), int(tn_t.sum()), 4000)
    if n > 50:
        fp_idx = rng.choice(np.where(fp_t)[0], n, replace=False)
        tn_idx = rng.choice(np.where(tn_t)[0], n, replace=False)
        Xd = np.vstack([Xt[fp_idx], Xt[tn_idx]])
        yd = np.r_[np.ones(n, int), np.zeros(n, int)]
        tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=args.seed).fit(Xd, yd)
        report["false_positive_discriminator"] = {
            "method": "depth-3 tree separating RF false positives from correct benign rows",
            "balanced_accuracy_on_its_own_sample": round(float(tree.score(Xd, yd)), 4),
            "rules": export_text(tree, feature_names=names, max_depth=3),
            "note": "Features are standardised, so thresholds are in z-score units.",
        }

        perm_n = min(args.perm_sample, len(yd))
        sel = rng.choice(len(yd), perm_n, replace=False)
        pi = permutation_importance(
            RandomForestClassifier(n_estimators=60, random_state=args.seed, n_jobs=-1).fit(Xd, yd),
            Xd[sel], yd[sel], n_repeats=5, random_state=args.seed, n_jobs=-1,
        )
        order = np.argsort(pi.importances_mean)[::-1][:10]
        report["permutation_importance_for_false_positives"] = [
            {"feature": names[i], "importance": round(float(pi.importances_mean[i]), 5),
             "std": round(float(pi.importances_std[i]), 5)}
            for i in order if pi.importances_mean[i] > 0
        ]

        if args.shap_sample > 0:
            try:
                import shap

                k = min(args.shap_sample, int(fp_t.sum()))
                sample = Xt[rng.choice(np.where(fp_t)[0], k, replace=False)]
                values = shap.TreeExplainer(rf).shap_values(sample, check_additivity=False)
                arr = values[..., 1] if getattr(values, "ndim", 2) == 3 else values
                mean_abs = np.abs(arr).mean(axis=0)
                signed = arr.mean(axis=0)
                top = np.argsort(mean_abs)[::-1][:10]
                report["shap_on_random_forest_false_positives"] = {
                    "rows_explained": int(k),
                    "reading": "positive mean_shap pushes the model TOWARDS calling the row an attack",
                    "features": [
                        {"feature": names[i], "mean_abs_shap": round(float(mean_abs[i]), 5),
                         "mean_shap": round(float(signed[i]), 5)}
                        for i in top
                    ],
                }
            except Exception as exc:  # noqa: BLE001
                report["shap_on_random_forest_false_positives"] = {"skipped": f"{type(exc).__name__}: {exc}"}

    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Diagnosis written to {args.out_report}")
    ag = report["model_agreement_on_false_positives"]
    print(f"  false positives shared by all three models: {ag['share_of_errors_shared_by_all']:.1%} "
          f"({ag['flagged_by_all_three']} of {ag['flagged_by_at_least_one']})")


if __name__ == "__main__":
    main()
