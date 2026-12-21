"""Explainable AI with SHAP: why did a model call this flow malicious?

Covers the section 8 bonus ("interpretabilite avec SHAP"). Produces artefacts the
dashboard loads, so explanations in the interface are real model attributions rather
than decoration.

Explainer choice per model, and why
-----------------------------------
SHAP explainers are not interchangeable. Each is matched to the model's structure:

    random_forest        TreeExplainer   exact for tree ensembles, no sampling error
    logistic_regression  LinearExplainer exact for a linear model given a background
    keras_mlp            GradientExplainer   expected gradients, the practical choice
                         for a Keras network; KernelExplainer would be model-agnostic
                         but costs thousands of forward passes per row
    isolation_forest     TreeExplainer on the raw anomaly score

The Isolation Forest case is reported SEPARATELY and labelled as an explanation of an
ANOMALY SCORE, not of an attack classification. Conflating the two is exactly the error
requirement C3 warns against. Both readings are measured at the same 0.376 base rate:
as a classifier its F1 is 0.539 (c4_model_optimization.json), while as a ranker its
precision over the top 1000 scored rows is 0.953, a lift of 2.54 over the base rate
(c4_feature_engineering.json, baseline configuration). The two readings genuinely
differ, which is why they are reported separately.

What is produced
----------------
    global      mean absolute SHAP per feature, the model-wide view
    beeswarm    per-feature value against impact, showing direction not just magnitude
    local       per-alert attributions with baseline, contributions and final score
    false_pos   what pushes benign traffic over the line, continuing Experiment 1

Honesty about what SHAP means
-----------------------------
A SHAP value is the contribution of a feature TO THIS MODEL'S OUTPUT. It is not a causal
claim about network behaviour. With features that are exact functions of each other
(smean = sbytes/spkts, dmean = dbytes/dpkts, rate = (spkts+dpkts-1)/dur, all confirmed
at 100% agreement in Experiment 6) attribution is SPLIT ARBITRARILY between the
correlated columns, so individual rankings among them should not be over-read. That
caveat is written into the output rather than left to the reader.

    python blue/detection/explain_shap.py
    python blue/detection/explain_shap.py --quick     # smaller samples
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE.parent / "data") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "data"))

PROCESSED = Path("data/processed/unsw_suricata_dataset.npz")
ARTIFACTS = Path("blue/detection/artifacts")
REPORTS_DIR = Path("blue/detection/reports")
SHAP_DIR = REPORTS_DIR / "shap"
FIGURES = SHAP_DIR / "figures"

# Confirmed exact functional dependencies, Experiment 6. Attribution between these is
# arbitrary, so the report says so next to any ranking that involves them.
REDUNDANT = {"smean", "dmean", "rate"}


def load_models():
    from tensorflow import keras

    out = {}
    rf = ARTIFACTS / "unsw_suricata_tuned_rf.joblib"
    lr = ARTIFACTS / "unsw_suricata_tuned_logreg.joblib"
    iso = ARTIFACTS / "unsw_suricata_tuned_isoforest.joblib"
    mlp = ARTIFACTS / "unsw_suricata_tuned_mlp.keras"
    if rf.exists():
        out["random_forest"] = ("tree", joblib.load(rf)["model"])
    if lr.exists():
        out["logistic_regression"] = ("linear", joblib.load(lr)["model"])
    if mlp.exists():
        out["keras_mlp"] = ("deep", keras.models.load_model(mlp))
    if iso.exists():
        out["isolation_forest"] = ("tree_anomaly", joblib.load(iso)["model"])
    return out


def positive_class(values):
    """SHAP returns different shapes per explainer; reduce to the attack-class matrix."""
    arr = np.asarray(values)
    if arr.ndim == 3:
        return arr[..., 1] if arr.shape[-1] == 2 else arr[..., 0]
    return arr


def narrate(names, contributions, values, top: int = 3) -> str:
    """Plain-language summary built ONLY from the actual attributions and values.

    The phrase depends on whether the feature is HIGH or LOW for this row, not just on
    which feature it is. Features are standardised, so the sign of the value says which
    side of typical the row sits on. Getting this wrong produces confident nonsense like
    calling a high dmean "very small reply packets", so the direction is read explicitly.
    """
    order = np.argsort(np.abs(contributions))[::-1][:top]
    # (phrase when the value is high, phrase when the value is low)
    phrases = {
        "sload": ("high source throughput", "low source throughput"),
        "dload": ("heavy traffic returning", "little traffic returning"),
        "rate": ("an unusually high packet rate", "an unusually low packet rate"),
        "dmean": ("large reply packets", "very small reply packets"),
        "smean": ("large packets from the source", "small packets from the source"),
        "spkts": ("many packets sent", "few packets sent"),
        "dpkts": ("many packets received", "few packets received"),
        "dur": ("a long flow duration", "a very short flow duration"),
        "sbytes": ("a large volume sent", "a small volume sent"),
        "dbytes": ("a large volume received", "a small volume received"),
    }

    def describe(i):
        name = names[i]
        if name.startswith(("proto_", "service_", "state_")):
            kind, _, label = name.partition("_")
            present = values[i] > 0.5
            return f"{kind} {label}" if present else f"the absence of {kind} {label}"
        pair = phrases.get(name)
        if pair is None:
            return f"the {name} value"
        return pair[0] if values[i] >= 0 else pair[1]

    pushes_up = [describe(i) for i in order if contributions[i] > 0]
    pushes_down = [describe(i) for i in order if contributions[i] < 0]
    parts = []
    if pushes_up:
        parts.append("flagged mainly because of " + ", ".join(pushes_up))
    if pushes_down:
        parts.append("argued against by " + ", ".join(pushes_down))
    return ("This flow was " + "; ".join(parts) + ".") if parts else "No feature dominated this prediction."


def explain_model(name, kind, model, X_bg, X_explain, feature_names, args) -> dict:
    import shap

    started = time.perf_counter()
    entry = {"explainer": None, "rows_explained": int(len(X_explain))}

    if kind in ("tree", "tree_anomaly"):
        explainer = shap.TreeExplainer(model)
        entry["explainer"] = "TreeExplainer (exact for tree ensembles)"
        values = positive_class(explainer.shap_values(X_explain, check_additivity=False))
        base = explainer.expected_value
        base = float(np.ravel(base)[-1]) if np.ndim(base) else float(base)
    elif kind == "linear":
        explainer = shap.LinearExplainer(model, X_bg)
        entry["explainer"] = "LinearExplainer (exact for a linear model)"
        values = positive_class(explainer.shap_values(X_explain))
        base = float(np.ravel(explainer.expected_value)[0])
    else:
        explainer = shap.GradientExplainer(model, X_bg)
        entry["explainer"] = "GradientExplainer (expected gradients; KernelExplainer would cost thousands of passes per row)"
        values = positive_class(explainer.shap_values(X_explain))
        base = float(np.mean(model.predict(X_bg, batch_size=2048, verbose=0)))

    entry["seconds"] = round(time.perf_counter() - started, 1)
    entry["base_value"] = round(base, 5)
    if kind == "tree_anomaly":
        entry["interpretation_warning"] = (
            "These explain an ANOMALY SCORE, not an attack classification. At the same "
            "0.376 base rate the Isolation Forest ranks well (Prec@1000 0.953, lift 2.54) "
            "and classifies poorly (F1 0.539). Do not read these as evidence of attack (C3)."
        )

    mean_abs = np.abs(values).mean(axis=0)
    signed = values.mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:15]
    entry["global_importance"] = [
        {
            "feature": feature_names[i],
            "mean_abs_shap": round(float(mean_abs[i]), 5),
            "mean_shap": round(float(signed[i]), 5),
            "direction": "towards attack" if signed[i] > 0 else "towards benign",
            "attribution_shared_with_redundant_features": feature_names[i] in REDUNDANT,
        }
        for i in order
    ]

    FIGURES.mkdir(parents=True, exist_ok=True)
    try:
        plt.figure(figsize=(9, 5.5))
        shap.summary_plot(values, X_explain, feature_names=feature_names, plot_type="bar", show=False, max_display=12)
        plt.title(f"{name}: mean absolute SHAP", loc="left", fontsize=12)
        plt.tight_layout(); plt.savefig(FIGURES / f"{name}_global_bar.png", dpi=140); plt.close()

        plt.figure(figsize=(9, 5.5))
        shap.summary_plot(values, X_explain, feature_names=feature_names, show=False, max_display=12)
        plt.title(f"{name}: feature value against impact", loc="left", fontsize=12)
        plt.tight_layout(); plt.savefig(FIGURES / f"{name}_beeswarm.png", dpi=140); plt.close()
        entry["figures"] = [f"blue/detection/reports/shap/figures/{name}_global_bar.png",
                            f"blue/detection/reports/shap/figures/{name}_beeswarm.png"]
    except Exception as exc:  # noqa: BLE001
        entry["figures_error"] = f"{type(exc).__name__}: {exc}"

    return entry, values, base


def main() -> None:
    parser = argparse.ArgumentParser(description="SHAP explainability for the Blue detectors.")
    parser.add_argument("--dataset", default=str(PROCESSED))
    parser.add_argument("--background", type=int, default=200, help="Background rows for the explainers.")
    parser.add_argument("--explain", type=int, default=800, help="Rows explained for the global view.")
    parser.add_argument("--local-alerts", type=int, default=40, help="Alerts cached with full local attributions.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.quick:
        args.background, args.explain, args.local_alerts = 100, 250, 15

    dataset = Path(args.dataset)
    if not dataset.exists():
        raise FileNotFoundError(f"{dataset} not found. Run blue/data/preprocess.py first.")

    data = np.load(dataset, allow_pickle=True)
    # Background comes from TRAINING rows only: a background drawn from evaluation data
    # would leak the evaluation distribution into the explanation baseline.
    X_train = data["X_train"].astype(np.float32)
    X_test, y_test = data["X_test"].astype(np.float32), data["y_test_bin"].astype(int)
    names = [str(v) for v in data["feature_names"]]

    rng = np.random.default_rng(args.seed)
    X_bg = X_train[rng.choice(len(X_train), min(args.background, len(X_train)), replace=False)]
    idx_explain = rng.choice(len(X_test), min(args.explain, len(X_test)), replace=False)
    X_explain = X_test[idx_explain]

    models = load_models()
    if not models:
        raise FileNotFoundError("No tuned artifacts found. Run blue/detection/optimize_models.py first.")
    print(f"[shap] models: {list(models)} | background {len(X_bg)} | explaining {len(X_explain)}")

    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "module": "Explainable AI with SHAP (cahier section 8 bonus)",
        "random_seed": args.seed,
        "background_rows": int(len(X_bg)),
        "background_source": "training split only; an evaluation-drawn background would leak that distribution into the baseline",
        "limitations": {
            "attribution_is_not_causation": (
                "A SHAP value is a feature's contribution to THIS MODEL'S output, not a "
                "statement about what causes an intrusion."
            ),
            "redundant_features_split_credit": (
                "smean, dmean and rate are exact functions of other columns (confirmed at "
                "100% agreement in Experiment 6). SHAP divides credit among correlated "
                "features arbitrarily, so their relative ranking should not be over-read."
            ),
            "explainer_approximation": (
                "TreeExplainer and LinearExplainer are exact for their model families. "
                "GradientExplainer approximates via expected gradients and varies slightly "
                "between runs with the background sample."
            ),
        },
        "models": {},
    }

    local_cache = {}
    for name, (kind, model) in models.items():
        print(f"  explaining {name} ...")
        try:
            entry, values, base = explain_model(name, kind, model, X_bg, X_explain, names, args)
        except Exception as exc:  # noqa: BLE001
            report["models"][name] = {"failed": f"{type(exc).__name__}: {exc}"}
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            continue

        # Continue Experiment 1: what pushes benign traffic over the line.
        if kind in ("tree", "linear", "deep"):
            scorer = (lambda X: model.predict(X, batch_size=4096, verbose=0).ravel()) if kind == "deep" \
                else (lambda X: model.predict_proba(X)[:, 1])
            s = scorer(X_explain)
            yy = y_test[idx_explain]
            fp = (yy == 0) & (s >= 0.5)
            tn = (yy == 0) & (s < 0.5)
            if fp.sum() >= 5:
                fp_mean, tn_mean = values[fp].mean(axis=0), values[tn].mean(axis=0) if tn.sum() else np.zeros_like(values[0])
                gap = fp_mean - tn_mean
                top = np.argsort(np.abs(gap))[::-1][:8]
                entry["false_positive_explanation"] = {
                    "false_positives_in_sample": int(fp.sum()),
                    "correct_benign_in_sample": int(tn.sum()),
                    "features_pushing_benign_over_the_line": [
                        {"feature": names[i], "mean_shap_false_positive": round(float(fp_mean[i]), 5),
                         "mean_shap_correct_benign": round(float(tn_mean[i]), 5),
                         "gap": round(float(gap[i]), 5)}
                        for i in top
                    ],
                }

        # Cache local attributions the dashboard can read without recomputing.
        k = min(args.local_alerts, len(X_explain))
        picks = np.argsort(np.abs(values).sum(axis=1))[::-1][:k]
        local_cache[name] = [
            {
                "row": int(idx_explain[p]),
                "true_label": int(y_test[idx_explain[p]]),
                "base_value": entry["base_value"],
                "shap_sum": round(float(values[p].sum()), 5),
                "model_output_estimate": round(float(entry["base_value"] + values[p].sum()), 5),
                "top_contributions": [
                    {"feature": names[i], "shap": round(float(values[p][i]), 5),
                     "value": round(float(X_explain[p][i]), 4),
                     "direction": "towards attack" if values[p][i] > 0 else "towards benign"}
                    for i in np.argsort(np.abs(values[p]))[::-1][:8]
                ],
                "narrative": narrate(names, values[p], X_explain[p]),
            }
            for p in picks
        ]
        report["models"][name] = entry

    (SHAP_DIR / "local_explanations.json").write_text(json.dumps(local_cache, indent=2), encoding="utf-8")
    (SHAP_DIR / "shap_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n[OK] SHAP artefacts written:")
    print(f"  {SHAP_DIR / 'shap_report.json'}")
    print(f"  {SHAP_DIR / 'local_explanations.json'}")
    for name, entry in report["models"].items():
        if "global_importance" in entry:
            top3 = ", ".join(f"{f['feature']}({f['mean_shap']:+.3f})" for f in entry["global_importance"][:3])
            print(f"  {name:22} {entry['explainer'][:38]:40} top: {top3}")


if __name__ == "__main__":
    main()
