"""Hyperparameter optimisation for the four required detectors.

The cahier requires all four algorithms (Logistic Regression, Random Forest, Isolation
Forest, Keras MLP). None of them is removed or replaced here. Each is tuned inside the
role module C assigns it, and the before/after numbers are reported so the comparison
is experimental rather than asserted.

What was actually untuned before
--------------------------------
    Logistic Regression   C left at the default 1.0, regularisation never searched
    Random Forest         fixed 200 trees / depth 24 / leaf 2, max_features default
    Isolation Forest      max_samples="auto", which means 256 rows out of ~47000
    Keras MLP             architecture, learning rate and dropout all fixed

Isolation Forest was already fitted on normal traffic only, which is correct for an
anomaly detector, so that is kept.

Selection metric per role
-------------------------
Supervised models are selected on validation PR-AUC: threshold-free, so the search is
not entangled with the separate threshold question, and focused on the positive class,
which matters at a 38% attack rate.

Isolation Forest is selected on validation ROC-AUC, because its job here is to RANK
observations for analyst inspection, not to assert that something is an attack (C3).
The script also writes the most anomalous flows to a file, which is the "analyse
d'anomalies et inspection d'exemples" module C asks for.

Protocol
--------
    X_train   every candidate is fitted here
    X_val     every candidate is scored here, and the winner is chosen here
    X_test    touched once, at the very end, to report before against after

Nothing in train_baselines.py or train_deep_anomaly.py is modified, and the tuned
models are saved under their own prefix so the shipped artifacts stay intact.

    python blue/detection/optimize_models.py            # full search
    python blue/detection/optimize_models.py --quick    # smaller grids
"""

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from sklearn.ensemble import IsolationForest, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROCESSED = Path("data/processed/unsw_suricata_dataset.npz")
ARTIFACTS = Path("blue/detection/artifacts")
REPORTS_DIR = Path("blue/detection/reports")
TUNED_PREFIX = "unsw_suricata_tuned"

# The settings currently shipped, used as the "before" column.
BASELINE_PARAMS = {
    "logistic_regression": {"C": 1.0, "penalty": "l2", "class_weight": "balanced", "max_iter": 1000},
    "random_forest": {
        "n_estimators": 200,
        "max_depth": 24,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
    },
    "isolation_forest": {"n_estimators": 200, "max_samples": "auto", "max_features": 1.0},
    "keras_mlp": {"units": (256, 128, 64), "dropout": (0.30, 0.25, 0.15), "lr": 1e-3, "batch_size": 512},
}


def grids(quick: bool) -> dict:
    if quick:
        return {
            "logistic_regression": {"C": [0.1, 1.0, 10.0]},
            "random_forest": {"n_estimators": [300], "max_depth": [24, None], "min_samples_leaf": [1, 2], "max_features": ["sqrt"]},
            "isolation_forest": {"n_estimators": [200], "max_samples": [256, 4096], "max_features": [1.0]},
            "keras_mlp": {"units": [(256, 128, 64)], "dropout": [(0.30, 0.25, 0.15), (0.20, 0.15, 0.10)], "lr": [1e-3]},
        }
    return {
        "logistic_regression": {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
        "random_forest": {
            "n_estimators": [200, 400],
            "max_depth": [18, 24, None],
            "min_samples_leaf": [1, 2],
            "max_features": ["sqrt", 0.3],
        },
        "isolation_forest": {
            "n_estimators": [200, 400],
            # The key one. "auto" caps at 256 rows, which is tiny next to ~47000 normals.
            "max_samples": [256, 2048, 8192, 32768],
            "max_features": [1.0, 0.6],
        },
        "keras_mlp": {
            "units": [(256, 128, 64), (512, 256, 128), (128, 64)],
            "dropout": [(0.30, 0.25, 0.15), (0.15, 0.10, 0.05)],
            "lr": [1e-3, 3e-4],
        },
    }


def combos(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def summarise(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    pred = (score >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (pred == 1)))
    fp = int(np.sum((y_true == 0) & (pred == 1)))
    tn = int(np.sum((y_true == 0) & (pred == 0)))
    fn = int(np.sum((y_true == 1) & (pred == 0)))
    return {
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        "pr_auc": float(average_precision_score(y_true, score)),
        "roc_auc": float(roc_auc_score(y_true, score)),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def best_f1_threshold(y_true: np.ndarray, score: np.ndarray) -> float:
    candidates = np.unique(np.quantile(score, np.linspace(0.02, 0.98, 200)))
    best, best_f1 = float(np.median(score)), -1.0
    for threshold in candidates:
        f1 = f1_score(y_true, (score >= threshold).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best = f1, float(threshold)
    return best


def fit_logreg(params: dict, X: np.ndarray, y: np.ndarray, seed: int):
    model = LogisticRegression(
        C=params["C"], penalty="l2", class_weight="balanced",
        max_iter=2000, n_jobs=-1, random_state=seed,
    )
    model.fit(X, y)
    return model


def fit_forest(params: dict, X: np.ndarray, y: np.ndarray, seed: int):
    model = RandomForestClassifier(
        n_estimators=params["n_estimators"], max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"], max_features=params["max_features"],
        class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
    )
    model.fit(X, y)
    return model


def fit_isoforest(params: dict, X_normal: np.ndarray, seed: int):
    """Fitted on normal traffic only, so "anomalous" means "unlike normal"."""
    model = IsolationForest(
        n_estimators=params["n_estimators"], max_samples=params["max_samples"],
        max_features=params["max_features"], contamination="auto",
        n_jobs=-1, random_state=seed,
    )
    model.fit(X_normal)
    return model


def fit_mlp(params: dict, X: np.ndarray, y: np.ndarray, X_val, y_val, seed: int, epochs: int):
    from tensorflow import keras
    from tensorflow.keras import layers

    keras.utils.set_random_seed(seed)
    inputs = keras.Input(shape=(X.shape[1],))
    x = inputs
    for units, rate in zip(params["units"], params["dropout"]):
        x = layers.Dense(units, activation="relu")(x)
        x = layers.Dropout(rate)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=params["lr"]), loss="binary_crossentropy")
    weight = {0: 1.0, 1: float((y == 0).sum() / max((y == 1).sum(), 1))}
    model.fit(
        X, y.astype(np.float32),
        validation_data=(X_val, y_val.astype(np.float32)),
        epochs=epochs, batch_size=512, class_weight=weight, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)],
    )
    return model


def search(name: str, candidates: list[dict], fit_fn, score_fn, metric_fn, y_val: np.ndarray) -> dict:
    """Fit every candidate on train, score on validation, keep the best."""
    trials = []
    best = None
    for params in candidates:
        started = time.perf_counter()
        model = fit_fn(params)
        score = score_fn(model)
        metric = float(metric_fn(y_val, score))
        elapsed = round(time.perf_counter() - started, 1)
        trials.append({"params": {k: str(v) for k, v in params.items()}, "val_metric": round(metric, 5), "seconds": elapsed})
        print(f"    {metric:.5f}  {elapsed:>6.1f}s  {params}")
        if best is None or metric > best["metric"]:
            best = {"metric": metric, "params": params, "model": model}
    print(f"  -> best {name}: {best['metric']:.5f} with {best['params']}")
    return {"best": best, "trials": trials}


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune the four required detectors (module C).")
    parser.add_argument("--dataset", default=str(PROCESSED))
    parser.add_argument("--quick", action="store_true", help="Smaller grids for a fast pass.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--skip-mlp", action="store_true", help="Skip the MLP search (needs TensorFlow).")
    parser.add_argument("--inspect-top", type=int, default=25, help="Most anomalous flows to write out.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-report", default=str(REPORTS_DIR / "c4_model_optimization.json"))
    args = parser.parse_args()

    dataset = Path(args.dataset)
    if not dataset.exists():
        raise FileNotFoundError(f"{dataset} not found. Run blue/data/preprocess.py first.")

    data = np.load(dataset, allow_pickle=True)
    X_tr, y_tr = data["X_train"].astype(np.float32), data["y_train_bin"].astype(int)
    X_va, y_va = data["X_val"].astype(np.float32), data["y_val_bin"].astype(int)
    X_te, y_te = data["X_test"].astype(np.float32), data["y_test_bin"].astype(int)
    feature_names = [str(v) for v in data["feature_names"]]
    X_tr_normal = X_tr[y_tr == 0]

    print(f"[data] train={len(y_tr)} (normals {len(X_tr_normal)}) val={len(y_va)} test={len(y_te)}")
    grid = grids(args.quick)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "result_status": {
            "status": "EXPLORATORY, not a clean held-out measurement",
            "reason": (
                "Selection happens on validation only, but the experimenter inspected test "
                "metrics during development and chose later experiments accordingly. Treat "
                "test numbers as optimistic; the Red Team traces are the uncontaminated set."
            ),
        },
        "random_seed": args.seed,
        "requirement": "module C, all four required algorithms tuned inside their role",
        "note": "No algorithm is removed or replaced. Each is optimised and compared before against after.",
        "protocol": {
            "fitted_on": "X_train",
            "selected_on": "X_val",
            "evaluated_on": "X_test, once, at the end",
            "selection_metric": {
                "supervised": "validation PR-AUC (threshold-free, positive-class focused)",
                "isolation_forest": "validation ROC-AUC (ranking quality for inspection, not proof)",
            },
        },
        "models": {},
    }

    # ---------------------------------------------------------------- logistic regression
    print("\n[1/4] Logistic Regression, searching C ...")
    lr_res = search(
        "logistic_regression", combos(grid["logistic_regression"]),
        lambda p: fit_logreg(p, X_tr, y_tr, args.seed),
        lambda m: m.predict_proba(X_va)[:, 1],
        average_precision_score, y_va,
    )
    lr_base = fit_logreg(BASELINE_PARAMS["logistic_regression"], X_tr, y_tr, args.seed)

    # ---------------------------------------------------------------- random forest
    print("\n[2/4] Random Forest ...")
    rf_res = search(
        "random_forest", combos(grid["random_forest"]),
        lambda p: fit_forest(p, X_tr, y_tr, args.seed),
        lambda m: m.predict_proba(X_va)[:, 1],
        average_precision_score, y_va,
    )
    rf_base = fit_forest(BASELINE_PARAMS["random_forest"], X_tr, y_tr, args.seed)

    # ---------------------------------------------------------------- isolation forest
    print("\n[3/4] Isolation Forest, ranking quality for inspection ...")
    iso_res = search(
        "isolation_forest", combos(grid["isolation_forest"]),
        lambda p: fit_isoforest(p, X_tr_normal, args.seed),
        lambda m: -m.score_samples(X_va),
        roc_auc_score, y_va,
    )
    iso_base = fit_isoforest(BASELINE_PARAMS["isolation_forest"], X_tr_normal, args.seed)

    # ---------------------------------------------------------------- keras mlp
    mlp_res, mlp_base = None, None
    if not args.skip_mlp:
        print("\n[4/4] Keras MLP ...")
        mlp_res = search(
            "keras_mlp", combos(grid["keras_mlp"]),
            lambda p: fit_mlp(p, X_tr, y_tr, X_va, y_va, args.seed, args.epochs),
            lambda m: m.predict(X_va, batch_size=4096, verbose=0).ravel(),
            average_precision_score, y_va,
        )
        mlp_base = fit_mlp(BASELINE_PARAMS["keras_mlp"], X_tr, y_tr, X_va, y_va, args.seed, args.epochs)

    # ---------------------------------------------------------------- before against after
    print("\n[eval] scoring baseline and tuned models on the untouched test set ...")

    def record(name: str, base_model, tuned, score_test, score_val) -> None:
        base_score_val, base_score_test = score_val(base_model), score_test(base_model)
        tuned_score_val, tuned_score_test = score_val(tuned["best"]["model"]), score_test(tuned["best"]["model"])
        base_th = best_f1_threshold(y_va, base_score_val)
        tuned_th = best_f1_threshold(y_va, tuned_score_val)
        report["models"][name] = {
            "baseline_params": {k: str(v) for k, v in BASELINE_PARAMS[name].items()},
            "tuned_params": {k: str(v) for k, v in tuned["best"]["params"].items()},
            "val_selection_metric": round(tuned["best"]["metric"], 5),
            "before": summarise(y_te, base_score_test, base_th),
            "after": summarise(y_te, tuned_score_test, tuned_th),
            "trials": tuned["trials"],
        }

    record("logistic_regression", lr_base, lr_res,
           lambda m: m.predict_proba(X_te)[:, 1], lambda m: m.predict_proba(X_va)[:, 1])
    record("random_forest", rf_base, rf_res,
           lambda m: m.predict_proba(X_te)[:, 1], lambda m: m.predict_proba(X_va)[:, 1])
    record("isolation_forest", iso_base, iso_res,
           lambda m: -m.score_samples(X_te), lambda m: -m.score_samples(X_va))
    if mlp_res is not None:
        record("keras_mlp", mlp_base, mlp_res,
               lambda m: m.predict(X_te, batch_size=4096, verbose=0).ravel(),
               lambda m: m.predict(X_va, batch_size=4096, verbose=0).ravel())

    # ------------------------------------------------- isolation forest inspection (C)
    # Module C asks for "analyse d'anomalies et inspection d'exemples". The anomaly score
    # is a queue for a human to look at, never a verdict on its own (C3).
    iso_model = iso_res["best"]["model"]
    test_anomaly = -iso_model.score_samples(X_te)
    order = np.argsort(test_anomaly)[::-1][: args.inspect_top]
    numeric = [i for i, n in enumerate(feature_names) if n in set(str(v) for v in data["num_cols"])]
    inspection = [
        {
            "rank": rank + 1,
            "row": int(idx),
            "anomaly_score": round(float(test_anomaly[idx]), 5),
            "true_label": int(y_te[idx]),
            "scaled_numeric_features": {feature_names[i]: round(float(X_te[idx, i]), 3) for i in numeric},
        }
        for rank, idx in enumerate(order)
    ]
    hit_rate = float(np.mean([row["true_label"] for row in inspection]))
    report["isolation_forest_inspection"] = {
        "role": "rank observations for analyst inspection; never proof of attack on its own (C3)",
        "top_n": args.inspect_top,
        "precision_at_top_n": hit_rate,
        "base_rate": float(y_te.mean()),
        "lift_over_base_rate": round(hit_rate / float(y_te.mean()), 3) if y_te.mean() else None,
        "examples": inspection,
    }

    joblib.dump({"model": lr_res["best"]["model"], "params": lr_res["best"]["params"]}, ARTIFACTS / f"{TUNED_PREFIX}_logreg.joblib")
    joblib.dump({"model": rf_res["best"]["model"], "params": rf_res["best"]["params"]}, ARTIFACTS / f"{TUNED_PREFIX}_rf.joblib")
    joblib.dump({"model": iso_model, "params": iso_res["best"]["params"]}, ARTIFACTS / f"{TUNED_PREFIX}_isoforest.joblib")
    if mlp_res is not None:
        # Saved in Keras format so train_stacking.py --tuned can load it like the others.
        mlp_res["best"]["model"].save(ARTIFACTS / f"{TUNED_PREFIX}_mlp.keras")
        joblib.dump(
            {"params": {k: str(v) for k, v in mlp_res["best"]["params"].items()},
             "keras_path": str(ARTIFACTS / f"{TUNED_PREFIX}_mlp.keras")},
            ARTIFACTS / f"{TUNED_PREFIX}_mlp_meta.joblib",
        )

    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")

    header = f"  {'model':22}{'PR-AUC before':>15}{'after':>9}{'F1 before':>12}{'after':>9}{'recall after':>14}"
    print(f"\n[OK] All four kept and tuned. Test-set comparison:\n")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for name, m in report["models"].items():
        b, a = m["before"], m["after"]
        print(f"  {name:22}{b['pr_auc']:>15.4f}{a['pr_auc']:>9.4f}{b['f1']:>12.4f}{a['f1']:>9.4f}{a['recall']:>14.4f}")
    print(f"\n  Isolation Forest inspection: {hit_rate:.1%} of its top {args.inspect_top} are real attacks "
          f"(base rate {y_te.mean():.1%}).")
    print(f"  Report: {args.out_report}")


if __name__ == "__main__":
    main()
