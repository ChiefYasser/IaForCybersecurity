import json
import os
import time
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

PROCESSED_DIR = os.path.join("data", "processed")
ARTIFACTS_DIR = os.path.join("blue", "detection", "artifacts")
REPORTS_DIR = os.path.join("blue", "detection", "reports")

DATASETS = ["unsw_full", "unsw_suricata"]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "false_positive_rate": fpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def find_best_threshold(
    y_val: np.ndarray,
    y_val_score: np.ndarray,
    max_fpr: float | None = None,
) -> float:
    low, high = float(np.percentile(y_val_score, 5)), float(np.percentile(y_val_score, 95))
    if np.isclose(low, high):
        return float(np.median(y_val_score))

    grid = np.linspace(low, high, 81)
    neg_mask = y_val == 0
    num_neg = int(np.sum(neg_mask))

    def _search(enforce_fpr: bool) -> tuple[float, float]:
        best_th = float(np.median(y_val_score))
        best_f1 = -1.0
        for th in grid:
            preds = (y_val_score >= th).astype(int)
            if enforce_fpr and max_fpr is not None and num_neg > 0:
                fpr = float(np.sum(preds[neg_mask] == 1) / num_neg)
                if fpr > max_fpr:
                    continue
            score = f1_score(y_val, preds, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_th = float(th)
        return best_th, best_f1

    best_th, best_f1 = _search(enforce_fpr=(max_fpr is not None))
    if max_fpr is not None and best_f1 < 0.0:
        best_th, _ = _search(enforce_fpr=False)
    return best_th


def build_mlp(input_dim: int) -> keras.Model:
    inputs = keras.Input(shape=(input_dim,), name="flow_features")
    x = layers.Dense(256, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.15)(x)

    outputs = layers.Dense(1, activation="sigmoid", name="attack_prob")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="unsw_mlp_detector")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="acc"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def run_for_dataset(prefix: str) -> dict:
    npz_path = os.path.join(PROCESSED_DIR, f"{prefix}_dataset.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Missing {npz_path}. Run blue/data/preprocess.py first.")

    data = np.load(npz_path, allow_pickle=True)
    X_train = data["X_train"]
    y_train_bin = data["y_train_bin"]

    X_val = data["X_val"]
    y_val_bin = data["y_val_bin"]

    X_test = data["X_test"]
    y_test_bin = data["y_test_bin"]

    results = {}

    # 1. Isolation Forest (trained on Normal flows only; higher anomaly_score => more anomalous/attack)
    X_train_normal = X_train[y_train_bin == 0]
    t0 = time.perf_counter()
    iso = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination="auto",
        n_jobs=-1,
        random_state=42,
    )
    iso.fit(X_train_normal)
    iso_train_sec = time.perf_counter() - t0

    val_anom_score = -iso.score_samples(X_val)
    iso_th = find_best_threshold(y_val_bin, val_anom_score, max_fpr=0.15)

    t1 = time.perf_counter()
    test_anom_score = -iso.score_samples(X_test)
    iso_infer_ms = ((time.perf_counter() - t1) / max(len(X_test), 1)) * 1000.0
    iso_test_pred = (test_anom_score >= iso_th).astype(int)

    iso_metrics = compute_metrics(y_test_bin, iso_test_pred, test_anom_score)
    iso_metrics["threshold"] = iso_th
    iso_metrics["normal_train_rows"] = int(len(X_train_normal))
    iso_metrics["train_time_sec"] = round(iso_train_sec, 3)
    iso_metrics["avg_infer_ms_per_sample"] = round(iso_infer_ms, 5)
    results["isolation_forest"] = iso_metrics

    joblib.dump(
        {"model": iso, "threshold": iso_th, "prefix": prefix},
        os.path.join(ARTIFACTS_DIR, f"{prefix}_isoforest.joblib"),
    )

    # 2. TensorFlow / Keras MLP
    tf.keras.utils.set_random_seed(42)
    pos_count = max(int(np.sum(y_train_bin == 1)), 1)
    neg_count = max(int(np.sum(y_train_bin == 0)), 1)
    class_weight = {
        0: float(len(y_train_bin) / (2.0 * neg_count)),
        1: float(len(y_train_bin) / (2.0 * pos_count)),
    }

    mlp = build_mlp(X_train.shape[1])
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=4,
            restore_best_weights=True,
        )
    ]

    t0 = time.perf_counter()
    history = mlp.fit(
        X_train,
        y_train_bin.astype(np.float32),
        validation_data=(X_val, y_val_bin.astype(np.float32)),
        epochs=25,
        batch_size=512,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=0,
    )
    mlp_train_sec = time.perf_counter() - t0

    val_prob = mlp.predict(X_val, batch_size=1024, verbose=0).ravel()
    mlp_th = find_best_threshold(y_val_bin, val_prob)

    t1 = time.perf_counter()
    test_prob = mlp.predict(X_test, batch_size=1024, verbose=0).ravel()
    mlp_infer_ms = ((time.perf_counter() - t1) / max(len(X_test), 1)) * 1000.0
    mlp_test_pred = (test_prob >= mlp_th).astype(int)

    mlp_metrics = compute_metrics(y_test_bin, mlp_test_pred, test_prob)
    mlp_metrics["threshold"] = mlp_th
    mlp_metrics["epochs_ran"] = len(history.history.get("loss", []))
    mlp_metrics["train_time_sec"] = round(mlp_train_sec, 3)
    mlp_metrics["avg_infer_ms_per_sample"] = round(mlp_infer_ms, 5)
    results["keras_mlp"] = mlp_metrics

    keras_path = os.path.join(ARTIFACTS_DIR, f"{prefix}_mlp.keras")
    mlp.save(keras_path)
    joblib.dump(
        {"keras_path": keras_path, "threshold": mlp_th, "prefix": prefix},
        os.path.join(ARTIFACTS_DIR, f"{prefix}_mlp_meta.joblib"),
    )

    return results


def main():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    summary = {}
    for prefix in DATASETS:
        print(f"[TRAIN] Running Isolation Forest & Keras MLP on '{prefix}'...")
        res = run_for_dataset(prefix)
        summary[prefix] = res
        for model_name, m in res.items():
            print(
                f"  -> {model_name:20s} | F1={m['f1']:.4f} | ROC-AUC={m['roc_auc']:.4f} | "
                f"FPR={m['false_positive_rate']:.4f} | {m['avg_infer_ms_per_sample']:.4f} ms/row"
            )

    out_path = os.path.join(REPORTS_DIR, "s4_deep_anomaly_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved S4 metrics to {out_path}")


if __name__ == "__main__":
    main()