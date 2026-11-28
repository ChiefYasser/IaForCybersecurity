import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

PROCESSED_DIR = Path("data/processed")
ARTIFACTS_DIR = Path("blue/detection/artifacts")
REPORTS_DIR = Path("blue/detection/reports")

NUM_COLS = [
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sload",
    "dload",
    "smean",
    "dmean",
]
CAT_COLS = ["proto", "service", "state"]

ALLOWED_PROTO = {"tcp", "udp", "icmp", "arp", "ospf", "sctp", "unas", "unknown"}
ALLOWED_SERVICE = {
    "none",
    "http",
    "https",
    "dns",
    "tls",
    "ssh",
    "ftp",
    "ftp-data",
    "smtp",
    "pop3",
    "imap",
    "snmp",
    "dhcp",
    "smb",
    "unknown",
}
ALLOWED_STATE = {"CON", "FIN", "REQ", "INT", "RST", "ACC", "CLO", "ECO", "PAR", "URN", "UNKNOWN"}


def validate_and_repair_flows(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Validate and repair Suricata-aligned flow features against domain constraints."""
    out = df.copy()
    violations: list[dict] = []

    for col in NUM_COLS:
        if col not in out.columns:
            out[col] = 0.0
        vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=np.float64)
        bad_mask = ~np.isfinite(vals) | (vals < 0.0)
        if np.any(bad_mask):
            violations.append(
                {"row_indices": np.where(bad_mask)[0].tolist()[:20], "feature": col, "issue": "non_finite_or_negative"}
            )
            vals = np.where(bad_mask, 0.0, vals)

        if col == "dur":
            min_dur_mask = vals < 1e-6
            if np.any(min_dur_mask):
                violations.append(
                    {"row_indices": np.where(min_dur_mask)[0].tolist()[:20], "feature": "dur", "issue": "below_min_dur"}
                )
                vals = np.maximum(vals, 1e-6)
        elif col in {"spkts", "dpkts", "sbytes", "dbytes"}:
            max_cap = 1e9 if "bytes" in col else 1e7
            cap_mask = vals > max_cap
            if np.any(cap_mask):
                violations.append(
                    {"row_indices": np.where(cap_mask)[0].tolist()[:20], "feature": col, "issue": "above_domain_cap"}
                )
                vals = np.clip(vals, 0.0, max_cap)

        out[col] = vals.astype(np.float32)

    # Reconcile derived rates and mean packet sizes with packet/byte/duration counts
    dur = np.maximum(out["dur"].to_numpy(dtype=np.float64), 1e-6)
    spkts = out["spkts"].to_numpy(dtype=np.float64)
    dpkts = out["dpkts"].to_numpy(dtype=np.float64)
    sbytes = out["sbytes"].to_numpy(dtype=np.float64)
    dbytes = out["dbytes"].to_numpy(dtype=np.float64)

    out["rate"] = ((spkts + dpkts) / dur).astype(np.float32)
    out["sload"] = ((sbytes * 8.0) / dur).astype(np.float32)
    out["dload"] = ((dbytes * 8.0) / dur).astype(np.float32)
    out["smean"] = np.where(spkts > 0, sbytes / np.maximum(spkts, 1.0), 0.0).astype(np.float32)
    out["dmean"] = np.where(dpkts > 0, dbytes / np.maximum(dpkts, 1.0), 0.0).astype(np.float32)

    for col, allowed in [("proto", ALLOWED_PROTO), ("service", ALLOWED_SERVICE), ("state", ALLOWED_STATE)]:
        if col not in out.columns:
            out[col] = "unknown"
        series = out[col].astype(str).str.strip()
        if col != "state":
            series = series.str.lower()
        else:
            series = series.str.upper()
        fallback = "UNKNOWN" if col == "state" else "unknown"
        invalid_mask = ~series.isin(allowed)
        if invalid_mask.any():
            violations.append(
                {
                    "row_indices": series.index[invalid_mask].tolist()[:20],
                    "feature": col,
                    "issue": "unrecognized_category",
                }
            )
            series = series.where(~invalid_mask, fallback)
        out[col] = series

    return out, violations


def make_domain_perturbed_matrix(X: np.ndarray, rng: np.random.Generator, scale: float = 0.15) -> np.ndarray:
    """Apply bounded feature jitter in scaled space to simulate evasion perturbations."""
    noise = rng.normal(loc=0.0, scale=scale, size=X.shape).astype(X.dtype)
    return np.clip(X + noise, -8.0, 8.0)


def classification_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    fnr = float(1.0 - recall) if np.sum(y_true == 1) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": recall,
        "fnr": fnr,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate perturbation-hardened defense on unsw_suricata.")
    parser.add_argument("--dataset", default=str(PROCESSED_DIR / "unsw_suricata_dataset.npz"))
    parser.add_argument("--baseline-rf", default=str(ARTIFACTS_DIR / "unsw_suricata_rf.joblib"))
    parser.add_argument("--out-model", default=str(ARTIFACTS_DIR / "unsw_suricata_defended_rf.joblib"))
    parser.add_argument("--out-report", default=str(REPORTS_DIR / "b5_adversarial_defense.json"))
    parser.add_argument("--noise-scale", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not Path(args.dataset).exists():
        raise FileNotFoundError(f"Processed dataset not found: {args.dataset}. Run blue/data/preprocess.py first.")

    data = np.load(args.dataset, allow_pickle=True)
    X_train = data["X_train"]
    y_train = data["y_train_bin"].astype(int)
    X_test = data["X_test"]
    y_test = data["y_test_bin"].astype(int)

    rng = np.random.default_rng(args.seed)
    X_adv_test = make_domain_perturbed_matrix(X_test, rng, scale=args.noise_scale)

    # Baseline model before defense
    baseline_bundle = joblib.load(args.baseline_rf)
    base_model = baseline_bundle["binary_model"]
    base_th = float(baseline_bundle.get("threshold", 0.5))

    clean_before = classification_summary(y_test, (base_model.predict_proba(X_test)[:, 1] >= base_th).astype(int))
    adv_before = classification_summary(y_test, (base_model.predict_proba(X_adv_test)[:, 1] >= base_th).astype(int))

    # Adversarial augmentation on training set only
    X_train_aug = np.vstack([X_train, make_domain_perturbed_matrix(X_train, rng, scale=args.noise_scale)])
    y_train_aug = np.concatenate([y_train, y_train])

    defended_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=18,
        class_weight="balanced_subsample",
        random_state=args.seed,
        n_jobs=-1,
    )
    defended_model.fit(X_train_aug, y_train_aug)

    clean_after = classification_summary(y_test, (defended_model.predict_proba(X_test)[:, 1] >= base_th).astype(int))
    adv_after = classification_summary(y_test, (defended_model.predict_proba(X_adv_test)[:, 1] >= base_th).astype(int))

    Path(args.out_model).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "binary_model": defended_model,
            "threshold": base_th,
            "noise_scale": args.noise_scale,
            "defense": "domain_validation + adversarial_training",
        },
        args.out_model,
    )

    report = {
        "noise_scale": args.noise_scale,
        "threshold": base_th,
        "clean_before_defense": clean_before,
        "adversarial_before_defense": adv_before,
        "clean_after_defense": clean_after,
        "adversarial_after_defense": adv_after,
    }
    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("[OK] Adversarial defense evaluation complete.")
    print(f"  Adversarial FNR before defense : {adv_before['fnr']:.4f} (Recall={adv_before['recall']:.4f}, F1={adv_before['f1']:.4f})")
    print(f"  Adversarial FNR after  defense : {adv_after['fnr']:.4f} (Recall={adv_after['recall']:.4f}, F1={adv_after['f1']:.4f})")
    print(f"  Saved defended model to '{args.out_model}' and report to '{args.out_report}'.")


if __name__ == "__main__":
    main()