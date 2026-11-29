"""Measure the triage simulator's parameters from the real detectors.

The reinforcement learning environment in rl_triage.py originally used an attack prior
and an alert mix that I chose by hand. They were plausible but not empirical, which is
a fair thing to criticise in a report. This script replaces the guess with a
measurement.

It runs the four trained detectors over the held-out test set exactly the way
blue/detection/predict_alerts.py scores live Suricata flows (same ensemble vote rule,
same severity function, same thresholds), buckets every row into the discrete
(severity, confidence) cell the agent sees, and records two things per cell:

    how often that cell occurs           -> the alert mix
    how often that cell is a real attack -> the attack prior

Because the labels come from the dataset, the attack prior is ground truth rather than
an assumption. The joint cell distribution is kept rather than two marginals, since
severity and confidence are strongly correlated: both are functions of the same model
scores, and pretending they are independent would misrepresent the alert stream.

    python blue/soar/fit_rl_priors.py

Writes blue/soar/reports/b3_rl_priors.json, which rl_triage.py picks up automatically.
"""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

PROCESSED = Path("data/processed/unsw_suricata_dataset.npz")
ARTIFACTS = Path("blue/detection/artifacts")
REPORTS_DIR = Path("blue/soar/reports")

SEVERITY_LEVELS = ["low", "high", "critical"]
CONFIDENCE_LEVELS = ["low", "medium", "high"]

# "confiance" is measured as ensemble AGREEMENT, not as the strongest single
# probability. The spread between the three supervised models (max minus min) is small
# when they agree and large when they do not.
#
# This replaces an earlier definition that bucketed max_prob directly. That was wrong
# in a structural way: severity is also computed from max_prob, so two of the three
# state dimensions were functions of the same number and four of the nine cells could
# never occur. Measured on the test split, max_prob buckets leave 4 of 9 cells empty;
# agreement leaves 1. Agreement is also the more faithful reading of "confiance": three
# models agreeing is confidence, one model shouting is not.
#
# The edges are the terciles of the observed spread, recorded in the output so the
# dashboard buckets a live alert exactly the way the prior was fitted.
AGREEMENT_QUANTILES = (0.34, 0.67)


def compute_severity(max_prob: float, votes: int, is_attack: bool, is_anomaly: bool) -> str:
    """Copied from blue/detection/predict_alerts.py so the buckets match the real SOAR."""
    if is_attack and (votes >= 2 or max_prob >= 0.85):
        return "critical"
    if is_attack or (is_anomaly and max_prob >= 0.60):
        return "high"
    if is_anomaly:
        return "low"
    return "info"


def severity_bucket(name: str) -> int:
    if name == "critical":
        return 2
    if name == "high":
        return 1
    return 0  # "low" and "info" both map onto the agent's lowest severity


def agreement_edges(spreads: np.ndarray) -> tuple[float, float]:
    """Tercile cut points on the ensemble spread, used as the confidence buckets."""
    low, high = np.quantile(spreads, AGREEMENT_QUANTILES)
    return float(low), float(high)


def confidence_bucket(spread: float, edges: tuple[float, float]) -> int:
    """Small spread means the models agree, which is high confidence."""
    if spread <= edges[0]:
        return 2  # high agreement
    if spread <= edges[1]:
        return 1  # medium
    return 0  # the models disagree


def score_test_set(X: np.ndarray) -> dict:
    """Run the four detectors, mirroring predict_alerts.score_flows."""
    from tensorflow import keras  # imported late so the module loads without TF

    lr = joblib.load(ARTIFACTS / "unsw_suricata_logreg.joblib")
    lr_prob = lr["model"].predict_proba(X)[:, 1]
    lr_pred = (lr_prob >= float(lr.get("threshold", 0.5))).astype(int)

    rf = joblib.load(ARTIFACTS / "unsw_suricata_rf.joblib")
    rf_prob = rf["binary_model"].predict_proba(X)[:, 1]
    rf_pred = (rf_prob >= float(rf.get("threshold", 0.5))).astype(int)

    iso = joblib.load(ARTIFACTS / "unsw_suricata_isoforest.joblib")
    iso_score = -iso["model"].score_samples(X)
    iso_pred = (iso_score >= float(iso.get("threshold", 0.0))).astype(int)

    mlp_meta = joblib.load(ARTIFACTS / "unsw_suricata_mlp_meta.joblib")
    mlp = keras.models.load_model(mlp_meta["keras_path"])
    mlp_prob = mlp.predict(X, batch_size=4096, verbose=0).ravel()
    mlp_pred = (mlp_prob >= float(mlp_meta.get("threshold", 0.5))).astype(int)

    return {
        "lr_prob": lr_prob,
        "lr_pred": lr_pred,
        "rf_prob": rf_prob,
        "rf_pred": rf_pred,
        "iso_pred": iso_pred,
        "mlp_prob": mlp_prob,
        "mlp_pred": mlp_pred,
    }


def build_cells(preds: dict, y_true: np.ndarray) -> dict:
    votes = preds["lr_pred"] + preds["rf_pred"] + preds["mlp_pred"]
    supervised = np.vstack([preds["lr_prob"], preds["rf_prob"], preds["mlp_prob"]])
    max_prob = supervised.max(axis=0)
    spread = max_prob - supervised.min(axis=0)
    edges = agreement_edges(spread)
    is_attack = (votes >= 2) | (max_prob >= 0.85)
    is_anomaly = preds["iso_pred"].astype(bool)

    n_sev, n_conf = len(SEVERITY_LEVELS), len(CONFIDENCE_LEVELS)
    counts = np.zeros((n_sev, n_conf), dtype=np.int64)
    attacks = np.zeros((n_sev, n_conf), dtype=np.int64)

    for i in range(len(y_true)):
        severity = compute_severity(
            float(max_prob[i]), int(votes[i]), bool(is_attack[i]), bool(is_anomaly[i])
        )
        s = severity_bucket(severity)
        c = confidence_bucket(float(spread[i]), edges)
        counts[s, c] += 1
        attacks[s, c] += int(y_true[i])

    total = int(counts.sum())
    cell_mix = counts / total

    # Cells never observed get the overall attack rate rather than 0, which would tell
    # the agent that an unseen combination is definitely benign.
    overall_rate = float(y_true.mean())
    with np.errstate(invalid="ignore", divide="ignore"):
        attack_prior = np.where(counts > 0, attacks / np.maximum(counts, 1), overall_rate)

    return {
        "counts": counts,
        "attacks": attacks,
        "cell_mix": cell_mix,
        "attack_prior": attack_prior,
        "total": total,
        "overall_attack_rate": overall_rate,
        "agreement_edges": edges,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the RL triage priors from real detector output.")
    parser.add_argument("--dataset", default=str(PROCESSED))
    parser.add_argument("--out", default=str(REPORTS_DIR / "b3_rl_priors.json"))
    parser.add_argument(
        "--split",
        default="test",
        choices=["test", "val"],
        help="Which split to measure on. Test is the held-out one.",
    )
    args = parser.parse_args()

    dataset = Path(args.dataset)
    if not dataset.exists():
        raise FileNotFoundError(
            f"{dataset} not found. Run blue/data/preprocess.py first, then "
            "blue/detection/train_baselines.py and train_deep_anomaly.py."
        )

    data = np.load(dataset, allow_pickle=True)
    X = data["X_test" if args.split == "test" else "X_val"].astype(np.float32)
    y = data["y_test_bin" if args.split == "test" else "y_val_bin"].astype(int)
    print(f"[data] {dataset} split={args.split} rows={len(y)} attack_rate={y.mean():.3f}")

    preds = score_test_set(X)
    cells = build_cells(preds, y)

    payload = {
        "source": f"{dataset} ({args.split} split)",
        "rows": cells["total"],
        "overall_attack_rate": round(cells["overall_attack_rate"], 4),
        "severity_levels": SEVERITY_LEVELS,
        "confidence_levels": CONFIDENCE_LEVELS,
        "confidence_definition": "ensemble agreement: spread between the three supervised probabilities",
        "agreement_edges": list(cells["agreement_edges"]),
        "empty_cells": int((cells["counts"] == 0).sum()),
        "method": (
            "four trained detectors scored over the held-out split with the same "
            "ensemble vote rule and severity function as predict_alerts.py; attack "
            "prior is the measured ground-truth rate per cell"
        ),
        "cell_counts": cells["counts"].tolist(),
        "cell_mix": np.round(cells["cell_mix"], 6).tolist(),
        "attack_prior": np.round(cells["attack_prior"], 6).tolist(),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n[OK] Measured alert mix and attack prior per state cell.")
    header = f"  {'severity':<10}{'confidence':<12}{'share':>9}{'attack rate':>13}{'rows':>9}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for s, sev in enumerate(SEVERITY_LEVELS):
        for c, conf in enumerate(CONFIDENCE_LEVELS):
            print(
                f"  {sev:<10}{conf:<12}{cells['cell_mix'][s, c]:>9.4f}"
                f"{cells['attack_prior'][s, c]:>13.4f}{cells['counts'][s, c]:>9d}"
            )
    print(f"\n  Written to {args.out}. rl_triage.py picks it up automatically.")


if __name__ == "__main__":
    main()
