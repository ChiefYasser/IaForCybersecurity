"""Red Team adversarial evaluation (tasks Y5, Y6, Y7; requirements E1 to E4).

Threat model: the attacker can ask a detector for its verdict (labels only) and can change
only what they control in their own traffic, and only upwards:
  * add packets,
  * pad packets with extra bytes,
  * slow the connection down.
Derived features are recomputed from those changes. Protocol, service, state and the
server's replies stay as they were. This assumes the attack still works after the change,
which is not verified here.

Everything runs offline on the UNSW-NB15 test split. Run from the repository root:
    python red/adversarial/evasion.py
"""
import argparse
import itertools
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blue" / "soar"))
DATA = ROOT / "data" / "processed" / "unsw_suricata_dataset.npz"
ARTIFACTS = ROOT / "blue" / "detection" / "artifacts"
OUT = Path(__file__).resolve().parent / "reports"

DUR_FACTORS = [1.0, 1.5, 2.0, 5.0, 10.0]
EXTRA_PACKETS = [0, 1, 2, 5, 10, 20]
PADDING = [0, 50, 100, 300, 600]  # extra bytes per packet
MAX_PACKET_BYTES = 1500


def perturb(raw, names, dur_factor, extra, padding):
    """Apply one change to unscaled numeric features. (1, 0, 0) returns the input unchanged."""
    out = raw.copy()
    col = {name: i for i, name in enumerate(names)}
    dur, spkts, dpkts = raw[:, col["dur"]], raw[:, col["spkts"]], raw[:, col["dpkts"]]
    sbytes, smean = raw[:, col["sbytes"]], raw[:, col["smean"]]

    new_dur = dur * dur_factor
    new_spkts = spkts + extra
    new_smean = np.maximum(smean, np.minimum(smean + padding, MAX_PACKET_BYTES))
    new_sbytes = sbytes * np.divide(new_spkts * new_smean, spkts * smean,
                                    out=np.ones_like(sbytes), where=spkts * smean > 0)
    # Derived values are scaled by the change in their inputs, keeping the dataset's own
    # definitions intact.
    time_ratio = np.divide(dur, new_dur, out=np.ones_like(dur), where=new_dur > 0)
    pkts_before = np.maximum(spkts + dpkts - 1, 1)
    pkts_after = np.maximum(new_spkts + dpkts - 1, 1)
    byte_ratio = np.divide(new_sbytes, sbytes, out=np.ones_like(sbytes), where=sbytes > 0)

    out[:, col["dur"]] = new_dur
    out[:, col["spkts"]] = new_spkts
    out[:, col["sbytes"]] = new_sbytes
    out[:, col["smean"]] = new_smean
    out[:, col["rate"]] = raw[:, col["rate"]] * pkts_after / pkts_before * time_ratio
    out[:, col["sload"]] = raw[:, col["sload"]] * byte_ratio * time_ratio
    out[:, col["dload"]] = raw[:, col["dload"]] * time_ratio
    return out


def load_detectors():
    """Blue's trained detectors as functions returning 1 (attack) or 0 (benign)."""
    from tensorflow import keras

    def load(name):
        return joblib.load(ARTIFACTS / f"unsw_suricata_{name}.joblib")

    lr, rf, iso, meta = load("logreg"), load("rf"), load("isoforest"), load("mlp_meta")
    mlp = keras.models.load_model(ROOT / meta["keras_path"])

    def probabilities(model, forest, X):
        return (model.predict_proba(X)[:, 1] if forest is None else forest.predict_proba(X)[:, 1])

    p_lr = lambda X: lr["model"].predict_proba(X)[:, 1]
    p_rf = lambda X: rf["binary_model"].predict_proba(X)[:, 1]
    p_mlp = lambda X: mlp.predict(X, batch_size=4096, verbose=0).ravel()

    def ensemble(forest_prob, forest_threshold):
        """Same vote rule as blue/detection/predict_alerts.py."""
        def decide(X):
            probs = [p_lr(X), forest_prob(X), p_mlp(X)]
            cuts = [lr["threshold"], forest_threshold, meta["threshold"]]
            votes = sum((p >= c).astype(int) for p, c in zip(probs, cuts))
            return ((votes >= 2) | (np.max(probs, axis=0) >= 0.85)).astype(int)
        return decide

    detectors = {
        "logistic_regression": lambda X: (p_lr(X) >= lr["threshold"]).astype(int),
        "random_forest": lambda X: (p_rf(X) >= rf["threshold"]).astype(int),
        "keras_mlp": lambda X: (p_mlp(X) >= meta["threshold"]).astype(int),
        "isolation_forest": lambda X: (-iso["model"].score_samples(X) >= iso["threshold"]).astype(int),
        "ensemble": ensemble(p_rf, rf["threshold"]),
    }

    defended_path = ARTIFACTS / "unsw_suricata_defended_rf.joblib"
    if defended_path.exists():
        d = joblib.load(defended_path)
        p_def = lambda X: d["binary_model"].predict_proba(X)[:, 1]
        detectors["defended_rf (noise training)"] = lambda X: (p_def(X) >= d["threshold"]).astype(int)
        detectors["ensemble with defended_rf"] = ensemble(p_def, d["threshold"])
    return detectors


def art_defended_logreg(data, seed=7):
    """Rebuild the ART-hardened logistic regression of blue/soar/adversarial_art.py."""
    import adversarial_art as blue
    from sklearn.linear_model import LogisticRegression

    c = blue.build_constraints(data["X_train"], data["feature_names"], data["num_cols"], data["cat_cols"])
    base = LogisticRegression(max_iter=1000, random_state=seed).fit(data["X_train"], data["y_train"])
    attacks = data["X_train"][data["y_train"] == 1][:6000]
    batches = [blue.generate_attack(blue.wrap(base, c), attacks, c, name, 0.5) for name in ("pgd", "deepfool")]
    X = np.vstack([data["X_train"], *batches])
    y = np.concatenate([data["y_train"], np.ones(sum(map(len, batches)), dtype=int)])
    model = LogisticRegression(max_iter=1000, random_state=seed).fit(X, y)
    cut = blue.tune_threshold(model.predict_proba(data["X_cal"])[:, 1], data["y_cal"], None)

    def decide(X):
        repaired, _ = blue.repair_inputs(X, c)
        return (model.predict_proba(repaired)[:, 1] >= cut).astype(int)

    # How realistic are ART's own examples? Count rows breaking basic packet arithmetic.
    adversarial = blue.generate_attack(blue.wrap(base, c), data["X_eval_attacks"], c, "pgd", 0.5)
    return decide, adversarial


def inconsistent_share(X, names, scaler):
    """Share of rows where the mean packet size no longer matches bytes / packets."""
    raw = scaler.inverse_transform(X[:, : len(names)])
    col = {n: raw[:, i] for i, n in enumerate(names)}
    expected = col["sbytes"] / np.maximum(col["spkts"], 1)
    return float(np.mean(np.abs(col["smean"] - expected) > np.maximum(2.0, 0.05 * np.abs(expected))))


def scores(detect_benign, detected_attack):
    tp, fn = int(detected_attack.sum()), int((1 - detected_attack).sum())
    fp = int(detect_benign.sum())
    recall = tp / (tp + fn)
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"recall": round(recall, 4), "fnr": round(1 - recall, 4), "f1": round(f1, 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=1000, help="attack rows (and as many benign rows)")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    z = np.load(DATA, allow_pickle=True)
    prep = joblib.load(ARTIFACTS / "unsw_suricata_preprocessor.joblib")
    scaler, names = prep["scaler"], [str(n) for n in z["num_cols"]]
    rng = np.random.default_rng(args.seed)
    X_test, y_test = z["X_test"].astype(np.float32), z["y_test_bin"].astype(int)
    pick = lambda label: X_test[rng.choice(np.flatnonzero(y_test == label), args.rows, replace=False)]
    attacks, benign = pick(1), pick(0)

    detectors = load_detectors()
    data = {"X_train": z["X_train"].astype(np.float32), "y_train": z["y_train_bin"].astype(int),
            "X_cal": z["X_val"].astype(np.float32), "y_cal": z["y_val_bin"].astype(int),
            "X_eval_attacks": attacks, "feature_names": [str(v) for v in z["feature_names"]],
            "num_cols": names, "cat_cols": [str(v) for v in z["cat_cols"]]}
    detectors["art_defended_logreg"], art_examples = art_defended_logreg(data)

    raw = scaler.inverse_transform(attacks[:, : len(names)])
    candidates = []
    for change in itertools.product(DUR_FACTORS, EXTRA_PACKETS, PADDING):
        if change == (1.0, 0, 0):
            continue
        X = attacks.copy()
        X[:, : len(names)] = scaler.transform(perturb(raw, names, *change))
        candidates.append((change, X))

    results = {}
    for name, detect in detectors.items():
        clean = detect(attacks)
        still_detected = clean.copy()
        cost = np.full(len(attacks), np.nan)
        wins = {}
        for number, (change, X) in enumerate(candidates, start=1):
            todo = np.flatnonzero(still_detected == 1)
            if not len(todo):
                break
            evaded = todo[detect(X[todo]) == 0]
            still_detected[evaded] = 0
            cost[evaded] = number
            if len(evaded):
                wins[change] = len(evaded)
        false_alarms = detect(benign)
        detected = int(clean.sum())
        evaded = detected - int(still_detected.sum())
        results[name] = {
            "before": scores(false_alarms, clean),
            "after_attack": scores(false_alarms, still_detected),
            "false_positive_rate": round(float(false_alarms.mean()), 4),
            "attacks_detected_before": detected,
            "evaded": evaded,
            "evasion_rate": round(evaded / detected, 4) if detected else 0.0,
            "top_changes (duration factor, extra packets, padding)": [
                {"change": list(k), "rows": v} for k, v in sorted(wins.items(), key=lambda kv: -kv[1])[:3]],
        }
        print(f"{name:30s} recall {results[name]['before']['recall']:.3f} -> "
              f"{results[name]['after_attack']['recall']:.3f}  evaded {evaded}/{detected}", flush=True)

    report = {
        "requirements": ["E1", "E2", "E3", "E4"],
        "threat_model": "label-only evasion; attacker adds packets, pads bytes or slows down",
        "data": "UNSW-NB15 test split, unsw_suricata profile",
        "attack_rows": args.rows, "benign_rows": args.rows, "seed": args.seed,
        "candidates_per_row": len(candidates),
        "f1_note": "F1 is measured on a balanced sample, so it is not comparable to the S3/S4 reports.",
        "consistency_check": {
            "art_pgd_rows_with_inconsistent_packet_size": round(inconsistent_share(art_examples, names, scaler), 4),
            "original_rows": round(inconsistent_share(attacks, names, scaler), 4),
            "red_rows_largest_change": round(inconsistent_share(candidates[-1][1], names, scaler), 4),
        },
        "results": results,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "evasion.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Red Team evasion results (Y5 to Y7)", "",
             f"{args.rows} attack and {args.rows} benign rows, {len(candidates)} candidate changes per attack row.", "",
             "| Detector | Recall before | Recall after | F1 before | F1 after | Evaded | False positive rate |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {n} | {r['before']['recall']:.3f} | {r['after_attack']['recall']:.3f} | {r['before']['f1']:.3f} | "
              f"{r['after_attack']['f1']:.3f} | {r['evasion_rate']:.1%} | {r['false_positive_rate']:.1%} |"
              for n, r in results.items()]
    c = report["consistency_check"]
    lines += ["", "## Are the examples consistent (E3)?", "",
              "Share of rows where mean packet size no longer matches bytes divided by packets:", "",
              f"- original attack rows: {c['original_rows']:.1%}",
              f"- Red changes (largest): {c['red_rows_largest_change']:.1%}",
              f"- ART PGD examples: {c['art_pgd_rows_with_inconsistent_packet_size']:.1%}", ""]
    (OUT / "evasion.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(c))


if __name__ == "__main__":
    main()
