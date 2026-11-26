import argparse
import datetime as dt
import json
import os
import sys
import joblib
import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from tensorflow import keras

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from evaluate_unseen import (  # noqa: E402
    ARTIFACTS_DIR,
    DEFAULT_EVE_PATH,
    SUPPORTED_EVENT_TYPES,
    SURICATA_CAT_COLS,
    SURICATA_NUM_COLS,
    extract_flow_row,
    inspect_eve_summary,
    transform_for_model,
)

DEFAULT_OUT_JSONL = os.path.join("data", "logs", "ai_alerts.jsonl")


def load_flows_with_metadata(eve_path: str, attack_ips: set[str]) -> tuple[pd.DataFrame, list[dict]]:
    if not os.path.exists(eve_path):
        raise FileNotFoundError(f"Suricata log not found at '{eve_path}'.")

    rows = []
    meta_rows = []
    with open(eve_path, "r", encoding="utf-8", errors="ignore") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            if rec.get("event_type") not in SUPPORTED_EVENT_TYPES:
                continue

            feat = extract_flow_row(rec, attack_ips)
            feat.pop("_y_true", None)
            rows.append(feat)

            alert_obj = rec.get("alert") if isinstance(rec.get("alert"), dict) else {}
            dest_port = rec.get("dest_port")
            if dest_port is None and isinstance(rec.get("flow"), dict):
                dest_port = rec["flow"].get("dest_port")

            meta_rows.append(
                {
                    "line_no": line_no,
                    "timestamp": rec.get("timestamp") or dt.datetime.now(dt.timezone.utc).isoformat(),
                    "event_type": rec.get("event_type"),
                    "src_ip": rec.get("src_ip"),
                    "src_port": rec.get("src_port"),
                    "dest_ip": rec.get("dest_ip"),
                    "dest_port": dest_port,
                    "suricata_signature": alert_obj.get("signature"),
                    "suricata_severity": alert_obj.get("severity"),
                }
            )

    if not rows:
        diag = inspect_eve_summary(eve_path)
        raise ValueError(
            f"No supported event records found in '{eve_path}'. "
            f"Summary ({diag['total_lines']} lines): types={diag['type_counts']}"
        )

    df = pd.DataFrame(rows)
    for col in SURICATA_NUM_COLS:
        df[col] = (
            pd.to_numeric(df[col], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
    for col in SURICATA_CAT_COLS:
        df[col] = (
            df[col]
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .replace({"": "unknown", "-": "none"})
        )

    return df, meta_rows


def compute_severity(max_prob: float, votes: int, is_attack: bool, is_anomaly: bool) -> str:
    if is_attack and (votes >= 2 or max_prob >= 0.85):
        return "critical"
    if is_attack or (is_anomaly and max_prob >= 0.60):
        return "high"
    if is_anomaly:
        return "low"
    return "info"


def score_flows(X: np.ndarray) -> dict[str, np.ndarray]:
    lr_bundle = joblib.load(os.path.join(ARTIFACTS_DIR, "unsw_suricata_logreg.joblib"))
    lr_prob = lr_bundle["model"].predict_proba(X)[:, 1]
    lr_pred = (lr_prob >= float(lr_bundle.get("threshold", 0.5))).astype(int)

    rf_bundle = joblib.load(os.path.join(ARTIFACTS_DIR, "unsw_suricata_rf.joblib"))
    rf_prob = rf_bundle["binary_model"].predict_proba(X)[:, 1]
    rf_pred = (rf_prob >= float(rf_bundle.get("threshold", 0.5))).astype(int)
    mc_enc = rf_bundle["multiclass_model"].predict(X)
    rf_attack_cat = rf_bundle["label_encoder"].inverse_transform(mc_enc)

    iso_bundle = joblib.load(os.path.join(ARTIFACTS_DIR, "unsw_suricata_isoforest.joblib"))
    iso_score = -iso_bundle["model"].score_samples(X)
    iso_pred = (iso_score >= float(iso_bundle.get("threshold", 0.0))).astype(int)

    mlp_meta = joblib.load(os.path.join(ARTIFACTS_DIR, "unsw_suricata_mlp_meta.joblib"))
    mlp_model = keras.models.load_model(mlp_meta["keras_path"])
    mlp_prob = mlp_model.predict(X, batch_size=512, verbose=0).ravel()
    mlp_pred = (mlp_prob >= float(mlp_meta.get("threshold", 0.5))).astype(int)

    return {
        "lr_prob": lr_prob,
        "lr_pred": lr_pred,
        "rf_prob": rf_prob,
        "rf_pred": rf_pred,
        "rf_attack_cat": rf_attack_cat,
        "iso_score": iso_score,
        "iso_pred": iso_pred,
        "mlp_prob": mlp_prob,
        "mlp_pred": mlp_pred,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Score Suricata eve.json flows and emit JSONL alerts for SOAR/dashboard."
    )
    parser.add_argument("--eve-path", default=DEFAULT_EVE_PATH, help="Input Suricata eve.json path.")
    parser.add_argument("--out-jsonl", default=DEFAULT_OUT_JSONL, help="Output JSONL alerts path.")
    parser.add_argument("--attack-ips", default="", help="Optional comma-separated attacker IPs.")
    parser.add_argument(
        "--only-detections",
        action="store_true",
        help="Write only rows flagged as attack or anomaly by at least one model.",
    )
    parser.add_argument(
        "--attacks-only",
        action="store_true",
        help="Write only rows where is_attack is True (consensus/high-confidence detections).",
    )
    args = parser.parse_args()

    prep_path = os.path.join(ARTIFACTS_DIR, "unsw_suricata_preprocessor.joblib")
    if not os.path.exists(prep_path):
        raise FileNotFoundError(f"Missing {prep_path}. Run blue/data/preprocess.py first.")

    attack_ips = {ip.strip() for ip in args.attack_ips.split(",") if ip.strip()}
    prep_bundle = joblib.load(prep_path)
    df_flows, meta_rows = load_flows_with_metadata(args.eve_path, attack_ips)
    X = transform_for_model(df_flows, prep_bundle)
    preds = score_flows(X)

    os.makedirs(os.path.dirname(args.out_jsonl) or ".", exist_ok=True)
    written = 0
    flagged_attacks = 0
    flagged_anomalies = 0

    with open(args.out_jsonl, "w", encoding="utf-8") as out:
        for i, meta in enumerate(meta_rows):
            votes = int(preds["lr_pred"][i] + preds["rf_pred"][i] + preds["mlp_pred"][i])
            max_prob = float(max(preds["lr_prob"][i], preds["rf_prob"][i], preds["mlp_prob"][i]))
            is_attack = bool(votes >= 2 or max_prob >= 0.85)
            is_anomaly = bool(preds["iso_pred"][i])

            if is_attack:
                flagged_attacks += 1
            if is_anomaly:
                flagged_anomalies += 1

            if args.attacks_only and not is_attack:
                continue
            if args.only_detections and not (is_attack or is_anomaly):
                continue

            attack_cat = str(preds["rf_attack_cat"][i]) if is_attack else "Normal"
            record = {
                **meta,
                "flow_features": {
                    "proto": str(df_flows.loc[i, "proto"]),
                    "service": str(df_flows.loc[i, "service"]),
                    "state": str(df_flows.loc[i, "state"]),
                    "dur": float(df_flows.loc[i, "dur"]),
                    "sbytes": float(df_flows.loc[i, "sbytes"]),
                    "dbytes": float(df_flows.loc[i, "dbytes"]),
                    "rate": float(df_flows.loc[i, "rate"]),
                },
                "detection": {
                    "is_attack": is_attack,
                    "is_anomaly": is_anomaly,
                    "severity": compute_severity(max_prob, votes, is_attack, is_anomaly),
                    "attack_category": attack_cat,
                    "ensemble_votes": votes,
                    "scores": {
                        "logreg_prob": round(float(preds["lr_prob"][i]), 5),
                        "rf_prob": round(float(preds["rf_prob"][i]), 5),
                        "mlp_prob": round(float(preds["mlp_prob"][i]), 5),
                        "isoforest_anomaly_score": round(float(preds["iso_score"][i]), 5),
                    },
                },
            }
            out.write(json.dumps(record) + "\n")
            written += 1

    print(
        f"[OK] Scored {len(meta_rows)} flows ({flagged_attacks} attacks, {flagged_anomalies} anomalies); "
        f"wrote {written} JSONL records to '{args.out_jsonl}'."
    )


if __name__ == "__main__":
    main()
