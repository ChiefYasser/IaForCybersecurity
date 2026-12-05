import argparse
import datetime as dt
import json
import os
import time
import re
from collections import Counter
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from tensorflow import keras

ARTIFACTS_DIR = os.path.join("blue", "detection", "artifacts")
REPORTS_DIR = os.path.join("blue", "detection", "reports")
DEFAULT_EVE_PATH = os.path.join("data", "logs", "eve.json")

SUPPORTED_EVENT_TYPES = {
    "flow",
    "netflow",
    "alert",
    "http",
    "dns",
    "tls",
    "ssh",
    "anomaly",
}

SURICATA_NUM_COLS = [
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
SURICATA_CAT_COLS = ["proto", "service", "state"]


def parse_timestamp(ts_str: str | None) -> float | None:
    if not ts_str:
        return None
    try:
        return dt.datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _first_number(candidates: list, default: float) -> float:
    for val in candidates:
        if val is not None and val != "":
            try:
                num = float(val)
                if np.isfinite(num):
                    return num
            except (TypeError, ValueError):
                continue
    return default


def parse_eve_timestamp(value: str) -> dt.datetime | None:
    """Parse a Suricata eve.json timestamp such as 2026-11-29T10:00:00.000000+0000."""
    text = str(value).strip()
    if not text:
        return None
    # fromisoformat wants +00:00, Suricata writes +0000.
    match = re.match(r"^(.*)([+-]\d{2})(\d{2})$", text)
    if match:
        text = f"{match.group(1)}{match.group(2)}:{match.group(3)}"
    try:
        return dt.datetime.fromisoformat(text)
    except ValueError:
        return None


def parse_attack_windows(spec: str) -> list[tuple[dt.datetime, dt.datetime]]:
    """Parse "start/end,start/end" into datetime ranges used to label attack traffic."""
    windows = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "/" not in chunk:
            raise ValueError(f"Attack window '{chunk}' must look like START/END.")
        start_text, end_text = chunk.split("/", 1)
        start, end = parse_eve_timestamp(start_text), parse_eve_timestamp(end_text)
        if start is None or end is None:
            raise ValueError(f"Could not parse attack window '{chunk}'.")
        if end < start:
            raise ValueError(f"Attack window '{chunk}' ends before it starts.")
        windows.append((start, end))
    return windows


def infer_ground_truth(
    record: dict,
    attack_ips: set[str],
    attack_windows: list[tuple[dt.datetime, dt.datetime]] | None = None,
) -> int | None:
    """Label one unseen flow.

    Ground truth has to come from something the Red Team recorded: the attacker source
    IP, or the start and end of an approved scenario. An earlier version fell back to
    treating every Suricata "alert" or "anomaly" event as a confirmed attack. Suricata
    anomaly events are protocol decoder notices, not attacks, so that fallback labelled
    2016 of 2018 lab flows as attacks and made every S5 metric meaningless. It is gone
    on purpose: with no labelling source the caller is told to supply one.
    """
    if "label" in record and record["label"] in (0, 1, True, False):
        return int(record["label"])

    if attack_ips:
        src_ip = str(record.get("src_ip", "")).strip()
        return 1 if (src_ip and src_ip in attack_ips) else 0

    if attack_windows:
        # Flow records are written after a connection closes, so use its start time.
        flow = record.get("flow") or record.get("netflow") or {}
        stamp = parse_eve_timestamp(flow.get("start") or record.get("timestamp", ""))
        if stamp is None:
            return 0
        for start, end in attack_windows:
            if start <= stamp <= end:
                return 1
        return 0

    # No labelling source. Return None so callers that do not need a label, such as
    # predict_alerts.py, keep working; load_eve_flows turns this into a clear error.
    return None


def check_label_balance(y_true: np.ndarray, min_share: float = 0.05, min_rows: int = 20) -> None:
    """Refuse to report metrics on a degenerate label distribution.

    This is the guard that would have caught the original S5 run, where the trace was
    labelled 2016 attack against 2 normal and Isolation Forest scored F1 0.9995 purely
    by predicting "attack" for every single row.
    """
    total = int(len(y_true))
    attacks = int(np.sum(y_true == 1))
    normals = total - attacks
    if total == 0:
        raise ValueError("No flows to evaluate.")

    smaller = min(attacks, normals)
    share = smaller / total
    if smaller < min_rows or share < min_share:
        raise ValueError(
            f"Degenerate ground truth: {attacks} attack / {normals} normal out of {total} "
            f"flows (minority share {share:.2%}). Precision, recall, F1 and ROC-AUC are "
            f"not meaningful on this split, and a classifier that always answers with the "
            f"majority class would look near perfect. Fix the labelling before reporting: "
            f"check --attack-ips / --attack-windows against the scenario sheet."
        )


def inspect_eve_summary(eve_path: str) -> dict:
    type_counts: Counter[str] = Counter()
    sample_keys: dict[str, list[str]] = {}
    total_lines = 0

    with open(eve_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total_lines += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                type_counts["<invalid_json>"] += 1
                continue
            etype = str(rec.get("event_type", "<missing_event_type>"))
            type_counts[etype] += 1
            if etype not in sample_keys:
                sample_keys[etype] = list(rec.keys())[:15]

    return {
        "total_lines": total_lines,
        "type_counts": dict(type_counts),
        "sample_keys": sample_keys,
    }


def extract_flow_row(rec: dict, attack_ips: set[str], attack_windows=None) -> dict:
    flow = rec.get("flow") if isinstance(rec.get("flow"), dict) else {}
    netflow = rec.get("netflow") if isinstance(rec.get("netflow"), dict) else {}
    tcp = rec.get("tcp") if isinstance(rec.get("tcp"), dict) else {}
    http = rec.get("http") if isinstance(rec.get("http"), dict) else {}
    dns = rec.get("dns") if isinstance(rec.get("dns"), dict) else {}
    tls = rec.get("tls") if isinstance(rec.get("tls"), dict) else {}
    ssh = rec.get("ssh") if isinstance(rec.get("ssh"), dict) else {}

    start_ts = parse_timestamp(
        flow.get("start") or netflow.get("start") or rec.get("timestamp")
    )
    end_ts = parse_timestamp(
        flow.get("end") or netflow.get("end") or rec.get("timestamp")
    )

    dur = _first_number(
        [
            flow.get("age"),
            netflow.get("age"),
            (end_ts - start_ts)
            if (start_ts is not None and end_ts is not None and end_ts > start_ts)
            else None,
        ],
        default=1e-6,
    )
    dur = max(dur, 1e-6)

    spkts = max(
        _first_number(
            [
                flow.get("pkts_toserver"),
                netflow.get("pkts"),
                rec.get("pkts_toserver"),
            ],
            default=1.0,
        ),
        0.0,
    )
    dpkts = max(
        _first_number(
            [
                flow.get("pkts_toclient"),
                rec.get("pkts_toclient"),
            ],
            default=0.0,
        ),
        0.0,
    )
    sbytes = max(
        _first_number(
            [
                flow.get("bytes_toserver"),
                netflow.get("bytes"),
                rec.get("bytes_toserver"),
                http.get("request_body_len"),
            ],
            default=0.0,
        ),
        0.0,
    )
    dbytes = max(
        _first_number(
            [
                flow.get("bytes_toclient"),
                rec.get("bytes_toclient"),
                http.get("response_body_len"),
            ],
            default=0.0,
        ),
        0.0,
    )

    total_pkts = spkts + dpkts
    rate = total_pkts / dur
    sload = (sbytes * 8.0) / dur
    dload = (dbytes * 8.0) / dur
    smean = sbytes / max(spkts, 1.0)
    dmean = dbytes / max(dpkts, 1.0) if dpkts > 0 else 0.0

    proto_raw = rec.get("proto") or netflow.get("proto") or "tcp"
    proto = str(proto_raw).strip().lower() or "unknown"

    inferred_app = rec.get("app_proto")
    if not inferred_app or str(inferred_app).strip().lower() in {"", "-", "unknown", "failed"}:
        if http:
            inferred_app = "http"
        elif dns:
            inferred_app = "dns"
        elif tls:
            inferred_app = "tls"
        elif ssh:
            inferred_app = "ssh"
        else:
            inferred_app = "none"

    service = str(inferred_app).strip().lower()
    if service in {"", "-", "unknown", "failed"}:
        service = "none"

    state_raw = (
        flow.get("state")
        or tcp.get("state")
        or rec.get("state")
        or ("ALERT" if rec.get("event_type") == "alert" else "unknown")
    )
    state_clean = str(state_raw).strip().upper()
    state_map = {
        "ESTABLISHED": "CON",
        "CLOSED": "FIN",
        "NEW": "REQ",
        "BYPASS": "INT",
    }
    state = state_map.get(state_clean, state_clean if state_clean else "unknown")

    return {
        "dur": dur,
        "spkts": spkts,
        "dpkts": dpkts,
        "sbytes": sbytes,
        "dbytes": dbytes,
        "rate": rate,
        "sload": sload,
        "dload": dload,
        "smean": smean,
        "dmean": dmean,
        "proto": proto,
        "service": service,
        "state": state,
        "_y_true": infer_ground_truth(rec, attack_ips, attack_windows),
    }


def load_eve_flows(eve_path: str, attack_ips: set[str], attack_windows=None) -> tuple[pd.DataFrame, np.ndarray]:
    if not os.path.exists(eve_path):
        raise FileNotFoundError(
            f"Suricata log not found at '{eve_path}'. Pass --eve-path <path/to/eve.json>."
        )

    rows = []
    with open(eve_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            if rec.get("event_type") in SUPPORTED_EVENT_TYPES:
                rows.append(extract_flow_row(rec, attack_ips, attack_windows))

    if not rows:
        diag = inspect_eve_summary(eve_path)
        raise ValueError(
            f"No supported event records {sorted(SUPPORTED_EVENT_TYPES)} found in '{eve_path}'. "
            f"Summary ({diag['total_lines']} lines): types={diag['type_counts']}, "
            f"sample_keys={diag['sample_keys']}"
        )

    df = pd.DataFrame(rows)
    labels = df.pop("_y_true")
    if labels.isna().any():
        raise ValueError(
            "No ground-truth source for the unseen trace. Pass --attack-ips with the "
            "attacker container address, or --attack-windows with the start and end of "
            "each approved scenario from the scenario sheet. Suricata alert and anomaly "
            "events are decoder notices, not attack labels."
        )
    y_true = labels.to_numpy(dtype=np.int64)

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

    return df, y_true


def transform_for_model(df: pd.DataFrame, prep_bundle: dict) -> np.ndarray:
    scaler = prep_bundle["scaler"]
    ohe = prep_bundle["ohe"]

    X_num = scaler.transform(df[SURICATA_NUM_COLS].astype(np.float64))
    X_cat = ohe.transform(df[SURICATA_CAT_COLS])
    return np.hstack([X_num, X_cat]).astype(np.float32)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    has_both_classes = len(np.unique(y_true)) > 1
    roc_val = float(roc_auc_score(y_true, y_score)) if has_both_classes else None

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_val,
        "false_positive_rate": fpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_models(X: np.ndarray, y_true: np.ndarray) -> dict:
    results = {}

    lr_bundle = joblib.load(os.path.join(ARTIFACTS_DIR, "unsw_suricata_logreg.joblib"))
    lr_model = lr_bundle["model"]
    lr_th = float(lr_bundle.get("threshold", 0.5))
    t0 = time.perf_counter()
    lr_prob = lr_model.predict_proba(X)[:, 1]
    lr_ms = ((time.perf_counter() - t0) / max(len(X), 1)) * 1000.0
    lr_pred = (lr_prob >= lr_th).astype(int)
    results["logistic_regression"] = {
        **compute_metrics(y_true, lr_pred, lr_prob),
        "threshold": lr_th,
        "avg_infer_ms_per_sample": round(lr_ms, 5),
    }

    rf_bundle = joblib.load(os.path.join(ARTIFACTS_DIR, "unsw_suricata_rf.joblib"))
    rf_model = rf_bundle["binary_model"]
    rf_th = float(rf_bundle.get("threshold", 0.5))
    t0 = time.perf_counter()
    rf_prob = rf_model.predict_proba(X)[:, 1]
    rf_ms = ((time.perf_counter() - t0) / max(len(X), 1)) * 1000.0
    rf_pred = (rf_prob >= rf_th).astype(int)
    results["random_forest"] = {
        **compute_metrics(y_true, rf_pred, rf_prob),
        "threshold": rf_th,
        "avg_infer_ms_per_sample": round(rf_ms, 5),
    }

    iso_bundle = joblib.load(os.path.join(ARTIFACTS_DIR, "unsw_suricata_isoforest.joblib"))
    iso_model = iso_bundle["model"]
    iso_th = float(iso_bundle.get("threshold", 0.0))
    t0 = time.perf_counter()
    iso_score = -iso_model.score_samples(X)
    iso_ms = ((time.perf_counter() - t0) / max(len(X), 1)) * 1000.0
    iso_pred = (iso_score >= iso_th).astype(int)
    results["isolation_forest"] = {
        **compute_metrics(y_true, iso_pred, iso_score),
        "threshold": iso_th,
        "avg_infer_ms_per_sample": round(iso_ms, 5),
    }

    mlp_meta = joblib.load(os.path.join(ARTIFACTS_DIR, "unsw_suricata_mlp_meta.joblib"))
    mlp_th = float(mlp_meta.get("threshold", 0.5))
    mlp_model = keras.models.load_model(mlp_meta["keras_path"])
    t0 = time.perf_counter()
    mlp_prob = mlp_model.predict(X, batch_size=512, verbose=0).ravel()
    mlp_ms = ((time.perf_counter() - t0) / max(len(X), 1)) * 1000.0
    mlp_pred = (mlp_prob >= mlp_th).astype(int)
    results["keras_mlp"] = {
        **compute_metrics(y_true, mlp_pred, mlp_prob),
        "threshold": mlp_th,
        "avg_infer_ms_per_sample": round(mlp_ms, 5),
    }

    return results


def trace_provenance(eve_path: str) -> list[str]:
    """Say where the trace came from, so "unseen" is never read as "generalisation".

    A replay of the UNSW test split is drawn from the same distribution the models were
    trained on. Those numbers measure that the pipeline runs end to end; they do NOT
    measure generalisation to new traffic, and they do not satisfy R2, which asks for
    Red scenarios that were not used for training. Without this note the table reads as
    if it did, which is exactly the kind of mistake that got the first version of this
    report withdrawn.
    """
    try:
        with open(eve_path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if '"replay"' in line and '"replay": true' in line.replace("True", "true"):
                    return [
                        "> **This is a replay, not an unseen capture.** The trace is built from "
                        "UNSW-NB15 rows, the same distribution the models were trained on. These "
                        "numbers show the pipeline works end to end. They are **not** evidence of "
                        "generalisation to new traffic, and they do **not** satisfy R2, which "
                        "requires Red scenarios not used for training.",
                        "",
                    ]
                break
    except OSError:
        pass
    return []


def write_markdown_table(comparison: dict, eve_path: str, total_flows: int, out_md: str) -> None:
    lines = [
        "# S5 Unseen Suricata Trace Evaluation & Model Comparison",
        "",
        f"- **Trace Source:** `{eve_path}`",
        f"- **Evaluated Flows:** `{total_flows}`",
        "",
        *trace_provenance(eve_path),
        "| Model | Precision | Recall | F1-Score | ROC-AUC | False Positive Rate | Latency (ms/flow) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for model_name, m in comparison.items():
        auc_str = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "N/A"
        lines.append(
            f"| {model_name} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['f1']:.4f} | {auc_str} | {m['false_positive_rate']:.4f} | "
            f"{m['avg_infer_ms_per_sample']:.5f} |"
        )
    lines.append("")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate S3/S4 models on unseen Suricata eve.json traces."
    )
    parser.add_argument(
        "--eve-path", default=DEFAULT_EVE_PATH, help="Path to Suricata eve.json log file."
    )
    parser.add_argument(
        "--attack-ips",
        default="",
        help="Comma-separated attacker source IPs used to label positive ground-truth flows.",
    )
    parser.add_argument(
        "--attack-windows",
        default="",
        help=(
            "Comma-separated scenario windows START/END in ISO time, used to label attack "
            "flows when the attacker address is not fixed. Example: "
            "2026-11-29T10:00:00+0000/2026-11-29T10:12:00+0000"
        ),
    )
    parser.add_argument(
        "--allow-degenerate-labels",
        action="store_true",
        help="Report metrics even when one class is nearly empty. Only for debugging.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Print event_type counts and sample keys in eve.json without running model inference.",
    )
    args = parser.parse_args()

    if args.inspect_only:
        diag = inspect_eve_summary(args.eve_path)
        print(json.dumps(diag, indent=2))
        return

    attack_ips = {ip.strip() for ip in args.attack_ips.split(",") if ip.strip()}
    attack_windows = parse_attack_windows(args.attack_windows)

    prep_path = os.path.join(ARTIFACTS_DIR, "unsw_suricata_preprocessor.joblib")
    if not os.path.exists(prep_path):
        raise FileNotFoundError(f"Missing {prep_path}. Run blue/data/preprocess.py first.")

    prep_bundle = joblib.load(prep_path)
    df_flows, y_true = load_eve_flows(args.eve_path, attack_ips, attack_windows)
    X_unseen = transform_for_model(df_flows, prep_bundle)

    # Refuse to produce a report on a degenerate split (see check_label_balance).
    if not args.allow_degenerate_labels:
        check_label_balance(y_true)

    comparison = evaluate_models(X_unseen, y_true)

    os.makedirs(REPORTS_DIR, exist_ok=True)
    out_json = os.path.join(REPORTS_DIR, "s5_unseen_comparison.json")
    out_md = os.path.join(REPORTS_DIR, "s5_unseen_comparison.md")

    payload = {
        "eve_path": args.eve_path,
        "ground_truth_source": (
            "attack_ips" if attack_ips else "attack_windows" if attack_windows else "trace labels"
        ),
        "evaluated_flows": int(len(df_flows)),
        "attack_flow_count": int(np.sum(y_true == 1)),
        "normal_flow_count": int(np.sum(y_true == 0)),
        "models": comparison,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    write_markdown_table(comparison, args.eve_path, len(df_flows), out_md)

    print(
        f"[OK] Evaluated {len(df_flows)} flows from '{args.eve_path}' "
        f"({int(np.sum(y_true == 1))} attack / {int(np.sum(y_true == 0))} normal)."
    )
    for model_name, m in comparison.items():
        auc_str = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "N/A"
        print(
            f"  -> {model_name:20s} | P={m['precision']:.4f} | R={m['recall']:.4f} | "
            f"F1={m['f1']:.4f} | AUC={auc_str} | FPR={m['false_positive_rate']:.4f}"
        )
    print(f"[OK] Saved JSON to {out_json} and Markdown report to {out_md}")


if __name__ == "__main__":
    main()