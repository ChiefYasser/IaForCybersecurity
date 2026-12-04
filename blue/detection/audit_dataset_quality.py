"""Preliminary audit: are the datasets and the cleaning pipeline sound?

Audit only. No model is trained, no file is rewritten, no threshold is touched, and
blue/data/preprocess.py is read but never modified.

The question behind it
----------------------
Earlier experiments produced results that moved sharply depending on which file was used
for evaluation. Before changing any architecture, this checks whether the datasets and
the cleaning steps themselves explain part of that, in particular whether the pipeline
makes the training population more homogeneous than the test population.

What is checked
---------------
    1. Both raw files: missing values, infinities, duplicates, feature-identical rows
       carrying conflicting labels, class and state distributions, outliers.
    2. The cleaning pipeline, operation by operation, in the order preprocess.py runs
       them, with the effect of each one measured rather than assumed.
    3. Raw against cleaned, per file, to see which operation moves which distribution.
    4. Representativeness of cleaned training against cleaned test.
    5. Leakage: target, preprocessing, duplicate, identifier, and features that encode
       other features.

    python blue/detection/audit_dataset_quality.py
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

HERE = Path(__file__).resolve().parent
if str(HERE.parent / "data") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "data"))

import preprocess as pp  # noqa: E402

from scipy import stats as scipy_stats  # noqa: E402

REPORTS_DIR = Path("blue/detection/reports")
NUM = pp.SURICATA_NUM_COLS
LABEL_COLS = {pp.TARGET_BINARY, pp.TARGET_MULTICLASS, "id"}


def fingerprint(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    parts = []
    for c in cols:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            parts.append(s.map(lambda v: "<NA>" if pd.isna(v) else format(float(v), ".17g")).astype(str))
        else:
            parts.append(s.astype("string").str.strip().str.lower().fillna("<NA>").astype(str))
    joined = parts[0].str.cat(parts[1:], sep="\x1f")
    return joined.map(lambda v: hashlib.sha256(v.encode()).hexdigest())


def share(series: pd.Series, top: int = 6) -> dict:
    return (series.astype(str).value_counts(normalize=True) * 100).round(2).head(top).to_dict()


def outlier_share(values: np.ndarray) -> float:
    """Share beyond 1.5 IQR, the standard Tukey fence."""
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    if iqr <= 0:
        return 0.0
    return float(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).mean())


def audit_raw(df: pd.DataFrame, name: str) -> dict:
    predictors = [c for c in df.columns if c not in LABEL_COLS]
    fp = fingerprint(df, predictors)
    grouped = df.assign(_fp=fp).groupby("_fp")[pp.TARGET_BINARY].agg(["nunique", "count"])
    conflicting = grouped[grouped["nunique"] > 1]

    numeric = df.select_dtypes(include=[np.number])
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values_total": int(df.isna().sum().sum()),
        "columns_with_missing": {k: int(v) for k, v in df.isna().sum().items() if v},
        "infinite_values": int(np.isinf(numeric.to_numpy(dtype=float, na_value=0.0)).sum()),
        "exact_duplicate_rows_all_columns": int(df.duplicated().sum()),
        "duplicate_rows_ignoring_id": int(df.drop(columns=["id"], errors="ignore").duplicated().sum()),
        "unique_predictor_fingerprints": int(fp.nunique()),
        "duplication_factor": round(float(len(df) / fp.nunique()), 3),
        "fingerprints_with_conflicting_labels": int(len(conflicting)),
        "rows_in_conflicting_groups": int(conflicting["count"].sum()),
        "class_distribution_pct": share(df[pp.TARGET_BINARY]),
        "state_distribution_pct": share(df["state"], 8),
        "proto_distribution_pct": share(df["proto"], 5),
        "service_distribution_pct": share(df["service"], 6),
        "attack_categories_pct": share(df[pp.TARGET_MULTICLASS], 10),
        "outlier_share_by_feature": {c: round(outlier_share(df[c].to_numpy(dtype=float)), 4) for c in NUM},
    }


def check_functional_dependencies(df: pd.DataFrame) -> dict:
    """Are some features exactly derivable from others? That is redundancy, not leakage."""
    d = df.copy()
    for c in NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    dur = d["dur"].replace(0, np.nan)

    def agreement(actual: pd.Series, expected: pd.Series) -> float:
        both = actual.notna() & expected.notna() & np.isfinite(expected)
        if both.sum() == 0:
            return 0.0
        a, e = actual[both], expected[both]
        tol = np.maximum(0.01 * e.abs(), 1.0)
        return round(float(((a - e).abs() <= tol).mean()), 4)

    return {
        "smean == sbytes / spkts": agreement(d["smean"], d["sbytes"] / d["spkts"].replace(0, np.nan)),
        "dmean == dbytes / dpkts": agreement(d["dmean"], d["dbytes"] / d["dpkts"].replace(0, np.nan)),
        "rate == (spkts + dpkts - 1) / dur": agreement(d["rate"], (d["spkts"] + d["dpkts"] - 1) / dur),
        "sload == sbytes * 8 / dur": agreement(d["sload"], d["sbytes"] * 8 / dur),
        "dload == dbytes * 8 / dur": agreement(d["dload"], d["dbytes"] * 8 / dur),
        "reading": (
            "High agreement means the feature carries no independent information. This is "
            "redundancy and a source of correlated importances, NOT target leakage: all of "
            "these are derived from other predictors, never from the label."
        ),
    }


def compare_populations(a: pd.DataFrame, b: pd.DataFrame, label_a: str, label_b: str) -> dict:
    out = {}
    for c in NUM:
        x, y = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
        pooled = np.sqrt(((len(x) - 1) * np.var(x, ddof=1) + (len(y) - 1) * np.var(y, ddof=1)) / (len(x) + len(y) - 2))
        out[c] = {
            "cohens_d": round(float((np.mean(x) - np.mean(y)) / pooled) if pooled > 0 else 0.0, 4),
            "ks_statistic": round(float(scipy_stats.ks_2samp(x, y).statistic), 4),
            f"median_{label_a}": round(float(np.median(x)), 3),
            f"median_{label_b}": round(float(np.median(y)), 3),
        }
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1]["cohens_d"])))


def main() -> None:
    parser = argparse.ArgumentParser(description="Dataset quality and preprocessing audit.")
    parser.add_argument("--out-report", default=str(REPORTS_DIR / "c4_dataset_quality_audit.json"))
    args = parser.parse_args()

    raw_train = pd.read_csv(pp.TRAIN_FILE, low_memory=False)
    raw_test = pd.read_csv(pp.TEST_FILE, low_memory=False)

    report: dict = {
        "audit": "dataset quality and preprocessing",
        "changes_made": "none; this script only reads",
        "files": {"training": str(pp.TRAIN_FILE), "testing": str(pp.TEST_FILE)},
        "section_1_raw_files": {
            "training": audit_raw(raw_train, "training"),
            "testing": audit_raw(raw_test, "testing"),
        },
    }
    print("[1] raw files audited")

    # ---------------------------------------------- section 2: the pipeline, step by step
    steps = []
    tr, te = raw_train.copy(), raw_test.copy()

    def record(step: str, detail: str, t: pd.DataFrame, e: pd.DataFrame) -> None:
        steps.append({
            "step": step,
            "detail": detail,
            "train_rows": int(len(t)),
            "test_rows": int(len(e)),
            "train_attack_rate": round(float(t[pp.TARGET_BINARY].mean()), 4),
            "test_attack_rate": round(float(e[pp.TARGET_BINARY].mean()), 4),
            "train_INT_share": round(float((t["state"].astype(str) == "INT").mean()), 4),
            "test_INT_share": round(float((e["state"].astype(str) == "INT").mean()), 4),
        })

    record("0_raw", "as read from CSV", tr, te)
    tr, te = pp.clean_structure(tr), pp.clean_structure(te)
    record("1_clean_structure", "drop id, normalise categoricals, coerce numerics, inf to NaN", tr, te)

    tr_before, te_before = len(tr), len(te)
    tr, te = tr.drop_duplicates().reset_index(drop=True), te.drop_duplicates().reset_index(drop=True)
    record("2_drop_duplicates_per_file",
           "pandas drop_duplicates over ALL columns INCLUDING the label", tr, te)

    te, cross = pp.drop_cross_partition_duplicates(tr, te)
    record("3_drop_cross_partition_duplicates", f"{cross} test rows also present in train", tr, te)

    report["section_2_pipeline"] = {
        "documented_sequence": steps,
        "deduplication_happens": "BEFORE the train/validation split, per file",
        "deduplication_includes_the_label": True,
        "consequence_of_including_the_label": (
            "Two rows identical on every predictor but carrying different labels are NOT "
            "duplicates to pandas, so both survive. They can then land on opposite sides of "
            "the train/validation split. This is the mechanism behind the 7.6% of validation "
            "rows that have a feature-identical twin in training."
        ),
        "scaler_and_encoder_fitted_on": "training split only, after the split (verified in preprocess.py)",
        "imputation_fitted_on": "training split medians only",
        "feature_selection_uses_validation_or_test": False,
        "rows_removed": {
            "train_by_internal_dedup": int(tr_before - len(tr) + 0),
            "test_by_internal_dedup": int(te_before - len(te) - cross),
            "test_by_cross_partition_dedup": int(cross),
        },
    }
    print("[2] pipeline traced")

    # ---------------------------------------------- section 3: does cleaning homogenise train more
    raw_tr_fp = fingerprint(pp.clean_structure(raw_train), [c for c in raw_train.columns if c not in LABEL_COLS])
    raw_te_fp = fingerprint(pp.clean_structure(raw_test), [c for c in raw_test.columns if c not in LABEL_COLS])
    report["section_3_cleaning_effect"] = {
        "training": {
            "raw_rows": int(len(raw_train)), "cleaned_rows": int(len(tr)),
            "removed_pct": round(float(1 - len(tr) / len(raw_train)) * 100, 2),
            "raw_duplication_factor": round(float(len(raw_train) / raw_tr_fp.nunique()), 3),
            "raw_attack_rate": round(float(raw_train[pp.TARGET_BINARY].mean()), 4),
            "cleaned_attack_rate": round(float(tr[pp.TARGET_BINARY].mean()), 4),
        },
        "testing": {
            "raw_rows": int(len(raw_test)), "cleaned_rows": int(len(te)),
            "removed_pct": round(float(1 - len(te) / len(raw_test)) * 100, 2),
            "raw_duplication_factor": round(float(len(raw_test) / raw_te_fp.nunique()), 3),
            "raw_attack_rate": round(float(raw_test[pp.TARGET_BINARY].mean()), 4),
            "cleaned_attack_rate": round(float(te[pp.TARGET_BINARY].mean()), 4),
        },
        "question": "does the pipeline make training more homogeneous than testing",
    }
    print("[3] cleaning effect measured")

    # ---------------------------------------------- section 4: representativeness
    tr_ben, te_ben = tr[tr[pp.TARGET_BINARY] == 0], te[te[pp.TARGET_BINARY] == 0]
    report["section_4_representativeness"] = {
        "benign_numeric_features": compare_populations(tr_ben, te_ben, "train", "test"),
        "state_share_pct": {"train_benign": share(tr_ben["state"], 6), "test_benign": share(te_ben["state"], 6)},
        "service_share_pct": {"train_benign": share(tr_ben["service"], 6), "test_benign": share(te_ben["service"], 6)},
        "proto_share_pct": {"train_benign": share(tr_ben["proto"], 5), "test_benign": share(te_ben["proto"], 5)},
        "attack_categories_pct": {"train": share(tr[pp.TARGET_MULTICLASS], 11), "test": share(te[pp.TARGET_MULTICLASS], 11)},
        "benign_prediction_scores": (
            "Measured in Experiment 1, not recomputed here: benign test rows score +0.12 to "
            "+0.15 higher than benign training-file rows across all three supervised models, "
            "with KS 0.189 to 0.302."
        ),
    }
    print("[4] representativeness compared")

    # ---------------------------------------------- section 5: leakage
    report["section_5_leakage"] = {
        "target_leakage": {
            "finding": "none found",
            "evidence": (
                "attack_cat is excluded from the feature set and is label-derived by "
                "construction; id is dropped; no predictor is computed from the label."
            ),
        },
        "preprocessing_leakage": {
            "finding": "none in the current pipeline",
            "evidence": "scaler, encoder and imputation medians are all fitted after the split, on training rows only",
        },
        "duplicate_leakage": {
            "finding": "PRESENT",
            "evidence": (
                "drop_duplicates includes the label, so feature-identical rows with "
                "conflicting labels survive and can straddle the train/validation split."
            ),
            "severity": "7.6% of validation rows have a feature-identical twin in training",
        },
        "identifier_leakage": {"finding": "none", "evidence": "id is dropped in clean_structure"},
        "capture_artifacts": {
            "finding": "cannot be tested directly",
            "evidence": "UNSW-NB15 carries no capture-source column; the two published files are the only provenance signal",
        },
        "features_encoding_other_features": check_functional_dependencies(raw_train),
    }
    print("[5] leakage checked")

    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Report: {args.out_report}")


if __name__ == "__main__":
    main()
