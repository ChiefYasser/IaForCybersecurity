"""Preparation pipeline for UNSW-NB15 (module B of the cahier des charges).

B3 missing values, duplicates, categories, normalisation, class imbalance
B4 train / validation / test split, transformations fitted on the training set only
B5 no data leakage: identifiers, duplicates, label-derived columns, consistent splits

Three leakage and traceability fixes were applied after an audit of the original
version, all of them recorded in blue/detection/reports/s2_data_quality.json:

1. Duplicates were removed inside each partition but not between them, which left
   1302 distinct feature rows present in both training and test. They are now dropped
   from the test side (B5).
2. Deduplication removes about a third of each file and flips the test set from
   attack-majority to normal-majority. That was invisible before, so the counts and
   class balance are now written to a report (B2, B3).
3. Median imputation was computed on the test file itself and on train plus validation
   before the split. Medians now come from the training split only (B4). This dataset
   happens to contain no missing values, so the numbers do not move, but the pipeline
   is no longer wrong for the next dataset.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
ARTIFACTS_DIR = os.path.join("blue", "detection", "artifacts")
REPORTS_DIR = os.path.join("blue", "detection", "reports")

TRAIN_FILE = os.path.join(RAW_DIR, "UNSW_NB15_training-set.csv")
TEST_FILE = os.path.join(RAW_DIR, "UNSW_NB15_testing-set.csv")

# "id" is a row counter. Keeping it would let a model memorise the row order, which is
# the identifier leakage B5 warns about.
DROP_COLS = ["id"]
TARGET_BINARY = "label"
TARGET_MULTICLASS = "attack_cat"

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


def split_column_kinds(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    if TARGET_MULTICLASS in cat_cols:
        cat_cols.remove(TARGET_MULTICLASS)
    num_cols = [c for c in df.columns if c not in cat_cols + [TARGET_BINARY, TARGET_MULTICLASS]]
    return num_cols, cat_cols


def clean_structure(df: pd.DataFrame) -> pd.DataFrame:
    """Structural cleaning only. No imputation here, so nothing is fitted on test data."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    for col in DROP_COLS:
        if col in df.columns:
            df = df.drop(columns=[col])

    if TARGET_MULTICLASS in df.columns:
        df[TARGET_MULTICLASS] = (
            df[TARGET_MULTICLASS].fillna("Normal").astype(str).str.strip().replace({"": "Normal"})
        )

    if TARGET_BINARY in df.columns:
        df[TARGET_BINARY] = pd.to_numeric(df[TARGET_BINARY], errors="coerce").fillna(0).astype(int)

    _num_cols, cat_cols = split_column_kinds(df)
    for col in cat_cols:
        df[col] = (
            df[col].fillna("unknown").astype(str).str.strip().replace({"": "unknown", "-": "none"})
        )

    num_cols, _cat_cols = split_column_kinds(df)
    for col in num_cols:
        # Leave missing values as NaN: they are filled later with training medians.
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

    return df.reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (TARGET_BINARY, TARGET_MULTICLASS)]


def drop_cross_partition_duplicates(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove test rows whose feature vector already appears in training (B5).

    Without this a model is scored partly on rows it memorised. The original pipeline
    deduplicated each file on its own, which does not catch this.
    """
    cols = feature_columns(train_df)
    train_keys = set(map(tuple, train_df[cols].astype(str).itertuples(index=False, name=None)))
    test_keys = list(map(tuple, test_df[cols].astype(str).itertuples(index=False, name=None)))
    keep_mask = np.array([key not in train_keys for key in test_keys], dtype=bool)
    removed = int((~keep_mask).sum())
    return test_df.loc[keep_mask].reset_index(drop=True), removed


def class_balance(df: pd.DataFrame) -> dict:
    counts = df[TARGET_BINARY].value_counts().to_dict()
    normal = int(counts.get(0, 0))
    attack = int(counts.get(1, 0))
    total = normal + attack
    return {
        "normal": normal,
        "attack": attack,
        "attack_share": round(attack / total, 4) if total else 0.0,
    }


def fit_medians(train_df: pd.DataFrame, num_cols: list[str]) -> dict:
    """B4: imputation statistics come from the training split and nowhere else."""
    medians = {}
    for col in num_cols:
        value = train_df[col].median()
        medians[col] = 0.0 if pd.isna(value) else float(value)
    return medians


def apply_medians(df: pd.DataFrame, medians: dict) -> tuple[pd.DataFrame, int]:
    out = df.copy()
    filled = 0
    for col, value in medians.items():
        if col in out.columns:
            filled += int(out[col].isna().sum())
            out[col] = out[col].fillna(value)
    return out, filled


def fit_transform_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    prefix: str,
) -> dict:
    scaler = StandardScaler()
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    X_tr_num = scaler.fit_transform(train_df[num_cols].astype(np.float64))
    X_va_num = scaler.transform(val_df[num_cols].astype(np.float64))
    X_te_num = scaler.transform(test_df[num_cols].astype(np.float64))

    X_tr_cat = ohe.fit_transform(train_df[cat_cols])
    X_va_cat = ohe.transform(val_df[cat_cols])
    X_te_cat = ohe.transform(test_df[cat_cols])

    feature_names = list(num_cols) + list(ohe.get_feature_names_out(cat_cols))

    X_train = np.hstack([X_tr_num, X_tr_cat]).astype(np.float32)
    X_val = np.hstack([X_va_num, X_va_cat]).astype(np.float32)
    X_test = np.hstack([X_te_num, X_te_cat]).astype(np.float32)

    bundle = {
        "feature_names": feature_names,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "X_train": X_train,
        "y_train_bin": train_df[TARGET_BINARY].to_numpy(dtype=np.int64),
        "y_train_multi": train_df[TARGET_MULTICLASS].to_numpy(),
        "X_val": X_val,
        "y_val_bin": val_df[TARGET_BINARY].to_numpy(dtype=np.int64),
        "y_val_multi": val_df[TARGET_MULTICLASS].to_numpy(),
        "X_test": X_test,
        "y_test_bin": test_df[TARGET_BINARY].to_numpy(dtype=np.int64),
        "y_test_multi": test_df[TARGET_MULTICLASS].to_numpy(),
    }

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    np.savez_compressed(os.path.join(PROCESSED_DIR, f"{prefix}_dataset.npz"), **bundle)
    joblib.dump(
        {"scaler": scaler, "ohe": ohe, "feature_names": feature_names},
        os.path.join(ARTIFACTS_DIR, f"{prefix}_preprocessor.joblib"),
    )

    # Categories present in test but never seen in training get an all-zero block from
    # handle_unknown="ignore". Worth knowing about, so it is counted rather than hidden.
    unseen = {}
    for col in cat_cols:
        missing = sorted(set(test_df[col].astype(str)) - set(train_df[col].astype(str)))
        if missing:
            unseen[col] = missing

    bundle["_unseen_categories"] = unseen
    return bundle


def main():
    raw_train = pd.read_csv(TRAIN_FILE, low_memory=False)
    raw_test = pd.read_csv(TEST_FILE, low_memory=False)

    quality = {
        "raw": {
            "train_rows": int(len(raw_train)),
            "test_rows": int(len(raw_test)),
            "train_balance": class_balance(raw_train),
            "test_balance": class_balance(raw_test),
        }
    }

    clean_train_full = clean_structure(raw_train)
    clean_test = clean_structure(raw_test)

    # B3: duplicates inside each partition.
    before_train, before_test = len(clean_train_full), len(clean_test)
    clean_train_full = clean_train_full.drop_duplicates().reset_index(drop=True)
    clean_test = clean_test.drop_duplicates().reset_index(drop=True)

    # B5: duplicates across partitions, which the original pipeline missed.
    clean_test, cross_removed = drop_cross_partition_duplicates(clean_train_full, clean_test)

    quality["deduplicated"] = {
        "train_rows": int(len(clean_train_full)),
        "test_rows": int(len(clean_test)),
        "train_duplicates_removed": int(before_train - len(clean_train_full)),
        "test_duplicates_removed": int(before_test - len(clean_test) - cross_removed),
        "test_rows_also_present_in_train_removed": cross_removed,
        "train_balance": class_balance(clean_train_full),
        "test_balance": class_balance(clean_test),
        "note": (
            "Deduplication removes roughly a third of each file and moves the test set "
            "from attack-majority to normal-majority. Metrics below are therefore not "
            "directly comparable with published UNSW-NB15 results."
        ),
    }

    # B4: split first, then fit everything on the training split only.
    train_df, val_df = train_test_split(
        clean_train_full,
        test_size=0.15,
        random_state=42,
        stratify=clean_train_full[TARGET_BINARY],
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    all_num_cols, all_cat_cols = split_column_kinds(train_df)
    medians = fit_medians(train_df, all_num_cols)
    train_df, filled_train = apply_medians(train_df, medians)
    val_df, filled_val = apply_medians(val_df, medians)
    clean_test, filled_test = apply_medians(clean_test, medians)

    quality["split"] = {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(clean_test)),
        "train_balance": class_balance(train_df),
        "val_balance": class_balance(val_df),
        "test_balance": class_balance(clean_test),
        "imputation": {
            "source": "training split medians only (B4)",
            "missing_values_filled": {
                "train": filled_train,
                "val": filled_val,
                "test": filled_test,
            },
        },
        "class_imbalance_strategy": (
            "handled at model level with class_weight in train_baselines.py and "
            "train_deep_anomaly.py, plus a decision threshold tuned on validation"
        ),
    }

    full_bundle = fit_transform_features(
        train_df, val_df, clean_test, all_num_cols, all_cat_cols, prefix="unsw_full"
    )
    suricata_bundle = fit_transform_features(
        train_df, val_df, clean_test, SURICATA_NUM_COLS, SURICATA_CAT_COLS, prefix="unsw_suricata"
    )

    quality["features"] = {
        "unsw_full": {
            "count": int(full_bundle["X_train"].shape[1]),
            "unseen_test_categories": full_bundle["_unseen_categories"],
        },
        "unsw_suricata": {
            "count": int(suricata_bundle["X_train"].shape[1]),
            "unseen_test_categories": suricata_bundle["_unseen_categories"],
        },
    }

    os.makedirs(REPORTS_DIR, exist_ok=True)
    report_path = os.path.join(REPORTS_DIR, "s2_data_quality.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2)

    dedup = quality["deduplicated"]
    print(f"[OK] Raw: train={quality['raw']['train_rows']}, test={quality['raw']['test_rows']}")
    print(
        f"[OK] After dedup: train={dedup['train_rows']} "
        f"(-{dedup['train_duplicates_removed']}), test={dedup['test_rows']} "
        f"(-{dedup['test_duplicates_removed']} internal, -{cross_removed} shared with train)"
    )
    print(
        f"[OK] Test attack share: {quality['raw']['test_balance']['attack_share']:.1%} raw "
        f"-> {dedup['test_balance']['attack_share']:.1%} after dedup"
    )
    print(
        f"[OK] Split: train={quality['split']['train_rows']}, "
        f"val={quality['split']['val_rows']}, test={quality['split']['test_rows']}"
    )
    print(
        f"[OK] Features: full={quality['features']['unsw_full']['count']}, "
        f"suricata={quality['features']['unsw_suricata']['count']}"
    )
    print(f"[OK] Saved datasets to {PROCESSED_DIR}/, preprocessors to {ARTIFACTS_DIR}/")
    print(f"[OK] Data quality report: {report_path}")


if __name__ == "__main__":
    main()
