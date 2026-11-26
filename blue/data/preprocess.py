import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
ARTIFACTS_DIR = os.path.join("blue", "detection", "artifacts")

TRAIN_FILE = os.path.join(RAW_DIR, "UNSW_NB15_training-set.csv")
TEST_FILE = os.path.join(RAW_DIR, "UNSW_NB15_testing-set.csv")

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


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    for col in DROP_COLS:
        if col in df.columns:
            df = df.drop(columns=[col])

    if TARGET_MULTICLASS in df.columns:
        df[TARGET_MULTICLASS] = (
            df[TARGET_MULTICLASS]
            .fillna("Normal")
            .astype(str)
            .str.strip()
            .replace({"": "Normal"})
        )

    if TARGET_BINARY in df.columns:
        df[TARGET_BINARY] = pd.to_numeric(df[TARGET_BINARY], errors="coerce").fillna(0).astype(int)

    cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    if TARGET_MULTICLASS in cat_cols:
        cat_cols.remove(TARGET_MULTICLASS)

    for col in cat_cols:
        df[col] = (
            df[col]
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .replace({"": "unknown", "-": "none"})
        )

    num_cols = [c for c in df.columns if c not in cat_cols + [TARGET_BINARY, TARGET_MULTICLASS]]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
        median_val = df[col].median()
        df[col] = df[col].fillna(0.0 if pd.isna(median_val) else median_val)

    return df.drop_duplicates().reset_index(drop=True)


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

    np.savez_compressed(
        os.path.join(PROCESSED_DIR, f"{prefix}_dataset.npz"),
        **bundle,
    )
    joblib.dump(
        {"scaler": scaler, "ohe": ohe, "feature_names": feature_names},
        os.path.join(ARTIFACTS_DIR, f"{prefix}_preprocessor.joblib"),
    )

    return bundle


def main():
    raw_train = pd.read_csv(TRAIN_FILE, low_memory=False)
    raw_test = pd.read_csv(TEST_FILE, low_memory=False)

    clean_train_full = clean_dataframe(raw_train)
    clean_test = clean_dataframe(raw_test)

    train_df, val_df = train_test_split(
        clean_train_full,
        test_size=0.15,
        random_state=42,
        stratify=clean_train_full[TARGET_BINARY],
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    all_cat_cols = [
        c
        for c in train_df.select_dtypes(include=["object", "string"]).columns
        if c != TARGET_MULTICLASS
    ]
    all_num_cols = [
        c for c in train_df.columns if c not in all_cat_cols + [TARGET_BINARY, TARGET_MULTICLASS]
    ]

    full_bundle = fit_transform_features(
        train_df, val_df, clean_test, all_num_cols, all_cat_cols, prefix="unsw_full"
    )
    suricata_bundle = fit_transform_features(
        train_df, val_df, clean_test, SURICATA_NUM_COLS, SURICATA_CAT_COLS, prefix="unsw_suricata"
    )

    print(f"[OK] Full features: {full_bundle['X_train'].shape[1]} | Train={full_bundle['X_train'].shape[0]}, Val={full_bundle['X_val'].shape[0]}, Test={full_bundle['X_test'].shape[0]}")
    print(f"[OK] Suricata-aligned features: {suricata_bundle['X_train'].shape[1]}")
    print(f"[OK] Saved datasets to {PROCESSED_DIR}/ and preprocessors to {ARTIFACTS_DIR}/")


if __name__ == "__main__":
    main()