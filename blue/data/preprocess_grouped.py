"""Experimental preprocessing: group-aware partitioning that cannot leak duplicates.

This is a SEPARATE pipeline. blue/data/preprocess.py is untouched and remains the
production path. Nothing here overwrites it or its outputs.

The defect this fixes
---------------------
preprocess.py deduplicates with pandas drop_duplicates over all columns INCLUDING the
label. Two rows identical on every predictor but carrying different labels are therefore
not duplicates, both survive, and they can land on opposite sides of the train/validation
split. Measured consequence: 7.6% of validation rows have a feature-identical twin in
training, which inflates every validation number and every threshold chosen from one.

What this does instead
----------------------
Rows are never silently deleted. Each row gets a SHA-256 fingerprint of its raw
predictor vector, and the fingerprint is used as a grouping key so that no predictor
vector can appear in more than one partition. Repeated observations are kept, because a
flow that genuinely occurs a thousand times is information about the traffic, not noise
to be thrown away. Contradictory-label groups are kept and reported rather than removed,
since nothing in the flow features can decide which label is right.

    train        fit model parameters
    selection    choose hyperparameters
    calibration  choose decision thresholds
    final_eval   measured once, never used for any decision

Evaluation can then be read two ways, and the experiment reports both:

    row-weighted          every row counts, so frequent traffic dominates, which is
                          what a deployed sensor actually sees
    fingerprint-weighted  every distinct flow pattern counts once, which removes the
                          influence of repetition on the headline numbers
"""

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import preprocess as pp

LABEL_DERIVED = {pp.TARGET_BINARY, pp.TARGET_MULTICLASS, "id"}
MISSING_TOKEN = "<NA>"
DEFAULT_ASSIGNMENT = {
    **{k: "train" for k in range(6)},
    6: "selection",
    7: "calibration",
    8: "final_eval",
    9: "final_eval",
}


def predictor_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in LABEL_DERIVED]


def fingerprint(df: pd.DataFrame, columns: list[str] | None = None) -> pd.Series:
    """Stable SHA-256 of the ordered raw predictor values.

    Floats use '.17g', which round-trips float64 exactly: no artificial differences are
    created by formatting and no real ones are lost. Categoricals are stripped and
    lowercased. Missing values get one fixed token. Labels never participate, so two
    rows with identical predictors hash identically whatever their labels say.
    """
    columns = columns or predictor_columns(df)
    parts = []
    for col in columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            parts.append(s.map(lambda v: MISSING_TOKEN if pd.isna(v) else format(float(v), ".17g")).astype(str))
        else:
            parts.append(s.astype("string").str.strip().str.lower().fillna(MISSING_TOKEN).astype(str))
    joined = parts[0].str.cat(parts[1:], sep="\x1f")
    return joined.map(lambda v: hashlib.sha256(v.encode("utf-8")).hexdigest())


def conflicting_label_report(df: pd.DataFrame, fp: pd.Series) -> dict:
    """Groups whose rows disagree about the label. Reported, never deleted."""
    grouped = df.assign(_fp=fp).groupby("_fp")[pp.TARGET_BINARY].agg(["nunique", "count", "sum"])
    conflicting = grouped[grouped["nunique"] > 1]
    rows = df["_fp"].isin(set(conflicting.index)) if "_fp" in df else fp.isin(set(conflicting.index))
    y = df[pp.TARGET_BINARY].to_numpy(int)
    minority = int((conflicting[["count"]].to_numpy().ravel() - np.maximum(
        conflicting["sum"].to_numpy(), conflicting["count"].to_numpy() - conflicting["sum"].to_numpy()
    )).sum())
    return {
        "fingerprints_with_conflicting_labels": int(len(conflicting)),
        "rows_involved": int(rows.sum()),
        "share_of_rows": round(float(rows.mean()), 5),
        "benign_rows_involved": int(((y == 0) & rows.to_numpy()).sum()),
        "attack_rows_involved": int(((y == 1) & rows.to_numpy()).sum()),
        "irreducible_error_rows": minority,
        "irreducible_error_share": round(float(minority / max(len(df), 1)), 5),
        "by_state": df[rows].groupby(df["state"].astype(str)).size().sort_values(ascending=False).head(6).to_dict(),
        "policy": "preserved, never deleted; a deterministic model cannot answer one input two ways",
    }


def build_partitions(df: pd.DataFrame, seed: int = 42, assignment: dict | None = None) -> dict:
    """Four mutually exclusive partitions, group-disjoint on the fingerprint."""
    fp = fingerprint(df)
    y = df[pp.TARGET_BINARY].to_numpy(int)
    is_int = (df["state"].astype(str) == "INT").to_numpy()

    # Stratify on label and INT jointly so both survive the grouping constraint.
    strat = y * 2 + is_int.astype(int)
    folds = np.full(len(df), -1)
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(splitter.split(df, strat, groups=fp)):
        folds[idx] = k

    assignment = assignment or DEFAULT_ASSIGNMENT
    names = np.array([assignment[f] for f in folds])
    parts = {name: np.where(names == name)[0] for name in sorted(set(assignment.values()))}

    fps = {name: set(fp.iloc[idx]) for name, idx in parts.items()}
    crossings = {
        f"{a} & {b}": len(fps[a] & fps[b])
        for i, a in enumerate(parts) for b in list(parts)[i + 1:]
    }
    integrity = {
        "fingerprints_shared_between_partitions": crossings,
        "group_separation_verified": all(v == 0 for v in crossings.values()),
        "partitions": {
            name: {
                "rows": int(len(idx)),
                "unique_fingerprints": int(fp.iloc[idx].nunique()),
                "attack_rate": round(float(y[idx].mean()), 4),
                "int_share": round(float(is_int[idx].mean()), 4),
                "benign_int_rows": int(((y[idx] == 0) & is_int[idx]).sum()),
            }
            for name, idx in parts.items()
        },
    }
    if not integrity["group_separation_verified"]:
        raise RuntimeError(f"group separation failed: {crossings}")

    return {"fingerprint": fp, "indices": parts, "integrity": integrity}


def unique_fingerprint_mask(fp: pd.Series, indices: np.ndarray) -> np.ndarray:
    """Positions within `indices` that are the first occurrence of their fingerprint."""
    seen, keep = set(), []
    for position, value in enumerate(fp.iloc[indices].to_numpy()):
        if value not in seen:
            seen.add(value)
            keep.append(position)
    mask = np.zeros(len(indices), dtype=bool)
    mask[keep] = True
    return mask
