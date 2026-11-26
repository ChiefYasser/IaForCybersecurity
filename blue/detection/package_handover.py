import argparse
import hashlib
import json
import os
import shutil
import datetime as dt
import numpy as np

PROCESSED_DIR = os.path.join("data", "processed")
ARTIFACTS_DIR = os.path.join("blue", "detection", "artifacts")
REPORTS_DIR = os.path.join("blue", "detection", "reports")
DEFAULT_OUT_DIR = os.path.join("blue", "detection", "handover_d7")

PREFIXES = ["unsw_full", "unsw_suricata"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_test_splits(npz_path: str, out_test_dir: str, prefix: str) -> dict:
    data = np.load(npz_path, allow_pickle=True)
    test_bundle = {
        "feature_names": data["feature_names"],
        "num_cols": data["num_cols"],
        "cat_cols": data["cat_cols"],
        "X_test": data["X_test"],
        "y_test_bin": data["y_test_bin"],
        "y_test_multi": data["y_test_multi"],
    }
    out_npz = os.path.join(out_test_dir, f"{prefix}_test_set.npz")
    np.savez_compressed(out_npz, **test_bundle)
    return {
        "file": os.path.relpath(out_npz, start=os.path.dirname(out_test_dir)),
        "X_test_shape": list(data["X_test"].shape),
        "attack_count": int(np.sum(data["y_test_bin"] == 1)),
        "normal_count": int(np.sum(data["y_test_bin"] == 0)),
        "sha256": sha256_file(out_npz),
    }


def copy_if_exists(src: str, dst: str, manifest_entries: list[dict], base_dir: str) -> None:
    if not os.path.exists(src):
        print(f"[WARN] Missing optional artifact: {src}")
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    manifest_entries.append(
        {
            "file": os.path.relpath(dst, start=base_dir),
            "size_bytes": os.path.getsize(dst),
            "sha256": sha256_file(dst),
        }
    )


def main():
    parser = argparse.ArgumentParser(
        description="Package S3/S4 trained models, preprocessors, and test sets for Day 7 handover."
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help="Target handover directory for Yassir and Abdullah.",
    )
    parser.add_argument(
        "--archive",
        action="store_true",
        help="Also create a .zip archive next to the handover folder.",
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    models_out = os.path.join(out_dir, "models")
    tests_out = os.path.join(out_dir, "test_set")
    reports_out = os.path.join(out_dir, "reports")

    os.makedirs(models_out, exist_ok=True)
    os.makedirs(tests_out, exist_ok=True)
    os.makedirs(reports_out, exist_ok=True)

    copied_artifacts: list[dict] = []
    test_summaries: dict[str, dict] = {}

    for prefix in PREFIXES:
        artifact_names = [
            f"{prefix}_preprocessor.joblib",
            f"{prefix}_logreg.joblib",
            f"{prefix}_rf.joblib",
            f"{prefix}_isoforest.joblib",
            f"{prefix}_mlp.keras",
            f"{prefix}_mlp_meta.joblib",
        ]
        for fname in artifact_names:
            copy_if_exists(
                os.path.join(ARTIFACTS_DIR, fname),
                os.path.join(models_out, fname),
                copied_artifacts,
                out_dir,
            )

        npz_path = os.path.join(PROCESSED_DIR, f"{prefix}_dataset.npz")
        if os.path.exists(npz_path):
            test_summaries[prefix] = export_test_splits(npz_path, tests_out, prefix)
        else:
            print(f"[WARN] Missing processed dataset: {npz_path}")

    for rname in ["s3_baselines_metrics.json", "s4_deep_anomaly_metrics.json"]:
        copy_if_exists(
            os.path.join(REPORTS_DIR, rname),
            os.path.join(reports_out, rname),
            copied_artifacts,
            out_dir,
        )

    manifest = {
        "handover_milestone": "Test handover",
        "from_owner": "Soufiane Baannou (Blue Team ))",
        "to_owners": [
            "Yassir Nmar (Red Team )",
            "Abdullah Lagrini (Blue Team )",
        ],
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "models_and_reports": copied_artifacts,
        "test_sets": test_summaries,
    }

    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[OK] Handover package written to '{out_dir}'")
    print(f"[OK] Packaged {len(copied_artifacts)} model/report files and {len(test_summaries)} test splits.")
    print(f"[OK] Manifest saved to '{manifest_path}'")

    if args.archive:
        archive_base = out_dir.rstrip("/\\")
        archive_path = shutil.make_archive(archive_base, "zip", root_dir=out_dir)
        print(f"[OK] Created zip bundle at '{archive_path}'")


if __name__ == "__main__":
    main()