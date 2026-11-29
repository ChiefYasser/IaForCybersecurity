import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REPORTS_DIR = os.path.join("blue", "detection", "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "isolation_forest": "Isolation Forest",
    "keras_mlp": "Keras MLP",
}


def load_json_if_exists(path: str) -> dict | None:
    if not os.path.exists(path):
        print(f"[WARN] Report not found, skipping chart source: {path}")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_benchmark_df(s3_data: dict | None, s4_data: dict | None) -> pd.DataFrame:
    rows = []
    for source in (s3_data, s4_data):
        if not source:
            continue
        for profile, models in source.items():
            for model_key, metrics in models.items():
                rows.append(
                    {
                        "profile": profile,
                        "model": MODEL_LABELS.get(model_key, model_key),
                        "precision": metrics.get("precision", 0.0),
                        "recall": metrics.get("recall", 0.0),
                        "f1": metrics.get("f1", 0.0),
                        "roc_auc": metrics.get("roc_auc", 0.0),
                        "false_positive_rate": metrics.get("false_positive_rate", 0.0),
                        "avg_infer_ms_per_sample": metrics.get("avg_infer_ms_per_sample", 0.0),
                    }
                )
    return pd.DataFrame(rows)


def plot_benchmark_metrics(df: pd.DataFrame, out_dir: str) -> None:
    if df.empty:
        return

    for profile, grp in df.groupby("profile"):
        melted = grp.melt(
            id_vars="model",
            value_vars=["precision", "recall", "f1", "roc_auc"],
            var_name="metric",
            value_name="score",
        )
        plt.figure(figsize=(10, 5.5))
        ax = sns.barplot(data=melted, x="model", y="score", hue="metric")
        ax.set_title(f"Model Performance Comparison ({profile})")
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Model")
        ax.set_ylabel("Score")
        plt.xticks(rotation=15, ha="right")
        plt.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        out_path = os.path.join(out_dir, f"{profile}_metrics_comparison.png")
        plt.savefig(out_path, dpi=180)
        plt.close()

        plt.figure(figsize=(8, 4.8))
        fpr_ax = sns.barplot(data=grp, x="model", y="false_positive_rate")
        fpr_ax.set_title(f"False Positive Rate by Model ({profile})")
        fpr_ax.set_xlabel("Model")
        fpr_ax.set_ylabel("False Positive Rate")
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()
        fpr_path = os.path.join(out_dir, f"{profile}_fpr_comparison.png")
        plt.savefig(fpr_path, dpi=180)
        plt.close()


def plot_unseen_s5(s5_data: dict | None, out_dir: str) -> None:
    # Never draw a chart from a report that has been marked invalid. The first S5 run
    # was labelled 2016 attack against 2 normal, and these two figures showed an
    # always-positive Isolation Forest as the best model at F1 0.9995. Charting a
    # retracted result is how a withdrawn number finds its way into a slide deck.
    if s5_data and str(s5_data.get("status", "")).upper() == "INVALID":
        print("[SKIP] S5 report is marked INVALID, not drawing its charts.")
        for stale in ("s5_unseen_evaluation.png", "s5_best_model_confusion_matrix.png"):
            stale_path = os.path.join(out_dir, stale)
            if os.path.exists(stale_path):
                os.remove(stale_path)
                print(f"[SKIP] Removed stale figure {stale_path}")
        return

    if not s5_data or not s5_data.get("models"):
        return

    rows = []
    for model_key, metrics in s5_data["models"].items():
        rows.append(
            {
                "model": MODEL_LABELS.get(model_key, model_key),
                "precision": metrics.get("precision", 0.0),
                "recall": metrics.get("recall", 0.0),
                "f1": metrics.get("f1", 0.0),
                "false_positive_rate": metrics.get("false_positive_rate", 0.0),
                "latency_ms": metrics.get("avg_infer_ms_per_sample", 0.0),
            }
        )
    df_s5 = pd.DataFrame(rows)
    melted = df_s5.melt(
        id_vars="model",
        value_vars=["precision", "recall", "f1", "false_positive_rate"],
        var_name="metric",
        value_name="value",
    )

    plt.figure(figsize=(10, 5.5))
    ax = sns.barplot(data=melted, x="model", y="value", hue="metric")
    ax.set_title(
        f"Unseen Suricata Trace Evaluation (n={s5_data.get('evaluated_flows', 0)} flows)"
    )
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Model")
    ax.set_ylabel("Rate / Score")
    plt.xticks(rotation=15, ha="right")
    plt.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    out_path = os.path.join(out_dir, "s5_unseen_evaluation.png")
    plt.savefig(out_path, dpi=180)
    plt.close()

    # Confusion matrix heatmap for the highest F1 model on S5
    best_key = max(
        s5_data["models"].keys(),
        key=lambda k: s5_data["models"][k].get("f1", 0.0),
    )
    best_m = s5_data["models"][best_key]
    cm = np.array(
        [
            [best_m.get("tn", 0), best_m.get("fp", 0)],
            [best_m.get("fn", 0), best_m.get("tp", 0)],
        ]
    )
    plt.figure(figsize=(5.5, 4.5))
    hm = sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred Normal (0)", "Pred Attack (1)"],
        yticklabels=["True Normal (0)", "True Attack (1)"],
    )
    hm.set_title(f"S5 Confusion Matrix — {MODEL_LABELS.get(best_key, best_key)}")
    plt.tight_layout()
    cm_path = os.path.join(out_dir, "s5_best_model_confusion_matrix.png")
    plt.savefig(cm_path, dpi=180)
    plt.close()


def main():
    sns.set_theme(style="whitegrid")
    os.makedirs(FIGURES_DIR, exist_ok=True)

    s3_data = load_json_if_exists(os.path.join(REPORTS_DIR, "s3_baselines_metrics.json"))
    s4_data = load_json_if_exists(os.path.join(REPORTS_DIR, "s4_deep_anomaly_metrics.json"))
    s5_data = load_json_if_exists(os.path.join(REPORTS_DIR, "s5_unseen_comparison.json"))

    df_bench = build_benchmark_df(s3_data, s4_data)
    plot_benchmark_metrics(df_bench, FIGURES_DIR)
    plot_unseen_s5(s5_data, FIGURES_DIR)

    print(f"[OK] Chart generation finished. Output directory: {FIGURES_DIR}")


if __name__ == "__main__":
    main()