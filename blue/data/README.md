
# Blue Team — Data & AI Detection (`blue/`)

**Owner:** Soufiane Baannou  
**Team:** Blue Team — Data & AI Detection  
**Scope:** Tasks `S1–S5` and Day 7 (`D7`) Model/Test-Set Handover  
**Dataset:** UNSW-NB15  
**Python Version:** 3.12

---

## 1. Project Overview

The Blue Team module is responsible for developing, training, evaluating, and packaging machine learning models for network intrusion detection.

The project uses the UNSW-NB15 dataset to build supervised and unsupervised detection models and evaluate their ability to identify attacks in unseen network traffic.

The module supports two feature profiles:

- **unsw_full:** Full-feature academic benchmarking.
- **unsw_suricata:** Suricata-compatible inference using network flow features extracted from `eve.json`.

The final objective is to deliver trained models, evaluation reports, preprocessing pipelines, and test datasets to the Red Team and SOAR/Defense teams.

---

## 2. Project Directory Structure

```text
IaForCybersecurity/
│
├── data-dictionary.md
│
├── data/
│   ├── raw/
│   │   ├── UNSW_NB15_training-set.csv
│   │   └── UNSW_NB15_testing-set.csv
│   │
│   ├── processed/
│   │   ├── unsw_full_dataset.npz
│   │   └── unsw_suricata_dataset.npz
│   │
│   └── logs/
│       └── eve.json
│
└── blue/
    ├── README.md
    │
    ├── data/
    │   ├── download_dataset.py
    │   └── preprocess.py
    │
    └── detection/
        ├── train_baselines.py
        ├── train_deep_anomaly.py
        ├── evaluate_unseen.py
        ├── package_handover.py
        │
        ├── artifacts/
        │
        ├── reports/
        │
        └── handover_d7/
            ├── models/
            ├── test_set/
            ├── reports/
            └── manifest.json
```

---

## 3. Task Roadmap & Deliverables

| Task | Days | Description | Deliverable |
|---|---|---|---|
| S1 | D1–D2 | Dataset selection and schema documentation | `download_dataset.py`, `data-dictionary.md` |
| S2 | D3–D4 | Cleaning, feature engineering, encoding and splitting | `preprocess.py`, processed `.npz` files |
| S3 | D5 | Supervised baseline classifiers | `s3_baselines_metrics.json` |
| S4 | D6–D7 | Unsupervised anomaly detection and neural network | `s4_deep_anomaly_metrics.json` |
| D7 | End D7 | Model and test-set handover | `handover_d7/` |
| S5 | D8–D9 | Unseen lab trace evaluation and model comparison | `s5_unseen_comparison.json`, `.md` |

### Task descriptions

**S1 — Dataset Selection and Documentation**
- Download UNSW-NB15 training and testing datasets.
- Validate downloaded files.
- Document dataset structure, features, labels and attack categories.
- Document the mapping between UNSW-NB15 and Suricata telemetry.

**S2 — Data Preprocessing**
- Handle missing and infinite values.
- Clean and normalize features.
- Encode categorical variables.
- Split data into training, validation and testing sets.
- Export preprocessing pipelines and processed datasets.

**S3 — Supervised Baselines**
- Train Logistic Regression.
- Train Random Forest.
- Support binary and multiclass classification.
- Tune decision thresholds using validation data.
- Generate classification metrics.

**S4 — Deep Learning and Anomaly Detection**
- Train Isolation Forest on normal traffic only.
- Train a TensorFlow/Keras Multilayer Perceptron (MLP).
- Apply early stopping and validation-based threshold selection.
- Compare model performance.

**D7 — Handover**
- Package all trained models.
- Export fitted preprocessors.
- Include standardized test datasets.
- Generate SHA-256 checksums.
- Deliver the handover bundle to the Red Team and SOAR/Defense teams.

**S5 — Unseen Traffic Evaluation**
- Parse Suricata `eve.json` events.
- Inspect available event types and features.
- Extract compatible network flow features.
- Evaluate the four Suricata-aligned models.
- Compare performance on unseen laboratory traffic.

---

## 4. Dual Feature Profile Strategy

To support academic benchmarking and real-time Docker laboratory inference, every training pipeline produces two model variants.

### 4.1. `unsw_full` — Benchmark Profile

**Purpose:** Academic benchmarking and offline adversarial robustness experiments.

Features:
- All 42 cleaned UNSW-NB15 input features.
- Numerical and one-hot encoded categorical features.
- Identifier (`id`) dropped to prevent data leakage.

Used for:
- S3 supervised model comparison.
- S4 anomaly detection comparison.
- Y5–Y6 offline adversarial robustness experiments.
- B5 adversarial defense experiments.

### 4.2. `unsw_suricata` — Lab-Aligned Profile

**Purpose:** Inference using network flow information extracted from Suricata `eve.json`.

The profile contains 13 features directly derivable from Suricata flow records.

**Numerical features (10):**

```text
dur
spkts
dpkts
sbytes
dbytes
rate
sload
dload
smean
dmean
```

**Categorical features (3):**

```text
proto
service
state
```

This profile enables the models to operate on compatible network flow telemetry collected from the Docker-based laboratory.

**Important:** Suricata event fields must be mapped and validated against the training schema. Missing or unavailable features must be handled explicitly rather than silently fabricated.

---

## 5. End-to-End Execution Guide

All commands must be executed from the repository root using the Python 3.12 virtual environment.

### Environment Setup

Activate the virtual environment:

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux:**

```bash
source .venv/bin/activate
```

Install project dependencies:

```bash
pip install -r requirements.txt
```

### Step 1 — Download Raw Dataset (S1)

```bash
python blue/data/download_dataset.py
```

Expected output:

```text
data/raw/
├── UNSW_NB15_training-set.csv
└── UNSW_NB15_testing-set.csv
```

### Step 2 — Preprocess Dataset (S2)

```bash
python blue/data/preprocess.py
```

Processing includes:

- Missing and infinite value handling.
- Feature cleaning.
- Categorical encoding.
- StandardScaler normalization.
- OneHotEncoder with `handle_unknown="ignore"`.
- Training and validation splitting (85% / 15%).
- Exporting fitted preprocessing objects.

Expected output:

```text
data/processed/
├── unsw_full_dataset.npz
└── unsw_suricata_dataset.npz
```

The preprocessing pipeline must fit its transformations exclusively on training data to prevent data leakage. The original UNSW-NB15 testing partition must remain independent.

### Step 3 — Train Supervised Baselines (S3)

```bash
python blue/detection/train_baselines.py
```

Models:

1. Logistic Regression
2. Random Forest

Classification tasks:

- Binary classification: Normal vs Attack.
- Multiclass classification: Attack categories.

Additional operations:

- Class-balanced training.
- Validation-based F1 threshold optimization.
- Classification reports.
- Precision, Recall, F1-score and other evaluation metrics.

Expected output:

```text
blue/detection/artifacts/
blue/detection/reports/
└── s3_baselines_metrics.json
```

### Step 4 — Train Deep Anomaly Models (S4)

```bash
python blue/detection/train_deep_anomaly.py
```

Models:

**Isolation Forest**
- Trained exclusively on normal baseline traffic (`label == 0`).
- Uses anomaly scores for attack detection.
- Decision threshold selected using validation data.

**TensorFlow/Keras MLP**

Architecture:

```text
Input Layer
    |
Dense (256)
    |
Batch Normalization
    |
Dropout
    |
Dense (128)
    |
Batch Normalization
    |
Dropout
    |
Dense (64)
    |
Output Layer
```

Training configuration:
- TensorFlow/Keras.
- EarlyStopping on validation AUC.
- Validation-based probability threshold.
- Binary attack detection.

Expected output:

```text
blue/detection/artifacts/
blue/detection/reports/
└── s4_deep_anomaly_metrics.json
```

### Step 5 — Package Day 7 Handover (D7)

```bash
python blue/detection/package_handover.py --archive
```

The script exports:

- Trained models.
- Preprocessing pipelines.
- Test datasets.
- Evaluation reports.
- SHA-256 file checksums.
- Recipient mapping and metadata.

Expected output:

```text
blue/detection/handover_d7/
```

An archive is also generated when `--archive` is enabled.

### Step 6 — Evaluate Unseen Suricata Traces (S5)

First, inspect available Suricata event types:

```bash
python blue/detection/evaluate_unseen.py \
    --eve-path data/logs/eve.json \
    --inspect-only
```

Then evaluate the four `unsw_suricata` models:

```bash
python blue/detection/evaluate_unseen.py \
    --eve-path data/logs/eve.json \
    --attack-ips 172.21.0.3
```

The evaluation should:
- Parse Suricata NDJSON telemetry.
- Extract compatible network flow features.
- Apply the fitted preprocessing pipeline.
- Run all four detection models.
- Compare model predictions and anomaly scores.
- Export evaluation results.

Expected output:

```text
blue/detection/reports/
├── s5_unseen_comparison.json
└── s5_unseen_comparison.md
```

**Note:** Unseen traffic without ground-truth labels can support inference and detection analysis, but it cannot independently establish classification accuracy, precision, recall or F1-score.

---

## 6. Saved Artifacts & Handover Interface

The `handover_d7/` directory provides the interface between the Blue Team and the other project teams.

### 6.1. Model Artifacts

| Artifact | Description |
|---|---|
| `<prefix>_preprocessor.joblib` | Fitted scaler, encoder and feature names |
| `<prefix>_logreg.joblib` | Logistic Regression model, threshold and profile |
| `<prefix>_rf.joblib` | Binary and multiclass Random Forest models |
| `<prefix>_isoforest.joblib` | Isolation Forest model and anomaly threshold |
| `<prefix>_mlp.keras` | Trained Keras neural network |
| `<prefix>_mlp_meta.joblib` | MLP probability threshold and metadata |

The `<prefix>` identifies the feature profile:

```text
unsw_full
unsw_suricata
```

### 6.2. Test Dataset

```text
test_set/
├── unsw_full_test_set.npz
└── unsw_suricata_test_set.npz
```

Each test dataset contains:

```python
X_test
y_test_bin
y_test_multi
feature_names
```

### 6.3. Manifest

```text
manifest.json
```

Contains:
- Model metadata.
- Feature profile information.
- Model descriptions.
- Recipient mapping.
- SHA-256 checksums for packaged files.

### 6.4. Isolation Forest Scoring

The Isolation Forest anomaly score is calculated as:

```python
anomaly_score = -model.score_samples(X)
```

An observation is classified as anomalous when:

```python
is_attack = anomaly_score >= threshold
```

### 6.5. Handover Directory

```text
handover_d7/
│
├── models/
│   ├── unsw_full_preprocessor.joblib
│   ├── unsw_full_logreg.joblib
│   ├── unsw_full_rf.joblib
│   ├── unsw_full_isoforest.joblib
│   ├── unsw_full_mlp.keras
│   ├── unsw_full_mlp_meta.joblib
│   │
│   ├── unsw_suricata_preprocessor.joblib
│   ├── unsw_suricata_logreg.joblib
│   ├── unsw_suricata_rf.joblib
│   ├── unsw_suricata_isoforest.joblib
│   ├── unsw_suricata_mlp.keras
│   └── unsw_suricata_mlp_meta.joblib
│
├── test_set/
│   ├── unsw_full_test_set.npz
│   └── unsw_suricata_test_set.npz
│
├── reports/
│
└── manifest.json
```

---

## 7. Team Handover & Integration

The Blue Team provides trained detection models and evaluation datasets to support the remaining project components.

| Recipient | Responsibility | Blue Team Deliverables |
|---|---|---|
| Yassir Nmar | Adversarial sample generation (E1–E3) and degradation testing (E4) | Models, preprocessors, thresholds and test sets |
| Abdullah Lagrini | SOAR priority scoring, Streamlit dashboard and adversarial defense (E5–E6) | Model inference interface, metadata and evaluation reports |
| Red Team | Offensive testing and adversarial robustness evaluation | Baseline models and standardized test datasets |

### Integration Requirements

All teams should use the same:
- Feature ordering.
- Preprocessing transformations.
- Model versions.
- Decision thresholds.
- Label mappings.

The `manifest.json` file serves as the integrity and metadata reference for the handover bundle.

---

## 8. Evaluation Metrics

The models should be compared using consistent evaluation metrics.

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Reliability of attack predictions |
| Recall | Ability to detect actual attacks |
| F1-score | Balance between precision and recall |
| ROC-AUC | Binary classification discrimination |
| PR-AUC | Performance under class imbalance |
| Confusion Matrix | Distribution of correct and incorrect predictions |
| Inference Time | Detection latency |

For anomaly detection, include false positive rate and false negative rate where ground-truth labels are available.

---

## 9. Final Deliverables Checklist

### S1 — Dataset

- [ ] Download UNSW-NB15 training dataset.
- [ ] Download UNSW-NB15 testing dataset.
- [ ] Validate downloaded files.
- [ ] Complete `data-dictionary.md`.

### S2 — Preprocessing

- [ ] Clean missing and infinite values.
- [ ] Encode categorical features.
- [ ] Normalize numerical features.
- [ ] Generate both feature profiles.
- [ ] Export preprocessing objects.
- [ ] Generate train, validation and test splits.

### S3 — Baseline Models

- [ ] Train Logistic Regression.
- [ ] Train Random Forest.
- [ ] Implement binary classification.
- [ ] Implement multiclass classification.
- [ ] Optimize decision thresholds.
- [ ] Export metrics.

### S4 — Deep Anomaly Detection

- [ ] Train Isolation Forest.
- [ ] Train TensorFlow/Keras MLP.
- [ ] Implement early stopping.
- [ ] Optimize anomaly thresholds.
- [ ] Export metrics and model artifacts.

### D7 — Handover

- [ ] Package all trained models.
- [ ] Package preprocessors.
- [ ] Export standardized test datasets.
- [ ] Generate `manifest.json`.
- [ ] Calculate SHA-256 checksums.
- [ ] Generate ZIP archive.
- [ ] Deliver bundle to Yassir and Abdullah.

### S5 — Unseen Lab Evaluation

- [ ] Inspect Suricata event types.
- [ ] Validate feature extraction.
- [ ] Evaluate four Suricata-aligned models.
- [ ] Compare detection results.
- [ ] Generate JSON and Markdown reports.

---

## 10. Expected Final Output

At the end of the Blue Team implementation, the project should provide:

1. A documented and reproducible UNSW-NB15 data pipeline.
2. Two compatible feature profiles.
3. Supervised baseline detection models.
4. Unsupervised anomaly detection models.
5. A trained neural network.
6. Evaluation reports for academic benchmarking.
7. Evaluation results on unseen Suricata laboratory traffic.
8. A verified Day 7 handover package for Red Team and SOAR/Defense integration.

**Blue Team Objective:** Deliver reliable, reproducible and deployment-compatible AI-based network intrusion detection models for the cybersecurity laboratory.
