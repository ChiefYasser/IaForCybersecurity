# S5 Unseen Suricata Trace Evaluation & Model Comparison

- **Trace Source:** `data/logs/eve.json`
- **Evaluated Flows:** `1009`

| Model | Precision | Recall | F1-Score | ROC-AUC | False Positive Rate | Latency (ms/flow) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| logistic_regression | 1.0000 | 0.0010 | 0.0020 | N/A | 0.0000 | 0.00082 |
| random_forest | 1.0000 | 0.0010 | 0.0020 | N/A | 0.0000 | 0.12384 |
| isolation_forest | 1.0000 | 1.0000 | 1.0000 | N/A | 0.0000 | 0.02506 |
| keras_mlp | 1.0000 | 0.0020 | 0.0040 | N/A | 0.0000 | 0.45345 |
