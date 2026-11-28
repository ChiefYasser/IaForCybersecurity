# S5 Unseen Suricata Trace Evaluation & Model Comparison

- **Trace Source:** `data/logs/eve.json`
- **Evaluated Flows:** `2018`

| Model | Precision | Recall | F1-Score | ROC-AUC | False Positive Rate | Latency (ms/flow) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| logistic_regression | 1.0000 | 0.0005 | 0.0010 | 0.0035 | 0.0000 | 0.00047 |
| random_forest | 0.3333 | 0.0005 | 0.0010 | 0.0005 | 1.0000 | 0.06450 |
| isolation_forest | 0.9990 | 1.0000 | 0.9995 | 0.9995 | 1.0000 | 0.02179 |
| keras_mlp | 0.6000 | 0.0015 | 0.0030 | 0.0000 | 1.0000 | 0.24956 |
