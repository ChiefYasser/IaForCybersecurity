# S5 Unseen Suricata Trace Evaluation & Model Comparison

- **Trace Source:** `blue/data/demo_trace/eve.json`
- **Evaluated Flows:** `200`

> **This is a replay, not an unseen capture.** The trace is built from UNSW-NB15 rows, the same distribution the models were trained on. These numbers show the pipeline works end to end. They are **not** evidence of generalisation to new traffic, and they do **not** satisfy R2, which requires Red scenarios not used for training.

| Model | Precision | Recall | F1-Score | ROC-AUC | False Positive Rate | Latency (ms/flow) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| logistic_regression | 0.5484 | 0.2429 | 0.3366 | 0.7704 | 0.1077 | 0.00592 |
| random_forest | 0.7188 | 0.9857 | 0.8313 | 0.9674 | 0.2077 | 0.62835 |
| isolation_forest | 0.6400 | 0.6857 | 0.6621 | 0.7154 | 0.2077 | 0.25619 |
| keras_mlp | 0.5982 | 0.9571 | 0.7363 | 0.9399 | 0.3462 | 1.65542 |
