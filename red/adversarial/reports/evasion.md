# Red Team evasion results (Y5 to Y7)

1000 attack and 1000 benign rows, 149 candidate changes per attack row.

| Detector | Recall before | Recall after | F1 before | F1 after | Evaded | False positive rate |
|---|---|---|---|---|---|---|
| logistic_regression | 0.963 | 0.882 | 0.792 | 0.751 | 8.4% | 46.8% |
| random_forest | 0.965 | 0.804 | 0.861 | 0.773 | 16.7% | 27.7% |
| keras_mlp | 0.990 | 0.540 | 0.827 | 0.556 | 45.5% | 40.4% |
| isolation_forest | 0.390 | 0.305 | 0.494 | 0.408 | 21.8% | 18.9% |
| ensemble | 0.998 | 0.906 | 0.830 | 0.783 | 9.2% | 40.7% |
| defended_rf (noise training) | 0.992 | 0.946 | 0.842 | 0.819 | 4.6% | 36.4% |
| ensemble with defended_rf | 0.998 | 0.919 | 0.828 | 0.788 | 7.9% | 41.2% |
| art_defended_logreg | 0.931 | 0.931 | 0.760 | 0.760 | 0.0% | 51.8% |

## Are the examples consistent (E3)?

Share of rows where mean packet size no longer matches bytes divided by packets:

- original attack rows: 0.0%
- Red changes (largest): 0.0%
- ART PGD examples: 100.0%
