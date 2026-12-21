# Sources and what was reused

Rule L3 of the cahier:

> « Citer les sources consultées (articles, documentation, dépôts) et indiquer ce qui a
> été réutilisé ou adapté. »

This file records what the Blue Team side of the project used, and in each case whether
it was **reused as-is**, **adapted**, or only **consulted**. Where a method is used, the
paper that defines it is cited so the choice can be checked rather than taken on faith.

---

## Dataset

| Source | Use |
|---|---|
| Moustafa, N. and Slay, J. *UNSW-NB15: a comprehensive data set for network intrusion detection systems*, MilCIS 2015. [Project page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) | **Reused as-is.** The training and test CSV files are the project's data (B1). Downloaded by `blue/data/download_dataset.py`. |
| Moustafa, N. and Slay, J. *The evaluation of Network Anomaly Detection Systems*, Information Security Journal, 2016. | **Consulted** for the published baseline figures, which is why `s2_data_quality.json` records that deduplication shifts the test set from 55.1% to 37.6% attack: without that note our metrics are not comparable to published ones. |

The dataset's own feature definitions are the basis of `blue/data/data-dictionary.md`
(B2), extended by us with the mapping onto Suricata `eve.json` fields, which is our own
work and not from the dataset authors.

## Methods

| Method | Source | Use |
|---|---|---|
| Random Forest | Breiman, L. *Random Forests*, Machine Learning 45, 2001. | **Reused** via scikit-learn (C, supervised minimum). |
| Isolation Forest | Liu, F. T., Ting, K. M., Zhou, Z.-H. *Isolation Forest*, ICDM 2008. | **Reused** via scikit-learn (C, unsupervised minimum). The `max_samples` tuning in Experiment 2 follows the paper's point that the default subsample is deliberately small. |
| Q-learning | Watkins, C. and Dayan, P. *Q-learning*, Machine Learning 8, 1992. | **Adapted.** The tabular update rule is standard; the state space (gravité, confiance, coût), the reward table and the reference policy are ours, in `blue/soar/rl_triage.py` (7.6). |
| SHAP | Lundberg, S. and Lee, S.-I. *A Unified Approach to Interpreting Model Predictions*, NeurIPS 2017. | **Reused** via the `shap` library. TreeExplainer follows Lundberg et al., *From local explanations to global understanding*, Nature Machine Intelligence, 2020. |
| FGSM | Goodfellow, I., Shlens, J., Szegedy, C. *Explaining and Harnessing Adversarial Examples*, ICLR 2015. | **Reused** via ART (E2). |
| PGD and adversarial training | Madry, A. et al. *Towards Deep Learning Models Resistant to Adversarial Attacks*, ICLR 2018. | **Reused** via ART. The E5 defense is adversarial training in the sense of this paper. |
| DeepFool | Moosavi-Dezfooli, S.-M., Fawzi, A., Frossard, P. *DeepFool*, CVPR 2016. | **Reused** via ART, added as a second attack family for multi-norm training. |
| HopSkipJump | Chen, J., Jordan, M., Wainwright, M. *HopSkipJumpAttack*, IEEE S&P 2020. | **Reused** via ART. Chosen because it is decision-based, so it also applies to the Random Forest, which has no usable gradient. |
| Platt scaling | Platt, J. *Probabilistic outputs for support vector machines*, 1999. | **Reused** via scikit-learn's `CalibratedClassifierCV` in Experiment 8. |
| Isotonic regression for calibration | Zadrozny, B. and Elkan, C. *Transforming classifier scores into accurate multiclass probability estimates*, KDD 2002. | **Reused**, same experiment. |
| Brier score | Brier, G. W. *Verification of forecasts expressed in terms of probability*, 1950. | **Reused** as the calibration quality metric in Experiment 8. |

## Libraries and documentation

| Tool | Version used | Use |
|---|---|---|
| [scikit-learn](https://scikit-learn.org/stable/) | 1.8.0 | **Reused.** Models, metrics, `StratifiedGroupKFold` for the group-aware splits (B5). |
| [Adversarial Robustness Toolbox](https://github.com/Trusted-AI/adversarial-robustness-toolbox) | 1.20.1 | **Reused.** All adversarial examples in E2 to E6. Its `SklearnClassifier`, feature `mask` and per-feature `clip_values` are what make the E3 constraints enforceable. |
| [SHAP](https://github.com/shap/shap) | 0.54.1 | **Reused** for the section 8 interpretability bonus. |
| [TensorFlow / Keras](https://www.tensorflow.org/) | 2.21.0 | **Reused.** The main MLP (7.7). |
| [PyTorch](https://pytorch.org/) | 2.15.0 | **Reused** by the Red pair for the second-framework mini-example (7.7). |
| [Streamlit](https://docs.streamlit.io/) | 1.67.0 | **Reused** for the dashboard. The theming and layout are ours. |
| [Suricata](https://docs.suricata.io/) | lab | **Reused** by the Red pair for trace collection. The `eve.json` field names in the data dictionary come from its documentation. |
| pandas 2.2.3, NumPy 2.5.3, matplotlib 3.10.3 | | **Reused** as standard tooling. |

## Adapted rather than reused

- **The Suricata-to-UNSW feature profile.** Mapping `eve.json` flow records onto the
  UNSW-NB15 predictor set is our own construction, documented in the data dictionary. It
  is the reason a model trained on UNSW can score live lab traffic at all.
- **The RL state space and reward table.** Q-learning is standard; the decision that
  "confiance" should mean *ensemble agreement* rather than maximum probability is our
  own, and was made because measurement showed severity and confidence were otherwise
  the same number, leaving 12 of 27 states unreachable.
- **The coherence repair in `enforce_feature_coherence`.** ART enforces value ranges and
  can freeze features with a mask, but does not know that `smean = sbytes/spkts`. The
  back-solving repair is ours, written in response to the Red Team's measurement (see
  [the R3 loop](r3-improvement-loop.md)).

## Not used, and why

- **CleverHans.** E6 allows ART *or* CleverHans. ART was chosen because it supports
  scikit-learn estimators directly, which matters here: three of the four required
  detectors are scikit-learn models, and CleverHans targets deep learning frameworks.
- **CIC-IDS2017**, suggested in the brief alongside UNSW-NB15. Not used: one dataset
  carried end to end with its quality audited was judged more useful than two handled
  shallowly. This is a choice, not an oversight.
- **An existing SOAR orchestrator** such as Shuffle. The brief makes this optional; the
  Python playbooks in `blue/soar/playbooks.py` satisfy D1 to D5 without the integration
  cost.

## On the use of AI assistance

This project is about AI in cybersecurity, so it is worth being explicit: AI coding
assistance was used while developing and documenting the Blue Team work. Every number
reported in these documents is produced by a script in this repository and can be
regenerated by running it. Where a figure could not be traced back to a committed report
during review, it was corrected rather than kept, and those corrections are recorded in
`docs/journal.md`.
