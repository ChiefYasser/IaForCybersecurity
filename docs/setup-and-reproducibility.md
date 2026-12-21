# Setup, and what "reproducible" means here

A clean clone of this repository cannot run the pipeline until the dataset is downloaded
and the models are trained. That is deliberate: the UNSW-NB15 CSVs and the trained
artifacts are hundreds of megabytes and are gitignored. It was also, until now,
undocumented, so a reader following the README reached a stack trace rather than a model.

This page is the missing setup sequence, and an honest statement of how far results
reproduce.

---

## Setup, in order

```bash
pip install -r requirements.txt

python blue/data/download_dataset.py     # UNSW-NB15 CSVs into data/raw/        (~47 MB)
python blue/data/preprocess.py           # clean, split, scale -> data/processed/
python blue/detection/train_baselines.py # logistic regression + random forest
python blue/detection/train_deep_anomaly.py  # isolation forest + Keras MLP
```

Until `train_*` has run, `blue/detection/artifacts/` does not exist and anything that
loads a model fails. That includes `predict_alerts.py`, `evaluate_unseen.py`,
`explain_shap.py` and the Red Team's `evasion.py`.

Then the whole demonstration is one command:

```bash
python demo.py            # the five steps of section 9, paced for a recording
python demo.py --fast     # same, without pauses, to check it still works
```

### What runs without any setup

- `pytest tests/ -q`, all 169 tests. They stub TensorFlow and Streamlit and build their
  own fixtures, so they never need the dataset.
- `streamlit run dashboard/app.py`. It falls back to the committed demo trace in
  `blue/data/demo_trace/`, so the dashboard shows real data on a fresh clone.
- `blue/soar/adversarial_art.py`, which falls back to the committed D7 handover test set.

---

## Verified from scratch on 2026-12-21

A fresh clone, a new virtual environment, dataset downloaded, all four models retrained:

| Check | Result |
|---|---|
| 169 tests | pass |
| `preprocess.py` | reproduced every documented figure **exactly** |
| Baselines | logistic regression F1 0.695, random forest F1 0.784 |
| Deep and anomaly | isolation forest F1 0.447, Keras MLP F1 0.743 |
| `demo.py`, five steps | all pass |
| Red `evasion.py` | passes, and its coherence check reads **0.0** |
| Red `mini_pytorch/mlp.py` | passes, F1 0.7365 against 0.7367 committed |

The preprocessing figures reproduced to the digit: 2030 cross-partition duplicates
removed, the test attack share moving 55.1% to 37.6%, and the 91579 / 16161 / 53915
split. The data pipeline is deterministic.

---

## Where reproduction is exact, and where it is not

This distinction matters more than a blanket claim of reproducibility.

**Exact, across library versions.** Everything deterministic: the preprocessing counts,
the duplicate removal, the group-disjoint partitions, the Q-learning policy, and the
feature-coherence checks in E3.

**Approximate, across library versions.** The two models whose training depends on
library internals. Retrained under scikit-learn 1.10 and TensorFlow 2.22, against the
committed figures produced under scikit-learn 1.8 and TensorFlow 2.21:

| Model | Committed | Retrained | Difference |
|---|---|---|---|
| Random forest, suricata profile | F1 0.7932 | F1 0.7835 | -0.010 |
| Keras MLP, suricata profile | F1 0.7371 | F1 0.7428 | +0.006 |

About one point of F1, in both directions, with recall and false positive rate trading
against each other as the tuned threshold moves. Nothing in the project's conclusions
turns on a single point of F1, and the ranking of the models does not change. But a
reader who retrains and sees 0.7835 where this repository says 0.7932 should know why.

**The committed reports are the ones the documents cite.** Retraining deliberately does
not overwrite them, because the figures quoted across the contribution document, the
traceability matrix and the handover were measured together under one set of versions.
Mixing numbers from two environments into one report would be worse than either.

To reproduce the committed numbers rather than merely similar ones, install the pinned
versions in `requirements.txt`.

---

## A defect this exercise found

`train_baselines.py` called `LogisticRegression(n_jobs=-1)`. scikit-learn removed that
argument in 1.10, so on any environment installed after that release the script raised
`TypeError` before training anything. Since `requirements.txt` carried no version pins,
that is what a fresh clone got.

The argument had never done anything: `n_jobs` applies to the liblinear and saga
one-vs-rest paths, not to the default lbfgs solver. It is removed, and no result changes.

The underlying cause was the missing pins, so `requirements.txt` now pins the versions
this project was measured with.
