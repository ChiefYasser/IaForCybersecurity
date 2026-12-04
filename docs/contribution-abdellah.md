# Contribution: Mohamed Abdellah Lagrini (Blue Team)

What I added to the project, which requirement of the cahier des charges each piece
answers, how to run it, and what is still weak about it.

The data pipeline, the detection models, the first version of the SOAR, the dashboard
and `defense.py` were written by Soufiane. Everything below is mine, except section 5,
which is an audit and repair of his modules.

## Summary

| # | What | Requirement | Files |
|---|---|---|---|
| 1 | Q-learning triage mini-experiment, on measured priors | section 7.6 (Blue Team) | `blue/soar/rl_triage.py`, `blue/soar/fit_rl_priors.py` |
| 2 | Adversarial evaluation and defense with ART | E5, E6, plus E3 and E4 | `blue/soar/adversarial_art.py` |
| 3 | The four simulated SOAR action types | D4 | `blue/soar/playbooks.py` |
| 4 | Learned RL policy wired into the dashboard | section 8 bonus | `dashboard/app.py` |
| 5 | Audit and repair of the Blue pipeline | B2, B4, B5, C1, C2, C3, R2 | `blue/data/preprocess.py`, `blue/detection/` |
| 6 | Controlled optimisation of the four required detectors | C4 | `blue/detection/optimize_models.py` |
| 7 | Stacked ensemble, an additional experiment | C4 | `blue/detection/train_stacking.py` |
| 8 | Test suite, 160 tests | quality | `tests/` |

## How to run it

My two experiments run from a clean clone with no dataset, because they fall back to
the D7 handover test set that is committed to the repository.

```bash
pip install -r requirements.txt
python blue/soar/rl_triage.py                     # Q-learning triage experiment
python blue/soar/adversarial_art.py               # ART attack and defense
python blue/soar/adversarial_art.py --black-box   # adds the decision-based attacks, slow
pytest tests/ -q                                  # 160 tests
```

The full Blue pipeline, to regenerate everything from the raw dataset:

```bash
python blue/data/download_dataset.py         # UNSW-NB15 into data/raw/
python blue/data/preprocess.py               # splits + data quality report
python blue/detection/train_baselines.py     # Logistic Regression + Random Forest
python blue/detection/train_deep_anomaly.py  # Isolation Forest + Keras MLP
python blue/soar/fit_rl_priors.py            # measure the RL priors from the detectors
python blue/soar/rl_triage.py                # then the agent trains on measured priors
```

## Where the Blue column stands

| Task | Status | Note |
|---|---|---|
| S1 dataset and data dictionary | done | dictionary is `blue/data/data-dictionary.md` |
| S2 preparation pipeline | done | leakage and imputation defects repaired, section 5 |
| S3 Logistic Regression + Random Forest | done | retrained on the corrected split |
| S4 Isolation Forest + TensorFlow MLP | done | retrained on the corrected split, section 5.7 |
| S5 test on unseen traces, compare | **blocked** | labelling bug fixed, but a valid run needs a lab trace with known attack windows, which depends on the Red scenarios (R1) |
| B2 alert priority and playbooks | done | D4 action types added |
| B3 Q-learning mini-experiment | done | section 1 |
| B4 dashboard and audit log | done | RL advisory panel added, section 4 |
| B5 adversarial defense | done | E5 and E6, section 2 |

## Documents and generated reports

| Document | Contents |
|---|---|
| [Data dictionary](../blue/data/data-dictionary.md) | dataset, targets, attack classes, every feature and its Suricata `eve.json` mapping (B1, B2) |
| [Cost of errors](cost-of-errors.md) | why a false negative costs more than a false positive here (C1, C2, C3) |
| [S5 withdrawal notice](../blue/detection/reports/s5_unseen_comparison.md) | why the first unseen-trace evaluation was invalid |
| [Progress journal](journal.md) | daily log including abandoned approaches (L2) |

| Generated report | Produced by |
|---|---|
| `blue/detection/reports/s2_data_quality.json` | `blue/data/preprocess.py` |
| `blue/detection/reports/s3_baselines_metrics.json` | `blue/detection/train_baselines.py` |
| `blue/detection/reports/s4_deep_anomaly_metrics.json` | `blue/detection/train_deep_anomaly.py` |
| `blue/soar/reports/b3_rl_priors.json` | `blue/soar/fit_rl_priors.py` |
| `blue/soar/reports/b3_rl_triage.json` | `blue/soar/rl_triage.py` |
| `blue/soar/reports/e6_art_adversarial.json` | `blue/soar/adversarial_art.py` |

---

## 1. Q-learning triage mini-experiment (section 7.6)

The cahier asks for "un petit environnement simule ou un agent choisit entre
*ignorer*, *analyser* et *escalader*", with "des etats discrets (gravite, confiance,
cout), des recompenses et une politique de reference".

**States.** 27 discrete states, the product of the three dimensions the cahier names:

| Dimension | Cahier | Levels |
|---|---|---|
| Severity | gravite | low, high, critical |
| Confidence | confiance | low, medium, high (**ensemble agreement**, see below) |
| Cost | cout | cheap, moderate, expensive |

The cost dimension is what makes the problem sequential. An analyst shift has 6
capacity tokens; `analyze` costs 1, `escalate` costs 2, `ignore` costs 0, and one token
returns per alert. Spending capacity on a weak alert now means not having it for a
critical alert later, so the discount factor does real work.

**Rewards.** Missing an attack costs far more than wasting analyst time, which is C1
written as numbers:

| | attack | benign |
|---|---|---|
| ignore | -10 | +1 |
| analyze | +4 | -1 |
| escalate | +10 | -6 |

**Reference policy.** The P1/P2/P3 rule already in `playbooks.py`. Comparing against
the SOAR the project actually ships is more honest than inventing a weak baseline.

### The priors are measured, not invented

The first version used an attack prior and alert mix I chose by hand.
`fit_rl_priors.py` replaces the guess with a measurement: it runs the four trained
detectors over the held-out test set with the same ensemble vote rule and severity
function as `predict_alerts.py`, buckets every row into the state the agent sees, and
records how often each cell occurs and how often it is a real attack. The labels come
from the dataset, so the attack prior is ground truth.

### Confidence means agreement, not loudness

The first version also defined confidence as a bucket of the strongest supervised
probability. That was wrong in a structural way, and the measurement is what exposed
it: **severity is also computed from `max_prob`**, so two of the three state dimensions
were functions of the same number and four of the nine cells could never occur, leaving
12 of 27 states permanently unlearnable.

Confidence is now **ensemble agreement**: the spread between the three supervised
probabilities, bucketed at the measured terciles (0.068 and 0.225). Small spread means
the models agree. Measured on the test split:

| Second dimension | Empty cells |
|---|---|
| `max_prob` buckets (old) | **4 of 9** |
| vote count | 4 of 9 |
| isolation-forest flag | 2 of 9 |
| **ensemble spread (chosen)** | **1 of 9** |

It is also the more faithful reading of "confiance". Three models agreeing is
confidence; one model shouting over two quiet ones is not.

| severity / confidence | share | measured attack rate | rows |
|---|---|---|---|
| low / low (models disagree) | 10.7% | 0.0726 | 5744 |
| low / medium | 9.2% | 0.0555 | 4977 |
| low / high (models agree) | 22.9% | **0.0009** | 12353 |
| high / low | 0.4% | 0.1403 | 221 |
| high / medium | 0.1% | 0.5667 | 30 |
| critical / low | 21.9% | **0.6809** | 11827 |
| critical / medium | 23.7% | **0.4884** | 12785 |
| critical / high | 11.1% | **0.8699** | 5978 |
| high / high | 0% | never observed | 0 |

The finding that survives from the earlier version, now sharper: among alerts the
ensemble calls **critical**, the real attack rate runs from **48.8%** at medium
agreement to **87.0%** at high agreement. The severity label on its own is a poor
guide, which is why the reference rule over-escalates, and the agent has somewhere
useful to improve on it.

### Unlearnable states defer to the rule

One cell still never occurs, so 3 of the 27 states cannot be learned, down from 12. A
state visited fewer than 30 times has a Q-row that is mostly noise, so the agent falls
back to the reference rule there and the policy file records `training_visits`,
`learned_action` and `fell_back_to_rule` per state. **4 of 27 states defer**, down from
13, and the agent now has real evidence in the other 23.

### Results

Tabular Q-learning, 4000 training episodes of 40 alerts, evaluated over 2000 fresh
episodes with the same alert stream for every policy.

| Policy | Reward / alert | Missed attacks | False escalations | Analyst load |
|---|---|---|---|---|
| **Q-learning** | **+2.352** | **1.8%** | **12.9%** | 67.9% |
| Reference rule | +1.870 | 15.2% | 29.3% | 50.5% |
| Always analyze | +0.875 | 0.0% | 0.0% | 100.0% |
| Always escalate | -1.852 | 45.0% | 55.0% | 55.0% |
| Always ignore | -3.125 | 100.0% | 0.0% | 0.0% |

![Learning curve](../blue/soar/reports/figures/b3_rl_learning_curve.png)

![Policy comparison](../blue/soar/reports/figures/b3_rl_policy_comparison.png)

The agent beats the rule on **both** error types at once: missed attacks 15.2% to 1.8%,
false escalations 29.3% to 12.9%, for 1.3x the analyst load. It differs from the rule in
11 of 27 states, up from 5 under the old state representation, because far more of the
table is now reachable.

Two things still worth saying at the defense:

- **"Always escalate" misses 44.6% of attacks.** That looks absurd until you see its
  45% overload rate: escalating everything drains the capacity budget, and an alert
  left in the queue is the same outcome as ignoring it. The agent found this unaided.
- **"Always analyze" still has zero errors**, at the price of occupying the analyst on
  every alert. The chart therefore plots analyst load alongside the two error rates.

---

## 2. Adversarial evaluation and defense with ART (E5, E6)

**Why this was needed.** `defense.py` implements an E5 defense but perturbs features
with plain Gaussian noise and never imports ART. E6 says to use ART or CleverHans
"lorsque l'outil prend en charge le modele et les donnees ; sinon justifier une
experience reproductible equivalente". ART supports both the scikit-learn models and
this tabular data, so the fallback clause did not apply and E6 was unmet.

**Threat model.** The adversary controls the attack traffic and wants it classified as
normal, so the attack is *targeted* towards the benign class and applied only to rows
whose true label is attack. An untargeted attack would also flip benign rows into
attacks, which no attacker wants and which would flatter the defense.

**Domain constraints (E3).** Verified in the report, not asserted: only the 10
continuous flow features may move, the 154 one-hot columns are frozen with an ART
feature mask, every value is clipped to its per-feature training range, and the budget
is bounded by eps. The run confirms **0 categorical values modified, 0 out of range**.

### Results

Logistic regression on the Suricata profile, trained on the full corrected pipeline,
PGD at eps=0.5 over 4000 attack rows. The defense is adversarially trained on **two**
attack families, PGD (bounded L-infinity) and DeepFool (minimal L2), plus input repair.

| | Clean recall | Clean F1 | Clean FPR | Recall under attack | FNR under attack |
|---|---|---|---|---|---|
| Before defense | 0.958 | 0.696 | 0.478 | **0.004** | **99.7%** |
| After defense | 0.923 | 0.675 | 0.523 | **0.901** | **9.9%** |

![Before and after](../blue/soar/reports/figures/e6_art_before_after.png)

![Budget sweep](../blue/soar/reports/figures/e6_art_eps_sweep.png)

A bounded, domain-valid perturbation of ten numeric features takes recall from 96% to
0.4%. The defense brings it back to 90% for 3.5 points of clean recall. Training on two
families rather than one improved the in-family result from 14.1% FNR to 9.9%. The
sweep still shows degradation with budget: at eps=1.0 the defended FNR is 47.6%.

DeepFool does not accept ART's feature mask and will rewrite the one-hot protocol
columns, so its output is projected back onto the valid domain (frozen columns restored,
values clipped) before use. That projection is what E3 asks for anyway, and it keeps the
two families comparable.

### The defense still does not survive a different attack family

This is the most important result in my part, it is negative, and **the standard remedy
did not fix it**.

The defense is trained on two gradient-based families. HopSkipJump is decision-based: it
sees only the predicted label and walks the boundary geometrically.

| Test | Attack | Relationship to training | Baseline | Defended |
|---|---|---|---|---|
| Easy | FGSM | same L-infinity family as PGD | 99.7% FNR | **9.9% FNR** |
| **Hard** | **HopSkipJump** | **decision-based, gradient-free** | **48.7% evaded** | **100.0% evaded** |

Against FGSM the defense looks excellent, because FGSM and PGD share a threat model, so
that test was never informative. Against HopSkipJump the defended model is evaded on
**every row it previously detected, 38 of 38**, while the undefended baseline is evaded
on 48.7%. The defended model is *more* evadable than the undefended one.

I attempted the textbook fix, multi-norm adversarial training, by adding DeepFool's L2
examples. It improved the in-family numbers and changed nothing here. The honest
conclusion is that adversarial training against gradient attacks does not buy robustness
against a decision-based attack on this model, and may reshape the boundary in a way
that helps a boundary-walking search. Anyone reading the before-and-after table without
this test would draw the wrong conclusion.

Evasion is counted only on rows the model classified correctly before the attack.
Without that, a failed attack shows up as recall going *up*, which looks like the attack
helped the detector. The report records `rows_detected_before_attack`,
`rows_successfully_evaded` and `attack_failed` for exactly this reason.

### The Random Forest resists, at three times the budget

| Model | Attack | Access | Evaded, of rows detected |
|---|---|---|---|
| Logistic regression | PGD | gradients, white box | ~100% |
| Logistic regression | HopSkipJump | labels only, black box | 100% (defended), 48.7% (baseline) |
| Random Forest | HopSkipJump | labels only, black box | **0 of 38** |

Re-run at `max_iter=12` and `max_eval=600`, three times the earlier budget and 229
seconds for 40 rows, HopSkipJump evaded the Random Forest on **zero** rows. That is a
much better established floor than the earlier 2.6% at `max_iter=4`, but it is still a
floor: it says this attack at this budget failed, not that the model is robust. The
contrast is the useful part. The same attack that defeats the defended logistic
regression completely cannot touch the forest.

---

## 3. The four simulated SOAR actions (D4)

D4 asks for "ouvrir un ticket, demander une analyse, proposer un blocage fictif,
escalader a un analyste". The playbooks previously produced only a mock block and a
throttle. Each now expands into explicit actions recorded under `simulated_actions`:

| Playbook | Actions |
|---|---|
| `playbook_1_simulate_isolate_source` (P1) | open_ticket, propose_mock_block, escalate_to_analyst |
| `playbook_2_simulate_throttle_target` (P2/P3) | open_ticket, request_analysis, propose_mock_block |

The ticket always opens, because an alert that reached a human review should leave a
trace even when the human rejects the response. Everything else is marked
`SIMULATED_SKIPPED` with the reason unless a human approves. Every status string starts
with `SIMULATED_`, and a test enforces it.

---

## 4. The RL agent in the dashboard (section 8 bonus)

Section 8 lists "agent RL integre au simulateur de decision" as a bonus. The dashboard
loads the learned policy and shows the agent's recommendation beside the heuristic
suggestion. A live alert is projected onto the agent's state: severity from the
detection block, confidence from the strongest supervised probability using the same
cut points as `fit_rl_priors.py`, and cost from the number of deferred alerts still in
the audit log.

The panel distinguishes a learned recommendation from a deferral:

![RL advisory panel](screenshots/dashboard-rl-advisory.jpg)

Here the alert lands in `high/high/cheap`, one of the states that never occurs in real
traffic. The agent says so plainly, reports that it saw the state 0 times, falls back to
the rule, and still shows what its unreliable preference would have been. A
confident-looking recommendation backed by an all-zero Q-row would be worse than none.

The policy table shows the whole table with visit counts and which rows are deference:

![Learned policy table](screenshots/dashboard-rl-policy-table.jpg)

The agent only advises. The decision written to the audit log is the human one. The
panel hides itself when no policy file exists, and `docker-compose.yml` mounts
`blue/soar/reports` read-only so the policy is visible inside the container.

---

## 5. Audit and repair of the Blue pipeline

Six defects in modules B and C, all fixed. Figures measured on the actual UNSW-NB15
files.

### 5.1 The S5 unseen evaluation was measuring nothing (R2, C2, C3)

`evaluate_unseen.py` defaulted `--attack-ips` to empty, and the fallback labelled every
Suricata `alert` **and `anomaly`** event as a confirmed attack. Suricata `anomaly`
events are protocol decoder notices. The trace came out labelled **2016 attack against
2 normal** of 2018 flows, and on that split:

- Isolation Forest was reported as the best model in the project at **F1 0.9995**. It is
  the trivial always-positive classifier: `tp=2016, fp=2, tn=0, fn=0`. Its own false
  positive rate of 1.0000 sits in the same row.
- The three supervised models returned ROC-AUC of 0.0035, 0.0005 and **0.0000**, below
  random, the signature of inverted labels.

Presenting that anomaly score as evidence of attack is precisely what C3 forbids.

Fixed: the `alert`/`anomaly` fallback is gone; labels must come from `--attack-ips` or
the new `--attack-windows`; and `check_label_balance()` refuses to write a report when
either class falls below 5 percent or 20 rows. The old report is marked `INVALID` rather
than deleted. **R2 remains unsatisfied** until a lab trace with known attack windows
exists.

### 5.2 Duplicate rows leaked between train and test (B5)

`drop_duplicates()` ran per file, so **2030 test rows also present in training**
survived. Now dropped from the test side. Retraining moved the supervised numbers very
little (Suricata Random Forest F1 0.791 to 0.793), so the leak was real but minor.
Worth saying plainly rather than implying it rescued the results.

### 5.3 Deduplication silently changed the evaluation distribution (B2, B3)

```
train 175341 -> 107740   (38.5% removed)
test   82332 ->  53915   (32.0% internal + 2030 shared with train)
test attack share: 55.1% -> 37.6%
```

Deduplicating is correct for B3, but it flips the test set from attack-majority to
normal-majority, so our metrics are not comparable to published UNSW-NB15 numbers.
Nothing recorded it. `preprocess.py` now writes `s2_data_quality.json` with counts,
class balance at every stage, and unseen categories.

### 5.4 Imputation was fitted on the wrong data (B4)

Medians were computed on the test file itself and on train plus validation before the
split. Now training-split only. **Practical impact is zero**: UNSW-NB15 has no missing
values, so the imputation never fired. Fixed anyway, because it is the first thing a
reader auditing for leakage will look at.

### 5.5 The threshold had no stated operating point (C1, C2)

Threshold selection maximised F1, which at this class balance pushes hard towards
recall. Both `train_baselines.py` and `adversarial_art.py` now accept `--max-fpr`, and
`adversarial_art.py` **always reports all three operating points** so the trade is
visible without re-running anything:

| Rule | Threshold | Recall | FPR |
|---|---|---|---|
| F1-max (default) | 0.45 | 0.958 | **0.478** |
| FPR budget 0.25 | 0.62 | 0.895 | 0.432 |
| FPR budget 0.15 | 0.72 | 0.573 | **0.183** |

And for the S3 baselines:

| Model | Rule | Recall | Precision | FPR |
|---|---|---|---|---|
| suricata / logistic | F1-max | 0.956 | 0.546 | 0.479 |
| suricata / logistic | FPR budget 0.15 | 0.583 | 0.635 | 0.201 |
| suricata / random forest | F1-max | 0.952 | 0.680 | 0.270 |
| suricata / random forest | FPR budget 0.15 | 0.952 | 0.680 | 0.270 |

Two honest notes. The Random Forest rows are identical because **no threshold in the
grid meets a 15 percent validation budget**, so it warns and falls back: that model
cannot be brought under the budget by moving the threshold alone. And the budget is
enforced on validation, so the test FPR lands above it, which is ordinary
generalisation gap.

The high false positive rate is a property of the 13-feature Suricata profile, matching
the S3 baseline, not something the defense introduced. It is now an explicit, measured
choice rather than an invisible default: we take recall over precision, and the numbers
for choosing otherwise are in the report.

### 5.6 The data dictionary the project linked to was the blank template (B2)

`docs/getting-started.md` pointed S1 at `docs/data-dictionary.md`, which had empty
tables, while the real 100-line dictionary sat in `blue/data/`. The link now points at
the real file.

### 5.7 Everything was retrained on the corrected split

| Profile / model | F1 before | F1 after | ROC-AUC after | FPR after |
|---|---|---|---|---|
| full / isolation forest | 0.602 | **0.476** | 0.675 | 0.210 |
| full / keras MLP | 0.817 | 0.797 | 0.961 | 0.278 |
| suricata / isolation forest | 0.548 | **0.447** | **0.582** | 0.163 |
| suricata / keras MLP | 0.746 | 0.737 | 0.931 | 0.418 |

The Isolation Forest lost the most, which fits: an unsupervised model gains more from
memorised duplicates. Its **ROC-AUC of 0.582 on the Suricata profile is barely above
random (0.5)**, the empirical backing for C3.

`plot_comparison.py` was also drawing two charts from the S5 report, including a
confusion matrix for the highest-F1 model, which was the always-positive Isolation
Forest at F1 0.9995. It now refuses to chart a report marked `INVALID` and removes those
figures, because a retracted number that survives as a picture ends up in a slide deck.

### 5.8 C1 was never answered

Nothing argued the cost of false negatives against false positives. Written up in
[cost-of-errors.md](cost-of-errors.md), using the same numbers as the RL reward table so
the two are consistent rather than separately invented.

---

## 6. Tests

160 tests, `pytest tests/ -q`, about 11 seconds.

| File | Covers |
|---|---|
| `tests/test_rl_triage.py` | state encoding, cost boundaries, environment invariants, determinism, and the claim that the agent beats the reference rule |
| `tests/test_adversarial_art.py` | constraint construction, input repair, threshold tuning, metric arithmetic, and that every ART attack respects E3 |
| `tests/test_playbooks.py` | prioritisation, all four D4 action types, the human-in-the-loop gate, and the D5 audit schema |
| `tests/test_dashboard.py` | the dashboard imported against real log files with Streamlit stubbed, plus the RL state mapping |
| `tests/test_data_quality.py` | cross-partition duplicate removal, training-only imputation, the labelling rules, and the degenerate-label guard |

Three worth pointing at. One asserts every reachable live alert maps onto a state the
agent knows, so nothing falls through the advisory panel. One asserts `dashboard/app.py`
and `blue/soar/playbooks.py` return the same priority for every combination of severity,
votes and attack flag, because the rule is duplicated in both files. One is a regression
test built from the exact 2016-against-2 split that produced the F1 0.9995 artefact.

---

## 7. Controlled optimisation of the four required detectors (C4)

All four algorithms the cahier requires are kept. None is removed or replaced. Each was
tuned inside the role module C assigns it, baselines preserved, and the comparison is
reported whether or not it flatters the result.

**Protocol.** Every candidate is fitted on `X_train` and scored on `X_val`. `X_test` is
loaded once at the end. Seed 42 throughout. 57 configurations, about 40 minutes.

**Selection metric follows the role.** Supervised models on validation PR-AUC, which is
threshold-free so the search is not entangled with the separate threshold question.
Isolation Forest on ranking quality, because its job is to queue observations for an
analyst, not to assert an attack (C3).

### What was actually untuned

| Model | Original | Optimised | Moved? |
|---|---|---|---|
| Logistic Regression | `C=1.0` | `C=1.0` | **no** |
| Random Forest | 200 trees, depth 24, `max_features='sqrt'` | 200 trees, depth 18, `max_features=0.3` | yes |
| Isolation Forest | `max_samples='auto'` (**256 rows**) | `max_samples=32768`, `max_features=0.6` | yes |
| Keras MLP | dropout (0.30, 0.25, 0.15) | dropout (0.15, 0.10, 0.05) | yes, same architecture |

Isolation Forest was already fitted on normal traffic only, which is correct for an
anomaly detector, so that was kept.

### Results on the test set

| Model | PR-AUC | ROC-AUC | F1 | FPR |
|---|---|---|---|---|
| Logistic Regression | 0.7504 to 0.7504 | 0.8199 to 0.8199 | 0.6953 to 0.6953 | 0.479 to 0.479 |
| Random Forest | 0.9434 to **0.9464** | 0.9592 to 0.9612 | 0.7916 to 0.7902 | 0.274 to 0.281 |
| Isolation Forest | 0.4725 to **0.6214** | 0.5820 to **0.6392** | 0.5406 to 0.5391 | n/a |
| Keras MLP | 0.8963 to **0.9034** | 0.9309 to 0.9330 | 0.7356 to **0.7540** | 0.430 to **0.368** |

**Only two changes earned their place.** The Isolation Forest gained 31% relative PR-AUC,
and the MLP gained 1.8 points of F1 while dropping 6 points of false positive rate. The
Random Forest moved by +0.003 PR-AUC and −0.001 F1, which is noise and is reported as
such. Logistic Regression did not move at all: `C=1.0` was already optimal across 0.01 to
100, so the baseline was correctly configured from the start.

### Isolation Forest as a ranking queue, which is its actual role

`max_samples='auto'` caps at **256 rows out of roughly 47,000 normals**. That single
default was the largest defect found anywhere in module C.

| K | Prec@K tuned | Prec@K original | Recall@K tuned | Lift tuned |
|---|---|---|---|---|
| 100 | **0.960** | 0.720 | 0.005 | 2.56x |
| 500 | **0.930** | 0.412 | 0.023 | 2.48x |
| 1000 | **0.953** | 0.468 | 0.047 | 2.54x |
| 2500 | **0.973** | 0.534 | 0.120 | 2.59x |
| 5000 | **0.871** | 0.554 | 0.215 | 2.32x |

Base rate 37.6%. At K=2500 the analyst queue is **97% real attacks against 53% before**.

This is the honest way to present the Isolation Forest. As a classifier it stays weak,
F1 0.539, and that is exactly the point C3 makes. As a triage ranker it is strong. Two
different claims about the same model, and the cahier asks for the second one under
"analyse d'anomalies et inspection d'exemples". The 25 most anomalous flows with their
features are written into the report so there are concrete examples to show.

### A disclosure that belongs in the report

These test numbers are **exploratory, not a clean held-out measurement**. Hyperparameters
were selected on validation and `X_test` is loaded once per script, so the code is
correct. But I inspected test metrics repeatedly while developing, and used what I saw to
decide which experiments to run next. That is experimenter-in-the-loop selection and no
amount of correct code inside one script removes it. Both reports carry this statement in
a `result_status` field.

The Red Team lab traces (SC1, SC2) were produced afterwards and have never been scored.
They are the only uncontaminated evaluation available, which is why the next step is to
run against them.

---

## Limitations, honestly

Split into what I tried and could not fix, what is inherent to the approach, and what
is not mine.

### Tried to fix, did not work

- **Adversarial training does not generalise across attack families.** The defended
  model is evaded on 100% of rows by a decision-based attack, against 48.7% for the
  undefended baseline, so the defense makes this case *worse*. I attempted the textbook
  remedy, multi-norm adversarial training with PGD plus DeepFool: it improved the
  in-family FNR from 14.1% to 9.9% and changed the cross-family result not at all.
  Measured, not assumed, and the negative result is the finding. The next thing to try
  is including decision-based examples in training, which is slow enough that it needs
  planning rather than a flag.

### Inherent to the approach, not defects

- **The reward table is a policy judgement.** Ignoring an attack costs -10 and a wasted
  investigation costs -1. No measurement can produce those numbers; they encode how much
  the team thinks a miss is worth, and every RL formulation has to declare something
  like them. Same for the capacity model, 6 tokens regenerating at 1 per alert, which
  stands in for one analyst's throughput. The attack priors and alert mix, which *were*
  a fair criticism, are now measured from the real detectors.
- **The false positive rate is a chosen operating point.** 47.8% at the default. The
  13-feature Suricata profile cannot do much better without more features, which is
  module B territory, and the S3 baseline shows the same trade. All three operating
  points are now reported so the choice is explicit and reversible with `--max-fpr`.
- **One state cell still never occurs**, so 3 of 27 states are unlearnable, down from 12
  after changing confidence from "loudest model" to "ensemble agreement". The remaining
  gap is `high severity / high agreement`, which is close to a contradiction in how
  severity is defined. The agent defers to the rule there and the policy file flags it.
- **The Random Forest black-box result is a floor.** 0 of 38 evaded at `max_iter=12`
  means the attack failed at that budget, not that the model is robust. Establishing a
  ceiling would need a much longer run.

### Not mine to close

- **E1 to E4 belong to the Red Team** and are not done, so the defense has never faced a
  human adversary, only ART. R3 asks for a documented improvement loop, Red attacks,
  Blue measures and fixes, Red retries. That loop cannot close until the Red side
  exists, and **S5 cannot be re-run without it either**, because a valid unseen-trace
  evaluation needs a lab trace with known attack windows.
