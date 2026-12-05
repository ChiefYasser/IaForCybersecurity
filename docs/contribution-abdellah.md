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
| 7b | Cleaning policy, duplicate frequency and threshold transfer | B3, B5, C2, C4 | `blue/detection/experiment_*.py` |
| 8 | Explainability with SHAP, wired into the dashboard | section 8 bonus, C3 | `blue/detection/explain_shap.py` |
| 9 | Requirement traceability matrix | section 12 | [`requirement-traceability.md`](requirement-traceability.md) |
| 10 | Test suite, 168 tests | quality | `tests/` |

## How to run it

My two experiments run from a clean clone with no dataset, because they fall back to
the D7 handover test set that is committed to the repository.

```bash
pip install -r requirements.txt
python blue/soar/rl_triage.py                     # Q-learning triage experiment
python blue/soar/adversarial_art.py               # ART attack and defense
python blue/soar/adversarial_art.py --black-box   # adds the decision-based attacks, slow
pytest tests/ -q                                  # 168 tests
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
| [Requirement traceability](requirement-traceability.md) | every requirement ID, where it is implemented, its evidence and honest status |

| Generated report | Produced by |
|---|---|
| `blue/detection/reports/s2_data_quality.json` | `blue/data/preprocess.py` |
| `blue/detection/reports/s3_baselines_metrics.json` | `blue/detection/train_baselines.py` |
| `blue/detection/reports/s4_deep_anomaly_metrics.json` | `blue/detection/train_deep_anomaly.py` |
| `blue/soar/reports/b3_rl_priors.json` | `blue/soar/fit_rl_priors.py` |
| `blue/soar/reports/b3_rl_triage.json` | `blue/soar/rl_triage.py` |
| `blue/soar/reports/e6_art_adversarial.json` | `blue/soar/adversarial_art.py` |
| `blue/soar/reports/e9_cross_family_stability.json` | `blue/soar/experiment_cross_family.py` |
| `blue/detection/reports/c4_model_optimization.json` | `blue/detection/optimize_models.py` |
| `blue/detection/reports/c4_cleaning_redundancy.json` | `blue/detection/experiment_cleaning_redundancy.py` |
| `blue/detection/reports/c4_duplicate_policy.json` | `blue/detection/experiment_duplicate_policy.py` |
| `blue/detection/reports/c4_calibration_transfer.json` | `blue/detection/experiment_calibration.py` |
| `blue/detection/reports/shap/shap_report.json` | `blue/detection/explain_shap.py` |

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

### E3: the Red Team found a real defect in my attack, and it is now fixed

Yassir's evasion report measured that my ART examples broke the identity
`smean = sbytes/spkts` in **100% of rows**, while his own hand-built perturbations broke
it in 0%. I reproduced it independently rather than taking it on trust, and he was right.

E3 asks to "conserver les contraintes metier". I had enforced two of the three things
that phrase covers, value ranges and categorical consistency, and missed the third:
**coherence between features that are functions of each other**. A flow whose mean packet
size contradicts its own byte and packet counts is traffic no sensor could ever record,
so an attack that produces one is not demonstrating evasion.

Three of the ten numeric features are exact functions of the others. I measured this on
the raw training file rather than assuming it, and all three agree on 100% of rows:

```
smean = sbytes / spkts          dmean = dbytes / dpkts          rate = (spkts + dpkts - 1) / dur
```

`enforce_feature_coherence` inverts each adversarial row to real units using the same
fitted scaler the models use, re-derives those three columns, and re-scales. `sload` and
`dload` are deliberately **not** repaired: Experiment 6 measured them at **2.7%** and
**49.8%** agreement with `sbytes*8/dur` and `dbytes*8/dur`, so they are not deterministic
functions of these columns, and inventing a formula for them would have been guesswork
dressed as rigour.

**The mistake inside the fix, which is worth recording.** My first version repaired the
derived columns and then clipped every feature to its training range, exactly as before.
That silently undid the repair: **97.8% of rows were still incoherent**. The reason is
that `(sbytes, spkts, smean)` carries only two degrees of freedom, so a derived column
can never be clipped on its own. The working version clamps the *ratio* into its training
range and back-solves the byte count, so the range constraint and the coherence
constraint hold at the same time instead of fighting.

| Attack path | smean | dmean | rate | values out of range |
|---|---|---|---|---|
| White-box PGD | **0%** | **0%** | **0%** | **0** |
| Black-box HopSkipJump | **0%** | **0%** | **0%** | **0** |

Applied to the black-box path too, not only the gradient attacks, since a constraint that
holds only where it is convenient is not a constraint.

**The result that actually mattered.** I expected this to deflate my E5 numbers, because
a defense might look good merely by rejecting impossible flows. It did not: with coherence
enforced the attack still reaches **99.6% FNR** against the undefended model. So the
defense was not learning to spot physical nonsense, and the earlier E5 result stands
rather than being invalidated. Constraining the attacker is also the harder test, so the
numbers below are measured against a more realistic adversary than before.

Seven tests in `tests/test_adversarial_art.py::TestFeatureCoherence` pin this, including
one that asserts a scaler fitted on different columns is *rejected* rather than used to
invert rows into nonsense.

### The defense still does not survive a different attack family

This is the most important result in my part, it is negative, and **the standard remedy
did not fix it**.

The defense is trained on two gradient-based families. HopSkipJump is decision-based: it
sees only the predicted label and walks the boundary geometrically.

| Test | Attack | Relationship to training | Baseline | Defended |
|---|---|---|---|---|
| Easy | FGSM | same L-infinity family as PGD | 99.6% FNR | **3.9% FNR** |
| **Hard** | **HopSkipJump** | **decision-based, gradient-free** | **67.8% to 76.3% evaded** | **89.7% to 94.8% evaded** |

Against FGSM the defense looks excellent, because FGSM and PGD share a threat model, so
that test was never informative. Against HopSkipJump the defended model is evaded *more*
often than the undefended one. Adversarial training against gradient attacks did not buy
robustness against a boundary-walking search, and appears to reshape the boundary in a
way that helps it.

I attempted the textbook fix, multi-norm adversarial training, by adding DeepFool's L2
examples. It improved the in-family numbers and changed nothing here.

**Why this is stated as a range, and a correction to an earlier version of this document.**
An earlier draft reported this as "100% evaded, 38 of 38" against "48.7%" for the
baseline, taken from one run. That was not sound. ART exposes no seed for HopSkipJump's
internal random directions, and on 60 rows a single run is a noisy estimate: two
consecutive runs during this work disagreed about which model was *worse*. A figure that
can flip direction between runs cannot support the strongest claim in my part, so I
rebuilt the comparison as a repeated paired experiment
(`blue/soar/experiment_cross_family.py`, report `e9_cross_family_stability.json`): both
models attacked on identical rows with an identical budget, across five seeds.

| Seed | Baseline evaded | Defended evaded | Recall difference |
|---|---|---|---|
| 0 | 67.8% | 94.8% | -0.250 |
| 1 | 69.5% | 89.7% | -0.183 |
| 2 | 69.5% | 93.1% | -0.200 |
| 3 | 74.6% | 91.4% | -0.133 |
| 4 | 76.3% | 89.7% | -0.117 |

Mean difference in recall **-0.177, standard deviation 0.053, negative in 5 seeds out of
5.** The *direction* is therefore reportable and the conclusion stands; the *magnitude* is
not precise and the original "100%" figure should not be quoted. This is the honest form
of the finding, and it is stronger than the single run it replaces because it survives
repetition rather than depending on a draw.

These numbers are also measured against an attacker now constrained to emit coherent
flows (see E3 above), which is the harder and more realistic test.

Evasion is counted only on rows the model classified correctly before the attack.
Without that, a failed attack shows up as recall going *up*, which looks like the attack
helped the detector. The report records `rows_detected_before_attack`,
`rows_successfully_evaded` and `attack_failed` for exactly this reason.

### The Random Forest resists, at three times the budget

| Model | Attack | Access | Evaded, of rows detected |
|---|---|---|---|
| Logistic regression | PGD | gradients, white box | ~100% |
| Logistic regression | HopSkipJump | labels only, black box | 89.7-94.8% (defended), 67.8-76.3% (baseline) |
| Random Forest | HopSkipJump | labels only, black box | **0 of 38** |

Re-run at `max_iter=12` and `max_eval=600`, three times the earlier budget and 230
seconds for 60 rows, HopSkipJump evaded the Random Forest on **zero of 57 rows it had
detected** (`attack_failed: true` in the report). That is a much better established floor
than the earlier 2.6% at `max_iter=4`, but it is still a floor: it says this attack at
this budget failed, not that the model is robust. The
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

168 tests, `pytest tests/ -q`, about 17 seconds.

| File | Covers |
|---|---|
| `tests/test_rl_triage.py` | state encoding, cost boundaries, environment invariants, determinism, and the claim that the agent beats the reference rule |
| `tests/test_adversarial_art.py` | constraint construction, input repair, threshold tuning, metric arithmetic, and that every ART attack respects E3, including the seven `TestFeatureCoherence` tests on derived-feature repair |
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

## 7b. Data-policy experiments that changed nothing, and why that is the point

Three experiments asked whether the pipeline's data handling was leaving performance on
the table. All three answered no. **No change was adopted from any of them, and
`preprocess.py` is untouched.** They are reported because an experiment that fails to
beat the baseline is evidence the baseline is sound, and because quietly deleting them
would make the kept results look luckier than they are.

All three are run **group-disjoint on a SHA-256 fingerprint of the raw predictor vector**,
with partitions drawn from the training file only. The official test file was examined
repeatedly during the optimisation work, so it is no longer an untouched benchmark and is
never used to pick anything.

### Experiment 6: cleaning policy, duplicates and feature redundancy

Measured the functional dependencies between the numeric columns, on the raw file:

| Identity | Agreement |
|---|---|
| `smean == sbytes/spkts` | **100%** |
| `dmean == dbytes/dpkts` | **100%** |
| `rate == (spkts+dpkts-1)/dur` | **100%** |
| `sload == sbytes*8/dur` | 2.7% |
| `dload == dbytes*8/dur` | 49.8% |

Three columns are exactly redundant, and the numeric block is visibly collinear: VIF 73.9
for `dpkts`, 63.6 for `spkts`, 58.4 for `dbytes`, 47.9 for `sbytes`, all far above the
usual flag of 10. The textbook move is to drop the redundant features. **Ablation showed
that hurts every model**, so they stayed. Collinearity damages coefficient
*interpretation*, which is why the SHAP caveat above exists, not predictive performance.

This experiment is also what made the E3 fix possible: those three identities are exactly
what `enforce_feature_coherence` restores.

It also found **229 fingerprints carrying contradictory labels**, 940 rows, 0.54% of the
data, every one of them in state `INT`. They are **preserved, never deleted**: a
deterministic model cannot answer one input two ways, so this is an irreducible error
floor of about 0.18%, not a bug to clean away. Deleting them would have flattered every
metric in this document.

### Experiment 7: does duplicate frequency carry information?

Five training policies, identical evaluation rows, only the training data varies:

| Policy | Recall | F1 | FPR | PR-AUC |
|---|---|---|---|---|
| A, deduplicate (current) | 0.970 | 0.9592 | 0.111 | 0.9952 |
| B, keep every duplicate | 0.960 | 0.9587 | 0.091 | 0.9952 |
| C, inverse-frequency weights | 0.979 | 0.9589 | 0.135 | 0.9952 |
| D, cap at 3 | 0.977 | 0.9593 | 0.128 | 0.9952 |
| D, cap at 5 | 0.956 | 0.9581 | 0.084 | 0.9952 |

**PR-AUC is identical to four decimal places across all five.** The policies trade recall
against false positives along one curve and none of them moves the curve. Duplicate
frequency carries no usable signal here, so the simplest policy stays.

### Experiment 8: asking for a false positive rate and actually getting it

An operator says "I will tolerate 10% false positives". Five strategies were tested for
whether the realised FPR on a *different capture* matches the request, judged on
`|realised FPR - requested budget|`.

Isotonic regression was the best strategy in 10 of 12 model-and-budget cells, and it is
still not good enough. At a 10% budget the transfer error is 0.046 for logistic
regression but **0.116 for the random forest and 0.125 for the MLP**, meaning the operator
asked for 10% and got roughly 22%. My own hypothesis, thresholding on the alert-rate
quantile, was **consistently the worst of the five** (0.10 to 0.23 error everywhere).

**This is the one problem in my part I did not solve.** The honest statement is that a
threshold chosen on one capture does not transfer to another, and the cause is covariate
shift rather than miscalibration: isotonic regression improves the Brier score on the
calibration capture (0.0871 raw to 0.0729) and still misses the budget on the next one.
Anything deployed on new traffic needs its threshold re-fitted on labelled data from that
traffic, and the dashboard should not imply otherwise.

---

## 8. Explainable AI with SHAP (section 8 bonus)

Section 8 lists interpretability as a bonus. `blue/detection/explain_shap.py` produces
global importance, per-alert explanations and a false-positive study for all four
required detectors, and the dashboard reads the artefacts it writes.

**Explainers are matched to models, not chosen once.** This is the part that is easy to
get wrong, because SHAP will happily return numbers from the wrong explainer:

| Model | Explainer | Why |
|---|---|---|
| Random Forest | `TreeExplainer` | exact for tree ensembles |
| Isolation Forest | `TreeExplainer` | exact, and it is also a forest |
| Logistic Regression | `LinearExplainer` | exact for a linear model |
| Keras MLP | `GradientExplainer` | expected gradients; `KernelExplainer` would cost thousands of forward passes per row |

The background sample is 200 rows **drawn from the training split only**. Drawing it from
the evaluation data would leak that distribution into the baseline value that every SHAP
number is measured against.

### What the models actually look at

`dload`, the destination-to-source load, is the top feature for the Random Forest
(0.0911 mean |SHAP|), the logistic regression (4.165) and the MLP (0.140). Three model
families trained independently agree on the same dominant signal, which is consistent
with Experiment 1 and is reassuring: it means the ensemble is not three different
accidents.

![Random Forest global importance](../blue/detection/reports/shap/figures/random_forest_global_bar.png)

![Random Forest beeswarm](../blue/detection/reports/shap/figures/random_forest_beeswarm.png)

The bar chart ranks features by mean absolute SHAP. The beeswarm keeps the direction:
each dot is one flow, coloured by whether that feature's value was high or low, so a
feature that pushes towards "attack" only when it is large is visibly different from one
that does so when small. Eight figures are generated, two per model.

### Why the detector raises false alarms

This is the question the optimisation work kept running into, and SHAP answers it
directly. Comparing mean SHAP values on the Random Forest's **142 false positives**
against its **340 correctly-identified benign flows**:

| Feature | Mean SHAP, false positive | Mean SHAP, correct benign | Gap |
|---|---|---|---|
| `dload` | +0.070 | -0.080 | **0.150** |
| `rate` | +0.039 | -0.031 | 0.070 |
| `dmean` | +0.002 | -0.044 | 0.046 |
| `dpkts` | +0.017 | -0.028 | 0.045 |
| `sload` | +0.027 | -0.012 | 0.039 |

The same feature that makes the detector work is the one that makes it wrong: benign
flows with an unusually high `dload` get pushed across the line. That is a concrete,
checkable statement about the model's failure mode, which "the FPR is 0.37" is not.

### Three limitations recorded in the report

1. **A SHAP value is not a cause.** It is a feature's contribution to *this model's*
   output, not a claim about what causes an intrusion.
2. **Redundant features split credit arbitrarily.** `smean`, `dmean` and `rate` are exact
   functions of other columns, so their *relative* ranking should not be over-read. This
   is the same identity structure that E3 above depends on.
3. **Not every explainer is exact.** `TreeExplainer` and `LinearExplainer` are;
   `GradientExplainer` approximates and varies slightly between runs with the background
   sample.

### The Isolation Forest explanations carry a warning in the artefact itself

C3 forbids presenting an anomaly score as proof of attack, so the report embeds the
warning next to the numbers rather than in prose somewhere else: these explain an
**anomaly score**, not a classification. The Isolation Forest is a ranking aid
(Prec@1000 0.953, a lift of 2.54 over the 0.376 base rate) and a weak classifier
(F1 0.539 at that same base rate), and its SHAP values must not be read as evidence of
an attack. The ranking figure comes from `c4_feature_engineering.json` and the
classification figure from `c4_model_optimization.json`; both share the same split, so
the contrast is a real property of the model and not an artefact of two different
evaluations.

The dashboard surfaces all of this under **Explainable AI**, in four tabs: global
importance, explain one alert, false positives, and limitations. The limitations tab
exists so that the caveats travel with the figures instead of being left in a document
nobody opens.

![Explainable AI section](screenshots/dashboard-explainable-ai.jpg)

The four tabs, the model selector and the explainer metadata, running against the real
artefacts. `dload` leads the Random Forest at 0.0911 mean absolute SHAP, which is the
same answer Experiment 1 reached independently.

---

## 8b. Dashboard redesign

The dashboard worked but looked like an unstyled Streamlit script: one flat scroll of
identical subheaders, default colours, and a bar chart that ate the first screen. The
brief leaves "l'architecture, l'interface et le design du tableau de bord" to the team,
so this is a design decision I own rather than a default I inherited.

It is treated as **product UI, not a brand surface**: an analyst is mid-task, so the
interface should disappear into the work rather than perform. Concretely:

- **Theme tokens** in `.streamlit/config.toml` plus a token block in the app, so colour
  is defined once. One accent is reserved for primary actions and selection; the
  severity ramp carries state only and is never decoration.
- **One type family, fixed rem scale.** Product UI does not need display pairing or
  fluid headings, since analysts sit at a consistent DPI.
- **Section headers carry the requirement they answer** (`D1`, `D2 and D4`, `D5`, `7.6`,
  section 8 bonus). This is partly for the demo: the examiner can see which part of the
  cahier each panel satisfies without being told. A test asserts these labels stay
  present, so a future edit cannot silently drop them.
- **Empty states teach the interface.** "No events yet" became an explanation of which
  environment variable to set or which script to run.
- **The status pill states the safety rule in the interface itself**: responses are
  simulated and human approval is required. The rule belongs where an operator sees it,
  not only in a document.

Two bugs the redesign surfaced, both now fixed:

1. The event-mix chart rotated its category names until they were unreadable and filled
   the viewport. It is horizontal and height-capped.
2. Every panel printed an **absolute local path** as its data source. That is noise on
   screen, and it would have put a personal user directory into every screenshot pasted
   into the report. Paths are now shown relative to the repository.

![Triage panel](screenshots/dashboard-triage.jpg)

The alert table with the model's suggestion, awaiting a human decision (D2, D4).

---

## 9. Requirement traceability

`docs/requirement-traceability.md` maps **every** requirement identifier in the
professor's brief (A1-A4, B1-B5, C and C1-C4, D1-D5, E1-E6, sections 7.6, 7.7, 8, 9 and
12) to where it is implemented, what evidence validates it, and an honest status of
COMPLETE, PARTIAL, MISSING or NOT MINE.

Nothing is marked COMPLETE without evidence that was actually run, and requirements that
belong to a teammate are labelled as theirs rather than claimed. The gaps it records are
real: the section 9 demonstration needs Docker, the S5 unseen-trace evaluation has
working tooling but no valid run, cross-capture threshold transfer is unsolved, and the
report, slides, video and full contribution sheet are team deliverables I will not
fabricate on my teammates' behalf.

---

## Limitations, honestly

Split into what I tried and could not fix, what is inherent to the approach, and what
is not mine.

### Tried to fix, did not work

- **Adversarial training does not generalise across attack families.** Under a
  decision-based attack the defended model is evaded on 89.7% to 94.8% of rows against
  67.8% to 76.3% for the undefended baseline, so the defense makes this case *worse*.
  Measured across five seeds on identical rows, negative in 5 of 5, mean recall
  difference -0.177. I attempted the textbook remedy, multi-norm adversarial training
  with PGD plus DeepFool: it improved the in-family FNR to 3.9% and changed the
  cross-family result not at all. The negative result is the finding. The next thing to
  try is including decision-based examples in training, which is slow enough that it
  needs planning rather than a flag.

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
