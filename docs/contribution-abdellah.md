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
| 6 | Test suite, 127 tests | quality | `tests/` |

## How to run it

My two experiments run from a clean clone with no dataset, because they fall back to
the D7 handover test set that is committed to the repository.

```bash
pip install -r requirements.txt
python blue/soar/rl_triage.py                     # Q-learning triage experiment
python blue/soar/adversarial_art.py               # ART attack and defense
python blue/soar/adversarial_art.py --black-box   # adds the decision-based attacks, slow
pytest tests/ -q                                  # 127 tests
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
| Confidence | confiance | low, medium, high |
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

The first version used an attack prior and an alert mix I chose by hand.
`fit_rl_priors.py` replaces that guess with a measurement: it runs the four trained
detectors over the held-out test set with the same ensemble vote rule and severity
function as `predict_alerts.py`, buckets every row into the state the agent sees, and
records how often each cell occurs and how often it is a real attack. The labels come
from the dataset, so the attack prior is ground truth.

| severity / confidence | share of alerts | measured attack rate | rows |
|---|---|---|---|
| low / low | 32.2% | **0.0001** | 17333 |
| low / medium | 10.7% | 0.1225 | 5741 |
| high / medium | 0.5% | 0.1912 | 251 |
| critical / medium | 25.1% | **0.2954** | 13549 |
| critical / high | 31.6% | **0.9092** | 17041 |
| the other four cells | 0% | never observed | 0 |

Two findings fall straight out of this, neither visible with invented priors:

- **A "critical" alert at medium confidence is only 30% likely to be a real attack.**
  The severity label alone is a poor guide, which is exactly why the reference rule
  over-escalates.
- **Four of the nine cells never occur.** Severity and confidence are both functions of
  the same model score, so combinations like "high severity, low confidence" are
  impossible by construction. 12 of the 27 states can never be learned, however long
  the agent trains.

The joint cell distribution is kept rather than two marginals, because severity and
confidence are strongly correlated and pretending otherwise would misrepresent the
stream.

### Unlearnable states defer to the rule

A state visited fewer than 30 times has a Q-row that is mostly noise. The agent falls
back to the reference rule there, and the policy file records `fell_back_to_rule` and
`training_visits` per state so a reader can see which rows are evidence and which are
deference. **13 of 27 states defer**, and in 10 of them the agent's own unreliable
preference would have differed from the rule. The fallback is doing real work, not
decorating the output.

### Results

Tabular Q-learning, 4000 training episodes of 40 alerts, evaluated over 2000 fresh
episodes with the same alert stream for every policy.

| Policy | Reward / alert | Missed attacks | False escalations | Analyst load |
|---|---|---|---|---|
| **Q-learning** | **+2.787** | **2.7%** | **11.9%** | 61.6% |
| Reference rule | +1.878 | 15.2% | 29.3% | 50.5% |
| Always analyze | +0.877 | 0.0% | 0.0% | 100.0% |
| Always escalate | -1.811 | 44.6% | 54.7% | 55.0% |
| Always ignore | -3.130 | 100.0% | 0.0% | 0.0% |

![Learning curve](../blue/soar/reports/figures/b3_rl_learning_curve.png)

![Policy comparison](../blue/soar/reports/figures/b3_rl_policy_comparison.png)

On measured priors the agent beats the rule on **both** error types at once: missed
attacks 15.2% to 2.7%, false escalations 29.3% to 11.9%, for 1.2x the analyst load.
That is a better result than invented priors produced, and it is believable for a
specific reason: the rule escalates everything marked critical, but a quarter of the
stream is `critical / medium` where only 30% are real attacks. The agent learned to
investigate that cell instead of escalating it.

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
PGD at eps=0.5 over 4000 attack rows.

| | Clean recall | Clean F1 | Clean FPR | Recall under attack | FNR under attack |
|---|---|---|---|---|---|
| Before defense | 0.958 | 0.696 | 0.478 | **0.004** | **99.7%** |
| After defense | 0.924 | 0.676 | 0.523 | **0.859** | **14.1%** |

![Before and after](../blue/soar/reports/figures/e6_art_before_after.png)

![Budget sweep](../blue/soar/reports/figures/e6_art_eps_sweep.png)

A bounded, domain-valid perturbation of ten numeric features takes recall from 96% to
0.4%. ART adversarial training plus input repair brings it back to 86% for 3.4 points
of clean recall. The sweep shows the defense degrading as the budget grows: at eps=1.0
the defended FNR is back to 42%, so this buys robustness within a budget, not in
general.

### The defense does not survive a different attack family

This is the most important result in my part, and it is negative.

The defense was trained on PGD, an L-infinity gradient attack. Two transfer tests:

| Test | Attack | Relationship to training | Baseline | Defended |
|---|---|---|---|---|
| Easy | FGSM | same L-infinity family as PGD | 99.7% FNR | **14.1% FNR** |
| **Hard** | **HopSkipJump** | **decision-based, no gradients, different family** | **87.2% evaded** | **100.0% evaded** |

Against FGSM the defense looks excellent, because FGSM and PGD share a threat model, so
that test was never going to be informative. Against HopSkipJump, which sees only the
predicted label and searches the boundary geometrically, **the defended model is evaded
on every row it previously detected, 38 of 38, worse than the undefended baseline at 34
of 39.**

PGD adversarial training bought a false sense of security here. It fixed the attack it
was shown and left the model no better, arguably slightly worse, against an attack
built on a different principle. Anyone reading the before-and-after table without this
test would draw the wrong conclusion.

Evasion is counted only on rows the model classified correctly before the attack.
Without that, a failed attack shows up as recall going *up*, which looks like the
attack helped the detector and means nothing. The report records
`rows_detected_before_attack`, `rows_successfully_evaded` and `attack_failed` for
exactly this reason.

### The Random Forest resists this budget

| Model | Attack | Access | Evaded, of rows detected |
|---|---|---|---|
| Logistic regression | PGD | gradients, white box | ~100% |
| Logistic regression | HopSkipJump | labels only, black box | 87.2% |
| Random Forest | HopSkipJump | labels only, black box | **2.6%** |

Trained on the full corrected data, the Random Forest resisted HopSkipJump at
`max_iter=4`, with 1 of 38 detected rows evaded. I would not read that as "the Random
Forest is robust", only as "this attack at this budget failed against it". A larger
iteration budget is the obvious next experiment, and it is slow: 96 seconds for 40 rows,
which is why it sits behind a flag.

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
recall. Both `train_baselines.py` and `adversarial_art.py` now accept `--max-fpr`, with
the default unchanged so earlier numbers stay reproducible. Measured trade:

| Model | Rule | Recall | Precision | FPR |
|---|---|---|---|---|
| suricata / logistic (S3) | F1-max | 0.956 | 0.546 | **0.479** |
| suricata / logistic (S3) | FPR budget 0.15 | 0.583 | 0.635 | **0.201** |
| suricata / logistic (ART baseline) | F1-max | 0.958 | — | **0.478** |
| suricata / logistic (ART baseline) | FPR budget 0.15 | 0.573 | — | **0.183** |
| suricata / random forest | F1-max | 0.952 | 0.680 | 0.270 |
| suricata / random forest | FPR budget 0.15 | 0.952 | 0.680 | 0.270 |

Two honest notes. The Random Forest rows are identical because **no threshold in the
grid meets a 15 percent validation budget**, so it warns and falls back: that model
cannot be brought under the budget by moving the threshold alone. And the budget is
enforced on validation, so the test FPR lands above it, which is ordinary
generalisation gap.

The high false positive rate is a property of the Suricata feature profile, which has
only 10 numeric and 3 categorical features, not something the defense introduced. The
honest framing is that we **chose** recall over precision, and the knob to choose
differently now exists and is measured.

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

127 tests, `pytest tests/ -q`, about 13 seconds.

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

## Limitations, honestly

- **The defense does not generalise across attack families.** Measured in section 2, not
  merely suspected: against a decision-based attack the defended model is evaded on 100%
  of rows, worse than the undefended baseline. Adversarial training here is a patch for
  one attack, not robustness.
- **The false positive rate at the default operating point is high**, 47.8% before the
  defense. This is a property of the 13-feature Suricata profile, matching the S3
  baseline, and `--max-fpr` now exists with the trade measured in section 5.5. It is a
  stated choice rather than a defect, but it is still a lot of analyst time.
- **The RL environment is still a simulator.** The attack priors and alert mix are now
  measured from the real detectors on the real test set, which answers the previous and
  fairer version of this criticism. But the capacity model (6 tokens, 1 regenerating per
  alert) and the reward values remain declared policy choices. The reward table in
  particular encodes a judgement about how much a missed attack costs.
- **Twelve of the 27 states can never be learned**, because four of the nine
  (severity, confidence) cells never occur. The agent defers to the rule there and the
  policy file flags it, but that is a mitigation, not a fix. The real fix is a state
  representation whose dimensions are not all derived from the same model score.
- **The Random Forest black-box result is a floor, not a ceiling.** HopSkipJump at
  `max_iter=4` evaded only 2.6%. That says the attack failed at that budget, not that
  the model is robust.
- **E1 to E4 belong to the Red Team** and are not done, so the defense has never faced a
  human adversary, only ART. R3 asks for a documented improvement loop, Red attacks, Blue
  measures and fixes, Red retries. That loop cannot close until the Red side exists, and
  S5 cannot be re-run without it either.
