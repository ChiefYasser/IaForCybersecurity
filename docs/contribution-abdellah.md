# Contribution: Mohamed Abdellah Lagrini (Blue Team)

What I added to the project, which requirement of the cahier des charges each piece
answers, how to run it, and what I think is still weak about it.

Everything below is new work. The data pipeline, the detection models and the first
version of the SOAR, the dashboard and `defense.py` were written by Soufiane.

## Summary

| # | What | Requirement | Files |
|---|---|---|---|
| 1 | Q-learning triage mini-experiment | section 7.6 (Blue Team) | `blue/soar/rl_triage.py` |
| 2 | Adversarial evaluation and defense with ART | E5, E6, plus E3 and E4 | `blue/soar/adversarial_art.py` |
| 3 | The four simulated SOAR action types | D4 | `blue/soar/playbooks.py` |
| 4 | Learned RL policy wired into the dashboard | section 8 bonus | `dashboard/app.py` |
| 5 | Audit and repair of the Blue pipeline | B2, B4, B5, C1, C2, C3, R2 | `blue/data/preprocess.py`, `blue/detection/` |
| 6 | Test suite, 127 tests | quality | `tests/` |

## How to run it

My two experiments need nothing but a clean clone. They do not need the `data/` folder
or the 300 MB model artifacts, because they fall back to the D7 handover test set that
is committed to the repository.

```bash
pip install -r requirements.txt
python blue/soar/rl_triage.py            # Q-learning triage experiment, about 20 s
python blue/soar/adversarial_art.py      # ART attack and defense, about 20 s
python blue/soar/adversarial_art.py --black-box   # adds HopSkipJump on the RF, slow
pytest tests/ -q                         # 127 tests, about 13 s
```

The full Blue pipeline, if you want to regenerate everything from the raw dataset:

```bash
python blue/data/download_dataset.py        # UNSW-NB15 into data/raw/
python blue/data/preprocess.py              # splits + data quality report
python blue/detection/train_baselines.py    # Logistic Regression + Random Forest
python blue/detection/train_deep_anomaly.py # Isolation Forest + Keras MLP
```

## Where the Blue column stands

| Task | Status | Note |
|---|---|---|
| S1 dataset and data dictionary | done | dictionary is `blue/data/data-dictionary.md` |
| S2 preparation pipeline | done | leakage and imputation defects repaired, see section 5 |
| S3 Logistic Regression + Random Forest | done | regenerated on the corrected split |
| S4 Isolation Forest + TensorFlow MLP | done | retrained on the corrected split, section 5.7 |
| S5 test on unseen traces, compare | **blocked** | the labelling bug is fixed, but a valid run needs a lab trace with known attack windows, which depends on the Red scenarios (R1) |
| B2 alert priority and playbooks | done | D4 action types added |
| B3 Q-learning mini-experiment | done | this document, section 1 |
| B4 dashboard and audit log | done | RL advisory panel added, section 4 |
| B5 adversarial defense | done | E5 and E6, section 2 |

## Documents and generated reports

| Document | Contents |
|---|---|
| [Data dictionary](../blue/data/data-dictionary.md) | dataset, targets, attack classes, every feature and its Suricata `eve.json` mapping (B1, B2) |
| [Cost of errors](cost-of-errors.md) | why a false negative costs more than a false positive here, and what follows for thresholds (C1, C2, C3) |
| [S5 withdrawal notice](../blue/detection/reports/s5_unseen_comparison.md) | why the first unseen-trace evaluation was invalid and how to produce a valid one |
| [Progress journal](journal.md) | daily log including abandoned approaches (L2) |

| Generated report | Produced by |
|---|---|
| `blue/detection/reports/s2_data_quality.json` | `blue/data/preprocess.py` |
| `blue/detection/reports/s3_baselines_metrics.json` | `blue/detection/train_baselines.py` |
| `blue/detection/reports/s4_deep_anomaly_metrics.json` | `blue/detection/train_deep_anomaly.py` |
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

The cost dimension is the one that makes the problem interesting. An analyst shift has
6 capacity tokens; `analyze` costs 1, `escalate` costs 2, `ignore` costs 0, and one
token comes back per alert. Spending capacity on a weak alert now means not having it
for a critical alert later, so this is a genuine sequential decision problem and the
discount factor actually does something.

**Rewards.** Missing an attack costs far more than wasting an analyst's time, which is
requirement C1 written as numbers:

| | attack | benign |
|---|---|---|
| ignore | -10 | +1 |
| analyze | +4 | -1 |
| escalate | +10 | -6 |

**Reference policy.** The P1/P2/P3 rule already in `playbooks.py`: critical escalates,
high is investigated, low is dropped. Comparing against the SOAR the project actually
ships is more honest than inventing a weak baseline.

### Results

Tabular Q-learning, 4000 training episodes of 40 alerts, evaluated over 2000 fresh
episodes with the same alert stream for every policy.

| Policy | Reward / alert | Missed attacks | False escalations | Analyst load |
|---|---|---|---|---|
| **Q-learning** | **+0.955** | **3.9%** | 6.7% | 66.3% |
| Reference rule | +0.755 | 26.5% | 3.3% | 30.2% |
| Always analyze | +0.038 | 0.0% | 0.0% | 100.0% |
| Always ignore | -1.284 | 100.0% | 0.0% | 0.0% |
| Always escalate | -2.504 | 45.1% | 55.0% | 55.0% |

![Learning curve](../blue/soar/reports/figures/b3_rl_learning_curve.png)

![Policy comparison](../blue/soar/reports/figures/b3_rl_policy_comparison.png)

Three things worth saying out loud at the defense:

- The agent cuts missed attacks from 26.5% to 3.9% against the reference rule, and it
  pays for that with roughly double the analyst load. That trade is the whole point of
  the cost dimension.
- **"Always escalate" misses 45% of attacks.** That looks absurd until you see its
  45% overload rate: escalating everything drains the capacity budget, and once the
  budget is empty an alert is left in the queue, which is the same outcome as ignoring
  it. The agent discovered this without being told.
- **"Always analyze" beats the agent on both error rates** (0% and 0%) while losing
  badly on reward, because it occupies the analyst on every single alert. The policy
  comparison chart therefore shows analyst load as well as the two error rates. Showing
  only the errors would have been misleading.

The agent differs from the reference rule in 13 of the 27 states. The full policy
table, the Q-values and the per-state training visit counts are in
`blue/soar/reports/b3_rl_triage.json`.

---

## 2. Adversarial evaluation and defense with ART (E5, E6)

**Why this was needed.** `blue/soar/defense.py` already implemented an E5 defense, but
it perturbs features with plain Gaussian noise and never imports ART. E6 says to use
ART or CleverHans "lorsque l'outil prend en charge le modele et les donnees ; sinon
justifier une experience reproductible equivalente". ART does support both the
scikit-learn models and this tabular data, so the fallback clause did not apply and E6
was not met. `adversarial_art.py` closes that gap.

**Threat model.** The adversary controls the attack traffic and wants it classified as
normal, so the attack is *targeted* towards the benign class and applied only to rows
whose true label is attack. An untargeted attack would also flip benign rows into
attacks, which no real attacker wants and which would have flattered the defense.

**Domain constraints (E3).** Three constraints, all verified in the report rather than
asserted:

1. Only the 10 continuous flow features may move. The 154 one-hot columns for proto,
   service and state are frozen with an ART feature mask, so an attack can never
   produce a flow that claims to be two protocols at once.
2. Every value is clipped to the per-feature training range, passed to ART as
   per-feature `clip_values`.
3. The budget is bounded by eps and reported with every measurement.

The run confirms 0 categorical values modified and 0 values out of range.

### Results

Logistic regression on the Suricata-aligned profile, PGD at eps=0.5, 4000 attack rows.

| | Clean recall | Clean F1 | Recall under attack | FNR under attack |
|---|---|---|---|---|
| Before defense | 0.929 | 0.712 | **0.004** | **99.7%** |
| After defense | 0.903 | 0.683 | **0.993** | **0.7%** |

![Before and after](../blue/soar/reports/figures/e6_art_before_after.png)

![Budget sweep](../blue/soar/reports/figures/e6_art_eps_sweep.png)

The attack is devastating: a bounded, domain-valid perturbation of ten numeric features
takes recall from 93% to 0.4%. The defense, ART adversarial training plus input
validation and repair, brings it back to 99.3% for 2.6 points of clean recall.

**Generalisation check.** Adversarial training is known to overfit the attack it was
trained on, so the defended model is also tested against an attack family it never saw.
Trained on PGD, evaluated on FGSM: FNR 99.7% to 0.7%. I would not over-claim from this.
FGSM and PGD share the same L-infinity threat model, so transfer between them is the
easy case, and this says nothing about a different attack family.

### Black-box attack on the Random Forest

FGSM and PGD need gradients, which a Random Forest does not have, so the forest cannot
be attacked the same way. `--black-box` runs HopSkipJump instead, a decision-based
attack that only observes the predicted label, under the same domain constraints.

| Model | Attack | Access | Recall before | Recall after | Mean perturbation |
|---|---|---|---|---|---|
| Logistic regression | PGD | gradients (white box) | 0.929 | 0.004 | 0.50 |
| Random Forest | HopSkipJump | labels only (black box) | 0.925 | 0.025 to 0.100 | 0.03 to 0.09 |

This is the result I would lead with at the defense. The Random Forest is the model
`defense.py` hardens, and an attacker who can only see the predicted label still
evades it roughly 90 to 97% of the time, using an average perturbation an order of
magnitude smaller than the white-box attack needed. Knowing the model's internals
turns out not to be the thing that matters here.

**Why a range and not one number.** HopSkipJump picks random search directions and ART
exposes no seed for it. Setting the global numpy seed is not sufficient: four runs over
the same 40 rows gave adversarial recall of 0.025, 0.050, 0.075 and 0.100. I am
reporting the range rather than quoting whichever single run looked best. The
white-box results are fully deterministic and reproduce exactly on a clean rebuild.

It is also slow, about 96 seconds for 40 rows at `max_iter=4`, which is why it sits
behind a flag rather than in the default run.

---

## 3. The four simulated SOAR actions (D4)

D4 asks for simulated actions "ouvrir un ticket, demander une analyse, proposer un
blocage fictif, escalader a un analyste". The playbooks previously produced only a mock
block and a throttle. Each playbook now expands into explicit actions, recorded under
`simulated_actions` in the audit log:

| Playbook | Actions |
|---|---|
| `playbook_1_simulate_isolate_source` (P1) | open_ticket, propose_mock_block, escalate_to_analyst |
| `playbook_2_simulate_throttle_target` (P2/P3) | open_ticket, request_analysis, propose_mock_block |

The ticket always opens, because an alert that reached a human review should leave a
trace even when the human rejects the response. Everything else is marked
`SIMULATED_SKIPPED` with the reason unless a human approves, which keeps the
human-in-the-loop rule from section 3. Every status string starts with `SIMULATED_`,
and a test enforces that.

---

## 4. The RL agent in the dashboard (section 8 bonus)

Section 8 lists "agent RL integre au simulateur de decision" as a bonus. The dashboard
now loads the learned policy and shows the agent's recommendation next to the existing
heuristic suggestion. A live alert is projected onto the agent's discrete state:
severity from the detection block, confidence from the strongest supervised model
probability, and cost from the number of deferred alerts still sitting in the audit log.

![RL advisory panel](screenshots/dashboard-rl-advisory.jpg)

The agent only advises. The decision written to the audit log is still the human one.

A second panel lists the whole learned policy and flags the states where the agent
disagrees with the P1/P2/P3 rule:

![Learned policy table](screenshots/dashboard-rl-policy-table.jpg)

The panel disappears cleanly if `b3_rl_policy.json` has not been generated, so the
dashboard still runs without it. `docker-compose.yml` mounts `blue/soar/reports` into
the dashboard container read-only so the policy is visible inside Docker.

---

## 5. Audit and repair of the Blue pipeline

I went through modules B and C against the cahier and found six real defects. All are
fixed; the measurements below come from the actual UNSW-NB15 files.

### 5.1 The S5 unseen evaluation was measuring nothing (R2, C2, C3)

`evaluate_unseen.py` defaulted `--attack-ips` to empty, and the fallback labelled every
Suricata `alert` **and `anomaly`** event as a confirmed attack. Suricata `anomaly`
events are protocol decoder notices. The trace came out labelled **2016 attack against
2 normal** out of 2018 flows, and on that split:

- Isolation Forest was reported as the best model in the project at **F1 0.9995**. It
  is the trivial always-positive classifier: `tp=2016, fp=2, tn=0, fn=0`. Its own false
  positive rate of 1.0000 sits in the same row of the table.
- The three supervised models returned ROC-AUC of 0.0035, 0.0005 and **0.0000**, which
  is below random and is the signature of inverted labels, not a result.

Presenting that anomaly score as evidence of attack is precisely what C3 forbids.

Fixes: the `alert`/`anomaly` fallback is gone; labels must come from `--attack-ips` or
the new `--attack-windows` (scenario start/end from the scenario sheet); and
`check_label_balance()` now refuses to write a report when either class falls below
5 percent or 20 rows, naming the real counts in the error. The old report is marked
`INVALID` rather than deleted, so the mistake stays visible.

**R2 is still not satisfied**, and cannot be until there is a lab trace with known
attack windows, which depends on the Red scenarios.

### 5.2 Duplicate rows leaked between train and test (B5)

`drop_duplicates()` ran on each file separately, so rows present in both survived.
Measured: **2030 test rows also appear in training**. They are now dropped from the test
side. Retraining without them moved the numbers very little (Suricata Random Forest F1
0.791 to 0.793), so the leak was real but minor. Worth saying plainly rather than
implying it rescued the results.

### 5.3 Deduplication silently changed the evaluation distribution (B2, B3)

```
train 175341 -> 107740   (38.5% removed)
test   82332 ->  53915   (32.0% internal + 2030 shared with train)
test attack share: 55.1% -> 37.6%
```

Deduplicating is correct for B3, but it flips the test set from attack-majority to
normal-majority, which means none of our metrics are comparable to published UNSW-NB15
numbers. Nothing recorded this. `preprocess.py` now writes
`blue/detection/reports/s2_data_quality.json` with the counts, the class balance at
every stage, and the unseen-category list.

### 5.4 Imputation was fitted on the wrong data (B4)

Medians were computed on the test file itself, and on train plus validation before the
split. B4 says transformations are fitted on training only. **Practical impact is zero**:
UNSW-NB15 contains no missing values and no infinities, so the imputation never fired.
Fixed anyway, because it is the first thing a reader auditing for leakage will look at.

### 5.5 The threshold had no stated operating point (C1, C2)

`find_best_threshold()` maximised F1, which on this class balance pushes hard towards
recall. It now accepts `--max-fpr`. The default is unchanged so earlier numbers stay
reproducible. Measured trade:

| Model | Rule | F1 | Recall | Precision | FPR |
|---|---|---|---|---|---|
| suricata / logistic | F1-max (default) | 0.695 | 0.956 | 0.546 | **0.479** |
| suricata / logistic | FPR budget 0.15 | 0.608 | 0.583 | 0.635 | **0.201** |
| suricata / random forest | F1-max (default) | 0.793 | 0.952 | 0.680 | 0.270 |
| suricata / random forest | FPR budget 0.15 | 0.793 | 0.952 | 0.680 | 0.270 |

Two honest notes. The Random Forest rows are identical because **no threshold in the
grid met a 15 percent validation budget**, so it warned and fell back to best F1: you
cannot get this model under that budget by moving the threshold alone. And the budget is
enforced on validation, so the test FPR lands above it (0.201 rather than 0.15), which
is ordinary generalisation gap and is worth saying rather than hiding.

### 5.6 The data dictionary the project linked to was the blank template (B2)

`docs/getting-started.md` pointed S1 at `docs/data-dictionary.md`, which still had empty
tables, while the real 100-line dictionary sat in `blue/data/data-dictionary.md`.
Anyone following the link would conclude B2 was never done. The link now points at the
real file and the stub explains the redirect.

### 5.7 Everything was retrained on the corrected split

All four detectors were retrained after the leakage fix, the Keras MLP included. The
Isolation Forest lost the most, which makes sense: an unsupervised model benefits more
from memorised duplicates than a supervised one does.

| Profile / model | F1 before | F1 after | ROC-AUC after | FPR after |
|---|---|---|---|---|
| full / isolation forest | 0.602 | **0.476** | 0.675 | 0.210 |
| full / keras MLP | 0.817 | 0.797 | 0.961 | 0.278 |
| suricata / isolation forest | 0.548 | **0.447** | **0.582** | 0.163 |
| suricata / keras MLP | 0.746 | 0.737 | 0.931 | 0.418 |

The number to carry into the report is the Isolation Forest **ROC-AUC of 0.582 on the
Suricata profile**. That is barely above random, which is 0.5. The unsupervised
detector is close to useless on its own here, and that is the empirical backing for C3:
an anomaly score is a vote in the ensemble, never proof of an attack by itself.

`plot_comparison.py` also drew two charts from the S5 report, including a confusion
matrix for whichever model had the highest F1, which was the always-positive Isolation
Forest at F1 0.9995. It now refuses to chart a report marked `INVALID` and deletes those
two stale figures, because a retracted number that survives as a picture ends up in a
slide deck.

### 5.8 C1 was never answered

*"Expliquer le cout des faux negatifs et des faux positifs dans le contexte etudie."*
Nothing in the repo argued the cost. Written up in
[cost-of-errors.md](cost-of-errors.md), using the same numbers as the RL reward table so
the two are consistent instead of separately invented.

---

## 6. Tests

127 tests, `pytest tests/ -q`, about 13 seconds.

| File | Covers |
|---|---|
| `tests/test_rl_triage.py` | state encoding, cost boundaries, environment invariants, determinism, and the headline claim that the agent beats the reference rule |
| `tests/test_adversarial_art.py` | constraint construction, input repair, threshold tuning, metric arithmetic, and that every ART attack respects E3 |
| `tests/test_playbooks.py` | prioritisation, all four D4 action types, the human-in-the-loop gate, and the D5 audit schema |
| `tests/test_dashboard.py` | the dashboard imported against real log files with Streamlit stubbed, plus the RL state mapping |
| `tests/test_data_quality.py` | cross-partition duplicate removal, training-only imputation, the ground-truth labelling rules and the degenerate-label guard |

Two tests are worth pointing at specifically. One asserts that every reachable live
alert maps onto a state the agent knows, so nothing falls through the advisory panel.
Another asserts that `dashboard/app.py` and `blue/soar/playbooks.py` return the same
priority and playbook for every combination of severity, votes and attack flag, because
the prioritisation rule is duplicated in both files and would otherwise drift apart.

---

## Limitations, honestly

- **The false positive rate is bad.** 43% before the defense, 47% after. This is not
  something my defense introduced: the Suricata-aligned profile has only 10 numeric
  and 3 categorical features, and the S3 baseline report shows the same trade, with
  logistic regression at 0.560 precision. It is a property of the feature subset and it
  should be stated in the report rather than hidden.
- **The RL environment is a simulator, not measured lab data.** The attack priors and
  the alert mix are parameters I chose and declared. They are plausible, not empirical.
  Fitting them from real Suricata logs would be the obvious next step.
- **Rare states have untrustworthy actions.** The `expensive` cost states are visited
  between 17 and 103 times out of 160,000 training steps, and some of their learned
  actions are odd, for example `low/medium/expensive` escalates where the rule ignores.
  Visit counts are exported per state so a reader can see which rows to distrust.
- **The adversarial transfer result is the easy case**, as noted above.
- **The models in `adversarial_art.py` are rebuilt from the D7 handover test set**,
  split 50/20/30, not loaded from Soufiane's shipped artifacts, which are gitignored
  because the Random Forest alone is 227 MB. The numbers here are therefore not
  directly comparable with the S3 and S4 metrics, and the report says so. Running
  `blue/data/preprocess.py` first makes the script use the real processed dataset
  instead, automatically.
- **E1 to E4 belong to the Red Team** and are still not done, so the defense has never
  been tested against a human adversary, only against ART. R3 asks for a documented
  improvement loop, Red attacks, Blue measures and fixes, Red retries. That loop cannot
  close until the Red side exists.
