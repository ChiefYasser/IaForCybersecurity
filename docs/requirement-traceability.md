# Requirement traceability matrix

Every requirement identifier from the professor's `Projet-AI.docx`, where it is
implemented, what validates it, and its honest status.

**Rule applied: nothing is marked COMPLETE without evidence that was actually run.**
Where a requirement belongs to a teammate, that is stated rather than claimed.

Status values: **COMPLETE** (implemented and validated) · **PARTIAL** (implemented, gap
stated) · **MISSING** (not done) · **NOT MINE** (another student's scope)

---

## Module A, Red Team assisted by AI

| ID | Requirement | Implementation | Validation | Status |
|---|---|---|---|---|
| A1 | Two authorised scenarios | `docs/scenarios/SC1-reconnaissance.md`, `SC2-failed-logins.md`, `lab/attacker/scenarios/` | scenario sheets committed by Yassir | NOT MINE, done |
| A2 | AI assistant classifying or prioritising observations | `red/assistant/assistant.py`, TF-IDF + Logistic Regression | `red/assistant/reports/assistant.json` | NOT MINE, done |
| A3 | Record hypothesis, context, evidence, limits per scenario | `docs/scenarios/*.md` against `TEMPLATE.md` | sheets committed | NOT MINE, done |
| A4 | Compare AI against a simple rule | `red/assistant/reports/assistant.md` | report committed | NOT MINE, done |

---

## Cooperation rules between the two pairs

| ID | Requirement | Implementation | Validation | Status |
|---|---|---|---|---|
| R1 | Red gives Blue documented scenarios and traces by end of week 2 | `docs/scenarios/SC1`, `SC2`, `lab/run_scenario.py` | scenario sheets and traces committed | NOT MINE, done |
| R2 | Blue evaluates on Red scenarios **not** used for training | `blue/detection/evaluate_unseen.py`, `--attack-windows` | the tool now runs end to end and produces a valid report (RF F1 0.831, AUC 0.967 on the replay), but the replay is the **same distribution** the models trained on, so this is a pipeline check and **not** R2. R2 still needs a labelled Red capture | **MISSING** |
| R3 | At least one documented improvement loop: Red attacks, Blue measures and corrects, Red retries | [`docs/r3-improvement-loop.md`](r3-improvement-loop.md) | **closed and verified by Red's own instrument**: the inconsistent-packet-size rate on Blue's ART examples went from **100.0% to 0.0%** | **COMPLETE** |
| R4 | Each student can explain the other pair's work | not a repository artefact | for the soutenance | n/a |
| R5 | Work split within each pair, traced in the contribution sheet | `docs/contribution-abdellah.md` | covers one student; the team sheet is still missing | **PARTIAL** |

---

## Freedom and initiative rules

| ID | Requirement | Implementation | Status |
|---|---|---|---|
| L1 | Going beyond the minimum is encouraged | SHAP interpretability, stacking, group-aware evaluation, calibration transfer, 9 experiments | **COMPLETE** |
| L2 | Keep an experiment journal including abandoned paths and failures | `docs/journal.md` | every negative result recorded, including corrections to my own earlier claims | **COMPLETE** |
| L3 | Cite sources consulted and say what was reused or adapted | [`docs/references.md`](references.md) | papers, libraries with versions, what was adapted, and what was deliberately not used | **COMPLETE** |

---

## Module B, data collection, preparation and quality

| ID | Requirement | Implementation | Validation | Status |
|---|---|---|---|---|
| B1 | Use a cybersecurity dataset, lab logs if possible | UNSW-NB15 via `blue/data/download_dataset.py`; lab traces via `lab/run_scenario.py` | 175,341 + 82,332 rows downloaded and processed | **COMPLETE** |
| B2 | Data dictionary, classes, sources | `blue/data/data-dictionary.md` (100 lines, incl. Suricata field mapping) | link repointed from the blank stub; `c4_dataset_quality_audit.json` | **COMPLETE** |
| B3 | Missing values, duplicates, categories, normalisation, imbalance | `blue/data/preprocess.py` | 0 missing, 0 infinities confirmed; imbalance via `class_weight`; removal traced by class/state/category | **COMPLETE** |
| B4 | Train/val/test split, transforms fitted on training only | `preprocess.py` splits then fits | audit confirms scaler, encoder and medians all post-split; imputation defect found and fixed | **COMPLETE** |
| B5 | Avoid leakage: duplicates, identifiers, label-derived | `preprocess.py` + `blue/data/preprocess_grouped.py` | **2,030 cross-partition duplicates removed**; `id` dropped; group-aware splitting verified programmatically | **COMPLETE** |

---

## Module C, intelligent detection

| ID | Requirement | Implementation | Validation | Status |
|---|---|---|---|---|
| C, supervised | Logistic Regression + Random Forest | `blue/detection/train_baselines.py` | `s3_baselines_metrics.json`, retuned in `c4_model_optimization.json` | **COMPLETE** |
| C, unsupervised | K-Means **or** Isolation Forest | `blue/detection/train_deep_anomaly.py` | `s4_deep_anomaly_metrics.json`; `max_samples` auto (256) to 32768 raised **PR-AUC 0.4725 to 0.6214** and ROC-AUC 0.582 to 0.639 (`c4_model_optimization.json`) | **COMPLETE** |
| C, neural | Simple MLP with TensorFlow or PyTorch | `train_deep_anomaly.py`, Keras 256-128-64 | tuned dropout; F1 0.736 → 0.754, FPR 0.430 → 0.368 | **COMPLETE** |
| C1 | Explain the cost of false negatives and false positives | `docs/cost-of-errors.md` | written from the RL reward table so both agree | **COMPLETE** |
| C2 | Do not rely on accuracy alone | every report | precision, recall, F1, FPR, ROC-AUC, PR-AUC, recall at fixed FPR, row- and fingerprint-weighted | **COMPLETE** |
| C3 | Never present an anomaly score as proof of attack | ensemble keeps `is_anomaly` separate; SHAP labels the IF output as an anomaly score | **measured** at one base rate (0.376): classification F1 0.539 against ranking Prec@1000 0.953, lift 2.54 | **COMPLETE** |
| C4 | Optional: other algorithms, compared | `train_stacking.py`, `optimize_models.py`, `experiment_features.py`, `experiment_duplicate_policy.py` | stacking **loses** to RF alone (F1 0.772 vs 0.774), reported as a negative result | **COMPLETE** |

---

## Module D, SOAR

| ID | Requirement | Implementation | Validation | Status |
|---|---|---|---|---|
| D1 | Receive detection alerts | `blue/soar/playbooks.py` reads `ai_alerts.jsonl` | end-to-end run produces audit records | **COMPLETE** |
| D2 | Documented priority per alert | `prioritize_alert`, P1/P2/P3 | `tests/test_playbooks.py` asserts every branch | **COMPLETE** |
| D3 | At least two playbooks | `playbook_1_simulate_isolate_source`, `playbook_2_simulate_throttle_target` | tested both | **COMPLETE** |
| D4 | Simulated actions: ticket, analysis, mock block, escalation | `build_simulated_actions`, all four types | tested, incl. the human-in-the-loop gate | **COMPLETE** |
| D5 | Timestamped log: event, prediction, justification, human decision, result | `soar_audit.jsonl` | schema asserted in tests | **COMPLETE** |

---

## Module E, adversarial AI and robustness

| ID | Requirement | Implementation | Validation | Status |
|---|---|---|---|---|
| E1 | Select a model, define a realistic threat | `blue/soar/adversarial_art.py`, targeted evasion towards benign on attack rows only | documented in the report | **COMPLETE** |
| E2 | Perturbed examples on a local test set | ART FGSM, PGD, DeepFool, HopSkipJump | no action on any real system | **COMPLETE** |
| E3 | Preserve domain constraints | ART feature mask freezes 154 one-hot columns; per-feature clipping; `enforce_feature_coherence` re-derives smean, dmean and rate | **0 categorical modified, 0 out of range, 0% coherence violation**, confirmed independently by Red's re-run (100.0% to 0.0%, see [R3](r3-improvement-loop.md)) | **COMPLETE** |
| E4 | Compare before and after: recall, FNR, F1 | before/after plus an eps sweep | recall 0.958 → 0.004 under attack, 0.923 after defense | **COMPLETE** |
| E5 | Implement at least one defense, measure it | adversarial training on PGD + DeepFool, plus input validation and repair | FNR 99.7% → 9.9% in family | **COMPLETE** |
| E6 | Use ART or CleverHans where supported | ART throughout `adversarial_art.py` | `defense.py` used Gaussian noise and never imported ART; this closes E6 | **COMPLETE** |

**E3 was PARTIAL and is now fixed.** Yassir's evasion report measured that my ART PGD
examples broke `smean = sbytes/spkts` in **100% of rows**, which I verified
independently. That was a fair criticism: I had enforced value ranges and categorical
consistency but not coherence between derived features, which is what "coherence des
caracteristiques" asks for.

What the fix does. Three of the ten numeric features are exact functions of the others,
measured at 100% agreement on the raw training file:

    smean = sbytes / spkts        dmean = dbytes / dpkts        rate = (spkts + dpkts - 1) / dur

`enforce_feature_coherence` inverts each adversarial row to real units with the same
fitted scaler the models use, re-derives those three columns, and re-scales. `sload` and
`dload` are deliberately **not** repaired: Experiment 6 measured them at 2.7% and 49.8%
agreement with `sbytes*8/dur` and `dbytes*8/dur`, so they are not deterministic functions
of these columns and inventing a formula would be guesswork.

One subtlety cost a second iteration. The first version clipped every feature to its
training range *after* repairing, which silently undid the repair and still left **97.8%**
of rows incoherent. Because `(sbytes, spkts, smean)` has only two degrees of freedom, a
derived column can never be clipped on its own. The working version clamps the *ratio* to
its training range and back-solves the byte count, so the range constraint and the
coherence constraint hold together. Measured after the fix: **0% violation on all three,
0 values out of range.**

**The result that matters for E5.** I expected coherence to weaken the attack and deflate
the defense numbers. It did not: the attack still reaches **99.6% FNR** on the undefended
model with coherence enforced. So the defense was *not* merely learning to spot physically
impossible flows, and the earlier E5 result stands rather than being invalidated. Clean
recall 0.958, adversarial FNR 0.996 before the defense and 0.039 after.

Seven tests in `tests/test_adversarial_art.py::TestFeatureCoherence` pin this, including
one asserting that a scaler fitted on different columns is rejected rather than used to
invert rows into nonsense.

---

## Section 7.6, reinforcement learning

| Requirement | Implementation | Validation | Status |
|---|---|---|---|
| Simulated environment, ignore/analyse/escalate | `blue/soar/rl_triage.py` | runs in ~20s | **COMPLETE** |
| Discrete states: gravité, confiance, coût | 27 states; confidence = ensemble agreement | `b3_rl_priors.json`, measured from the real detectors | **COMPLETE** |
| Rewards and a reference policy | reward table; P1/P2/P3 rule as reference | agent 1.8% missed attacks vs rule 15.2% | **COMPLETE** |
| Tabular method | Q-learning, 27x3 table | 29 tests | **COMPLETE** |
| No action on real infrastructure | advisory only | a test greps the source for `subprocess`, `socket`, `iptables` | **COMPLETE** |

---

## Section 7.7, TensorFlow and PyTorch

| Requirement | Implementation | Status |
|---|---|---|
| Main MLP, Blue Team | Keras 256-128-64, `train_deep_anomaly.py` | **COMPLETE** |
| Mini-example, second framework, Red Team | `red/mini_pytorch/mlp.py`, PyTorch 64-32-1 | NOT MINE, done |

---

## Section 8, mandatory baseline and bonuses

| Item | Status | Evidence |
|---|---|---|
| Two documented offensive scenarios | NOT MINE, done | `docs/scenarios/` |
| Reproducible preparation pipeline | **COMPLETE** | `preprocess.py` + `s2_data_quality.json` |
| Logistic Regression + Random Forest | **COMPLETE** | `s3_baselines_metrics.json` |
| K-Means or Isolation Forest | **COMPLETE** | `s4_deep_anomaly_metrics.json` |
| One MLP | **COMPLETE** | same |
| Two simulated SOAR playbooks | **COMPLETE** | `playbooks.py` |
| One adversarial experiment and one defense | **COMPLETE** | `e6_art_adversarial.json` |
| Dashboard, logs, end-to-end demo | **COMPLETE** | runs from a clean clone via the committed replay trace; live lab capture still needs Docker |
| *Bonus*: SHAP interpretability | **COMPLETE** | `explain_shap.py`, 8 figures, dashboard section |
| *Bonus*: RL agent in the decision simulator | **COMPLETE** | advisory panel in the dashboard |
| *Bonus*: near real-time collection | NOT MINE | `lab/run_scenario.py` |

---

## Section 9, demonstration scenario

Runnable from a clean clone. See [`demo-scenario.md`](demo-scenario.md).

| Step | Status | Evidence |
|---|---|---|
| 1. Controlled event produced in the lab, **or an authorised trace replayed** | **COMPLETE** via replay | `blue/data/replay_to_eve.py`, 200 real UNSW-NB15 rows rendered as Suricata flow records |
| 2. Collector records events with timestamps and usable features | **COMPLETE** | all predictor fields present and verified |
| 3. AI detector classifies, dashboard shows it | **COMPLETE** | 100 of 200 flagged; dashboard opens on the committed trace with no configuration |
| 4. SOAR playbook selected, action simulated and logged | **COMPLETE** | 100 audit records, full D5 schema, all four D4 action types |
| 5. Adversarial variant, degradation, defense, comparison | **COMPLETE** | `adversarial_art.py` |

Measured on a 400-row replay against the dataset's own labels: recall **0.964**,
precision 0.665, F1 0.787, FPR 0.262. That is the documented operating point behaving as
documented.

**Two defects were found and fixed while verifying this.** `data/` is gitignored in its
entirety, so a clean clone had no trace at all; and the local eve.json fixture carried
none of the packet, byte or duration fields the detector reads, so every flow produced
**identical model scores** and zero detections. Both are recorded in `demo-scenario.md`.

**What it does not show**: it is a replay, not live lab traffic, so Suricata and the
collection path are not exercised; and the trace carries no signature alerts, so the
rule-based half of D1 is not exercised by it.

---

## Section 12, deliverables

| Deliverable | Status | Location |
|---|---|---|
| Code repository with README, requirements, run instructions | **COMPLETE** | repo root; versions pinned and the setup sequence written up in [`setup-and-reproducibility.md`](setup-and-reproducibility.md) after a clean-clone rebuild found both gaps |
| Technical report, 15–25 pages | **MISSING** | team deliverable, not written |
| Presentation, 10–15 slides | **MISSING** | team deliverable |
| Demonstration, 5–8 minutes | **PARTIAL** | the scenario runs end to end ([`demo-scenario.md`](demo-scenario.md)); the recording is not made |
| Contribution sheet for all students | **PARTIAL** | `docs/contribution-abdellah.md` covers one student; I will not invent the others' |
| Comparative tables | **COMPLETE** | `c4_*.json` reports |

---

## Honest summary of what is not done

1. **Demonstration workflow needs Docker**, which is not running here.
2. **S5 / R2 unseen-trace evaluation**: the labelling bug is fixed and the tooling accepts `--attack-windows`, but no valid run exists.
3. **Report, slides, video, full contribution sheet**: team deliverables. I will not fabricate teammates' contributions.
4. **Cross-capture threshold transfer is unsolved.** Five strategies tested; none reliably delivers a requested FPR on a different capture.
