# Handover: Blue Team contribution, Mohamed Abdellah Lagrini

One page to read before the presentation, and the honest state of the branch.

Branch: `blue-optimization`. Everything below is reproducible from the repository.
The shared `README.md` is deliberately untouched; my notes live in this folder.

---

## 1. What is finished and verified

| Area | State | Evidence |
|---|---|---|
| Q-learning triage, section 7.6 | done | `b3_rl_triage.json`, 29 tests |
| ART adversarial evaluation and defense, E1 to E6 | done | `e6_art_adversarial.json` |
| Derived-feature coherence, E3 | **fixed this session** | 0% violation on all three identities |
| Cross-family robustness, measured across seeds | **corrected this session** | `e9_cross_family_stability.json` |
| Four simulated SOAR actions, D4 | done | `tests/test_playbooks.py` |
| RL policy in the dashboard, section 8 bonus | done | advisory panel |
| SHAP explainability, section 8 bonus | done | `shap_report.json`, 8 figures, 4 dashboard tabs |
| Audit and repair of the Blue pipeline | done | section 5 of the contribution document |
| Optimisation of the four required detectors, C4 | done | `c4_model_optimization.json` |
| Requirement traceability | done | [`requirement-traceability.md`](requirement-traceability.md) |
| Test suite | **168 passing** | `pytest tests/ -q`, about 17 seconds |

All four mandatory algorithms are intact: logistic regression, random forest, isolation
forest and the Keras MLP. None was removed or swapped because of weak early results.

---

## 2. The two things that changed late, and why they matter

Both are corrections to my own work. They are listed first because a reader who only
remembers the old numbers would quote figures that are no longer true.

### E3, derived-feature coherence: a defect the Red Team found

Yassir measured that my ART examples broke `smean = sbytes/spkts` in **100% of rows**.
I reproduced it rather than taking it on trust, and he was right. Three features are
exact functions of others (`smean`, `dmean`, `rate`, all at 100% agreement on the raw
file), and my attack moved them independently, producing flows no sensor could record.

Fixed by re-deriving those three columns in real units after every attack, on the
black-box path as well as the gradient ones. A first attempt failed in an instructive
way: it clipped features to their training range *after* repairing, which undid the
repair and still left 97.8% of rows incoherent. A derived column cannot be clipped on
its own, so the working version clamps the ratio and back-solves the byte count.

**Measured after the fix: 0% violation on all three identities, 0 values out of range,
on both attack paths.** Critically, the attack still reaches **99.6% FNR** against the
undefended model, so the defense was not merely rejecting impossible flows and the E5
result survives rather than being invalidated.

### The cross-family claim was overstated, and is now measured properly

My strongest negative finding was that adversarial training makes the model *more*
evadable by a decision-based attack. It was based on one HopSkipJump run and published
as "100% evaded, 38 of 38" against "48.7%".

That was not sound: ART exposes no seed for HopSkipJump's randomness, and two
consecutive runs disagreed about which model was worse. Rebuilt as a paired experiment
across five seeds on identical rows:

| | Baseline evaded | Defended evaded |
|---|---|---|
| Range over 5 seeds | 67.8% to 76.3% | 89.7% to 94.8% |

Mean recall difference **-0.177, stdev 0.053, negative in 5 of 5**. The direction holds,
so the conclusion stands and is better established than before. **Do not quote the
"100%" figure.** Quote the range.

---

## 3. What is not done

Nothing here is hidden in a footnote. These are real gaps.

1. **The section 9 demonstration runs from a clean clone, but as a replay.** Two real
   defects were found and fixed while verifying it: `data/` is gitignored so a clone had
   no trace at all, and the local eve.json fixture carried none of the fields the
   detector reads, so every flow produced identical scores and zero detections. What is
   still missing is a run against live laboratory traffic, which needs Docker.
2. **S5 / R2, the unseen-trace evaluation, has no valid run.** The invalid-labelling bug
   is fixed and the tooling accepts `--attack-windows`, but producing a real result needs
   a labelled capture that does not exist yet.
3. **Cross-capture threshold transfer is unsolved.** Five strategies were tested. The
   best, isotonic regression, still misses a requested 10% false positive rate by 11.6
   points on the random forest. My own hypothesis was the worst of the five. Anything
   deployed on new traffic must have its threshold re-fitted on labelled data from that
   traffic.
4. **Report, slides, video and the full contribution sheet are team deliverables.** I
   have not written them, and I will not invent my teammates' contributions.
5. **The §9 demonstration runs end to end, but as a replay rather than live lab
   traffic.** Suricata and the collection path are not exercised, and the replay carries
   no signature alerts. See [`demo-scenario.md`](demo-scenario.md).

---

## 4. Negative results, kept on purpose

These cost real time and none of them improved anything. They are in the repository
because an experiment that fails to beat the baseline is evidence the baseline is sound,
and deleting them would make the kept results look luckier than they are.

| Idea | Outcome |
|---|---|
| Stacked ensemble over the four detectors | **loses** to the random forest alone, F1 0.772 against 0.774 |
| A specialist model for INT flows | ROC-AUC difference 0.0003 |
| Reply-ratio features | made INT detection worse |
| Dropping the redundant collinear features | hurt every model |
| Four alternative duplicate policies | PR-AUC identical to four decimals |
| Rate-quantile thresholding, my own idea | consistently the worst of five strategies |
| Multi-norm adversarial training as a cross-family fix | improved in-family, changed cross-family not at all |

---

## 5. Judgement calls a reader should be able to challenge

- **229 fingerprints carry contradictory labels** (940 rows, 0.54%, all in state `INT`).
  They are **preserved, never deleted.** A deterministic model cannot answer one input
  two ways, so this is an irreducible error floor near 0.18%. Deleting them would have
  flattered every metric in these documents.
- **The official test file is no longer an untouched benchmark.** It was examined
  repeatedly during optimisation, so later experiments are run group-disjoint on the
  training file and labelled as development measurements, not clean test results.
- **`sload` and `dload` are not repaired** by the coherence fix. They agree with
  `bytes*8/dur` only 2.7% and 49.8% of the time, so they are not deterministic functions
  of those columns and a formula would have been guesswork.
- **The isolation forest is a ranking aid, not a classifier.** At the same 0.376 base
  rate it reaches Prec@1000 0.953 (lift 2.54) as a ranker and F1 0.539 as a classifier.
  C3 forbids presenting an anomaly score as proof of attack, and the warning is embedded
  in the generated artefact next to the numbers, not only in prose.
- **All response actions remain simulated.** A test greps the source for `subprocess`,
  `socket` and `iptables` so this cannot regress quietly.

---

## 6. How to reproduce

```bash
pytest tests/ -q                                   # 168 tests, ~17s

python blue/soar/rl_triage.py                      # section 7.6, ~20s
python blue/soar/adversarial_art.py                # E1-E6 white box
python blue/soar/adversarial_art.py --black-box    # adds HopSkipJump, slow
python blue/soar/experiment_cross_family.py        # the 5-seed comparison
python blue/detection/explain_shap.py              # SHAP artefacts and figures

streamlit run dashboard/app.py                     # dashboard, incl. Explainable AI
```

The RL and ART experiments fall back to the committed D7 handover test set, so they run
from a clean clone with no dataset download. ART needs `adversarial-robustness-toolbox`.

---

## 7. Where to read more

| Document | Contents |
|---|---|
| [Setup and reproducibility](setup-and-reproducibility.md) | the setup sequence, and exactly how far results reproduce |
| [Demonstration](demo-scenario.md) | the section 9 scenario, run with `python demo.py` |
| [Contribution](contribution-abdellah.md) | the full account, with every experiment and its numbers |
| [Requirement traceability](requirement-traceability.md) | every requirement ID, its evidence and honest status |
| [Cost of errors](cost-of-errors.md) | C1, why a false negative costs more than a false positive here |
| [Data dictionary](../blue/data/data-dictionary.md) | B1 and B2 |
