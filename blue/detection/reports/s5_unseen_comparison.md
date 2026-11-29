# S5 unseen trace evaluation: WITHDRAWN, do not cite these numbers

**Status: invalid. This evaluation measured nothing and must be re-run.**

## Why it was withdrawn

The run labelled its ground truth from the Suricata `eve.json` trace with no attacker
address supplied. With `--attack-ips` empty, the old `infer_ground_truth()` fell back to
treating every Suricata `alert` **and `anomaly`** event as a confirmed attack. Suricata
`anomaly` events are protocol decoder notices, not attacks.

The result was a trace labelled **2016 attack against 2 normal** out of 2018 flows.

On a split that degenerate, every metric below is an artefact:

| Model | Precision | Recall | F1 | ROC-AUC | FPR | What it really shows |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| logistic_regression | 1.0000 | 0.0005 | 0.0010 | 0.0035 | 0.0000 | AUC below 0.5, the signature of inverted labels |
| random_forest | 0.3333 | 0.0005 | 0.0010 | 0.0005 | 1.0000 | same |
| isolation_forest | 0.9990 | 1.0000 | 0.9995 | 0.9995 | 1.0000 | `tp=2016, fp=2, tn=0, fn=0`: it answered "attack" for all 2018 rows |
| keras_mlp | 0.6000 | 0.0015 | 0.0030 | 0.0000 | 1.0000 | same as the others |

The Isolation Forest line is the important one. An F1 of 0.9995 looked like the best
result in the project, but the model is the trivial always-positive classifier, and its
own false positive rate of 1.0000 in the same row proves it. Reporting it as evidence of
detection is exactly what requirement C3 forbids: *"Ne jamais presenter un cluster ou un
score d'anomalie comme une preuve d'attaque a lui seul."*

## What was changed so this cannot happen again

1. `infer_ground_truth()` no longer treats `alert` or `anomaly` events as labels.
2. Labels must come from something the Red Team recorded: `--attack-ips` with the
   attacker container address, or `--attack-windows` with the start and end of each
   approved scenario from the scenario sheet.
3. `check_label_balance()` refuses to write a report when either class falls below
   5 percent or 20 rows, and names the actual counts in the error.

## How to produce a valid replacement

```bash
# labelled by attacker address
python blue/detection/evaluate_unseen.py --attack-ips 172.18.0.2

# or labelled by approved scenario window
python blue/detection/evaluate_unseen.py \
  --attack-windows 2026-11-29T10:00:00+0000/2026-11-29T10:12:00+0000
```

This needs a lab trace with known attack periods, which depends on the Red Team
scenarios (requirement R1). Until that exists, requirement R2, evaluating the detectors
on Red scenarios not used for training, is **not satisfied**.
