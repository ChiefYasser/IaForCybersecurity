# Section 9: the demonstration, and how to run it

Section 9 defines a five-step demonstration. This is how to run it, what each step
actually proves, and what it does not prove.

Step 1 allows either path:

> « Un evenement controle est produit dans le laboratoire, **ou une trace autorisee est
> rejouee**. »

This repository takes the **replay** path, because the laboratory path needs Docker.

---

## The problem this document exists to fix

The demonstration did not reproduce from a clean clone, for two reasons found while
checking the project against the brief:

1. **`data/` is gitignored in its entirety.** None of the demo logs were in the
   repository, so a fresh clone had no trace at all and the dashboard opened empty.
2. **The local eve.json fixture was not usable as a trace.** Its flow records carried
   only `timestamp`, `event_type`, `src_ip`, `dest_ip` and `dest_port`. None of the
   packet, byte or duration fields the detector reads were present, so every flow fell
   back to identical default values. Running the detector on it scored 170 flows with
   **identical probabilities on all four models** and found zero attacks. A
   demonstration built on that would have been a demonstration of nothing.

Both are fixed. A small demo trace built from real UNSW-NB15 rows is committed at
`blue/data/demo_trace/`, and the dashboard falls back to it automatically.

## Run it

```bash
# Steps 1 and 2: replay an authorised trace as Suricata-shaped flow records.
# Already committed at blue/data/demo_trace/eve.json; regenerate or resize with:
python blue/data/replay_to_eve.py --rows 400 --out data/logs/eve.json

# Step 3: the AI detector scores every flow.
python blue/detection/predict_alerts.py \
    --eve-path blue/data/demo_trace/eve.json \
    --out-jsonl blue/data/demo_trace/ai_alerts.jsonl

# Step 4: SOAR selects a playbook and simulates a response, with an audit record.
python blue/soar/playbooks.py \
    --alerts-path blue/data/demo_trace/ai_alerts.jsonl \
    --audit-path  blue/data/demo_trace/soar_audit.jsonl
# (add --auto-decision approve for a scripted run; the default prompts a human)

# Step 3 again, and step 5: the dashboard. No environment variables needed.
streamlit run dashboard/app.py

# Step 5: adversarial variant, degradation, defense, comparison.
python blue/soar/adversarial_art.py
```

## What each step produces

| Step | What runs | Evidence |
|---|---|---|
| 1. Controlled event or authorised replay | `blue/data/replay_to_eve.py` | 200 flow records, 70 attack and 130 normal, ground truth from the dataset |
| 2. Collector records events with timestamps and usable features | the replay writes Suricata-shaped records | `dur`, `spkts`, `dpkts`, `sbytes`, `dbytes`, `proto`, `service`, `state` all present |
| 3. AI detector classifies, dashboard displays | `predict_alerts.py`, `dashboard/app.py` | 100 of 200 flagged; the dashboard opens on the committed trace with no configuration |
| 4. SOAR playbook selected, action simulated and logged | `playbooks.py` | 100 audit records carrying event, prediction, justification, human decision and simulated result (D5), each with the four D4 action types |
| 5. Adversarial variant, degradation, defense, comparison | `adversarial_art.py` | recall 0.958 clean, 99.6% FNR under attack, 3.9% after the defense |

## Measured quality of the demonstration run

On a 400-row replay, scoring the detector's `is_attack` flag against the dataset's own
labels:

| | |
|---|---|
| True positives | 135 |
| False positives | 68 |
| True negatives | 192 |
| False negatives | 5 |
| **Recall** | **0.964** |
| **Precision** | **0.665** |
| **F1** | **0.787** |
| **False positive rate** | **0.262** |

This is the documented operating point behaving as documented: the ensemble is tuned to
miss very few attacks and pays for it with roughly one false alarm in four benign flows.
`docs/cost-of-errors.md` explains why that trade is the right one here, and the
dashboard shows three operating points rather than hiding the choice.

## What is real in the replay, and what is not

**Real.** Every field the model reads: `dur`, `spkts`, `dpkts`, `sbytes`, `dbytes`,
`proto`, `service`, `state`. They are copied from UNSW-NB15 rows, and the ground truth
used in the table above is the dataset's own label.

**Not real.** The addressing and the clock. UNSW-NB15 ships no IP addresses or
wall-clock timestamps, so each flow is given an address from the RFC 5737 documentation
ranges (`192.0.2.0/24`, `198.51.100.0/24`) and a regular three-second cadence. These are
cosmetic. **They are not model inputs**, and no claim is made about them.

Every record is tagged `"replay": true` with `replay_source`, `replay_ground_truth` and
`replay_attack_category`, so a reader of the log cannot mistake it for a live capture.

## What this demonstration does not show

- **It is not live laboratory traffic.** It is a replay of a public dataset, which the
  brief permits, but it does not exercise Suricata, the sensor configuration, or the
  collection path. Those run in the Docker lab, which did not run in this environment.
- **It contains no Suricata signature alerts**, because UNSW-NB15 rows are flow records
  and carry no rule hits. The dashboard says so in place of showing an empty table. The
  rule-based and AI-based halves of D1 are therefore not both exercised by this trace.
- **The detector scores flows it was trained on the distribution of.** The replay draws
  from the UNSW test split, so this measures the pipeline working end to end, not
  generalisation to new traffic. The cross-capture problem is unsolved and documented in
  Experiment 8.
- **R2 is still open.** Evaluating on Red scenarios not used for training needs a
  labelled lab capture with known attack windows, which does not exist yet.
