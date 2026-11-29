# Lab traces (handover R1: Red to Blue)

## Produce them

```bash
docker compose up -d
python lab/run_scenario.py normal --runs 10
python lab/run_scenario.py sc1 sc2 --runs 3
```

Each execution adds new runs. Do not generate other lab traffic while it is running.

## Files (in `data/traces/`, not committed)

| File | Content |
|---|---|
| `<run_id>.jsonl` | Suricata events of one run, one JSON object per line |
| `labelled.jsonl` | All runs together, each event with `label` (0 normal, 1 attack) and `run_id` |
| `manifest.csv` | One line per run: label, seed, start, end, attacker address, event and alert counts, exit code |

Labels: `normal`, `reconnaissance`, `failed_logins`. The label applies to the whole run.

Evaluate the detection models on the lab traffic:

```bash
python blue/detection/evaluate_unseen.py --eve-path data/traces/labelled.jsonl
```

## Rules for Blue

- **Split by run, never by event.** Events of one run must not appear in both training and test data (B5).
- **Keep some runs unseen** for the final evaluation (R2).
- **Do not use as features:** `alert` events (they come from our own rules), IP addresses, timestamps,
  `flow_id`, run IDs or seeds.
- A normal run contains failed logins on purpose. A single HTTP 401 does not mean attack.
- A few runs per class are a first sample, too few to train and evaluate a model on lab data alone.
  Ask Red for more, or use them mainly for testing next to the public dataset.
