# Red Team work (Yassir)

| Task | What | Where | Results |
|---|---|---|---|
| Y2 | Scenarios and labelled traces | `lab/`, [scenario sheets](../docs/scenarios/) | [traces.md](../docs/traces.md) |
| Y3 | AI assistant ranking observations (A2, A4) | `assistant/` | [assistant.md](assistant/reports/assistant.md) |
| Y4 | PyTorch mini-example | `mini_pytorch/` | [result.json](mini_pytorch/result.json) |
| Y5, Y6 | Adversarial samples and degradation (E1 to E4) | `adversarial/` | [evasion.md](adversarial/reports/evasion.md) |
| Y7 | Retry against the defenses | same script | defended rows of [evasion.md](adversarial/reports/evasion.md) |

## Reproduce

From the repository root, with the lab running and `pip install -r requirements.txt` done:

```bash
python blue/data/download_dataset.py
python blue/data/preprocess.py
python blue/detection/train_baselines.py
python blue/detection/train_deep_anomaly.py
python blue/soar/defense.py
python red/mini_pytorch/mlp.py
python red/adversarial/evasion.py
docker compose exec -T attacker python /scenarios/collect_observations.py > data/observations.jsonl
python red/assistant/assistant.py
```

The training scripts overwrite Blue's reports. Discard those changes unless Blue wants them:
`git checkout -- blue/detection/reports`.

## Limits to state in the report

**Assistant (Y3)**
- 78 observations from one application, 22 positive. The gain over the best rule is small (F1 0.61 against 0.54).
- Labels are a person's judgment and must be reviewed by the author (`assistant/labels.csv`).
- Leave-one-out lets similar pages (for example two files in `/ftp`) appear in training and test, which flatters the model.

**Evasion (Y5 to Y7)**
- Offline on UNSW-NB15 rows. It is not verified that a changed connection would still carry a working attack.
- The server's replies are held fixed, and one random sample of 1,000 attack rows (seed 7) is used.
- The attacker only needs verdicts, but up to 149 queries per row.
- The ART-hardened logistic regression resisted these changes, but it also flags about half of benign rows.
- ART PGD examples change derived features independently, so their packet sizes no longer match bytes and packets.
