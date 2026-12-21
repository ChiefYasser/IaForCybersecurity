# Getting started

## Everyone (day 1)

1. Install Git, Python 3.12 and Docker Desktop. Keep about 10 GB of disk free.
2. Start Docker Desktop, then clone the repository and start the lab:

```bash
git clone https://github.com/ChiefYasser/IaForCybersecurity.git
cd IaForCybersecurity
docker compose up -d --build
docker compose exec attacker sh /scenarios/smoke_test.sh
```

3. Open http://127.0.0.1:8501. You should see events and alerts.
4. Create the Python environment (large download because of TensorFlow and PyTorch):

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

5. Read and complete [scope.md](scope.md) together (task T1).

Stop the lab with `docker compose down`. If the target container is recreated or restarted, run
`docker compose up -d --force-recreate sensor` so the sensor attaches to it again.

To run the scenarios and record labelled traces, see [traces.md](traces.md).

## First task per member

| Member | Start with | Where | Done when |
|---|---|---|---|
| Yassir | Y1 lab, then Y2 scenarios | `lab/`, `docs/scenarios/` | Smoke test passes; two scenario sheets are approved |
| Yazid | Red pair, with Yassir | `lab/`, `red/` | Scenarios and adversarial work split within the Red pair |
| Soufianne | S1 dataset and dictionary | `data/raw/`, [data-dictionary.md](../blue/data/data-dictionary.md) | Dataset chosen, variables and classes documented |
| Abdullah | B1 sensor (from day 2) | `lab/sensor/`, `data/logs/eve.json` | Lab events are collected and the rules are understood |

## Folders

| Folder | Content | Owner |
|---|---|---|
| `lab/attacker/` | Attacker container and scenarios | Yassir, Yazid |
| `lab/sensor/` | Suricata rules | Abdullah |
| `red/` | AI assistant and adversarial work | Yassir, Yazid |
| `blue/data/`, `blue/detection/` | Pipeline and models | Soufianne |
| `blue/soar/`, `dashboard/` | Playbooks and dashboard | Abdullah |
| `data/` | Datasets and logs, never committed | Everyone |

## Team habits

- One branch per task (for example `y2-scenarios`), then a pull request.
- Add a line to [journal.md](journal.md) at the end of each working day.
- No secrets, real credentials or personal data in the repository.
