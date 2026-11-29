# AI for Cybersecurity: Red Team vs Blue Team

A two-week school project on using AI in cybersecurity. In an isolated Docker lab, we build a chain that goes **test → detect → respond → resist**.

Full specification: [Cahier des charges (PDF)](Cahier_des_Charges.pdf)

## Quick start

```bash
docker compose up -d --build
docker compose exec attacker sh /scenarios/smoke_test.sh
```

Then open http://127.0.0.1:8501. Full instructions: [Getting started](docs/getting-started.md).

The Blue Team analysis runs outside Docker:

```bash
pip install -r requirements.txt
python blue/data/download_dataset.py     # UNSW-NB15 into data/raw/
python blue/data/preprocess.py           # splits + data quality report
python blue/detection/train_baselines.py # Logistic Regression + Random Forest
python blue/soar/rl_triage.py            # Q-learning triage experiment
python blue/soar/adversarial_art.py      # ART attack + defense
pytest tests/ -q                         # 127 tests
```

`rl_triage.py` and `adversarial_art.py` run from a clean clone without the dataset.

## Team

| Member | Team | Area |
|---|---|---|
| Yassir Nmar | Red | Lab, offensive scenarios, AI assistant, adversarial attack |
| Soufianne Baanou | Blue | Data and AI detection |
| Abdullah Lagrini | Blue | Sensor, SOAR, dashboard, defense |

## Tasks

### Yassir Nmar (Red Team)

| Done | ID | Task | Days |
|---|---|---|---|
| ☐ | Y1 | Docker lab: attacker, target, network | D1 to D2 |
| ☐ | Y2 | 2 scenarios, sheets, traces (A1, A3) | D3 to D4 |
| ☐ | Y3 | AI assistant vs simple rule (A2, A4) | D5 to D6 |
| ☐ | Y4 | PyTorch mini-example | D7 |
| ☐ | Y5 | Adversarial samples (E1-E3) | D8 to D9 |
| ☐ | Y6 | Degradation measurement (E4) | D10 |
| ☐ | Y7 | Retry attack against the defense | D12 |

### Soufianne Baanou (Blue Team)

| Done | ID | Task | Days |
|---|---|---|---|
| ☑ | S1 | Dataset and data dictionary (B1, B2) | D1 to D2 |
| ☑ | S2 | Preparation pipeline (B3-B5) | D3 to D4 |
| ☑ | S3 | Logistic Regression + Random Forest | D5 |
| ☑ | S4 | Isolation Forest + TensorFlow MLP | D6 to D7 |
| ⚠ | S5 | Test on unseen traces, compare (C1-C3) | D8 to D9 |

### Abdullah Lagrini (Blue Team)

| Done | ID | Task | Days |
|---|---|---|---|
| ☐ | B1 | Suricata sensor and log collection | D2 to D3 |
| ☑ | B2 | Alert priority + 2 playbooks (D1-D5) | D4 to D6 |
| ☑ | B3 | Q-learning mini-experiment | D7 |
| ☑ | B4 | Streamlit dashboard and audit log | D8 to D9 |
| ☑ | B5 | Adversarial defense (E5, E6) | D10 to D11 |

Write-up of this column: [contribution-abdellah.md](docs/contribution-abdellah.md).

**S5 is blocked, not done.** The first unseen-trace evaluation labelled every Suricata
`anomaly` event as a confirmed attack, which produced a trace labelled 2016 attack
against 2 normal and an Isolation Forest "F1 0.9995" that was really a classifier
answering "attack" for every row. The labelling bug is fixed and a guard now refuses
degenerate splits, but a valid replacement needs a lab trace with known attack windows,
which depends on the Red scenarios (R1). Details:
[s5_unseen_comparison.md](blue/detection/reports/s5_unseen_comparison.md).

### Whole team

| Done | ID | Task | Days |
|---|---|---|---|
| ☐ | T1 | Scoping: scope, architecture, roles | D1 |
| ☐ | T2 | Integration and before/after evaluation | D11 to D12 |
| ☐ | T3 | Report and slides | D11 to D13 |
| ☐ | T4 | Demo rehearsal and backup video | D13 |
| ☐ | T5 | Final delivery and oral defense | D14 |

Letters in brackets are requirement IDs from the cahier des charges.

### Handovers

| By end of | From → To | What |
|---|---|---|
| D4 | Yassir → Soufianne, Abdullah | Scenario sheets and traces |
| D7 | Soufianne → Yassir, Abdullah | Trained models and test set |
| D9 | Yassir → Abdullah | Valid adversarial samples |
| D11 | Abdullah → Yassir | Defended model to attack again |

## Documents and reports

| Document | Contents |
|---|---|
| [Data dictionary](blue/data/data-dictionary.md) | Dataset, targets, attack classes, every feature and its Suricata `eve.json` mapping (B1, B2) |
| [Cost of errors](docs/cost-of-errors.md) | Why a false negative costs more than a false positive here, and what follows for thresholds (C1, C2, C3) |
| [Abdellah's contribution](docs/contribution-abdellah.md) | Q-learning experiment, ART defense, SOAR actions, and the Blue pipeline audit |
| [Progress journal](docs/journal.md) | Daily log including abandoned approaches (L2) |

| Generated report | Produced by |
|---|---|
| `blue/detection/reports/s2_data_quality.json` | `blue/data/preprocess.py` |
| `blue/detection/reports/s3_baselines_metrics.json` | `blue/detection/train_baselines.py` |
| `blue/detection/reports/s4_deep_anomaly_metrics.json` | `blue/detection/train_deep_anomaly.py` (**stale**: predates the B5 leakage fix, rerun it to refresh) |
| `blue/soar/reports/b3_rl_triage.json` | `blue/soar/rl_triage.py` |
| `blue/soar/reports/e6_art_adversarial.json` | `blue/soar/adversarial_art.py` |

## Gantt chart

![Gantt chart](docs/gantt.png)

## Architecture

![Architecture](docs/architecture.png)

## Tools

| Purpose | Tools |
|---|---|
| Lab and isolation | Docker |
| Target | OWASP Juice Shop |
| Authorized testing | Nmap, Python scripts |
| Collection | Suricata, Wireshark |
| Data | pandas, NumPy, UNSW-NB15 or CIC-IDS2017 |
| Machine learning | scikit-learn |
| Deep learning | TensorFlow/Keras (main MLP), PyTorch (mini-example) |
| Adversarial ML | Adversarial Robustness Toolbox (ART) |
| SOAR | Python playbooks |
| Dashboard and charts | Streamlit, Matplotlib, Seaborn |
| Development | Python, Jupyter, Google Colab, Git, GitHub |

## Safety rule

All offensive testing stays inside the authorized lab. No attack on the Internet, school infrastructure, third-party networks or real accounts. Automated responses are simulated by default.
