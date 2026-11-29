# AI for Cybersecurity: Red Team vs Blue Team

A two-week school project on using AI in cybersecurity. In an isolated Docker lab, we build a chain that goes **test → detect → respond → resist**.

Full specification: [Cahier des charges (PDF)](Cahier_des_Charges.pdf)

## Quick start

```bash
docker compose up -d --build
docker compose exec attacker sh /scenarios/smoke_test.sh
```

Then open http://127.0.0.1:8501. Full instructions: [Getting started](docs/getting-started.md).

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
| ☐ | S1 | Dataset and data dictionary (B1, B2) | D1 to D2 |
| ☐ | S2 | Preparation pipeline (B3-B5) | D3 to D4 |
| ☐ | S3 | Logistic Regression + Random Forest | D5 |
| ☐ | S4 | Isolation Forest + TensorFlow MLP | D6 to D7 |
| ☐ | S5 | Test on unseen traces, compare (C1-C3) | D8 to D9 |

### Abdullah Lagrini (Blue Team)

| Done | ID | Task | Days |
|---|---|---|---|
| ☐ | B1 | Suricata sensor and log collection | D2 to D3 |
| ☐ | B2 | Alert priority + 2 playbooks (D1-D5) | D4 to D6 |
| ☑ | B3 | Q-learning mini-experiment | D7 |
| ☐ | B4 | Streamlit dashboard and audit log | D8 to D9 |
| ☐ | B5 | Adversarial defense (E5, E6) | D10 to D11 |

Write-up of this column: [contribution-abdellah.md](docs/contribution-abdellah.md).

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
