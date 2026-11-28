Reads alerts from data/logs/ai_alerts.jsonl (and/or Suricata eve.json).

Assigns alert priority (P1/P2/P3 or critical/high/medium/low) based on severity, ensemble votes, or attack category (Reconnaissance/Exploits/DoS).

Implements 2 simulated playbooks (no destructive host actions—strictly simulated in the isolated Docker lab):

    Playbook 1 (isolate_or_block_source): Simulates blocking/quarantining a suspicious source IP (src_ip) on the lab network.

    Playbook 2 (rate_limit_or_throttle_target): Simulates rate-limiting / WAF-style throttling toward the target (dest_ip / Juice Shop).



Prompts for or accepts human-in-the-loop validation (approve / reject / defer) and appends a timestamped audit entry (timestamp, event, prediction, justification, human_decision, simulated_result) to data/logs/soar_audit.jsonl.














# Blue Team — SOAR Playbooks, Audit Log & Adversarial Defense (Tasks B2, B3 & B5)

Covered Requirements: **D1–D5** (Alert Prioritization, Simulated Playbooks & Human-in-the-Loop Audit Log), **B3** (Q-Learning Decision Mini-Experiment), **E5–E6** (Adversarial Input Validation & Perturbation-Hardened Defense)

---

## 1. Module Overview & Scripts

| File | Role | Key Inputs / Outputs |
| :--- | :--- | :--- |
| `blue/soar/playbooks.py` | Prioritizes AI/Suricata detections (`P1-Critical`, `P2-High`, `P3-Low`), maps alerts to **2 simulated SOAR playbooks**, prompts for (or records) **human-in-the-loop validation**, and writes a timestamped audit log. | Reads `data/logs/ai_alerts.jsonl` → writes `data/logs/soar_audit.jsonl` |
| `blue/soar/defense.py` | Implements domain-constrained flow feature validation/repair (`E5`) and perturbation-hardened retraining (`E6`) on `unsw_suricata`, outputting before/after clean and adversarial evaluation metrics. | Reads `data/processed/unsw_suricata_dataset.npz` & `unsw_suricata_rf.joblib` → writes `unsw_suricata_defended_rf.joblib` & `reports/b5_adversarial_defense.json` |
| `dashboard/app.py` | Streamlit operator interface reading `/logs/eve.json`, `/logs/ai_alerts.jsonl`, and `/logs/soar_audit.jsonl` to review sensor events, AI consensus attacks, human decisions, and simulated containment results. | Served on `http://127.0.0.1:8501` (`monitor` network) |

---

## 2. Simulated SOAR Playbooks & Human-in-the-Loop Policy (`D1–D5`)

### Safety & Containment Guardrails
* **Simulation-Only Execution:** All containment and mitigation actions run strictly in **simulation mode** inside the isolated `aicyber-lab` Docker environment. No live firewall rules, external network calls, or destructive host operations are executed.
* **Human-in-the-Loop Validation:** Every candidate playbook action requires an explicit human decision (`approved`, `rejected`, or `deferred`) before a simulated containment action is recorded as executed.

### Alert Prioritization & Playbook Mapping
1. **`P1-Critical` → `playbook_1_simulate_isolate_source`**
   * **Trigger:** `is_attack == True` with `severity == "critical"` or `ensemble_votes >= 3`.
   * **Simulated Action:** Logs a simulated lab network quarantine/isolation of `src_ip` when approved by the operator.
2. **`P2-High` / `P3-Low` → `playbook_2_simulate_throttle_target`**
   * **Trigger:** Lower-vote attacks, medium/high severity alerts, or anomaly-only triage items.
   * **Simulated Action:** Logs a simulated rate-limit/WAF throttle toward `dest_ip:dest_port` from `src_ip` when approved.

### Audit Log Schema (`data/logs/soar_audit.jsonl`)
Each line in `soar_audit.jsonl` records:
* `timestamp`: UTC ISO-8601 timestamp of the operator review.
* `event`: `line_no`, `event_timestamp`, `event_type`, `src_ip`, `dest_ip`, `dest_port`, and `suricata_signature`.
* `prediction`: Full AI detection block (`is_attack`, `is_anomaly`, `severity`, `attack_category`, `ensemble_votes`, and model `scores`).
* `priority`, `playbook`, `justification`: Deterministic rule rationale explaining why the alert received its priority and recommended playbook.
* `human_decision`: `approved`, `rejected`, or `deferred`.
* `simulated_result`: Human-readable record of the simulated action or skip reason.

### Quick Run Commands

```powershell
# Interactive human-in-the-loop review of consensus attacks
python blue/soar/playbooks.py --alerts-path data/logs/ai_alerts.jsonl --audit-path data/logs/soar_audit.jsonl

# Non-interactive smoke test (auto-approve)
python blue/soar/playbooks.py --alerts-path data/logs/ai_alerts.jsonl --audit-path data/logs/soar_audit.jsonl --auto-decision approve