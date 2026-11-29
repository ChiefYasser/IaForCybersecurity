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
---

# Added by Abdellah Lagrini

Full write-up with figures and screenshots: [docs/contribution-abdellah.md](../../docs/contribution-abdellah.md).

## `rl_triage.py` — Q-learning triage mini-experiment (cahier 7.6)

Simulated environment where an agent chooses between **ignore**, **analyze** and
**escalate**. 27 discrete states over the three dimensions the cahier names, gravite,
confiance and cout; rewards that make a missed attack cost far more than a wasted
investigation; and the P1/P2/P3 rule of `playbooks.py` used as the reference policy.

```bash
python blue/soar/rl_triage.py
```

Writes `reports/b3_rl_triage.json` (metrics, policy table, per-state training visit
counts), `reports/b3_rl_policy.json` (consumed by the dashboard) and two figures.

The agent reaches 3.9% missed attacks against the reference rule's 26.5%, at roughly
double the analyst load. It differs from the rule in 13 of 27 states.

## `adversarial_art.py` — ART adversarial evaluation and defense (cahier E5, E6)

`defense.py` covers E5 but uses Gaussian noise and never imports ART, so E6 was not
met. This script generates every adversarial example with ART instead.

```bash
python blue/soar/adversarial_art.py                # white box, about 20 seconds
python blue/soar/adversarial_art.py --black-box    # adds HopSkipJump on the RF, slow
```

- Targeted evasion towards the benign class, applied only to real attack rows.
- E3 enforced with an ART feature mask (the 154 one-hot columns are frozen) and
  per-feature `clip_values`. The report verifies 0 categorical values modified and
  0 values out of range.
- Defense: ART adversarial training plus input validation and repair.
- Works from a clean clone: falls back to the committed D7 handover test set when
  `data/processed/` is absent.

Headline: PGD takes recall from 0.929 to 0.004, the defense restores it to 0.993 for
2.6 points of clean recall. HopSkipJump, which sees only predicted labels, evades the
Random Forest with a perturbation an order of magnitude smaller than the white-box attack (the exact figure varies between runs, see the write-up).

## D4 simulated actions

`playbooks.py` now expands each playbook into the four action types D4 asks for:
`open_ticket`, `request_analysis`, `propose_mock_block` and `escalate_to_analyst`,
recorded under `simulated_actions` in the audit log. The ticket always opens; every
other action is skipped with a reason unless a human approves.

## Tests

```bash
pytest tests/ -q
```
