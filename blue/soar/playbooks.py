import argparse
import datetime as dt
import json
from pathlib import Path

DEFAULT_ALERTS_PATH = Path("data/logs/ai_alerts.jsonl")
DEFAULT_AUDIT_PATH = Path("data/soar/soar_audit.jsonl")

# Requirement D4 lists four kinds of simulated action: "ouvrir un ticket, demander une
# analyse, proposer un blocage fictif, escalader a un analyste". Every one of them is
# recorded as text only. Nothing in this file touches a firewall, a host or a network.
ACTION_OPEN_TICKET = "open_ticket"
ACTION_REQUEST_ANALYSIS = "request_analysis"
ACTION_PROPOSE_MOCK_BLOCK = "propose_mock_block"
ACTION_ESCALATE_TO_ANALYST = "escalate_to_analyst"

SIMULATED_ACTION_TYPES = [
    ACTION_OPEN_TICKET,
    ACTION_REQUEST_ANALYSIS,
    ACTION_PROPOSE_MOCK_BLOCK,
    ACTION_ESCALATE_TO_ANALYST,
]


def prioritize_alert(rec: dict) -> dict:
    det = rec.get("detection") if isinstance(rec.get("detection"), dict) else {}
    sev = str(det.get("severity", "low")).strip().lower()
    votes = int(det.get("ensemble_votes", 0) or 0)
    category = str(det.get("attack_category", "Unknown")).strip()
    is_attack = bool(det.get("is_attack", False))
    is_anomaly = bool(det.get("is_anomaly", False))

    if is_attack and (sev == "critical" or votes >= 3):
        priority = "P1-Critical"
        playbook = "playbook_1_simulate_isolate_source"
    elif is_attack or sev in {"high", "medium"} or votes >= 2:
        priority = "P2-High"
        playbook = "playbook_2_simulate_throttle_target"
    else:
        priority = "P3-Low"
        playbook = "playbook_2_simulate_throttle_target"

    justification = (
        f"is_attack={is_attack}, is_anomaly={is_anomaly}, severity={sev}, "
        f"votes={votes}, category={category}, suricata_sig={rec.get('suricata_signature')}"
    )
    return {
        "priority": priority,
        "playbook": playbook,
        "justification": justification,
    }


def ticket_reference(rec: dict) -> str:
    """Stable fake ticket id so the same alert always maps to the same ticket."""
    line_no = rec.get("line_no")
    return f"LAB-{line_no}" if line_no is not None else "LAB-UNKNOWN"


def build_simulated_actions(playbook: str, rec: dict, priority: str, decision: str) -> list[dict]:
    """Expand a playbook into the individual simulated actions required by D4.

    A ticket is always opened, because an alert that reached a human review should
    leave a trace even when the human rejects the response. The remaining actions
    depend on the priority and are only marked "executed" once a human approves.
    """
    src_ip = rec.get("src_ip", "unknown")
    dest_ip = rec.get("dest_ip", "unknown")
    dest_port = rec.get("dest_port", "unknown")
    approved = decision == "approved"

    planned = [
        {
            "type": ACTION_OPEN_TICKET,
            "detail": f"Open incident ticket {ticket_reference(rec)} for {src_ip} -> {dest_ip}:{dest_port} ({priority})",
            "always_runs": True,
        }
    ]

    if playbook == "playbook_1_simulate_isolate_source":
        planned.append(
            {
                "type": ACTION_PROPOSE_MOCK_BLOCK,
                "detail": f"Propose a mock isolation of source IP {src_ip} in lab policy (no live block applied)",
                "always_runs": False,
            }
        )
        planned.append(
            {
                "type": ACTION_ESCALATE_TO_ANALYST,
                "detail": f"Escalate {ticket_reference(rec)} to a tier-2 analyst for confirmation",
                "always_runs": False,
            }
        )
    else:
        planned.append(
            {
                "type": ACTION_REQUEST_ANALYSIS,
                "detail": f"Request deeper analysis of the flow {src_ip} -> {dest_ip}:{dest_port}",
                "always_runs": False,
            }
        )
        planned.append(
            {
                "type": ACTION_PROPOSE_MOCK_BLOCK,
                "detail": f"Propose a mock rate limit towards {dest_ip}:{dest_port} from {src_ip}",
                "always_runs": False,
            }
        )

    actions = []
    for item in planned:
        runs = item["always_runs"] or approved
        actions.append(
            {
                "type": item["type"],
                "detail": item["detail"],
                "status": "SIMULATED_EXECUTED" if runs else "SIMULATED_SKIPPED",
                "reason": "" if runs else f"human decision was '{decision}'",
            }
        )
    return actions


def simulate_playbook(playbook: str, rec: dict, approved: bool) -> str:
    src_ip = rec.get("src_ip", "unknown")
    dest_ip = rec.get("dest_ip", "unknown")
    dest_port = rec.get("dest_port", "unknown")
    if not approved:
        return f"SIMULATED_SKIPPED ({playbook}): Human did not approve action for {src_ip} -> {dest_ip}:{dest_port}"
    if playbook == "playbook_1_simulate_isolate_source":
        return f"SIMULATED_CONTAINMENT: Would isolate/quarantine source IP {src_ip} in lab policy (no live block applied)"
    return f"SIMULATED_MITIGATION: Would rate-limit/throttle traffic toward {dest_ip}:{dest_port} from {src_ip}"


def load_alerts(alerts_path: Path, attacks_only: bool = True) -> list[dict]:
    if not alerts_path.exists():
        raise FileNotFoundError(f"Alerts file not found: {alerts_path}")
    items = []
    with alerts_path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            is_attack = bool(rec.get("detection", {}).get("is_attack", False))
            if not attacks_only or is_attack:
                items.append(rec)
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Run simulated SOAR playbooks with human decision audit log.")
    parser.add_argument("--alerts-path", default=str(DEFAULT_ALERTS_PATH))
    parser.add_argument("--audit-path", default=str(DEFAULT_AUDIT_PATH))
    parser.add_argument("--all-records", action="store_true", help="Include non-attack anomaly rows too.")
    parser.add_argument(
        "--auto-decision",
        choices=["prompt", "approve", "reject"],
        default="prompt",
        help="Interactive prompt by default, or 'approve'/'reject' for scripted runs.",
    )
    args = parser.parse_args()

    alerts = load_alerts(Path(args.alerts_path), attacks_only=not args.all_records)
    audit_path = Path(args.audit_path)
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with audit_path.open("a", encoding="utf-8") as out:
        for rec in alerts:
            prio = prioritize_alert(rec)
            print(
                f"\n[line={rec.get('line_no')}] {rec.get('src_ip')} -> {rec.get('dest_ip')}:{rec.get('dest_port')} "
                f"| priority={prio['priority']} | playbook={prio['playbook']}"
            )
            print(f"  justification: {prio['justification']}")

            if args.auto_decision == "approve":
                decision = "approved"
            elif args.auto_decision == "reject":
                decision = "rejected"
            else:
                ans = input("  Human decision [a=approve, r=reject, d=defer]: ").strip().lower()
                if ans in {"a", "approve", "y", "yes"}:
                    decision = "approved"
                elif ans in {"r", "reject", "n", "no"}:
                    decision = "rejected"
                else:
                    decision = "deferred"

            sim_result = simulate_playbook(prio["playbook"], rec, approved=(decision == "approved"))
            audit_record = {
                "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                "event": {
                    "line_no": rec.get("line_no"),
                    "event_timestamp": rec.get("timestamp"),
                    "event_type": rec.get("event_type"),
                    "src_ip": rec.get("src_ip"),
                    "dest_ip": rec.get("dest_ip"),
                    "dest_port": rec.get("dest_port"),
                    "suricata_signature": rec.get("suricata_signature"),
                },
                "prediction": rec.get("detection", {}),
                "priority": prio["priority"],
                "playbook": prio["playbook"],
                "justification": prio["justification"],
                "human_decision": decision,
                "simulated_result": sim_result,
                "simulated_actions": build_simulated_actions(
                    prio["playbook"], rec, prio["priority"], decision
                ),
            }
            out.write(json.dumps(audit_record) + "\n")
            count += 1

    print(f"\n[OK] Appended {count} audit records to '{audit_path}'.")


if __name__ == "__main__":
    main()