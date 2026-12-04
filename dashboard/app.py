import datetime as dt
import json
import os
from collections import deque
from pathlib import Path

import pandas as pd
import streamlit as st

# The defaults are the paths inside the container. The environment overrides let the
# same app run straight from a clone for local checks and screenshots.
EVE_LOG = Path(os.environ.get("AICYBER_EVE_LOG", "/logs/eve.json"))
AI_ALERTS_LOG = Path(os.environ.get("AICYBER_AI_ALERTS_LOG", "/logs/ai_alerts.jsonl"))

# Learned Q-learning policy produced by blue/soar/rl_triage.py. Optional: when it is
# absent the dashboard simply hides the reinforcement learning panel.
# Fallback cut points if the policy file does not carry measured ones.
DEFAULT_AGREEMENT_EDGES = (0.07, 0.23)

RL_POLICY_CANDIDATES = [
    Path(os.environ.get("AICYBER_RL_POLICY", "/soar_reports/b3_rl_policy.json")),
    Path("/logs/b3_rl_policy.json"),
    Path("blue/soar/reports/b3_rl_policy.json"),
]

# SHAP artefacts produced by blue/detection/explain_shap.py. Optional: the Explainable
# AI tab explains how to generate them when they are absent, rather than showing nothing.
SHAP_REPORT_CANDIDATES = [
    Path(os.environ.get("AICYBER_SHAP_REPORT", "/soar_reports/../detection/reports/shap/shap_report.json")),
    Path("blue/detection/reports/shap/shap_report.json"),
]
SHAP_LOCAL_CANDIDATES = [
    Path(os.environ.get("AICYBER_SHAP_LOCAL", "/soar_reports/../detection/reports/shap/local_explanations.json")),
    Path("blue/detection/reports/shap/local_explanations.json"),
]

AUDIT_READ_CANDIDATES = [
    Path(os.environ.get("AICYBER_AUDIT_LOG", "/logs/soar_audit.jsonl")),
    Path("/logs/audit_log.jsonl"),
    Path("/audit/soar_audit.jsonl"),
    Path("/tmp/soar_audit.jsonl"),
]

AUDIT_WRITE_CANDIDATES = [
    Path(os.environ.get("AICYBER_AUDIT_LOG", "/logs/soar_audit.jsonl")),
    Path("/audit/soar_audit.jsonl"),
    Path("/tmp/soar_audit.jsonl"),
]

st.set_page_config(page_title="AI Cyber Lab", layout="wide")
st.title("AI Cyber Lab: sensor events, AI detections & SOAR audit")
st.button("Refresh")


def load_jsonl(path: Path, maxlen: int = 5000) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in deque(f, maxlen=maxlen):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def resolve_audit_read_path() -> Path | None:
    for p in AUDIT_READ_CANDIDATES:
        if p.exists():
            return p
    return None


def resolve_writable_audit_path() -> tuple[Path | None, str | None]:
    for target in AUDIT_WRITE_CANDIDATES:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8"):
                pass
            return target, None
        except OSError:
            continue
    return None, "No writable audit path available (check volume mounts in docker-compose.yml)."


def _model_probs(det: dict) -> dict[str, float]:
    scores = det.get("scores") if isinstance(det.get("scores"), dict) else {}
    return {
        "logreg": float(scores.get("logreg_prob", 0.0) or 0.0),
        "rf": float(scores.get("rf_prob", 0.0) or 0.0),
        "mlp": float(scores.get("mlp_prob", 0.0) or 0.0),
        "iso": float(scores.get("isoforest_anomaly_score", 0.0) or 0.0),
    }


def is_attack_or_suspicious(rec: dict) -> bool:
    """Return True only for confirmed attacks or strong high-confidence alerts."""
    det = rec.get("detection") if isinstance(rec.get("detection"), dict) else {}
    if bool(det.get("is_attack", False)):
        return True

    sev = str(det.get("severity", "")).strip().lower()
    votes = int(det.get("ensemble_votes", 0) or 0)
    probs = _model_probs(det)
    max_sup = max(probs["logreg"], probs["rf"], probs["mlp"])

    return sev in {"critical", "high"} and (votes >= 2 or max_sup >= 0.75)


def assess_model_certainty(rec: dict) -> dict:
    """Distinguish obvious attacks from uncertain/borderline alerts using ensemble outputs."""
    det = rec.get("detection") if isinstance(rec.get("detection"), dict) else {}
    is_attack = bool(det.get("is_attack", False))
    votes = int(det.get("ensemble_votes", 0) or 0)
    probs = _model_probs(det)
    sup_probs = [probs["logreg"], probs["rf"], probs["mlp"]]
    max_sup = max(sup_probs)
    mean_sup = sum(sup_probs) / len(sup_probs)
    spread = max_sup - min(sup_probs)

    obvious_attack = is_attack and ((votes >= 3 and max_sup >= 0.80) or (votes >= 2 and max_sup >= 0.90))
    uncertain = (not obvious_attack) and (
        votes == 1 or (0.45 <= max_sup < 0.85) or (is_attack and spread >= 0.65 and votes < 3)
    )

    if obvious_attack:
        certainty = "obvious_attack"
    elif uncertain:
        certainty = "uncertain"
    else:
        certainty = "moderate_signal"

    return {
        "certainty": certainty,
        "votes": votes,
        "max_sup": max_sup,
        "mean_sup": mean_sup,
        "spread": spread,
        "probs": probs,
    }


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
    else:
        priority = "P2-High" if (is_attack or sev in {"high", "medium"} or votes >= 2) else "P3-Low"
        playbook = "playbook_2_simulate_throttle_target"

    justification = (
        f"is_attack={is_attack}, is_anomaly={is_anomaly}, severity={sev}, "
        f"votes={votes}, category={category}, suricata_sig={rec.get('suricata_signature')}"
    )
    return {
        "priority": priority,
        "playbook": playbook,
        "category": category,
        "is_attack": is_attack,
        "justification": justification,
    }


def load_rl_policy() -> tuple[dict | None, Path | None]:
    """Load the Q-learning policy produced by blue/soar/rl_triage.py, if it exists.

    This is the section 8 bonus, "agent RL integre au simulateur de decision". The
    agent only ever advises: the human decision is still what gets written to the
    audit log.
    """
    for candidate in RL_POLICY_CANDIDATES:
        try:
            if candidate.exists():
                return json.loads(candidate.read_text(encoding="utf-8")), candidate
        except (OSError, json.JSONDecodeError):
            continue
    return None, None


def load_shap() -> tuple[dict | None, dict | None, Path | None]:
    """Load the cached SHAP artefacts, if explain_shap.py has been run.

    Explanations are read from disk rather than recomputed. SHAP on a Random Forest
    costs seconds per batch, which would make every dashboard interaction crawl, and
    the attributions do not change unless the model does.
    """
    report = local = found = None
    for candidate in SHAP_REPORT_CANDIDATES:
        try:
            if candidate.exists():
                report, found = json.loads(candidate.read_text(encoding="utf-8")), candidate
                break
        except (OSError, json.JSONDecodeError):
            continue
    for candidate in SHAP_LOCAL_CANDIDATES:
        try:
            if candidate.exists():
                local = json.loads(candidate.read_text(encoding="utf-8"))
                break
        except (OSError, json.JSONDecodeError):
            continue
    return report, local, found


def shap_figure_path(name: str) -> Path | None:
    for base in (Path("blue/detection/reports/shap/figures"), Path("/soar_reports/../detection/reports/shap/figures")):
        candidate = base / name
        try:
            if candidate.exists():
                return candidate
        except OSError:
            continue
    return None


def rl_cost_level(audit_rows: list[dict]) -> str:
    """Map the current review backlog onto the "cout" dimension of the RL state.

    Deferred alerts are the ones still waiting on an analyst, so they stand in for
    how expensive it is to spend analyst time on the next alert.
    """
    deferred = sum(1 for r in audit_rows if str(r.get("human_decision", "")).strip().lower() == "deferred")
    if deferred <= 2:
        return "cheap"
    if deferred <= 6:
        return "moderate"
    return "expensive"


def alert_to_rl_state(rec: dict, audit_rows: list[dict], agreement_edges: tuple | None = None) -> dict:
    """Project a live alert onto the discrete state the Q-learning agent was trained on."""
    det = rec.get("detection") if isinstance(rec.get("detection"), dict) else {}
    sev = str(det.get("severity", "low")).strip().lower()
    if sev == "critical":
        severity = "critical"
    elif sev in {"high", "medium"}:
        severity = "high"
    else:
        severity = "low"

    # "confiance" is ensemble agreement: how far apart the three supervised models are.
    # Bucketing the strongest probability instead would make this dimension a function
    # of the same number severity is built from, which is what left four of the nine
    # state cells permanently empty. The cut points come from the fitted priors so a
    # live alert is bucketed exactly the way the prior was measured.
    probs = _model_probs(rec.get("detection") or {})
    supervised = [probs["logreg"], probs["rf"], probs["mlp"]]
    spread = max(supervised) - min(supervised)
    low_edge, high_edge = agreement_edges or DEFAULT_AGREEMENT_EDGES
    if spread <= low_edge:
        confidence = "high"
    elif spread <= high_edge:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "severity": severity,
        "confidence": confidence,
        "cost": rl_cost_level(audit_rows),
        "ensemble_spread": spread,
        "max_supervised_prob": max(supervised),
    }


def rl_recommendation(policy: dict | None, state: dict) -> dict | None:
    """Look the state up in the learned policy table."""
    if not policy:
        return None
    for row in policy.get("policy", []):
        if (
            row.get("severity") == state["severity"]
            and row.get("confidence") == state["confidence"]
            and row.get("cost") == state["cost"]
        ):
            return row
    return None


def _learned_stats(matches: list[dict]) -> dict | None:
    if not matches:
        return None
    decisions = [str(m.get("human_decision", "")).strip().lower() for m in matches]
    total = len(decisions)
    approved = sum(1 for d in decisions if d == "approved")
    rejected = sum(1 for d in decisions if d == "rejected")
    deferred = sum(1 for d in decisions if d == "deferred")

    rewards = []
    for m, d in zip(matches, decisions):
        pred = m.get("prediction") if isinstance(m.get("prediction"), dict) else {}
        was_attack = bool(pred.get("is_attack", True))
        if d == "approved":
            rewards.append(1.0 if was_attack else -1.0)
        elif d == "rejected":
            rewards.append(-0.2)
        else:
            rewards.append(-0.05)

    return {
        "n": total,
        "approved": approved,
        "rejected": rejected,
        "deferred": deferred,
        "approval_rate": approved / total if total else 0.0,
        "q_value": sum(rewards) / len(rewards) if rewards else 0.0,
    }


def suggest_from_model_and_learning(rec: dict, prio: dict, audit_rows: list[dict]) -> dict:
    """Combine model certainty (obvious vs. uncertain) with learned past SOAR decisions."""
    cert = assess_model_certainty(rec)
    probs = cert["probs"]
    prob_summary = f"logreg={probs['logreg']:.2f}, rf={probs['rf']:.2f}, mlp={probs['mlp']:.2f}, votes={cert['votes']}"

    exact = [
        r
        for r in audit_rows
        if str((r.get("prediction") or {}).get("attack_category", "Unknown")).strip() == prio["category"]
        and str(r.get("priority", "")).strip() == prio["priority"]
        and str(r.get("playbook", "")).strip() == prio["playbook"]
    ]
    by_cat = [
        r
        for r in audit_rows
        if str((r.get("prediction") or {}).get("attack_category", "Unknown")).strip() == prio["category"]
    ]
    by_prio = [r for r in audit_rows if str(r.get("priority", "")).strip() == prio["priority"]]

    if exact:
        scope, stats = "exact match", _learned_stats(exact)
    elif by_cat:
        scope, stats = "category match", _learned_stats(by_cat)
    elif by_prio:
        scope, stats = "priority match", _learned_stats(by_prio)
    else:
        scope, stats = "no prior history", None

    if cert["certainty"] == "obvious_attack":
        if stats and stats["n"] >= 3 and stats["approval_rate"] <= 0.25 and stats["q_value"] < 0.0:
            return {
                "suggested_action": "defer",
                "certainty": cert["certainty"],
                "allow_quick_approve": False,
                "reason": (
                    f"Model sees strong attack ({prob_summary}), but past {scope} ({stats['n']} reviews) "
                    f"mostly rejected/deferred (Q={stats['q_value']:+.2f}) → review before approving."
                ),
            }
        hist_note = (
            f" | history: {stats['approval_rate']:.0%} approved across {stats['n']} ({scope}, Q={stats['q_value']:+.2f})"
            if stats
            else " | no prior history yet"
        )
        return {
            "suggested_action": "approve",
            "certainty": cert["certainty"],
            "allow_quick_approve": True,
            "reason": f"Obvious attack from models ({prob_summary}){hist_note} → suggests 'approve' ({prio['playbook']}).",
        }

    if cert["certainty"] == "uncertain":
        hist_note = (
            f" | history: {stats['approval_rate']:.0%} approved across {stats['n']} ({scope}, Q={stats['q_value']:+.2f})"
            if stats
            else ""
        )
        return {
            "suggested_action": "defer",
            "certainty": cert["certainty"],
            "allow_quick_approve": False,
            "reason": (
                f"Uncertain model signal ({prob_summary}, spread={cert['spread']:.2f}){hist_note} "
                f"→ models are not confident enough to auto-suggest 'approve'; recommend 'defer' or manual check."
            ),
        }

    if stats and stats["n"] >= 2 and stats["approval_rate"] <= 0.25 and stats["q_value"] < 0.0:
        return {
            "suggested_action": "reject",
            "certainty": cert["certainty"],
            "allow_quick_approve": False,
            "reason": (
                f"Moderate signal ({prob_summary}) with low historical approval "
                f"({stats['approval_rate']:.0%} over {stats['n']} {scope}, Q={stats['q_value']:+.2f}) → suggests 'reject'."
            ),
        }

    return {
        "suggested_action": "defer",
        "certainty": cert["certainty"],
        "allow_quick_approve": False,
        "reason": f"Moderate/incomplete signal ({prob_summary}) → recommend 'defer' until verified.",
    }


def simulate_playbook(playbook: str, rec: dict, decision: str) -> str:
    src_ip = rec.get("src_ip", "unknown")
    dest_ip = rec.get("dest_ip", "unknown")
    dest_port = rec.get("dest_port", "unknown")
    if decision != "approved":
        return f"SIMULATED_SKIPPED ({playbook}): Human decision '{decision}' for {src_ip} -> {dest_ip}:{dest_port}"
    if playbook == "playbook_1_simulate_isolate_source":
        return f"SIMULATED_CONTAINMENT: Would isolate/quarantine source IP {src_ip} in lab policy (no live block applied)"
    return f"SIMULATED_MITIGATION: Would rate-limit/throttle traffic toward {dest_ip}:{dest_port} from {src_ip}"


def append_audit_decision(rec: dict, decision: str, suggestion: dict) -> tuple[bool, str]:
    write_path, err = resolve_writable_audit_path()
    if write_path is None:
        return False, err or "Unable to write audit record."

    prio = prioritize_alert(rec)
    entry = {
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
        "system_suggestion": suggestion,
        "human_decision": decision,
        "simulated_result": simulate_playbook(prio["playbook"], rec, decision),
    }
    with write_path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(entry) + "\n")
    return True, f"Recorded '{decision}' (system suggested '{suggestion['suggested_action']}') to {write_path}"


events = [e for e in load_jsonl(EVE_LOG) if e.get("event_type") != "stats"]
if not events:
    st.info("No events yet. Run the smoke test, then press Refresh.")
    st.stop()

df = pd.json_normalize(events)
alerts = df[df["event_type"] == "alert"]

ai_rows = load_jsonl(AI_ALERTS_LOG)
actionable_rows = [r for r in ai_rows if is_attack_or_suspicious(r)]

audit_read_path = resolve_audit_read_path()
audit_rows = load_jsonl(audit_read_path) if audit_read_path else []
rl_policy, rl_policy_path = load_rl_policy()
audit_df = pd.json_normalize(audit_rows) if audit_rows else pd.DataFrame()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Events (last 5000 lines)", len(df))
m2.metric("Suricata Signature Alerts", len(alerts))
m3.metric("Attack / Suspicious Alerts", len(actionable_rows))
m4.metric("SOAR Audit Entries", len(audit_df))

st.bar_chart(df["event_type"].value_counts())

st.subheader("Latest Suricata signature alerts")
sig_cols = [c for c in ["timestamp", "src_ip", "dest_ip", "dest_port", "alert.signature"] if c in alerts]
st.dataframe(alerts[sig_cols].iloc[::-1], use_container_width=True, hide_index=True)

if actionable_rows:
    st.subheader("Attack & suspicious alerts — model suggestion & human approval")
    view_df = pd.json_normalize(actionable_rows)
    ai_cols = [
        c
        for c in [
            "line_no",
            "timestamp",
            "src_ip",
            "dest_ip",
            "dest_port",
            "suricata_signature",
            "detection.is_attack",
            "detection.severity",
            "detection.attack_category",
            "detection.ensemble_votes",
            "detection.is_anomaly",
            "detection.scores.logreg_prob",
            "detection.scores.rf_prob",
            "detection.scores.mlp_prob",
            "detection.scores.isoforest_anomaly_score",
        ]
        if c in view_df
    ]
    st.dataframe(view_df[ai_cols].iloc[::-1], use_container_width=True, hide_index=True)

    reviewed_lines = {
        r.get("event", {}).get("line_no")
        for r in audit_rows
        if isinstance(r.get("event"), dict) and r.get("event", {}).get("line_no") is not None
    }
    hide_reviewed = st.checkbox("Hide already-reviewed alerts from selector", value=False)
    selector_rows = (
        [r for r in actionable_rows if r.get("line_no") not in reviewed_lines]
        if hide_reviewed
        else actionable_rows
    )

    if not selector_rows:
        st.info("All actionable alerts have already been reviewed (uncheck above to review again).")
    else:
        options = {
            f"line={r.get('line_no')} | {r.get('src_ip')} -> {r.get('dest_ip')}:{r.get('dest_port')} "
            f"| attack={r.get('detection', {}).get('is_attack')} | votes={r.get('detection', {}).get('ensemble_votes')} "
            f"| cat={r.get('detection', {}).get('attack_category')}": r
            for r in reversed(selector_rows[-50:])
        }
        selected_label = st.selectbox("Select attack or suspicious alert for human decision", list(options.keys()))
        selected_rec = options[selected_label]
        prio_preview = prioritize_alert(selected_rec)
        suggestion = suggest_from_model_and_learning(selected_rec, prio_preview, audit_rows)

        banner_fn = st.warning if suggestion["certainty"] == "uncertain" else st.info
        banner_fn(
            f"**System Suggestion:** `{suggestion['suggested_action'].upper()}` "
            f"(`{suggestion['certainty']}`) — {suggestion['reason']}"
        )
        st.caption(
            f"Playbook: `{prio_preview['playbook']}` ({prio_preview['priority']}) — "
            f"{prio_preview['justification']}"
        )

        policy_edges = None
        if rl_policy and isinstance(rl_policy.get("agreement_edges"), list):
            edges = rl_policy["agreement_edges"]
            if len(edges) == 2:
                policy_edges = (float(edges[0]), float(edges[1]))
        rl_state = alert_to_rl_state(selected_rec, audit_rows, policy_edges)
        rl_row = rl_recommendation(rl_policy, rl_state)
        if rl_row is not None:
            q_values = rl_row.get("q_values", {})
            q_summary = ", ".join(f"{name}={value:+.2f}" for name, value in q_values.items())
            state_label = f"{rl_state['severity']}/{rl_state['confidence']}/{rl_state['cost']}"
            visits = rl_row.get("training_visits")

            if rl_row.get("fell_back_to_rule"):
                # The agent saw this state too rarely during training to be trusted, so
                # it defers. Saying so is the point: a confident-looking recommendation
                # backed by an all-zero Q-row would be worse than no recommendation.
                st.warning(
                    f"**Q-learning agent: deferring to the rule** for state `{state_label}` "
                    f"(gravite/confiance/cout). It saw this state only {visits} times in "
                    f"training, below the trust threshold, so it falls back to the P1/P2/P3 "
                    f"rule: `{str(rl_row.get('rule_action', 'n/a')).upper()}`. Its own "
                    f"unreliable preference would have been "
                    f"`{str(rl_row.get('learned_action', 'n/a')).upper()}`."
                )
            else:
                agrees = "agrees with" if rl_row["action"] == rl_row.get("rule_action") else "differs from"
                st.info(
                    f"**Q-learning agent (advisory):** `{rl_row['action'].upper()}` for state "
                    f"`{state_label}` (gravite/confiance/cout), learned over {visits} visits. "
                    f"It {agrees} the P1/P2/P3 reference rule, which says "
                    f"`{str(rl_row.get('rule_action', 'n/a')).upper()}`. Q-values: {q_summary}."
                )
            st.caption(
                "The agent only advises. The decision written to the audit log is the human one. "
                "Learned by blue/soar/rl_triage.py, cahier section 7.6."
            )
        elif rl_policy is None:
            st.caption("Q-learning policy not found. Run `python blue/soar/rl_triage.py` to enable the RL panel.")

        if suggestion["allow_quick_approve"]:
            b1, b2, b3, b4 = st.columns(4)
            if b1.button(f"Accept Suggestion ({suggestion['suggested_action'].title()})", type="primary"):
                ok, msg = append_audit_decision(selected_rec, suggestion["suggested_action"], suggestion)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.rerun()
            if b2.button("Approve"):
                ok, msg = append_audit_decision(selected_rec, "approved", suggestion)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.rerun()
            if b3.button("Reject"):
                ok, msg = append_audit_decision(selected_rec, "rejected", suggestion)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.rerun()
            if b4.button("Defer"):
                ok, msg = append_audit_decision(selected_rec, "deferred", suggestion)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.rerun()
        else:
            st.caption("Model is not certain enough to push 'approve'—use Defer/Reject, or Approve manually only if verified.")
            b1, b2, b3 = st.columns(3)
            if b1.button("Defer (Recommended)", type="primary"):
                ok, msg = append_audit_decision(selected_rec, "deferred", suggestion)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.rerun()
            if b2.button("Reject"):
                ok, msg = append_audit_decision(selected_rec, "rejected", suggestion)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.rerun()
            if b3.button("Approve Manually"):
                ok, msg = append_audit_decision(selected_rec, "approved", suggestion)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.rerun()

st.subheader("SOAR audit log (learned suggestions, human decisions & simulated actions)")
if audit_df.empty:
    st.info("No SOAR audit entries yet.")
else:
    st.caption(f"Reading from: `{audit_read_path}`")
    audit_cols = [
        c
        for c in [
            "timestamp",
            "event.line_no",
            "event.src_ip",
            "event.dest_ip",
            "event.dest_port",
            "priority",
            "playbook",
            "system_suggestion.suggested_action",
            "system_suggestion.certainty",
            "human_decision",
            "simulated_result",
            "justification",
        ]
        if c in audit_df.columns
    ]
    st.dataframe(audit_df[audit_cols or audit_df.columns].iloc[::-1], use_container_width=True, hide_index=True)
st.subheader("Q-learning triage policy (cahier 7.6, advisory only)")
if rl_policy is None:
    st.info("No learned policy found. Run `python blue/soar/rl_triage.py` to generate it.")
else:
    policy_rows = rl_policy.get("policy", [])
    policy_df = pd.DataFrame(policy_rows)
    if not policy_df.empty:
        policy_df["agrees_with_rule"] = policy_df["action"] == policy_df["rule_action"]
        disagreements = int((~policy_df["agrees_with_rule"]).sum())
        deferred = int(policy_df["fell_back_to_rule"].sum()) if "fell_back_to_rule" in policy_df else 0
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("States in the policy", len(policy_df))
        c2.metric("States where the agent differs", disagreements)
        c3.metric("States deferring to the rule", deferred)
        c4.metric("Actions", len(rl_policy.get("actions", [])))
        st.caption(f"Reading from: `{rl_policy_path}`")
        show_only_diff = st.checkbox("Show only states where the agent differs from the rule", value=False)
        view = policy_df[~policy_df["agrees_with_rule"]] if show_only_diff else policy_df
        columns = ["severity", "confidence", "cost", "action", "rule_action", "agrees_with_rule"]
        for extra in ("training_visits", "fell_back_to_rule"):
            if extra in view.columns:
                columns.append(extra)
        st.dataframe(
            view[columns],
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# Explainable AI (cahier section 8 bonus: "interpretabilite avec SHAP")
#
# Everything here is read from artefacts produced by blue/detection/explain_shap.py.
# Nothing is recomputed on page load and nothing is fabricated: if the artefacts are
# missing the section says how to generate them instead of showing placeholder values.
# ---------------------------------------------------------------------------
st.subheader("Explainable AI: why did the model decide that?")

shap_report, shap_local, shap_path = load_shap()

if shap_report is None:
    st.info(
        "No SHAP artefacts found. Generate them with "
        "`python blue/detection/explain_shap.py` (needs the tuned models from "
        "`optimize_models.py` and the processed dataset)."
    )
else:
    st.caption(f"Reading from: `{shap_path}`")
    explained = [m for m, v in shap_report.get("models", {}).items() if "global_importance" in v]

    if not explained:
        st.warning("The SHAP report contains no successful explanations.")
    else:
        tab_global, tab_local, tab_fp, tab_limits = st.tabs(
            ["Global importance", "Explain one alert", "False positives", "Limitations"]
        )

        with tab_global:
            model_choice = st.selectbox("Model", explained, key="shap_global_model")
            info = shap_report["models"][model_choice]
            c1, c2, c3 = st.columns(3)
            c1.metric("Explainer", info.get("explainer", "?").split(" ")[0])
            c2.metric("Rows explained", info.get("rows_explained", 0))
            c3.metric("Compute time", f"{info.get('seconds', 0)}s")

            if info.get("interpretation_warning"):
                st.warning(info["interpretation_warning"])

            importance = pd.DataFrame(info["global_importance"])
            st.dataframe(
                importance[["feature", "mean_abs_shap", "mean_shap", "direction",
                            "attribution_shared_with_redundant_features"]],
                use_container_width=True, hide_index=True,
            )
            for suffix, caption in (("global_bar", "Mean absolute SHAP: which features matter most"),
                                    ("beeswarm", "Feature value against impact: direction, not just magnitude")):
                figure = shap_figure_path(f"{model_choice}_{suffix}.png")
                if figure is not None:
                    st.image(str(figure), caption=caption, use_container_width=True)

        with tab_local:
            if not shap_local:
                st.info("No cached per-alert explanations. Rerun `explain_shap.py`.")
            else:
                model_choice = st.selectbox("Model", list(shap_local), key="shap_local_model")
                entries = shap_local[model_choice]
                labels = {
                    f"row {e['row']}  |  model output {e['model_output_estimate']:.3f}  |  "
                    f"true label {'ATTACK' if e['true_label'] == 1 else 'benign'}": e
                    for e in entries
                }
                chosen = labels[st.selectbox("Flow to explain", list(labels), key="shap_local_row")]

                m1, m2, m3 = st.columns(3)
                m1.metric("Baseline (average output)", f"{chosen['base_value']:.3f}")
                m2.metric("Sum of contributions", f"{chosen['shap_sum']:+.3f}")
                m3.metric("Model output", f"{chosen['model_output_estimate']:.3f}")

                st.markdown(f"**In plain terms:** {chosen['narrative']}")
                st.caption(
                    "Generated from this flow's actual SHAP values and feature values, "
                    "not from a template."
                )

                contributions = pd.DataFrame(chosen["top_contributions"])
                st.dataframe(contributions, use_container_width=True, hide_index=True)
                # Signed bar: the closest thing to a waterfall that renders natively.
                st.bar_chart(contributions.set_index("feature")["shap"])
                st.caption(
                    "Bars above zero pushed this flow towards 'attack', bars below towards "
                    "'benign'. Baseline plus the sum of all contributions equals the model output."
                )

        with tab_fp:
            with_fp = [m for m in explained if "false_positive_explanation" in shap_report["models"][m]]
            if not with_fp:
                st.info("No false-positive explanations in the current artefacts.")
            else:
                model_choice = st.selectbox("Model", with_fp, key="shap_fp_model")
                fp = shap_report["models"][model_choice]["false_positive_explanation"]
                c1, c2 = st.columns(2)
                c1.metric("False positives in sample", fp["false_positives_in_sample"])
                c2.metric("Correct benign in sample", fp["correct_benign_in_sample"])
                st.markdown(
                    "**What pushes legitimate traffic over the line.** Positive gap means the "
                    "feature contributed more towards 'attack' for false positives than for "
                    "benign traffic the model got right."
                )
                st.dataframe(
                    pd.DataFrame(fp["features_pushing_benign_over_the_line"]),
                    use_container_width=True, hide_index=True,
                )

        with tab_limits:
            st.markdown("**What a SHAP value is, and is not.**")
            for key, text in shap_report.get("limitations", {}).items():
                st.markdown(f"- **{key.replace('_', ' ')}**: {text}")
            st.caption(
                f"Background drawn from {shap_report.get('background_rows', '?')} training rows. "
                f"{shap_report.get('background_source', '')}"
            )
