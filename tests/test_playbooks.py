"""Tests for SOAR prioritisation and the D4 simulated actions."""

import json

import pytest

import playbooks


def make_alert(**overrides) -> dict:
    detection = {
        "is_attack": True,
        "is_anomaly": False,
        "severity": "critical",
        "attack_category": "Reconnaissance",
        "ensemble_votes": 4,
    }
    detection.update(overrides.pop("detection", {}))
    record = {
        "line_no": 7,
        "src_ip": "10.0.0.7",
        "dest_ip": "172.18.0.3",
        "dest_port": 3000,
        "suricata_signature": "LAB possible port scan",
        "detection": detection,
    }
    record.update(overrides)
    return record


class TestPrioritisation:
    def test_critical_attack_is_p1_and_isolates(self):
        prio = playbooks.prioritize_alert(make_alert())
        assert prio["priority"] == "P1-Critical"
        assert prio["playbook"] == "playbook_1_simulate_isolate_source"

    def test_three_votes_reaches_p1_even_without_critical_severity(self):
        prio = playbooks.prioritize_alert(make_alert(detection={"severity": "high", "ensemble_votes": 3}))
        assert prio["priority"] == "P1-Critical"

    def test_medium_severity_non_attack_is_p2(self):
        prio = playbooks.prioritize_alert(
            make_alert(detection={"is_attack": False, "severity": "medium", "ensemble_votes": 1})
        )
        assert prio["priority"] == "P2-High"
        assert prio["playbook"] == "playbook_2_simulate_throttle_target"

    def test_quiet_anomaly_is_p3(self):
        prio = playbooks.prioritize_alert(
            make_alert(detection={"is_attack": False, "severity": "low", "ensemble_votes": 0})
        )
        assert prio["priority"] == "P3-Low"

    def test_missing_detection_block_does_not_crash(self):
        prio = playbooks.prioritize_alert({"line_no": 1})
        assert prio["priority"] == "P3-Low"

    def test_justification_records_the_inputs(self):
        prio = playbooks.prioritize_alert(make_alert())
        assert "severity=critical" in prio["justification"]
        assert "votes=4" in prio["justification"]


class TestSimulatedActions:
    """Requirement D4: open a ticket, request analysis, propose a mock block, escalate."""

    def test_all_four_action_types_exist(self):
        assert set(playbooks.SIMULATED_ACTION_TYPES) == {
            "open_ticket",
            "request_analysis",
            "propose_mock_block",
            "escalate_to_analyst",
        }

    def test_isolate_playbook_blocks_and_escalates(self):
        actions = playbooks.build_simulated_actions(
            "playbook_1_simulate_isolate_source", make_alert(), "P1-Critical", "approved"
        )
        types = [a["type"] for a in actions]
        assert types == ["open_ticket", "propose_mock_block", "escalate_to_analyst"]
        assert all(a["status"] == "SIMULATED_EXECUTED" for a in actions)

    def test_throttle_playbook_requests_analysis(self):
        actions = playbooks.build_simulated_actions(
            "playbook_2_simulate_throttle_target", make_alert(), "P2-High", "approved"
        )
        types = [a["type"] for a in actions]
        assert types == ["open_ticket", "request_analysis", "propose_mock_block"]

    @pytest.mark.parametrize("decision", ["rejected", "deferred"])
    def test_without_approval_only_the_ticket_runs(self, decision):
        actions = playbooks.build_simulated_actions(
            "playbook_1_simulate_isolate_source", make_alert(), "P1-Critical", decision
        )
        executed = [a for a in actions if a["status"] == "SIMULATED_EXECUTED"]
        skipped = [a for a in actions if a["status"] == "SIMULATED_SKIPPED"]
        assert [a["type"] for a in executed] == ["open_ticket"]
        assert len(skipped) == 2
        assert all(decision in a["reason"] for a in skipped)

    def test_ticket_reference_is_stable_and_tied_to_the_line(self):
        alert = make_alert()
        assert playbooks.ticket_reference(alert) == "LAB-7"
        assert playbooks.ticket_reference(alert) == playbooks.ticket_reference(alert)

    def test_ticket_reference_handles_a_missing_line_number(self):
        assert playbooks.ticket_reference({}) == "LAB-UNKNOWN"

    def test_actions_name_the_endpoints_involved(self):
        actions = playbooks.build_simulated_actions(
            "playbook_2_simulate_throttle_target", make_alert(), "P2-High", "approved"
        )
        joined = " ".join(a["detail"] for a in actions)
        assert "10.0.0.7" in joined
        assert "172.18.0.3" in joined

    def test_nothing_claims_a_real_action_was_taken(self):
        """Every response must stay simulated, per the golden rule in section 3."""
        for playbook in ("playbook_1_simulate_isolate_source", "playbook_2_simulate_throttle_target"):
            actions = playbooks.build_simulated_actions(playbook, make_alert(), "P1-Critical", "approved")
            for action in actions:
                assert action["status"].startswith("SIMULATED_")


class TestAuditTrail:
    def test_end_to_end_run_writes_a_complete_audit_record(self, tmp_path, monkeypatch):
        alerts_path = tmp_path / "ai_alerts.jsonl"
        audit_path = tmp_path / "soar_audit.jsonl"
        alerts_path.write_text(json.dumps(make_alert()) + "\n", encoding="utf-8")

        monkeypatch.setattr(
            "sys.argv",
            [
                "playbooks.py",
                "--alerts-path",
                str(alerts_path),
                "--audit-path",
                str(audit_path),
                "--auto-decision",
                "approve",
            ],
        )
        playbooks.main()

        records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line]
        assert len(records) == 1
        record = records[0]

        # Requirement D5: timestamp, event, prediction, justification, human decision,
        # simulated result.
        for key in (
            "timestamp",
            "event",
            "prediction",
            "justification",
            "human_decision",
            "simulated_result",
            "simulated_actions",
        ):
            assert key in record

        assert record["human_decision"] == "approved"
        assert record["event"]["src_ip"] == "10.0.0.7"
        assert len(record["simulated_actions"]) == 3

    def test_rejected_decision_is_recorded_as_skipped(self, tmp_path, monkeypatch):
        alerts_path = tmp_path / "ai_alerts.jsonl"
        audit_path = tmp_path / "soar_audit.jsonl"
        alerts_path.write_text(json.dumps(make_alert()) + "\n", encoding="utf-8")

        monkeypatch.setattr(
            "sys.argv",
            [
                "playbooks.py",
                "--alerts-path",
                str(alerts_path),
                "--audit-path",
                str(audit_path),
                "--auto-decision",
                "reject",
            ],
        )
        playbooks.main()

        record = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[0])
        assert record["human_decision"] == "rejected"
        assert "SIMULATED_SKIPPED" in record["simulated_result"]

    def test_non_attack_rows_are_filtered_out_by_default(self, tmp_path):
        alerts_path = tmp_path / "ai_alerts.jsonl"
        quiet = make_alert(detection={"is_attack": False})
        alerts_path.write_text(json.dumps(quiet) + "\n" + json.dumps(make_alert()) + "\n", encoding="utf-8")

        assert len(playbooks.load_alerts(alerts_path, attacks_only=True)) == 1
        assert len(playbooks.load_alerts(alerts_path, attacks_only=False)) == 2

    def test_malformed_lines_are_skipped(self, tmp_path):
        alerts_path = tmp_path / "ai_alerts.jsonl"
        alerts_path.write_text("{not json\n\n" + json.dumps(make_alert()) + "\n", encoding="utf-8")
        assert len(playbooks.load_alerts(alerts_path)) == 1

    def test_missing_file_raises_a_clear_error(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            playbooks.load_alerts(tmp_path / "nope.jsonl")
