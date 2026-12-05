"""Tests for the dashboard, including the advisory RL panel (section 8 bonus).

dashboard/app.py is a Streamlit script, so it runs its UI calls at import time. The
fake_streamlit fixture replaces the library with a mock, which lets the data handling
and the RL state mapping be tested without a browser or a running server.
"""

import importlib
import json
import sys
from pathlib import Path

import pytest


def load_app(lab_logs, monkeypatch, with_audit: bool = True, with_policy: bool = True):
    """Import dashboard/app.py against a temporary logs directory."""
    monkeypatch.setenv("AICYBER_EVE_LOG", str(lab_logs["eve"]))
    monkeypatch.setenv("AICYBER_AI_ALERTS_LOG", str(lab_logs["alerts"]))
    monkeypatch.setenv("AICYBER_AUDIT_LOG", str(lab_logs["audit"]))
    monkeypatch.setenv(
        "AICYBER_RL_POLICY",
        str(lab_logs["policy"] if with_policy else lab_logs["dir"] / "absent.json"),
    )

    if with_audit:
        entry = {
            "timestamp": "2026-11-29T10:00:00+00:00",
            "event": {"line_no": 1, "src_ip": "10.0.0.1"},
            "prediction": {"is_attack": True, "attack_category": "Reconnaissance"},
            "priority": "P1-Critical",
            "playbook": "playbook_1_simulate_isolate_source",
            "human_decision": "deferred",
            "simulated_result": "SIMULATED_SKIPPED",
        }
        lab_logs["audit"].write_text(json.dumps(entry) + "\n", encoding="utf-8")

    repo_root = Path(__file__).resolve().parents[1]
    dashboard_dir = repo_root / "dashboard"
    if str(dashboard_dir) not in sys.path:
        sys.path.insert(0, str(dashboard_dir))

    sys.modules.pop("app", None)
    return importlib.import_module("app")


class TestDashboardImports:
    def test_app_runs_end_to_end_against_real_log_files(self, lab_logs, monkeypatch, fake_streamlit):
        """A smoke test: the whole script executes without raising."""
        app = load_app(lab_logs, monkeypatch)
        assert app is not None
        # The page identity is rendered as a styled header rather than st.title, so the
        # smoke test checks that the header actually reached the page.
        rendered = " ".join(
            str(call.args[0]) for call in fake_streamlit.markdown.call_args_list if call.args
        )
        assert "AI Cyber Lab" in rendered
        assert "app-header" in rendered

    def test_every_section_is_labelled_with_its_requirement(self, lab_logs, monkeypatch, fake_streamlit):
        """Each section names the cahier requirement it answers, for the demo and the report."""
        load_app(lab_logs, monkeypatch)
        rendered = " ".join(
            str(call.args[0]) for call in fake_streamlit.markdown.call_args_list if call.args
        )
        for requirement in ("D1", "D2", "D5", "7.6"):
            assert requirement in rendered, f"no section labelled {requirement}"

    def test_app_survives_a_missing_audit_log(self, lab_logs, monkeypatch, fake_streamlit):
        app = load_app(lab_logs, monkeypatch, with_audit=False)
        assert app is not None

    def test_app_survives_a_missing_rl_policy(self, lab_logs, monkeypatch, fake_streamlit):
        app = load_app(lab_logs, monkeypatch, with_policy=False)
        policy, path = app.load_rl_policy()
        assert policy is None or path is not None


class TestRlStateMapping:
    @pytest.fixture
    def app(self, lab_logs, monkeypatch, fake_streamlit):
        return load_app(lab_logs, monkeypatch)

    @pytest.mark.parametrize(
        "severity,expected",
        [("critical", "critical"), ("high", "high"), ("medium", "high"), ("low", "low"), ("info", "low")],
    )
    def test_severity_buckets(self, app, alert_record, severity, expected):
        alert_record["detection"]["severity"] = severity
        state = app.alert_to_rl_state(alert_record, [])
        assert state["severity"] == expected

    @pytest.mark.parametrize(
        "scores,expected",
        [
            ({"logreg_prob": 0.90, "rf_prob": 0.90, "mlp_prob": 0.90}, "high"),
            ({"logreg_prob": 0.90, "rf_prob": 0.88, "mlp_prob": 0.87}, "high"),
            ({"logreg_prob": 0.90, "rf_prob": 0.80, "mlp_prob": 0.78}, "medium"),
            ({"logreg_prob": 0.90, "rf_prob": 0.30, "mlp_prob": 0.10}, "low"),
            ({"logreg_prob": 0.20, "rf_prob": 0.19, "mlp_prob": 0.18}, "high"),
        ],
    )
    def test_confidence_is_ensemble_agreement(self, app, alert_record, scores, expected):
        """Agreement, not loudness: three models at 0.19 are confident, one at 0.90
        shouting over two quiet ones is not."""
        alert_record["detection"]["scores"] = scores
        state = app.alert_to_rl_state(alert_record, [], (0.07, 0.22))
        assert state["confidence"] == expected

    def test_confidence_is_independent_of_max_prob(self, app, alert_record):
        """This is the defect that left four of nine state cells permanently empty."""
        alert_record["detection"]["scores"] = {"logreg_prob": 0.95, "rf_prob": 0.94, "mlp_prob": 0.93}
        agreeing = app.alert_to_rl_state(alert_record, [], (0.07, 0.22))["confidence"]
        alert_record["detection"]["scores"] = {"logreg_prob": 0.95, "rf_prob": 0.30, "mlp_prob": 0.10}
        arguing = app.alert_to_rl_state(alert_record, [], (0.07, 0.22))["confidence"]
        assert agreeing != arguing

    def test_fitted_edges_override_the_defaults(self, app, alert_record):
        alert_record["detection"]["scores"] = {"logreg_prob": 0.9, "rf_prob": 0.75, "mlp_prob": 0.75}
        wide = app.alert_to_rl_state(alert_record, [], (0.50, 0.80))["confidence"]
        narrow = app.alert_to_rl_state(alert_record, [], (0.01, 0.05))["confidence"]
        assert wide == "high"
        assert narrow == "low"

    @pytest.mark.parametrize("deferred,expected", [(0, "cheap"), (2, "cheap"), (3, "moderate"), (6, "moderate"), (7, "expensive")])
    def test_cost_tracks_the_deferred_backlog(self, app, deferred, expected):
        audit = [{"human_decision": "deferred"} for _ in range(deferred)]
        audit += [{"human_decision": "approved"} for _ in range(5)]
        assert app.rl_cost_level(audit) == expected

    def test_state_has_the_three_required_dimensions(self, app, alert_record):
        state = app.alert_to_rl_state(alert_record, [])
        assert set(state) >= {"severity", "confidence", "cost"}

    def test_a_malformed_alert_still_maps_to_a_valid_state(self, app):
        state = app.alert_to_rl_state({}, [])
        assert state["severity"] == "low"
        # No scores means zero spread, which reads as full agreement.
        assert state["confidence"] in {"low", "medium", "high"}
        assert state["cost"] in {"cheap", "moderate", "expensive"}


class TestRlRecommendation:
    @pytest.fixture
    def app(self, lab_logs, monkeypatch, fake_streamlit):
        return load_app(lab_logs, monkeypatch)

    def test_policy_is_loaded_from_the_configured_path(self, app, lab_logs):
        policy, path = app.load_rl_policy()
        assert policy is not None
        assert path == lab_logs["policy"]
        assert len(policy["policy"]) == 27

    def test_lookup_finds_the_matching_state(self, app):
        policy, _path = app.load_rl_policy()
        row = app.rl_recommendation(policy, {"severity": "critical", "confidence": "high", "cost": "cheap"})
        assert row is not None
        assert row["action"] == "escalate"

    def test_lookup_returns_none_without_a_policy(self, app):
        assert app.rl_recommendation(None, {"severity": "low", "confidence": "low", "cost": "cheap"}) is None

    def test_lookup_returns_none_for_an_unknown_state(self, app):
        policy, _path = app.load_rl_policy()
        assert app.rl_recommendation(policy, {"severity": "nope", "confidence": "low", "cost": "cheap"}) is None

    def test_every_live_alert_maps_onto_a_state_the_agent_knows(self, app, alert_record):
        """No live alert may fall through the advisory panel."""
        policy, _path = app.load_rl_policy()
        for severity in ("info", "low", "medium", "high", "critical"):
            for prob in (0.1, 0.5, 0.6, 0.9, 1.0):
                for deferred in (0, 4, 9):
                    alert_record["detection"]["severity"] = severity
                    alert_record["detection"]["scores"] = {"logreg_prob": prob, "rf_prob": 0.0, "mlp_prob": 0.0}
                    audit = [{"human_decision": "deferred"}] * deferred
                    state = app.alert_to_rl_state(alert_record, audit)
                    assert app.rl_recommendation(policy, state) is not None


class TestAlertTriage:
    @pytest.fixture
    def app(self, lab_logs, monkeypatch, fake_streamlit):
        return load_app(lab_logs, monkeypatch)

    def test_confirmed_attacks_are_actionable(self, app, alert_record):
        assert app.is_attack_or_suspicious(alert_record) is True

    def test_quiet_rows_are_not_actionable(self, app, alert_record):
        alert_record["detection"].update({"is_attack": False, "severity": "low", "ensemble_votes": 0})
        alert_record["detection"]["scores"] = {"logreg_prob": 0.1, "rf_prob": 0.1, "mlp_prob": 0.1}
        assert app.is_attack_or_suspicious(alert_record) is False

    def test_dashboard_and_playbooks_agree_on_priority(self, app, alert_record):
        """Two copies of the rule exist, so they must not drift apart."""
        import playbooks

        for severity in ("low", "medium", "high", "critical"):
            for votes in (0, 1, 2, 3, 4):
                for is_attack in (True, False):
                    alert_record["detection"].update(
                        {"severity": severity, "ensemble_votes": votes, "is_attack": is_attack}
                    )
                    assert (
                        app.prioritize_alert(alert_record)["priority"]
                        == playbooks.prioritize_alert(alert_record)["priority"]
                    )
                    assert (
                        app.prioritize_alert(alert_record)["playbook"]
                        == playbooks.prioritize_alert(alert_record)["playbook"]
                    )
