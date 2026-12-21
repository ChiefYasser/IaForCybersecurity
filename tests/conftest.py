"""Shared test fixtures.

The modules under test live in blue/soar and dashboard, neither of which is an
installed package, so the repository root and those folders go on sys.path here.
"""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

for extra in (REPO_ROOT, REPO_ROOT / "blue" / "soar"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def alert_record() -> dict:
    """A single AI alert shaped like a line of data/logs/ai_alerts.jsonl."""
    return {
        "line_no": 42,
        "timestamp": "2026-11-29T10:00:00Z",
        "event_type": "flow",
        "src_ip": "10.0.0.7",
        "dest_ip": "172.18.0.3",
        "dest_port": 3000,
        "suricata_signature": "LAB possible port scan",
        "detection": {
            "is_attack": True,
            "is_anomaly": True,
            "severity": "critical",
            "attack_category": "Reconnaissance",
            "ensemble_votes": 4,
            "scores": {
                "logreg_prob": 0.91,
                "rf_prob": 0.95,
                "mlp_prob": 0.88,
                "isoforest_anomaly_score": 0.7,
            },
        },
    }


@pytest.fixture
def lab_logs(tmp_path: Path, alert_record: dict) -> dict:
    """A miniature data/logs directory: eve.json, ai_alerts.jsonl and a policy file."""
    logs = tmp_path / "logs"
    logs.mkdir()

    events = [
        {
            "timestamp": f"2026-11-29T10:{i:02d}:00.000000+0000",
            "event_type": ["flow", "http", "alert", "dns"][i % 4],
            "src_ip": f"10.0.0.{i % 5 + 1}",
            "dest_ip": "172.18.0.3",
            "dest_port": 3000,
            **({"alert": {"signature": "LAB possible port scan", "severity": 2}} if i % 4 == 2 else {}),
        }
        for i in range(20)
    ]
    (logs / "eve.json").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    alerts = []
    for i in range(1, 6):
        record = json.loads(json.dumps(alert_record))
        record["line_no"] = i
        record["src_ip"] = f"10.0.0.{i}"
        alerts.append(record)
    (logs / "ai_alerts.jsonl").write_text("\n".join(json.dumps(a) for a in alerts) + "\n", encoding="utf-8")

    policy = {
        "actions": ["ignore", "analyze", "escalate"],
        "state_dimensions": {
            "severity": ["low", "high", "critical"],
            "confidence": ["low", "medium", "high"],
            "cost": ["cheap", "moderate", "expensive"],
        },
        "policy": [
            {
                "state": 0,
                "severity": severity,
                "confidence": confidence,
                "cost": cost,
                "action": "escalate" if severity == "critical" else "analyze",
                "rule_action": "escalate" if severity == "critical" else "analyze",
                "q_values": {"ignore": -1.0, "analyze": 2.0, "escalate": 3.0},
                "training_visits": 100,
            }
            for severity in ["low", "high", "critical"]
            for confidence in ["low", "medium", "high"]
            for cost in ["cheap", "moderate", "expensive"]
        ],
    }
    (logs / "b3_rl_policy.json").write_text(json.dumps(policy), encoding="utf-8")

    return {
        "dir": logs,
        "eve": logs / "eve.json",
        "alerts": logs / "ai_alerts.jsonl",
        "audit": logs / "soar_audit.jsonl",
        "policy": logs / "b3_rl_policy.json",
    }


@pytest.fixture
def fake_streamlit(monkeypatch):
    """Stub out streamlit so dashboard/app.py can be imported and smoke tested.

    Streamlit scripts run their UI calls at import time. Replacing the module with a
    mock lets the data handling in app.py be exercised without a browser or server.
    """
    stub = MagicMock()

    def columns(spec, **_kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        return [MagicMock() for _ in range(count)]

    def tabs(labels, **_kwargs):
        """st.tabs returns one context manager per label, unpacked by the caller."""
        made = []
        for _ in labels:
            tab = MagicMock()
            tab.__enter__ = MagicMock(return_value=tab)
            tab.__exit__ = MagicMock(return_value=False)
            made.append(tab)
        return made

    stub.columns.side_effect = columns
    stub.tabs.side_effect = tabs
    stub.checkbox.return_value = False
    stub.button.return_value = False
    # Selecting the first option keeps the decision panel on a deterministic alert.
    stub.selectbox.side_effect = lambda _label, options, **_kwargs: list(options)[0]
    stub.image.return_value = None
    stub.bar_chart.return_value = None

    monkeypatch.setitem(sys.modules, "streamlit", stub)
    return stub


def _stub_tensorflow() -> None:
    """Let modules that import Keras be tested without installing TensorFlow.

    blue/detection/evaluate_unseen.py imports keras at module level but only uses it to
    load a saved MLP. The pure functions under test here never touch it, so a stub keeps
    the suite fast instead of pulling in a 500 MB dependency.
    """
    if "tensorflow" in sys.modules:
        return
    tensorflow = MagicMock()
    sys.modules["tensorflow"] = tensorflow
    sys.modules["tensorflow.keras"] = tensorflow.keras


_stub_tensorflow()
