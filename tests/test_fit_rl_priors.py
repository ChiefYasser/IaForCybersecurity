"""Tests for measuring the RL priors from real detector output."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "blue" / "soar") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "blue" / "soar"))

import fit_rl_priors as fp


class TestBuckets:
    @pytest.mark.parametrize(
        "max_prob,votes,is_attack,is_anomaly,expected",
        [
            (0.90, 3, True, False, "critical"),
            (0.90, 1, True, False, "critical"),
            (0.60, 1, True, False, "high"),
            (0.70, 0, False, True, "high"),
            (0.10, 0, False, True, "low"),
            (0.10, 0, False, False, "info"),
        ],
    )
    def test_severity_matches_predict_alerts(self, max_prob, votes, is_attack, is_anomaly, expected):
        assert fp.compute_severity(max_prob, votes, is_attack, is_anomaly) == expected

    def test_info_and_low_share_the_agents_lowest_bucket(self):
        assert fp.severity_bucket("info") == fp.severity_bucket("low") == 0
        assert fp.severity_bucket("high") == 1
        assert fp.severity_bucket("critical") == 2

    @pytest.mark.parametrize(
        "prob,expected", [(0.95, 2), (0.85, 2), (0.60, 1), (0.50, 1), (0.49, 0), (0.0, 0)]
    )
    def test_confidence_edges(self, prob, expected):
        assert fp.confidence_bucket(prob) == expected


class TestCellMeasurement:
    @pytest.fixture
    def preds(self):
        # Four rows: two confident attacks, one weak signal, one quiet.
        return {
            "lr_prob": np.array([0.95, 0.92, 0.55, 0.05]),
            "rf_prob": np.array([0.97, 0.90, 0.40, 0.02]),
            "mlp_prob": np.array([0.93, 0.88, 0.30, 0.01]),
            "lr_pred": np.array([1, 1, 0, 0]),
            "rf_pred": np.array([1, 1, 0, 0]),
            "mlp_pred": np.array([1, 1, 0, 0]),
            "iso_pred": np.array([0, 0, 1, 0]),
        }

    def test_shapes_and_normalisation(self, preds):
        out = fp.build_cells(preds, np.array([1, 1, 0, 0]))
        assert out["counts"].shape == (3, 3)
        assert out["attack_prior"].shape == (3, 3)
        assert out["cell_mix"].sum() == pytest.approx(1.0)
        assert out["total"] == 4

    def test_attack_prior_is_the_measured_rate(self, preds):
        out = fp.build_cells(preds, np.array([1, 1, 0, 0]))
        # Both confident attack rows land in the same cell and are both real attacks.
        s, c = fp.severity_bucket("critical"), fp.confidence_bucket(0.97)
        assert out["counts"][s, c] == 2
        assert out["attack_prior"][s, c] == pytest.approx(1.0)

    def test_unseen_cells_get_the_overall_rate_not_zero(self, preds):
        """Telling the agent an unobserved cell is definitely benign would be wrong."""
        y = np.array([1, 1, 0, 0])
        out = fp.build_cells(preds, y)
        empty = out["counts"] == 0
        assert empty.any()
        assert np.allclose(out["attack_prior"][empty], y.mean())

    def test_every_row_is_counted_exactly_once(self, preds):
        out = fp.build_cells(preds, np.array([1, 1, 0, 0]))
        assert int(out["counts"].sum()) == 4

    def test_attack_prior_stays_a_probability(self, preds):
        out = fp.build_cells(preds, np.array([1, 1, 0, 0]))
        assert np.all(out["attack_prior"] >= 0.0)
        assert np.all(out["attack_prior"] <= 1.0)
