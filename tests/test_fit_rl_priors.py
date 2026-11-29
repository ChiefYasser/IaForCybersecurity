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
        "spread,expected",
        [(0.00, 2), (0.05, 2), (0.10, 1), (0.20, 1), (0.30, 0), (0.90, 0)],
    )
    def test_agreement_buckets(self, spread, expected):
        """Small spread means the models agree, which is high confidence."""
        assert fp.confidence_bucket(spread, (0.07, 0.22)) == expected

    def test_confidence_is_not_a_function_of_max_prob(self):
        """The whole point of the change: two rows with the same max_prob but
        different agreement must land in different confidence buckets."""
        edges = (0.07, 0.22)
        agreeing = 0.95 - 0.93   # three models all near 0.95
        arguing = 0.95 - 0.20    # one model shouting, two quiet
        assert fp.confidence_bucket(agreeing, edges) != fp.confidence_bucket(arguing, edges)

    def test_edges_are_the_terciles_of_the_observed_spread(self):
        spreads = np.linspace(0.0, 1.0, 1001)
        low, high = fp.agreement_edges(spreads)
        assert low == pytest.approx(0.34, abs=0.01)
        assert high == pytest.approx(0.67, abs=0.01)
        assert low < high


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
        """Every populated cell's prior is exactly its own attack count over its rows."""
        out = fp.build_cells(preds, np.array([1, 1, 0, 0]))
        populated = out["counts"] > 0
        expected = out["attacks"][populated] / out["counts"][populated]
        np.testing.assert_allclose(out["attack_prior"][populated], expected)
        # And the attacks are where the labels say they are.
        assert int(out["attacks"].sum()) == 2

    def test_measured_edges_are_reported_for_the_dashboard(self, preds):
        out = fp.build_cells(preds, np.array([1, 1, 0, 0]))
        low, high = out["agreement_edges"]
        assert low <= high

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
