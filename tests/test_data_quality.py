"""Tests for the Blue data pipeline and the unseen-trace evaluation.

These cover the audit fixes: cross-partition duplicate leakage (B5), training-only
imputation (B4), and the ground-truth labelling that made the original S5 report
meaningless (R2, C2, C3).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "blue" / "data", REPO_ROOT / "blue" / "detection"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import preprocess  # noqa: E402


def frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


@pytest.fixture
def tiny():
    return frame(
        [
            {"id": 1, "dur": 1.0, "proto": "tcp", "label": 0, "attack_cat": "Normal"},
            {"id": 2, "dur": 2.0, "proto": "udp", "label": 1, "attack_cat": "DoS"},
            {"id": 3, "dur": 2.0, "proto": "udp", "label": 1, "attack_cat": "DoS"},
        ]
    )


class TestStructuralCleaning:
    def test_identifier_is_dropped(self, tiny):
        """B5: 'id' is a row counter and would leak row order into the model."""
        assert "id" not in preprocess.clean_structure(tiny).columns

    def test_imputation_is_not_applied_during_cleaning(self):
        """B4: cleaning must not fill values, or the statistic leaks across splits."""
        df = frame([{"dur": 1.0, "proto": "tcp", "label": 0, "attack_cat": "Normal"},
                    {"dur": None, "proto": "udp", "label": 1, "attack_cat": "DoS"}])
        cleaned = preprocess.clean_structure(df)
        assert cleaned["dur"].isna().sum() == 1

    def test_placeholder_categories_are_normalised(self):
        df = frame([{"dur": 1.0, "service": "-", "label": 0, "attack_cat": "Normal"},
                    {"dur": 1.0, "service": "  ", "label": 0, "attack_cat": "Normal"}])
        cleaned = preprocess.clean_structure(df)
        assert set(cleaned["service"]) == {"none", "unknown"}

    def test_infinities_become_missing_not_huge_numbers(self):
        df = frame([{"dur": np.inf, "proto": "tcp", "label": 0, "attack_cat": "Normal"}])
        assert preprocess.clean_structure(df)["dur"].isna().all()


class TestCrossPartitionDuplicates:
    """B5: the original pipeline deduplicated each file separately and missed these."""

    def test_rows_present_in_training_are_removed_from_test(self):
        train = frame([{"dur": 1.0, "proto": "tcp", "label": 0, "attack_cat": "Normal"},
                       {"dur": 2.0, "proto": "udp", "label": 1, "attack_cat": "DoS"}])
        test = frame([{"dur": 2.0, "proto": "udp", "label": 1, "attack_cat": "DoS"},
                      {"dur": 9.0, "proto": "tcp", "label": 0, "attack_cat": "Normal"}])
        cleaned, removed = preprocess.drop_cross_partition_duplicates(train, test)
        assert removed == 1
        assert len(cleaned) == 1
        assert cleaned.iloc[0]["dur"] == 9.0

    def test_a_disjoint_test_set_is_untouched(self):
        train = frame([{"dur": 1.0, "proto": "tcp", "label": 0, "attack_cat": "Normal"}])
        test = frame([{"dur": 5.0, "proto": "udp", "label": 1, "attack_cat": "DoS"}])
        cleaned, removed = preprocess.drop_cross_partition_duplicates(train, test)
        assert removed == 0
        assert len(cleaned) == 1

    def test_labels_are_ignored_when_matching(self):
        """A row with identical features is a duplicate even if its label differs."""
        train = frame([{"dur": 1.0, "proto": "tcp", "label": 0, "attack_cat": "Normal"}])
        test = frame([{"dur": 1.0, "proto": "tcp", "label": 1, "attack_cat": "DoS"}])
        _cleaned, removed = preprocess.drop_cross_partition_duplicates(train, test)
        assert removed == 1


class TestImputation:
    def test_medians_come_from_training_only(self):
        """B4: 'ajuster les transformations uniquement sur l'entrainement'."""
        train = frame([{"dur": 1.0}, {"dur": 3.0}])
        medians = preprocess.fit_medians(train, ["dur"])
        assert medians["dur"] == 2.0

        test = frame([{"dur": None}, {"dur": 100.0}])
        filled, count = preprocess.apply_medians(test, medians)
        assert count == 1
        # The gap is filled with the TRAINING median, not the test median of 100.
        assert filled["dur"].tolist() == [2.0, 100.0]

    def test_all_missing_column_falls_back_to_zero(self):
        medians = preprocess.fit_medians(frame([{"dur": None}, {"dur": None}]), ["dur"])
        assert medians["dur"] == 0.0


class TestClassBalance:
    def test_reports_counts_and_share(self):
        df = frame([{"label": 1}, {"label": 1}, {"label": 0}])
        out = preprocess.class_balance(df)
        assert out == {"normal": 1, "attack": 2, "attack_share": 0.6667}

    def test_empty_frame_does_not_divide_by_zero(self):
        out = preprocess.class_balance(frame([{"label": 1}]).iloc[0:0])
        assert out["attack_share"] == 0.0


class TestGroundTruthLabelling:
    """The S5 defect: Suricata anomaly events were being counted as confirmed attacks."""

    @pytest.fixture(autouse=True)
    def _import(self):
        import evaluate_unseen

        self.ev = evaluate_unseen

    def test_anomaly_events_are_no_longer_treated_as_attacks(self):
        record = {"event_type": "anomaly", "src_ip": "10.0.0.9"}
        assert self.ev.infer_ground_truth(record, set(), None) is None

    def test_alert_events_are_no_longer_treated_as_attacks(self):
        record = {"event_type": "alert", "src_ip": "10.0.0.9"}
        assert self.ev.infer_ground_truth(record, set(), None) is None

    def test_attacker_ip_labels_positively(self):
        attackers = {"10.0.0.9"}
        assert self.ev.infer_ground_truth({"src_ip": "10.0.0.9"}, attackers) == 1
        assert self.ev.infer_ground_truth({"src_ip": "10.0.0.1"}, attackers) == 0

    def test_an_explicit_label_in_the_trace_wins(self):
        assert self.ev.infer_ground_truth({"label": 1, "src_ip": "10.0.0.1"}, {"10.0.0.9"}) == 1

    def test_scenario_windows_label_by_time(self):
        windows = self.ev.parse_attack_windows(
            "2026-11-29T10:00:00+0000/2026-11-29T10:10:00+0000"
        )
        inside = {"timestamp": "2026-11-29T10:05:00.000000+0000"}
        outside = {"timestamp": "2026-11-29T11:30:00.000000+0000"}
        assert self.ev.infer_ground_truth(inside, set(), windows) == 1
        assert self.ev.infer_ground_truth(outside, set(), windows) == 0

    def test_flow_is_labelled_by_start_not_log_time(self):
        windows = self.ev.parse_attack_windows(
            "2026-11-29T10:00:00+0000/2026-11-29T10:10:00+0000"
        )
        started_inside = {
            "timestamp": "2026-11-29T10:11:00.000000+0000",
            "flow": {"start": "2026-11-29T10:09:59.000000+0000"},
        }
        logged_inside = {
            "timestamp": "2026-11-29T10:00:30.000000+0000",
            "flow": {"start": "2026-11-29T09:59:00.000000+0000"},
        }
        assert self.ev.infer_ground_truth(started_inside, set(), windows) == 1
        assert self.ev.infer_ground_truth(logged_inside, set(), windows) == 0

    def test_malformed_window_is_rejected(self):
        with pytest.raises(ValueError):
            self.ev.parse_attack_windows("not-a-window")

    def test_backwards_window_is_rejected(self):
        with pytest.raises(ValueError, match="ends before it starts"):
            self.ev.parse_attack_windows(
                "2026-11-29T11:00:00+0000/2026-11-29T10:00:00+0000"
            )

    def test_suricata_timestamp_format_parses(self):
        assert self.ev.parse_eve_timestamp("2026-11-29T10:05:00.000000+0000") is not None
        assert self.ev.parse_eve_timestamp("nonsense") is None


class TestDegenerateLabelGuard:
    """This guard is what would have stopped the original S5 report being published."""

    @pytest.fixture(autouse=True)
    def _import(self):
        import evaluate_unseen

        self.ev = evaluate_unseen

    def test_the_original_s5_split_is_rejected(self):
        """2016 attack against 2 normal, which produced the F1 0.9995 artefact."""
        y = np.array([1] * 2016 + [0] * 2)
        with pytest.raises(ValueError, match="Degenerate ground truth"):
            self.ev.check_label_balance(y)

    def test_an_all_one_class_split_is_rejected(self):
        with pytest.raises(ValueError, match="Degenerate ground truth"):
            self.ev.check_label_balance(np.ones(500, dtype=int))

    def test_a_balanced_split_passes(self):
        y = np.array([1] * 300 + [0] * 300)
        self.ev.check_label_balance(y)

    def test_a_realistic_imbalance_still_passes(self):
        y = np.array([1] * 100 + [0] * 900)
        self.ev.check_label_balance(y)

    def test_empty_input_is_rejected(self):
        with pytest.raises(ValueError, match="No flows"):
            self.ev.check_label_balance(np.array([], dtype=int))

    def test_the_message_names_the_actual_counts(self):
        y = np.array([1] * 2016 + [0] * 2)
        with pytest.raises(ValueError) as excinfo:
            self.ev.check_label_balance(y)
        assert "2016 attack / 2 normal" in str(excinfo.value)


class TestThresholdBudget:
    @pytest.fixture(autouse=True)
    def _import(self):
        import train_baselines

        self.tb = train_baselines

    def test_budget_lowers_the_false_positive_rate(self):
        rng = np.random.default_rng(0)
        y = np.array([0] * 600 + [1] * 400)
        probs = np.concatenate([rng.beta(2, 5, 600), rng.beta(5, 2, 400)])

        def fpr_at(th):
            preds = (probs >= th).astype(int)
            return float(np.sum(preds[y == 0] == 1) / np.sum(y == 0))

        unconstrained = self.tb.find_best_threshold(y, probs)
        budgeted = self.tb.find_best_threshold(y, probs, max_fpr=0.10)
        assert fpr_at(budgeted) <= 0.10
        assert budgeted >= unconstrained

    def test_default_behaviour_is_unchanged(self):
        rng = np.random.default_rng(1)
        y = np.array([0] * 300 + [1] * 300)
        probs = np.concatenate([rng.beta(2, 5, 300), rng.beta(5, 2, 300)])
        assert 0.2 <= self.tb.find_best_threshold(y, probs) <= 0.8
