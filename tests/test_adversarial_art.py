"""Tests for the ART adversarial evaluation and defense (cahier E3, E4, E5, E6)."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

import adversarial_art as art_mod


@pytest.fixture(scope="module")
def synthetic():
    """A small tabular set shaped like the Suricata profile: numerics plus one-hots."""
    rng = np.random.default_rng(0)
    n = 900
    numerics = rng.normal(size=(n, 4)).astype(np.float32)

    proto = np.zeros((n, 3), dtype=np.float32)
    proto[np.arange(n), rng.integers(0, 3, size=n)] = 1.0
    state = np.zeros((n, 2), dtype=np.float32)
    state[np.arange(n), rng.integers(0, 2, size=n)] = 1.0

    X = np.hstack([numerics, proto, state]).astype(np.float32)
    y = (numerics[:, 0] + numerics[:, 1] > 0).astype(int)

    feature_names = ["dur", "spkts", "sbytes", "rate", "proto_tcp", "proto_udp", "proto_icmp", "state_CON", "state_FIN"]
    return {
        "X": X,
        "y": y,
        "feature_names": feature_names,
        "num_cols": ["dur", "spkts", "sbytes", "rate"],
        "cat_cols": ["proto", "state"],
    }


@pytest.fixture(scope="module")
def constraints(synthetic):
    return art_mod.build_constraints(
        synthetic["X"], synthetic["feature_names"], synthetic["num_cols"], synthetic["cat_cols"]
    )


class TestConstraints:
    def test_only_numeric_features_are_perturbable(self, constraints):
        assert constraints["numeric_index"] == [0, 1, 2, 3]
        assert constraints["mask"].tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 0]

    def test_onehot_groups_are_discovered_from_the_column_names(self, constraints):
        assert constraints["onehot_groups"] == {"proto": [4, 5, 6], "state": [7, 8]}

    def test_bounds_are_per_feature_and_never_degenerate(self, constraints, synthetic):
        assert constraints["lo"].shape == (synthetic["X"].shape[1],)
        assert np.all(constraints["hi"] > constraints["lo"])


class TestInputRepair:
    def test_out_of_range_values_are_clipped_back(self, constraints, synthetic):
        X = synthetic["X"][:10].copy()
        X[0, 0] = 1e6
        repaired, stats = art_mod.repair_inputs(X, constraints)
        assert repaired[0, 0] <= constraints["hi"][0]
        assert stats["values_clipped"] >= 1

    def test_broken_onehot_is_snapped_to_a_single_category(self, constraints, synthetic):
        X = synthetic["X"][:5].copy()
        X[0, 4:7] = [0.4, 0.6, 0.5]  # three active protocols at once, impossible
        repaired, stats = art_mod.repair_inputs(X, constraints)
        assert repaired[0, 4:7].sum() == pytest.approx(1.0)
        assert repaired[0, 4:7].max() == pytest.approx(1.0)
        assert stats["rows_with_onehot_repaired"] >= 1

    def test_clean_rows_are_left_alone(self, constraints, synthetic):
        X = synthetic["X"][:20].copy()
        repaired, stats = art_mod.repair_inputs(X, constraints)
        np.testing.assert_allclose(repaired, X)
        assert stats["values_clipped"] == 0
        assert stats["rows_with_onehot_repaired"] == 0

    def test_repair_does_not_mutate_its_input(self, constraints, synthetic):
        X = synthetic["X"][:5].copy()
        before = X.copy()
        art_mod.repair_inputs(X, constraints)
        np.testing.assert_allclose(X, before)


class TestThresholdAndMetrics:
    def test_threshold_is_inside_the_search_range(self):
        rng = np.random.default_rng(1)
        probs = rng.uniform(size=500)
        y = (probs > 0.5).astype(int)
        threshold = art_mod.tune_threshold(probs, y)
        assert 0.05 <= threshold <= 0.95

    def test_threshold_separates_a_clean_signal(self):
        probs = np.array([0.1, 0.2, 0.8, 0.9])
        y = np.array([0, 0, 1, 1])
        threshold = art_mod.tune_threshold(probs, y)
        predictions = (probs >= threshold).astype(int)
        np.testing.assert_array_equal(predictions, y)

    def test_summary_counts_the_confusion_matrix(self):
        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([1, 0, 1, 0])
        out = art_mod.summarise(y_true, y_pred)
        assert (out["tp"], out["fn"], out["fp"], out["tn"]) == (1, 1, 1, 1)
        assert out["recall"] == pytest.approx(0.5)
        assert out["fnr"] == pytest.approx(0.5)
        assert out["fpr"] == pytest.approx(0.5)

    def test_fnr_is_always_one_minus_recall(self):
        rng = np.random.default_rng(2)
        for _ in range(10):
            y_true = rng.integers(0, 2, size=50)
            y_pred = rng.integers(0, 2, size=50)
            out = art_mod.summarise(y_true, y_pred)
            assert out["fnr"] == pytest.approx(1.0 - out["recall"])


class TestArtAttacks:
    @pytest.fixture(scope="class")
    def fitted(self, synthetic, constraints):
        model = LogisticRegression(max_iter=500).fit(synthetic["X"], synthetic["y"])
        return model, art_mod.wrap(model, constraints)

    def test_benign_target_forces_class_zero(self):
        target = art_mod.benign_target(4)
        assert target.shape == (4, 2)
        assert np.all(target[:, 0] == 1.0)
        assert np.all(target[:, 1] == 0.0)

    @pytest.mark.parametrize("attack", ["fgsm", "pgd"])
    def test_attack_respects_every_domain_constraint(self, attack, fitted, synthetic, constraints):
        """E3: categorical columns frozen, all values inside their training range."""
        _model, classifier = fitted
        rows = synthetic["X"][synthetic["y"] == 1][:60]
        adv = art_mod.generate_attack(classifier, rows, constraints, attack, eps=0.5)

        check = art_mod.verify_constraints(rows, adv, constraints)
        assert check["constraints_respected"] is True
        assert check["categorical_values_modified"] == 0
        assert check["values_below_training_min"] == 0
        assert check["values_above_training_max"] == 0

    @pytest.mark.parametrize("attack", ["fgsm", "pgd"])
    def test_attack_actually_lowers_recall(self, attack, fitted, synthetic, constraints):
        model, classifier = fitted
        rows = synthetic["X"][synthetic["y"] == 1][:200]
        adv = art_mod.generate_attack(classifier, rows, constraints, attack, eps=0.8)

        clean = art_mod.attack_recall(model, 0.5, rows)
        attacked = art_mod.attack_recall(model, 0.5, adv)
        assert attacked["recall"] < clean["recall"]

    def test_a_bigger_budget_is_at_least_as_effective(self, fitted, synthetic, constraints):
        model, classifier = fitted
        rows = synthetic["X"][synthetic["y"] == 1][:200]
        small = art_mod.attack_recall(
            model, 0.5, art_mod.generate_attack(classifier, rows, constraints, "pgd", eps=0.1)
        )
        large = art_mod.attack_recall(
            model, 0.5, art_mod.generate_attack(classifier, rows, constraints, "pgd", eps=1.0)
        )
        assert large["recall"] <= small["recall"]

    def test_unknown_attack_name_is_rejected(self, fitted, synthetic, constraints):
        _model, classifier = fitted
        with pytest.raises(ValueError, match="Unknown white-box attack"):
            art_mod.generate_attack(classifier, synthetic["X"][:5], constraints, "nonsense", eps=0.1)

    def test_verify_constraints_detects_a_violation(self, synthetic, constraints):
        rows = synthetic["X"][:10].copy()
        tampered = rows.copy()
        tampered[0, 4] = 1.0 - tampered[0, 4]  # touch a frozen categorical column
        check = art_mod.verify_constraints(rows, tampered, constraints)
        assert check["constraints_respected"] is False
        assert check["categorical_values_modified"] >= 1


class TestDatasetLoading:
    def test_falls_back_to_the_committed_handover_test_set(self, repo_root, monkeypatch):
        """The script must work from a clean clone, where data/ is gitignored."""
        monkeypatch.chdir(repo_root)
        monkeypatch.setattr(art_mod, "PROCESSED_DATASET", repo_root / "does" / "not" / "exist.npz")

        data = art_mod.load_dataset(seed=3)
        assert "handover_d7" in data["source"]
        assert len(data["X_train"]) > 0
        assert len(data["X_cal"]) > 0
        assert len(data["X_eval"]) > 0
        assert data["X_train"].shape[1] == len(data["feature_names"])

    def test_splits_do_not_overlap(self, repo_root, monkeypatch):
        monkeypatch.chdir(repo_root)
        monkeypatch.setattr(art_mod, "PROCESSED_DATASET", repo_root / "nope.npz")
        data = art_mod.load_dataset(seed=3)
        total = len(data["X_train"]) + len(data["X_cal"]) + len(data["X_eval"])
        assert total == 55945

    def test_raises_when_no_data_is_available(self, tmp_path, monkeypatch):
        monkeypatch.setattr(art_mod, "PROCESSED_DATASET", tmp_path / "a.npz")
        monkeypatch.setattr(art_mod, "HANDOVER_TEST_SET", tmp_path / "b.npz")
        with pytest.raises(FileNotFoundError, match="Run blue/data/preprocess.py"):
            art_mod.load_dataset(seed=1)


class TestDefenseEffect:
    def test_adversarial_training_recovers_recall_under_attack(self, synthetic, constraints):
        """The E5 claim: the defense measurably reduces the false negative rate."""
        X, y = synthetic["X"], synthetic["y"]
        split = len(X) // 2
        X_train, y_train = X[:split], y[:split]
        X_eval, y_eval = X[split:], y[split:]

        baseline = LogisticRegression(max_iter=500).fit(X_train, y_train)
        classifier = art_mod.wrap(baseline, constraints)

        eval_attacks = X_eval[y_eval == 1]
        adv_eval = art_mod.generate_attack(classifier, eval_attacks, constraints, "pgd", eps=0.8)
        before = art_mod.attack_recall(baseline, 0.5, adv_eval)

        train_attacks = X_train[y_train == 1]
        adv_train = art_mod.generate_attack(classifier, train_attacks, constraints, "pgd", eps=0.8)
        defended = LogisticRegression(max_iter=500).fit(
            np.vstack([X_train, adv_train]),
            np.concatenate([y_train, np.ones(len(adv_train), dtype=int)]),
        )
        after = art_mod.attack_recall(defended, 0.5, art_mod.repair_inputs(adv_eval, constraints)[0])

        assert after["recall"] > before["recall"]
        assert after["fnr"] < before["fnr"]


class TestFeatureCoherence:
    """E3 coherence: a perturbed flow must not contradict its own packet and byte counts.

    The Red Team measured that the first version of the ART attack broke
    smean = sbytes/spkts in 100% of rows. These tests pin the repair so the defect
    cannot come back unnoticed.
    """

    REAL_NUM_COLS = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sload", "dload", "smean", "dmean"]

    @pytest.fixture(scope="class")
    def coherent(self):
        """Rows that satisfy the three exact UNSW identities, plus a fitted scaler."""
        from sklearn.preprocessing import StandardScaler

        rng = np.random.default_rng(7)
        n = 400
        dur = rng.uniform(0.05, 30.0, n)
        spkts = rng.integers(2, 400, n).astype(float)
        dpkts = rng.integers(2, 400, n).astype(float)
        sbytes = spkts * rng.uniform(40, 1400, n)
        dbytes = dpkts * rng.uniform(40, 1400, n)
        raw = np.column_stack([
            dur, spkts, dpkts, sbytes, dbytes,
            (spkts + dpkts - 1.0) / dur,          # rate
            sbytes * 8 / dur, dbytes * 8 / dur,   # sload, dload
            sbytes / spkts, dbytes / dpkts,       # smean, dmean
        ])
        scaler = StandardScaler().fit(raw)
        X = np.hstack([
            scaler.transform(raw).astype(np.float32),
            np.eye(3, dtype=np.float32)[rng.integers(0, 3, n)],
        ]).astype(np.float32)
        feature_names = self.REAL_NUM_COLS + ["proto_tcp", "proto_udp", "proto_icmp"]
        cons = art_mod.build_constraints(X, feature_names, self.REAL_NUM_COLS, ["proto"])
        cons["scaler"] = scaler  # deterministic, independent of the on-disk artifact
        return {"X": X, "raw": raw, "scaler": scaler, "constraints": cons}

    def test_the_measure_sees_generated_rows_as_coherent(self, coherent):
        rates = art_mod.coherence_violation_rate(coherent["X"], coherent["constraints"])
        assert rates["smean"] == 0.0
        assert rates["dmean"] == 0.0
        assert rates["rate"] == 0.0

    def test_the_measure_flags_a_broken_derived_feature(self, coherent):
        broken = np.array(coherent["X"], copy=True)
        broken[:, self.REAL_NUM_COLS.index("smean")] += 5.0
        assert art_mod.coherence_violation_rate(broken, coherent["constraints"])["smean"] > 0.9

    def test_enforcement_restores_coherence_after_an_arbitrary_perturbation(self, coherent):
        rng = np.random.default_rng(3)
        attacked = np.array(coherent["X"], copy=True)
        attacked[:, :10] += rng.normal(0, 1.5, size=(len(attacked), 10)).astype(np.float32)
        assert art_mod.coherence_violation_rate(attacked, coherent["constraints"])["smean"] > 0.5

        repaired, info = art_mod.enforce_feature_coherence(attacked, coherent["constraints"])
        assert info["applied"] is True
        rates = art_mod.coherence_violation_rate(repaired, coherent["constraints"])
        assert rates["smean"] == 0.0, "smean must equal sbytes/spkts exactly"
        assert rates["dmean"] == 0.0
        assert rates["rate"] == 0.0

    def test_enforcement_also_keeps_every_value_in_the_training_range(self, coherent):
        """Clipping the derived column was what broke the first attempt, so both hold."""
        rng = np.random.default_rng(11)
        attacked = np.array(coherent["X"], copy=True)
        attacked[:, :10] += rng.normal(0, 3.0, size=(len(attacked), 10)).astype(np.float32)
        repaired, _ = art_mod.enforce_feature_coherence(attacked, coherent["constraints"])
        rates = art_mod.coherence_violation_rate(repaired, coherent["constraints"])
        assert rates["numeric_values_out_of_training_range"] == 0
        assert rates["smean"] == 0.0

    def test_the_one_hot_block_is_never_touched(self, coherent):
        rng = np.random.default_rng(5)
        attacked = np.array(coherent["X"], copy=True)
        attacked[:, :10] += rng.normal(0, 2.0, size=(len(attacked), 10)).astype(np.float32)
        repaired, _ = art_mod.enforce_feature_coherence(attacked, coherent["constraints"])
        assert np.array_equal(repaired[:, 10:], coherent["X"][:, 10:])

    def test_enforcement_is_skipped_rather_than_guessed_without_a_scaler(self, coherent):
        cons = dict(coherent["constraints"], scaler=None)
        out, info = art_mod.enforce_feature_coherence(coherent["X"], cons)
        assert info["applied"] is False
        assert np.array_equal(out, coherent["X"])

    def test_a_scaler_fitted_on_other_columns_is_rejected(self, synthetic):
        """build_constraints must not invert rows with a mismatched artifact."""
        cons = art_mod.build_constraints(
            synthetic["X"], synthetic["feature_names"], synthetic["num_cols"], synthetic["cat_cols"]
        )
        assert cons["scaler"] is None, "a 10-column scaler must not be used on 4 numeric columns"
