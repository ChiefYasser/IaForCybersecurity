"""Tests for the Q-learning triage mini-experiment (cahier 7.6)."""

import numpy as np
import pytest

import rl_triage as rl


class TestStateEncoding:
    def test_roundtrip_is_lossless_for_every_state(self):
        seen = set()
        for severity in range(len(rl.SEVERITY_LEVELS)):
            for confidence in range(len(rl.CONFIDENCE_LEVELS)):
                for cost in range(len(rl.COST_LEVELS)):
                    state = rl.encode_state(severity, confidence, cost)
                    assert rl.decode_state(state) == (severity, confidence, cost)
                    seen.add(state)
        assert seen == set(range(rl.N_STATES))

    def test_state_count_matches_the_three_declared_dimensions(self):
        assert rl.N_STATES == 27
        assert rl.N_ACTIONS == 3

    def test_label_is_readable(self):
        state = rl.encode_state(2, 2, 0)
        assert rl.state_label(state) == "critical/high/cheap"


class TestCostLevel:
    @pytest.mark.parametrize(
        "tokens,expected",
        [(6, 0), (5, 0), (4, 1), (2, 1), (1, 2), (0, 2)],
    )
    def test_boundaries(self, tokens, expected):
        assert rl.cost_level(tokens) == expected

    def test_every_reachable_capacity_maps_into_range(self):
        for tokens in range(0, rl.CAPACITY + 1):
            assert 0 <= rl.cost_level(tokens) < len(rl.COST_LEVELS)


class TestReferencePolicy:
    def test_critical_escalates_high_analyzes_low_ignores(self):
        for confidence in range(3):
            for cost in range(3):
                assert rl.ACTIONS[rl.rule_policy_action(rl.encode_state(2, confidence, cost))] == "escalate"
                assert rl.ACTIONS[rl.rule_policy_action(rl.encode_state(1, confidence, cost))] == "analyze"
                assert rl.ACTIONS[rl.rule_policy_action(rl.encode_state(0, confidence, cost))] == "ignore"


class TestEnvironment:
    def test_episode_has_the_declared_length(self):
        env = rl.TriageEnv(np.random.default_rng(0))
        env.reset()
        steps = 0
        done = False
        while not done:
            _state, _reward, done, _info = env.step(0)
            steps += 1
        assert steps == rl.ALERTS_PER_EPISODE

    def test_capacity_never_goes_negative_or_above_the_cap(self):
        env = rl.TriageEnv(np.random.default_rng(1))
        env.reset()
        done = False
        while not done:
            # Always escalate, the most expensive action, to stress the budget.
            _state, _reward, done, _info = env.step(rl.ACTIONS.index("escalate"))
            assert 0 <= env.tokens <= rl.CAPACITY

    def test_states_returned_are_always_valid(self):
        env = rl.TriageEnv(np.random.default_rng(2))
        state = env.reset()
        assert 0 <= state < rl.N_STATES
        done = False
        while not done:
            state, _reward, done, _info = env.step(np.random.default_rng(3).integers(3))
            assert 0 <= state < rl.N_STATES

    def test_ignoring_an_attack_is_punished_more_than_ignoring_benign(self):
        assert rl.REWARD_ATTACK["ignore"] < rl.REWARD_BENIGN["ignore"]
        assert rl.REWARD_ATTACK["escalate"] > rl.REWARD_ATTACK["analyze"] > rl.REWARD_ATTACK["ignore"]

    def test_overload_degrades_the_action_to_ignore(self):
        env = rl.TriageEnv(np.random.default_rng(4))
        env.reset()
        env.tokens = 0
        _state, reward, _done, info = env.step(rl.ACTIONS.index("escalate"))
        assert info["overloaded"] is True
        assert info["effective_action"] == "ignore"
        expected = (rl.REWARD_ATTACK if info["is_attack"] else rl.REWARD_BENIGN)["ignore"] + rl.OVERLOAD_PENALTY
        assert reward == pytest.approx(expected)

    def test_the_simulator_touches_no_real_infrastructure(self):
        """Section 7.6 requires 'aucune action sur une infrastructure reelle'."""
        source = (rl.Path(rl.__file__)).read_text(encoding="utf-8")
        for forbidden in ("subprocess", "socket", "requests", "os.system", "iptables"):
            assert forbidden not in source


class TestTraining:
    @pytest.fixture(scope="class")
    def trained(self):
        return rl.train_q_learning(episodes=600, seed=5)

    def test_returns_table_history_and_visits(self, trained):
        q_table, history, visits = trained
        assert q_table.shape == (rl.N_STATES, rl.N_ACTIONS)
        assert len(history) == 600
        assert visits.sum() == 600 * rl.ALERTS_PER_EPISODE

    def test_training_is_deterministic_for_a_fixed_seed(self):
        first, _, _ = rl.train_q_learning(episodes=120, seed=11)
        second, _, _ = rl.train_q_learning(episodes=120, seed=11)
        np.testing.assert_allclose(first, second)

    def test_a_different_seed_gives_a_different_table(self):
        first, _, _ = rl.train_q_learning(episodes=120, seed=11)
        second, _, _ = rl.train_q_learning(episodes=120, seed=12)
        assert not np.allclose(first, second)

    def test_every_state_is_visited_at_least_once(self, trained):
        _q_table, _history, visits = trained
        assert int(visits.min()) > 0

    def test_learning_improves_on_the_early_episodes(self, trained):
        _q_table, history, _visits = trained
        early = float(np.mean(history[:100]))
        late = float(np.mean(history[-100:]))
        assert late > early


class TestEvaluationAndExport:
    @pytest.fixture(scope="class")
    def trained(self):
        return rl.train_q_learning(episodes=1500, seed=42)

    def test_metrics_are_well_formed_rates(self):
        result = rl.evaluate_policy(rl.rule_policy_action, episodes=40, seed=9)
        for key in ("missed_attack_rate", "false_escalation_rate", "analyst_action_rate", "overload_rate"):
            assert 0.0 <= result[key] <= 1.0
        assert result["alerts"] == 40 * rl.ALERTS_PER_EPISODE
        assert result["attacks"] + result["benign"] == result["alerts"]

    def test_always_ignore_misses_every_attack(self):
        result = rl.evaluate_policy(rl.constant_policy("ignore"), episodes=30, seed=9)
        assert result["missed_attack_rate"] == pytest.approx(1.0)
        assert result["analyst_action_rate"] == pytest.approx(0.0)

    def test_always_analyze_never_escalates(self):
        result = rl.evaluate_policy(rl.constant_policy("analyze"), episodes=30, seed=9)
        assert result["false_escalation_rate"] == pytest.approx(0.0)

    def test_learned_policy_beats_the_reference_rule_on_reward(self, trained):
        """The headline claim of the experiment, asserted rather than assumed."""
        q_table, _history, _visits = trained
        agent = rl.evaluate_policy(rl.greedy_policy_from_q(q_table), episodes=200, seed=9)
        rule = rl.evaluate_policy(rl.rule_policy_action, episodes=200, seed=9)
        assert agent["mean_reward_per_alert"] > rule["mean_reward_per_alert"]

    def test_learned_policy_misses_fewer_attacks_than_the_rule(self, trained):
        q_table, _history, _visits = trained
        agent = rl.evaluate_policy(rl.greedy_policy_from_q(q_table), episodes=200, seed=9)
        rule = rl.evaluate_policy(rl.rule_policy_action, episodes=200, seed=9)
        assert agent["missed_attack_rate"] < rule["missed_attack_rate"]

    def test_export_covers_every_state_with_valid_actions(self, trained):
        q_table, _history, visits = trained
        rows = rl.export_policy(q_table, visits)
        assert len(rows) == rl.N_STATES
        assert {row["state"] for row in rows} == set(range(rl.N_STATES))
        for row in rows:
            assert row["action"] in rl.ACTIONS
            assert row["rule_action"] in rl.ACTIONS
            assert set(row["q_values"]) == set(rl.ACTIONS)
            assert row["training_visits"] >= 0

    def test_export_works_without_visit_counts(self, trained):
        q_table, _history, _visits = trained
        rows = rl.export_policy(q_table)
        assert all(row["training_visits"] is None for row in rows)


class TestFittedPriors:
    """The priors can be measured from the real detectors instead of declared."""

    def test_missing_file_leaves_the_declared_defaults(self, tmp_path):
        assert rl.load_fitted_priors(tmp_path / "absent.json") is False

    def test_a_valid_file_replaces_prior_and_mix(self, tmp_path, monkeypatch):
        import json

        prior = [[0.01, 0.1, 0.4], [0.3, 0.2, 0.5], [0.4, 0.3, 0.9]]
        mix = [[0.3, 0.1, 0.0], [0.0, 0.05, 0.0], [0.0, 0.25, 0.3]]
        path = tmp_path / "priors.json"
        path.write_text(json.dumps({"attack_prior": prior, "cell_mix": mix, "source": "unit test"}))

        monkeypatch.setattr(rl, "ATTACK_PRIOR", rl.ATTACK_PRIOR.copy())
        monkeypatch.setattr(rl, "CELL_MIX", np.array(rl.CELL_MIX, copy=True))
        assert rl.load_fitted_priors(path) is True
        np.testing.assert_allclose(rl.ATTACK_PRIOR, prior)
        np.testing.assert_allclose(rl.CELL_MIX.sum(), 1.0)
        assert rl.PRIORS_SOURCE == "unit test"

    def test_a_wrong_shape_is_rejected(self, tmp_path):
        import json

        path = tmp_path / "bad.json"
        path.write_text(json.dumps({"attack_prior": [[0.1, 0.2]], "cell_mix": [[1.0, 0.0]]}))
        assert rl.load_fitted_priors(path) is False

    def test_corrupt_json_is_rejected(self, tmp_path):
        path = tmp_path / "corrupt.json"
        path.write_text("{not json")
        assert rl.load_fitted_priors(path) is False

    def test_an_all_zero_mix_is_rejected(self, tmp_path):
        import json

        zeros = [[0.0] * 3 for _ in range(3)]
        path = tmp_path / "zero.json"
        path.write_text(json.dumps({"attack_prior": zeros, "cell_mix": zeros}))
        assert rl.load_fitted_priors(path) is False


class TestUnlearnedStateFallback:
    """Rarely visited states must defer to the reference rule, not act on noise."""

    def test_a_state_below_the_threshold_uses_the_rule(self):
        q = np.zeros((rl.N_STATES, rl.N_ACTIONS))
        state = rl.encode_state(2, 2, 0)  # critical, rule says escalate
        q[state] = [99.0, 0.0, 0.0]  # Q-table would say "ignore"
        visits = np.full(rl.N_STATES, 1000, dtype=np.int64)
        visits[state] = 3

        policy = rl.greedy_policy_from_q(q, visits, min_visits=30)
        assert rl.ACTIONS[policy(state)] == "escalate"

    def test_a_well_visited_state_uses_the_learned_action(self):
        q = np.zeros((rl.N_STATES, rl.N_ACTIONS))
        state = rl.encode_state(2, 2, 0)
        q[state] = [99.0, 0.0, 0.0]
        visits = np.full(rl.N_STATES, 1000, dtype=np.int64)

        policy = rl.greedy_policy_from_q(q, visits, min_visits=30)
        assert rl.ACTIONS[policy(state)] == "ignore"

    def test_the_fallback_is_off_when_min_visits_is_zero(self):
        q = np.zeros((rl.N_STATES, rl.N_ACTIONS))
        state = rl.encode_state(2, 2, 0)
        q[state] = [99.0, 0.0, 0.0]
        visits = np.zeros(rl.N_STATES, dtype=np.int64)
        assert rl.ACTIONS[rl.greedy_policy_from_q(q, visits, min_visits=0)(state)] == "ignore"

    def test_export_flags_which_rows_are_deference(self):
        q = np.zeros((rl.N_STATES, rl.N_ACTIONS))
        visits = np.full(rl.N_STATES, 1000, dtype=np.int64)
        visits[0] = 2
        rows = rl.export_policy(q, visits, min_visits=30)
        assert rows[0]["fell_back_to_rule"] is True
        assert rows[0]["action"] == rows[0]["rule_action"]
        assert rows[1]["fell_back_to_rule"] is False

    def test_export_records_the_unreliable_preference_too(self):
        q = np.zeros((rl.N_STATES, rl.N_ACTIONS))
        q[0] = [0.0, 0.0, 5.0]  # would escalate
        visits = np.zeros(rl.N_STATES, dtype=np.int64)
        rows = rl.export_policy(q, visits, min_visits=30)
        assert rows[0]["learned_action"] == "escalate"
        assert rows[0]["action"] == rows[0]["rule_action"]
