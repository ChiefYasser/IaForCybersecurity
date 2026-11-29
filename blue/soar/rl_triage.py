"""Reinforcement learning mini-experiment on simulated alert triage.

Covers section 7.6 of the cahier des charges, which is assigned to the Blue Team pair:

    "realiser un petit environnement simule ou un agent choisit entre << ignorer >>,
     << analyser >> et << escalader >>. Definir des etats discrets (gravite, confiance,
     cout), des recompenses et une politique de reference. Une methode tabulaire simple
     telle que Q-learning suffit. Aucune action sur une infrastructure reelle."

Mapping of the requirement onto this file:

    ignorer / analyser / escalader   -> ACTIONS
    gravite                          -> SEVERITY_LEVELS  (state dimension 1)
    confiance                        -> CONFIDENCE_LEVELS (state dimension 2)
    cout                             -> COST_LEVELS       (state dimension 3)
    recompenses                      -> REWARD_ATTACK / REWARD_BENIGN
    politique de reference           -> rule_policy_action, the P1/P2/P3 rule of playbooks.py
    methode tabulaire                -> train_q_learning

The environment is a declared simulator. Nothing here reads or touches a real host,
a real network or the Suricata log, which satisfies "aucune action sur une
infrastructure reelle".
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPORTS_DIR = Path("blue/soar/reports")
FIGURES_DIR = REPORTS_DIR / "figures"

# "gravite": the severity the detection module attached to the alert.
SEVERITY_LEVELS = ["low", "high", "critical"]
# "confiance": how much the model ensemble AGREES, measured as the spread between
# the three supervised probabilities. Deliberately not a function of max_prob, which
# severity already uses: see fit_rl_priors.py for why that mattered.
CONFIDENCE_LEVELS = ["low", "medium", "high"]
# "cout": how expensive an analyst action is right now, given the remaining capacity.
COST_LEVELS = ["cheap", "moderate", "expensive"]
# "ignorer", "analyser", "escalader".
ACTIONS = ["ignore", "analyze", "escalate"]

N_STATES = len(SEVERITY_LEVELS) * len(CONFIDENCE_LEVELS) * len(COST_LEVELS)
N_ACTIONS = len(ACTIONS)

# Probability that an alert in a given (severity, confidence) cell is really an attack.
# This is a declared simulator parameter. The agent never reads it, it only sees rewards.
ATTACK_PRIOR = np.array(
    [
        [0.02, 0.08, 0.20],  # severity low
        [0.25, 0.50, 0.75],  # severity high
        [0.45, 0.80, 0.95],  # severity critical
    ]
)

# How often each (severity, confidence) cell appears in the alert stream, as a joint
# distribution rather than two marginals: severity and confidence are both functions of
# the same model scores, so treating them as independent would misrepresent the stream.
# These defaults are a declared guess; blue/soar/fit_rl_priors.py replaces them with
# values measured from the real detectors, and PRIORS_PATH is loaded when it exists.
SEVERITY_MIX = np.array([0.70, 0.22, 0.08])
CONFIDENCE_MIX = np.array([0.45, 0.35, 0.20])
CELL_MIX = np.outer(SEVERITY_MIX, CONFIDENCE_MIX)

PRIORS_PATH = REPORTS_DIR / "b3_rl_priors.json"
PRIORS_SOURCE = "declared defaults (not measured)"
FITTED_AGREEMENT_EDGES: list | None = None

# Rewards, split by the hidden ground truth. A missed attack costs far more than a
# wasted investigation, which is requirement C1 ("expliquer le cout des faux negatifs
# et des faux positifs") expressed as numbers the agent can optimise.
REWARD_ATTACK = {"ignore": -10.0, "analyze": 4.0, "escalate": 10.0}
REWARD_BENIGN = {"ignore": 1.0, "analyze": -1.0, "escalate": -6.0}

# Analyst capacity each action consumes, in tokens.
ACTION_COST = {"ignore": 0, "analyze": 1, "escalate": 2}

# Extra penalty for spending analyst time while the queue is already saturated.
# This is what gives the "cout" state dimension something to do.
EXPENSIVE_SURCHARGE = {"ignore": 0.0, "analyze": -1.0, "escalate": -2.0}

CAPACITY = 6
CAPACITY_REGEN = 1
ALERTS_PER_EPISODE = 40
OVERLOAD_PENALTY = -1.0

# Figure colours come from a validated categorical palette. Nothing is set below
# 11 points so the figures stay readable when dropped into the report.
COLOR_AGENT = "#2a78d6"
COLOR_RULE = "#eb6834"
COLOR_SURFACE = "#fcfcfb"
COLOR_INK = "#0b0b0b"
COLOR_INK_SOFT = "#52514e"
COLOR_THIRD = "#1baf7a"
COLOR_GRID = "#d9d8d3"


def load_fitted_priors(path: Path = PRIORS_PATH) -> bool:
    """Replace the declared attack prior and alert mix with measured ones, if present.

    Returns True when a fitted file was loaded. Keeping the defaults as a fallback means
    the experiment still runs from a clean clone, with the source recorded in the report
    so nobody mistakes a guess for a measurement.
    """
    global ATTACK_PRIOR, CELL_MIX, SEVERITY_MIX, CONFIDENCE_MIX, PRIORS_SOURCE, FITTED_AGREEMENT_EDGES

    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        prior = np.asarray(payload["attack_prior"], dtype=float)
        mix = np.asarray(payload["cell_mix"], dtype=float)
    except (OSError, json.JSONDecodeError, KeyError, ValueError):
        return False

    expected = (len(SEVERITY_LEVELS), len(CONFIDENCE_LEVELS))
    if prior.shape != expected or mix.shape != expected:
        return False
    if not np.isfinite(prior).all() or not np.isfinite(mix).all() or mix.sum() <= 0:
        return False

    ATTACK_PRIOR = np.clip(prior, 0.0, 1.0)
    CELL_MIX = mix / mix.sum()
    SEVERITY_MIX = CELL_MIX.sum(axis=1)
    CONFIDENCE_MIX = CELL_MIX.sum(axis=0)
    PRIORS_SOURCE = payload.get("source", str(path))
    FITTED_AGREEMENT_EDGES = payload.get("agreement_edges")
    return True


def cost_level(tokens: int) -> int:
    """Map remaining analyst capacity onto the discrete "cout" state dimension."""
    if tokens >= 5:
        return 0  # cheap
    if tokens >= 2:
        return 1  # moderate
    return 2  # expensive


def encode_state(severity: int, confidence: int, cost: int) -> int:
    n_conf = len(CONFIDENCE_LEVELS)
    n_cost = len(COST_LEVELS)
    return severity * n_conf * n_cost + confidence * n_cost + cost


def decode_state(state: int) -> tuple[int, int, int]:
    n_cost = len(COST_LEVELS)
    n_conf = len(CONFIDENCE_LEVELS)
    cost = state % n_cost
    confidence = (state // n_cost) % n_conf
    severity = state // (n_cost * n_conf)
    return severity, confidence, cost


def state_label(state: int) -> str:
    severity, confidence, cost = decode_state(state)
    return f"{SEVERITY_LEVELS[severity]}/{CONFIDENCE_LEVELS[confidence]}/{COST_LEVELS[cost]}"


class TriageEnv:
    """One episode is an analyst shift of ALERTS_PER_EPISODE alerts.

    Spending capacity on a weak alert now means not having it for a critical alert
    later, so the problem is genuinely sequential rather than a one-shot
    classification. That is what makes a discount factor meaningful.
    """

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.tokens = CAPACITY
        self.step_index = 0
        self.severity = 0
        self.confidence = 0
        self.is_attack = False

    def reset(self) -> int:
        self.tokens = CAPACITY
        self.step_index = 0
        return self._draw_alert()

    def _draw_alert(self) -> int:
        # One draw from the joint cell distribution, so the correlation between
        # severity and confidence is preserved.
        flat = CELL_MIX.reshape(-1)
        cell = int(self.rng.choice(flat.size, p=flat / flat.sum()))
        self.severity, self.confidence = divmod(cell, len(CONFIDENCE_LEVELS))
        prior = ATTACK_PRIOR[self.severity, self.confidence]
        self.is_attack = bool(self.rng.random() < prior)
        return encode_state(self.severity, self.confidence, cost_level(self.tokens))

    def step(self, action_index: int) -> tuple[int, float, bool, dict]:
        action = ACTIONS[action_index]
        cost = ACTION_COST[action]
        level = cost_level(self.tokens)
        overloaded = cost > self.tokens
        rewards = REWARD_ATTACK if self.is_attack else REWARD_BENIGN

        if overloaded:
            # Not enough analyst capacity left, so the alert stays in the queue and
            # the outcome is the same as ignoring it, plus a penalty for the attempt.
            effective_action = "ignore"
            reward = rewards["ignore"] + OVERLOAD_PENALTY
        else:
            effective_action = action
            reward = rewards[action]
            if level == 2:
                reward += EXPENSIVE_SURCHARGE[action]
            self.tokens -= cost

        info = {
            "action": action,
            "effective_action": effective_action,
            "is_attack": self.is_attack,
            "overloaded": overloaded,
            "severity": self.severity,
            "confidence": self.confidence,
            "cost_level": level,
        }

        self.tokens = min(CAPACITY, self.tokens + CAPACITY_REGEN)
        self.step_index += 1
        done = self.step_index >= ALERTS_PER_EPISODE
        next_state = 0 if done else self._draw_alert()
        return next_state, reward, done, info


def rule_policy_action(state: int) -> int:
    """The reference policy ("politique de reference") required by section 7.6.

    It is the deterministic rule already used by blue/soar/playbooks.py, so the
    comparison is against the SOAR the project actually ships rather than a straw man.
    P1-Critical escalates, P2-High is investigated, P3-Low is dropped.
    """
    severity, _confidence, _cost = decode_state(state)
    if severity == 2:
        return ACTIONS.index("escalate")
    if severity == 1:
        return ACTIONS.index("analyze")
    return ACTIONS.index("ignore")


# A state seen fewer times than this during training has a Q-row that is mostly noise,
# so the agent defers to the reference rule there instead of acting on it. With the
# measured priors four of the nine (severity, confidence) cells never occur at all, so
# a third of the table can never be learned and this fallback is doing real work.
DEFAULT_MIN_VISITS = 30


def greedy_policy_from_q(q_table: np.ndarray, visits: np.ndarray | None = None, min_visits: int = 0):
    """Greedy over the Q-table, falling back to the reference rule in unlearned states."""

    def policy(state: int) -> int:
        if visits is not None and min_visits > 0 and visits[state] < min_visits:
            return rule_policy_action(state)
        return int(np.argmax(q_table[state]))

    return policy


def constant_policy(action_name: str):
    index = ACTIONS.index(action_name)

    def policy(_state: int) -> int:
        return index

    return policy


def train_q_learning(
    episodes: int = 4000,
    alpha: float = 0.10,
    gamma: float = 0.90,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    seed: int = 42,
) -> tuple[np.ndarray, list[float]]:
    """Tabular Q-learning with an epsilon-greedy behaviour policy."""
    rng = np.random.default_rng(seed)
    env = TriageEnv(rng)
    q_table = np.zeros((N_STATES, N_ACTIONS))
    # Visit counts make it possible to say which learned actions are trustworthy.
    visits = np.zeros(N_STATES, dtype=np.int64)
    decay = (epsilon_end / epsilon_start) ** (1.0 / max(episodes - 1, 1))
    epsilon = epsilon_start
    history = []

    for _ in range(episodes):
        state = env.reset()
        episode_reward = 0.0
        done = False
        while not done:
            if rng.random() < epsilon:
                action = int(rng.integers(N_ACTIONS))
            else:
                action = int(np.argmax(q_table[state]))

            visits[state] += 1
            next_state, reward, done, _info = env.step(action)
            if done:
                target = reward
            else:
                target = reward + gamma * float(np.max(q_table[next_state]))
            q_table[state, action] += alpha * (target - q_table[state, action])

            state = next_state
            episode_reward += reward

        history.append(episode_reward / ALERTS_PER_EPISODE)
        epsilon *= decay

    return q_table, history, visits


def evaluate_policy(policy_fn, episodes: int = 2000, seed: int = 1042) -> dict:
    """Run a policy on a fresh alert stream and report operational metrics."""
    rng = np.random.default_rng(seed)
    env = TriageEnv(rng)

    total_reward = 0.0
    alerts = 0
    attacks = 0
    benign = 0
    missed_attacks = 0
    false_escalations = 0
    analyst_actions = 0
    overloads = 0

    for _ in range(episodes):
        state = env.reset()
        done = False
        while not done:
            action = policy_fn(state)
            next_state, reward, done, info = env.step(action)

            total_reward += reward
            alerts += 1
            if info["is_attack"]:
                attacks += 1
                if info["effective_action"] == "ignore":
                    missed_attacks += 1
            else:
                benign += 1
                if info["effective_action"] == "escalate":
                    false_escalations += 1
            if info["effective_action"] in ("analyze", "escalate"):
                analyst_actions += 1
            if info["overloaded"]:
                overloads += 1

            state = next_state

    return {
        "mean_reward_per_alert": total_reward / alerts,
        "missed_attack_rate": missed_attacks / attacks if attacks else 0.0,
        "false_escalation_rate": false_escalations / benign if benign else 0.0,
        "analyst_action_rate": analyst_actions / alerts,
        "overload_rate": overloads / alerts,
        "alerts": alerts,
        "attacks": attacks,
        "benign": benign,
    }


def export_policy(
    q_table: np.ndarray,
    visits: np.ndarray | None = None,
    min_visits: int = 0,
) -> list[dict]:
    """Flatten the greedy policy into rows the dashboard and the report can read."""
    rows = []
    for state in range(N_STATES):
        severity, confidence, cost = decode_state(state)
        learned = int(np.argmax(q_table[state]))
        seen = int(visits[state]) if visits is not None else None
        unlearned = seen is not None and min_visits > 0 and seen < min_visits
        action = rule_policy_action(state) if unlearned else learned
        rows.append(
            {
                "state": state,
                "severity": SEVERITY_LEVELS[severity],
                "confidence": CONFIDENCE_LEVELS[confidence],
                "cost": COST_LEVELS[cost],
                "action": ACTIONS[action],
                "learned_action": ACTIONS[learned],
                "fell_back_to_rule": bool(unlearned),
                "rule_action": ACTIONS[rule_policy_action(state)],
                "q_values": {name: round(float(q_table[state, i]), 3) for i, name in enumerate(ACTIONS)},
                "training_visits": int(visits[state]) if visits is not None else None,
            }
        )
    return rows


def _style_axes(ax) -> None:
    ax.set_facecolor(COLOR_SURFACE)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLOR_GRID)
    ax.tick_params(colors=COLOR_INK_SOFT, labelsize=11)


def plot_learning_curve(history: list[float], rule_reward: float, greedy_reward: float, out_path: Path) -> None:
    """One question: does training converge, and where does it land versus the rule?

    The training curve is measured while the behaviour policy still explores at
    epsilon_end, so it sits below the greedy policy that is actually shipped. Both
    lines are drawn to keep that distinction honest.
    """
    window = max(len(history) // 100, 1)
    usable = len(history) - (len(history) % window)
    binned = np.asarray(history[:usable]).reshape(-1, window).mean(axis=1)
    episodes = np.arange(1, len(binned) + 1) * window

    fig, ax = plt.subplots(figsize=(9.4, 5.0), dpi=150)
    fig.patch.set_facecolor(COLOR_SURFACE)
    _style_axes(ax)

    ax.plot(episodes, binned, color=COLOR_AGENT, linewidth=2.0, label="Training reward (still exploring)")
    ax.axhline(
        greedy_reward,
        color=COLOR_THIRD,
        linewidth=2.0,
        linestyle="--",
        label="Learned policy, greedy evaluation",
    )
    ax.axhline(rule_reward, color=COLOR_RULE, linewidth=2.0, linestyle="--", label="Reference rule policy (P1/P2/P3)")

    gap = greedy_reward - rule_reward
    verdict = (
        "and clears it once exploration stops" if gap > 0.05
        else "and does not clearly beat it"
    )
    ax.set_title(
        f"Training converges against the reference rule, {verdict}",
        fontsize=12.5,
        color=COLOR_INK,
        pad=14,
        loc="left",
    )
    ax.set_xlabel("Training episode (one shift of 40 alerts)", fontsize=11, color=COLOR_INK_SOFT)
    ax.set_ylabel("Mean reward per alert", fontsize=11, color=COLOR_INK_SOFT)

    # The greedy and rule values sit close together, so one label goes above its
    # line and the other below it to keep them from overlapping.
    for value, color, label, dy in (
        (greedy_reward, COLOR_THIRD, f"greedy {greedy_reward:.2f}", 7),
        (rule_reward, COLOR_RULE, f"rule {rule_reward:.2f}", -19),
    ):
        ax.annotate(
            label,
            xy=(episodes[-1], value),
            xytext=(-6, dy),
            textcoords="offset points",
            ha="right",
            fontsize=11,
            color=color,
        )

    legend = ax.legend(frameon=False, fontsize=11, loc="lower right")
    for text in legend.get_texts():
        text.set_color(COLOR_INK_SOFT)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=COLOR_SURFACE)
    plt.close(fig)


def plot_policy_comparison(results: dict, out_path: Path) -> None:
    """One question: what does each policy trade off?

    Three rates, all in percent, so they share one axis honestly. Note that
    "always analyze" also reaches zero on both error rates, at the price of
    occupying the analyst on every single alert, so the chart has to show cost
    as well as error or it would misrepresent the result.
    """
    labels = list(results.keys())
    series = [
        ("Missed attacks (% of attacks)", [results[n]["missed_attack_rate"] * 100 for n in labels], COLOR_AGENT),
        ("False escalations (% of benign)", [results[n]["false_escalation_rate"] * 100 for n in labels], COLOR_RULE),
        ("Analyst load (% of alerts)", [results[n]["analyst_action_rate"] * 100 for n in labels], COLOR_THIRD),
    ]

    x = np.arange(len(labels))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10.4, 5.2), dpi=150)
    fig.patch.set_facecolor(COLOR_SURFACE)
    _style_axes(ax)

    for index, (name, values, color) in enumerate(series):
        offset = (index - 1) * width
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=name,
            color=color,
            edgecolor=COLOR_SURFACE,
            linewidth=2.0,
        )
        for bar in bars:
            ax.annotate(
                f"{bar.get_height():.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=11,
                color=color,
            )

    agent = results["Q-learning"]
    rule = results["Reference rule"]
    agent_missed = agent["missed_attack_rate"] * 100
    rule_missed = rule["missed_attack_rate"] * 100
    # Describe the analyst cost from the data instead of asserting a fixed multiple,
    # which stops being true as soon as the priors change.
    load_ratio = agent["analyst_action_rate"] / max(rule["analyst_action_rate"], 1e-9)
    cost_phrase = (
        f"for {load_ratio:.1f}x the analyst load" if load_ratio >= 1.05
        else "at a comparable analyst load"
    )
    ax.set_title(
        f"The agent cuts missed attacks from {rule_missed:.0f}% to {agent_missed:.0f}%, {cost_phrase}",
        fontsize=12.5,
        color=COLOR_INK,
        pad=14,
        loc="left",
    )
    ax.set_ylabel("Rate (%)", fontsize=11, color=COLOR_INK_SOFT)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, color=COLOR_INK_SOFT)
    ax.set_ylim(0, 125)

    legend = ax.legend(frameon=False, fontsize=11, loc="upper center", ncol=3)
    for text in legend.get_texts():
        text.set_color(COLOR_INK_SOFT)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=COLOR_SURFACE)
    plt.close(fig)


def build_report(args, q_table: np.ndarray, history: list[float], results: dict, visits: np.ndarray) -> dict:
    policy_rows = export_policy(q_table, visits, args.min_visits)
    disagreements = [row for row in policy_rows if row["action"] != row["rule_action"]]
    return {
        "experiment": "tabular Q-learning on simulated SOAR alert triage",
        "requirement": "cahier des charges section 7.6, binome Blue Team",
        "hyperparameters": {
            "episodes": args.episodes,
            "eval_episodes": args.eval_episodes,
            "alpha": args.alpha,
            "gamma": args.gamma,
            "epsilon_start": args.epsilon_start,
            "epsilon_end": args.epsilon_end,
            "seed": args.seed,
        },
        "environment": {
            "priors_source": PRIORS_SOURCE,
            "priors_are_measured": PRIORS_SOURCE != "declared defaults (not measured)",
            "min_visits_before_trusting_a_state": args.min_visits,
            "states_deferring_to_the_rule": sum(1 for r in policy_rows if r["fell_back_to_rule"]),
            "unreachable_cells": int(np.sum(np.asarray(CELL_MIX) == 0.0)),
            "states": N_STATES,
            "state_dimensions": {
                "severity_gravite": SEVERITY_LEVELS,
                "confidence_confiance": CONFIDENCE_LEVELS,
                "cost_cout": COST_LEVELS,
            },
            "actions": ACTIONS,
            "alerts_per_episode": ALERTS_PER_EPISODE,
            "attack_prior": ATTACK_PRIOR.tolist(),
            "cell_mix": np.asarray(CELL_MIX).tolist(),
            "severity_mix": np.asarray(SEVERITY_MIX).tolist(),
            "confidence_mix": np.asarray(CONFIDENCE_MIX).tolist(),
            "reward_attack": REWARD_ATTACK,
            "reward_benign": REWARD_BENIGN,
            "action_cost": ACTION_COST,
            "expensive_surcharge": EXPENSIVE_SURCHARGE,
            "capacity": CAPACITY,
            "capacity_regen_per_alert": CAPACITY_REGEN,
            "overload_penalty": OVERLOAD_PENALTY,
        },
        "results": results,
        "mean_reward_last_100_training_episodes": float(np.mean(history[-100:])),
        "states_where_agent_differs_from_rule": len(disagreements),
        "least_visited_states": [
            {"state": state_label(row["state"]), "action": row["action"], "visits": row["training_visits"]}
            for row in sorted(policy_rows, key=lambda r: r["training_visits"])[:5]
        ],
        "example_disagreements": [
            {
                "state": state_label(row["state"]),
                "agent": row["action"],
                "rule": row["rule_action"],
                "q_values": row["q_values"],
            }
            for row in disagreements[:8]
        ],
        "figures": [
            "blue/soar/reports/figures/b3_rl_learning_curve.png",
            "blue/soar/reports/figures/b3_rl_policy_comparison.png",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Q-learning triage mini-experiment (cahier 7.6).")
    parser.add_argument("--episodes", type=int, default=4000, help="Training episodes (shifts).")
    parser.add_argument("--eval-episodes", type=int, default=2000, help="Evaluation episodes per policy.")
    parser.add_argument("--alpha", type=float, default=0.10, help="Learning rate.")
    parser.add_argument("--gamma", type=float, default=0.90, help="Discount factor.")
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--min-visits",
        type=int,
        default=DEFAULT_MIN_VISITS,
        help="States visited fewer times than this defer to the reference rule. 0 disables.",
    )
    parser.add_argument(
        "--ignore-fitted-priors",
        action="store_true",
        help="Use the declared defaults even when b3_rl_priors.json exists.",
    )
    parser.add_argument("--out-report", default=str(REPORTS_DIR / "b3_rl_triage.json"))
    parser.add_argument("--out-policy", default=str(REPORTS_DIR / "b3_rl_policy.json"))
    parser.add_argument("--no-figures", action="store_true", help="Skip chart rendering.")
    args = parser.parse_args()

    fitted = False if args.ignore_fitted_priors else load_fitted_priors()
    print(f"[priors] {PRIORS_SOURCE}")
    if not fitted:
        print("[priors] run blue/soar/fit_rl_priors.py to measure these from the real detectors")

    q_table, history, visits = train_q_learning(
        episodes=args.episodes,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        seed=args.seed,
    )

    eval_seed = args.seed + 1000
    policies = {
        "Q-learning": greedy_policy_from_q(q_table, visits, args.min_visits),
        "Reference rule": rule_policy_action,
        "Always escalate": constant_policy("escalate"),
        "Always analyze": constant_policy("analyze"),
        "Always ignore": constant_policy("ignore"),
    }

    # The same evaluation seed for every policy, so all of them see the same alerts.
    results = {name: evaluate_policy(fn, args.eval_episodes, eval_seed) for name, fn in policies.items()}

    if not args.no_figures:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        plot_learning_curve(
            history,
            results["Reference rule"]["mean_reward_per_alert"],
            results["Q-learning"]["mean_reward_per_alert"],
            FIGURES_DIR / "b3_rl_learning_curve.png",
        )
        plot_policy_comparison(results, FIGURES_DIR / "b3_rl_policy_comparison.png")

    report = build_report(args, q_table, history, results, visits)
    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    Path(args.out_policy).write_text(
        json.dumps(
            {
                "actions": ACTIONS,
                "agreement_edges": FITTED_AGREEMENT_EDGES,
                "state_dimensions": {
                    "severity": SEVERITY_LEVELS,
                    "confidence": CONFIDENCE_LEVELS,
                    "cost": COST_LEVELS,
                },
                "policy": export_policy(q_table, visits, args.min_visits),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("[OK] Q-learning triage mini-experiment complete (cahier 7.6).")
    header = f"  {'policy':<17}{'reward/alert':>13}{'missed atk':>12}{'false esc':>11}{'analyst load':>14}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for name, metrics in results.items():
        print(
            f"  {name:<17}{metrics['mean_reward_per_alert']:>13.3f}"
            f"{metrics['missed_attack_rate']:>11.1%}{metrics['false_escalation_rate']:>11.1%}"
            f"{metrics['analyst_action_rate']:>14.1%}"
        )
    print(f"  Agent differs from the reference rule in {report['states_where_agent_differs_from_rule']}/{N_STATES} states.")
    print(f"  Report: {args.out_report}")
    print(f"  Policy: {args.out_policy}")


if __name__ == "__main__":
    main()
