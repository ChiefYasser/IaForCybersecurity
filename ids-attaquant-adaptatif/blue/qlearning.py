"""Agent Q-learning qui trie les alertes : ignorer, analyser ou escalader (cahier 7.6).
Q-learning agent that sorts alerts: ignore, analyse or escalate.

Etat / State   : gravite (part d'attaques du groupe K-Means) x confiance (votes des 3 modeles) x cout (temps restant de l'analyste)
Simulation     : une journee = 100 vraies alertes notees par nos modeles, et un temps limite
                 one day = 100 real alerts scored by our models, with limited analyst time
Apprentissage sur la validation, mesure sur le test / learns on validation, measured on test.
    python blue/qlearning.py
"""
import json
import os

import numpy as np

ACTIONS = ["ignorer", "analyser", "escalader"]
TIME = [0, 1, 2]                                  # temps de chaque action / time used by each action
REWARD = {True: [-10, 6, 10], False: [1, -1, -4]}  # vraie attaque / fausse alerte : real attack / false alert
ALERTS = 100
BUDGETS = {"normal": 110, "chargé": 80, "débordé": 50}   # unites de temps par jour / time units per day
GRAVITY, CONFIDENCE, COST = ["faible", "moyenne", "élevée"], ["faible", "moyenne", "élevée"], ["libre", "chargé", "débordé"]


# Plus l'analyste est deborde, plus son temps coute cher / the busier the analyst, the dearer the time
PRICE = [0, 2, 5]


def cost_level(budget, alerts_left):
    """Temps restant par alerte / time left per alert."""
    share = budget / max(alerts_left, 1)
    return 0 if share >= 1 else 1 if share >= 0.7 else 2


def rule(state):
    """Politique de reference : elle suit seulement la confiance / reference policy: follows confidence only."""
    return state[1]


def play(policy, alerts, rng, budget, q=None, epsilon=0.0, alpha=0.05, gamma=0.5):
    """Une journee de travail / one working day. Learns when q is given."""
    rows = rng.integers(0, len(alerts), ALERTS)
    log = []
    for i, row in enumerate(rows):
        gravity, confidence, attack = alerts[row]
        state = (gravity, confidence, cost_level(budget, ALERTS - i))
        action = int(rng.integers(3)) if rng.random() < epsilon else int(policy(state))
        exhausted = TIME[action] > budget
        if exhausted:
            action = 0                             # plus de temps : alerte non lue / no time left: alert unread
        budget -= TIME[action]
        reward = REWARD[bool(attack)][action]
        if q is not None and i + 1 < ALERTS and not exhausted:
            g2, c2, _ = alerts[rows[i + 1]]
            following = q[g2, c2, cost_level(budget, ALERTS - i - 1)].max()
            gain = reward - PRICE[state[2]] * TIME[action]
            q[state][action] += alpha * (gain + gamma * following - q[state][action])
        log.append((attack, action, reward))
    return np.array(log)


def measure(policy, alerts, budget, days=1000):
    rng = np.random.default_rng(7)
    log = np.vstack([play(policy, alerts, rng, budget) for _ in range(days)])
    attack, action, reward = log[:, 0] == 1, log[:, 1], log[:, 2]
    return {"attaques_traitees": round(float((action[attack] > 0).mean()), 4),
            "attaques_manquees": round(float((action[attack] == 0).mean()), 4),
            "fausses_escalades": round(float((action[~attack] == 2).mean()), 4),
            "temps_utilise": round(float(np.take(TIME, action).sum() / (days * budget)), 4),
            "points_par_jour": round(float(reward.sum() / days), 1)}


def real_alerts():
    """(gravite, confiance, attaque) de chaque flux, d'apres les 4 modeles / from the 4 models."""
    import joblib
    from tensorflow import keras
    data, saved = np.load("models/unsw_donnees.npz"), joblib.load("models/unsw.joblib")
    network, limit = keras.models.load_model("models/mlp.keras"), saved["seuils"]
    out = []
    for x, y in ((data["Xv"], data["yv"]), (data["Xt"], data["yt"])):
        votes = ((saved["logistic"].predict_proba(x)[:, 1] >= limit["Régression logistique"]).astype(int)
                 + (saved["forest"].predict_proba(x)[:, 1] >= limit["Forêt aléatoire"])
                 + (network.predict(x, batch_size=4096, verbose=0).ravel() >= limit["Réseau de neurones"]))
        share = saved["share"][saved["kmeans"].predict(x)]
        out.append(np.column_stack([np.digitize(share, [1 / 3, 2 / 3]), np.array([0, 1, 1, 2])[votes], y]))
    return out


def main():
    learn, test = real_alerts()
    rng, q, days, curve = np.random.default_rng(42), np.zeros((3, 3, 3, 3)), 3000, []
    for day in range(days):                       # la charge change chaque jour / the load changes every day
        log = play(lambda s: q[s].argmax(), learn, rng, int(rng.integers(40, 121)), q,
                   max(0.05, 1 - day / 1500), max(0.1 * (1 - day / days), 0.003))
        curve.append(float(log[:, 2].sum()))
    report = {"journees": {name: {"budget": b, "regle": measure(rule, test, b), "agent": measure(lambda s: q[s].argmax(), test, b)}
                           for name, b in BUDGETS.items()},
              "points": {"attaque": REWARD[True], "fausse_alerte": REWARD[False]}, "alertes_par_jour": ALERTS,
              "courbe": [round(float(np.mean(curve[i:i + 100])), 1) for i in range(0, days, 100)],
              "prix_du_temps": PRICE,
              "table_q": {f"{GRAVITY[g]}/{CONFIDENCE[c]}/{COST[k]}": q[g, c, k].round(2).tolist()
                          for g in range(3) for c in range(3) for k in range(3)},
              "politique": {f"{GRAVITY[g]}/{CONFIDENCE[c]}/{COST[k]}": ACTIONS[int(q[g, c, k].argmax())]
                            for g in range(3) for c in range(3) for k in range(3)}}
    os.makedirs("reports", exist_ok=True)
    with open("reports/qlearning.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    for name, day in report["journees"].items():
        print(name, "\n  regle", day["regle"], "\n  agent", day["agent"])


if __name__ == "__main__":
    main()
