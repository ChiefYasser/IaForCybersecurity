"""L'attaquant adaptatif : il interroge l'IDS, apprend de ses reponses, puis essaie de passer.
The adaptive attacker: it queries the IDS, learns from the answers, then tries to get through.

Question : dans quelle mesure un attaquant adaptatif peut-il contourner un IDS fonde sur un ensemble de modeles ?
Menace : boite noire. L'attaquant voit seulement "alerte" ou "pas d'alerte". Il peut seulement ralentir son trafic,
envoyer plus de paquets ou plus d'octets ; les autres variables sont recalculees (duel.Space).
Threat: black box, only the yes/no alert is seen; only slower, more packets or more bytes; other features recomputed.
Deux effets : cacher ses attaques, et envoyer des leurres, des connexions inoffensives qui declenchent de fausses alertes.
Two effects: hide the attacks, and send decoys, harmless flows that raise false alerts.
Sondage sur la validation, mesure sur le test. Hors ligne, sur nos modeles. / Probing on validation, measured on test. Offline.
    python red/adaptatif.py
"""
import copy
import json
import sys
import time

sys.path[:0] = ["blue", "red"]
import joblib
import numpy as np
import tensorflow as tf
from sklearn.base import clone
from sklearn.neighbors import NearestNeighbors

import duel
import qlearning as ql
import train as T

TOURS, SONDES, ESSAIS = 8, 1500, 20     # tours de sondage, sondes par tour, essais par attaque / rounds, probes, tries per attack
# Les 9 variables que l'attaquant peut faire bouger : la defense les retire / the 9 features the attacker can move: the defence drops them
CONTROLEES = ["dur", "spkts", "sbytes", "rate", "sload", "dload", "sinpkt", "dinpkt", "smean"]
NOMS = ["Régression logistique", "Forêt aléatoire", "Réseau de neurones"]
START = time.time()


def sans(X, columns):
    """Les memes connexions, sans ces variables / the same flows without these features."""
    if len(columns):
        X = X.copy()
        X[:, columns] = 0
    return X


class Ids:
    """Trois modeles et un vote 2 sur 3 / three models and a 2-out-of-3 vote."""

    def __init__(self, logistic, forest, network, Xv, yv, retirees=()):
        self.models, self.retirees = [logistic, forest, network], list(retirees)
        self.limits = [T.balanced_threshold(yv, self.score(k, Xv)) for k in range(3)]

    def score(self, k, X):
        m, X = self.models[k], sans(X, self.retirees)
        return m.predict(X, batch_size=4096, verbose=0).ravel() if k == 2 else m.predict_proba(X)[:, 1]

    def alerts(self, X):
        """Une colonne par modele / one column per model."""
        return np.column_stack([self.score(k, X) >= self.limits[k] for k in range(3)])

    def answer(self, X, target):
        """Ce que voit l'attaquant / what the attacker sees. target : 0, 1, 2 ou "vote"."""
        return self.alerts(X).sum(1) >= 2 if target == "vote" else self.score(target, X) >= self.limits[target]


class Attacker:
    """Retient les attaques qui sont passees et imite la plus ressemblante. Regle choisie sur la validation.
    Remembers the attacks that got through and imitates the most similar one. Rule chosen on validation."""

    def __init__(self, space, seed=T.SEED):
        self.space, self.rng, self.rounds = space, np.random.default_rng(seed), []
        self.at = [space.names.index(n) for n in duel.FREE]
        self.before, self.after = None, None           # attaques reussies, avant et apres deguisement / successes, before and after

    def disguise(self, X):
        """80 % imitation d'un succes voisin, 20 % d'exploration / 80% imitate a similar success, 20% explore."""
        n = len(X)
        change = self.rng.uniform(0, duel.EPS, (n, 3))
        if self.before is not None and len(self.before) > 20:
            near = NearestNeighbors(n_neighbors=10).fit(self.before).kneighbors(X, return_distance=False)
            goal = self.after[near[np.arange(n), self.rng.integers(0, 10, n)]] + self.rng.normal(0, 0.05, (n, 3))
            same = self.rng.random(n) < 0.8
            change[same] = np.clip(goal - X[:, self.at], 0, duel.EPS)[same]
        out = X.copy()
        out[:, self.at] += change
        return self.space.valid(X, out)

    def probe(self, ids, target, X):
        """Sondage : seules les attaques detectees sont modifiees / probing: only detected attacks are modified."""
        caught = X[ids.answer(X, target)]
        for _ in range(TOURS):
            rows = caught[self.rng.integers(0, len(caught), SONDES)]
            trial = self.disguise(rows)
            passed = ~ids.answer(trial, target)
            new = rows[passed], trial[passed][:, self.at]
            self.before, self.after = new if self.before is None else (np.vstack([self.before, new[0]]), np.vstack([self.after, new[1]]))
            self.rounds.append(round(float(passed.mean()), 4))
        return self

    def evade(self, ids, target, X):
        """Jusqu'a ESSAIS essais par attaque, arret au premier succes / up to ESSAIS tries, stop at the first success."""
        out, caught = X.copy(), ids.answer(X, target)
        curve = [float(caught.mean())]
        for _ in range(ESSAIS):
            rows = np.flatnonzero(caught)
            if len(rows):
                trial = self.disguise(X[rows])
                passed = ~ids.answer(trial, target)
                out[rows[passed]] = trial[passed]
                caught[rows[passed]] = False
            curve.append(float(caught.mean()))
        return out, [round(c, 4) for c in curve]


class Leurre:
    """Le but inverse : declencher une alerte / the opposite goal: raise an alert."""

    def __init__(self, ids):
        self.ids = ids

    def answer(self, X, target):
        return ~self.ids.answer(X, target)


def lure_share(ids, space, spy, decoy, Xv, yv):
    """Part du trafic normal envoyee par l'attaquant : autant de fausses alertes creees que d'attaques cachees (validation).
    Share of normal traffic sent by the attacker: as many false alerts created as attacks hidden (validation only)."""
    hidden, raised = spy.evade(ids, "vote", Xv[yv == 1])[1], decoy.evade(Leurre(ids), "vote", Xv[yv == 0])[1]
    return min(1.0, round((hidden[0] - hidden[-1]) * (yv == 1).sum() / ((raised[0] - raised[-1]) * (yv == 0).sum()), 2))


def latency(ids, X, n=150):
    """Temps median pour decider d'une seule connexion, en ms / median time to decide on one flow."""
    ids.models[1].n_jobs, spent = 1, []
    for i in range(n):
        x, times = X[i:i + 1], []
        for k, call in enumerate([ids.models[0].predict_proba, ids.models[1].predict_proba, lambda v: ids.models[2](v, training=False).numpy()]):
            t = time.perf_counter(); call(x); times.append(1000 * (time.perf_counter() - t))
        spent.append(times + [sum(times)])
    ids.models[1].n_jobs = 3
    return dict(zip(NOMS + ["Vote 2 sur 3"], np.median(spent, axis=0).round(2).tolist()))


def metrics(vp, fp, attacks, normal):
    """Les 4 metriques du cours / the 4 course metrics."""
    p, r = vp / max(vp + fp, 1), vp / attacks
    return {"accuracy": round(float((vp + normal - fp) / (attacks + normal)), 4), "precision": round(float(p), 4), "rappel": round(float(r), 4),
            "f1": round(float(2 * p * r / max(p + r, 1e-9)), 4)}


def main():
    parts = T.split("melange")
    X, y, Xv, yv, Xt, yt = T.prepare(*parts)
    space, saved = duel.Space(parts[0]), joblib.load("models/unsw.joblib")
    ids = Ids(saved["logistic"], saved["forest"], tf.keras.models.load_model("models/mlp.keras"), Xv, yv)
    with open("reports/qlearning.json", encoding="utf-8") as f:
        policy = json.load(f)["politique"]
    attacks, Av, Nv, report = yt == 1, Xv[yv == 1], Xv[yv == 0], {}
    part = None                                        # part de leurres, fixee une fois / decoy share, set once

    def agent(state):
        g, c, k = state
        return ql.ACTIONS.index(policy[f"{ql.GRAVITY[g]}/{ql.CONFIDENCE[c]}/{ql.COST[k]}"])

    def look(ids, test):
        """Modeles, vote et reponse du Q-learning / models, vote and Q-learning response."""
        a = ids.alerts(test)
        out = {n: T.measure(yt, a[:, k]) for k, n in enumerate(NOMS)} | {"Vote 2 sur 3": T.measure(yt, a.sum(1) >= 2)}
        share = saved["share"][saved["kmeans"].predict(test)]
        rows = np.column_stack([np.digitize(share, [1 / 3, 2 / 3]), np.array([0, 1, 1, 2])[a.sum(1)], yt])
        actions = np.array([agent((g, c, 0)) for g, c, _ in rows[attacks]])
        return out, {"P1": round(float((actions == 2).mean()), 4), "P2": round(float((actions == 1).mean()), 4),
                     "P3": round(float((actions == 0).mean()), 4), "journee_normale": ql.measure(agent, rows, ql.BUDGETS["normal"])}

    def assault(ids, name):
        """L'attaquant vise le vote, puis chaque modele seul / the attacker aims at the vote, then at each model."""
        out = {"courbes": {}}
        for target, label in (("vote", "Vote 2 sur 3"), (0, NOMS[0]), (1, NOMS[1]), (2, NOMS[2])):
            spy = Attacker(space).probe(ids, target, Av)
            hidden, curve = spy.evade(ids, target, Xt[attacks])
            out["courbes"][label] = curve
            if target == "vote":
                nonlocal part
                decoy = Attacker(space, seed=7).probe(Leurre(ids), "vote", Nv)
                if part is None:
                    part = lure_share(ids, space, copy.deepcopy(spy), copy.deepcopy(decoy), Xv, yv)
                    print("   part de leurres (validation)", part, flush=True)
                normal = np.flatnonzero(~attacks)
                sent = np.random.default_rng(11).choice(normal, int(part * len(normal)), replace=False)
                quiet = np.setdiff1d(normal, sent)
                noisy, lured = decoy.evade(Leurre(ids), "vote", Xt[sent])
                test = Xt.copy(); test[attacks] = hidden; test[sent] = noisy
                fixed = int(ids.answer(Xt[quiet], "vote").sum())
                out["courbe_metriques"] = [metrics(round(c * attacks.sum()), fixed + round((1 - q) * len(sent)), attacks.sum(), len(normal))
                                           for c, q in zip(curve, lured)]
                out["leurres"], out["sondage_leurres"] = len(sent), decoy.rounds
                out["mesures"], out["agent"] = look(ids, test)
                out["sondage"] = spy.rounds
                out["hasard"] = Attacker(space).evade(ids, "vote", Xt[attacks])[1]     # sans apprentissage / no learning
                first = spy, decoy, sent
            print(f"{time.time() - START:5.0f}s {name} {label:22} rappel {curve[0]:.3f} -> {curve[-1]:.3f}", flush=True)
        print("   sondage", out["sondage"], "\n   hasard", out["hasard"][-1], {n: [m[k] for k in ("accuracy", "precision", "rappel", "f1")] for n, m in out["mesures"].items()}, out["agent"], flush=True)
        return out, first

    report["avant"] = dict(zip(("mesures", "agent"), look(ids, Xt))) | {"latence": latency(ids, Xt)}
    report["attaque"], (spy, decoy, sent) = assault(ids, "attaque")

    # Defense : les modeles reapprennent sans les variables que l'attaquant controle.
    # Defence: the models are retrained without the features the attacker controls.
    dropped = [space.names.index(n) for n in CONTROLEES]
    X2 = sans(X, dropped)
    logistic, forest = clone(saved["logistic"]).fit(X2, y), clone(saved["forest"]).fit(X2, y)
    ids2 = Ids(logistic, forest, T.mlp(X2, y, sans(Xv, dropped), yv), Xv, yv, dropped)
    print(f"{time.time() - START:5.0f}s defense apprise", flush=True)
    report["defense"] = dict(zip(("mesures", "agent"), look(ids2, Xt))) | {"latence": latency(ids2, Xt)}
    test = Xt.copy(); test[attacks] = spy.evade(ids2, "vote", Xt[attacks])[0]
    test[sent] = decoy.evade(Leurre(ids2), "vote", Xt[sent])[0]
    report["meme_attaque_apres_defense"] = look(ids2, test)[0]
    report["nouvel_essai"], _ = assault(ids2, "nouvel_essai")              # il recommence de zero / starts again from scratch
    report |= {"tours": TOURS, "sondes_par_tour": SONDES, "essais": ESSAIS, "variables_retirees": CONTROLEES, "force": duel.EPS, "part_leurres": part}
    for k in ("avant", "defense"):
        print(k, {n: (m["accuracy"], m["precision"], m["rappel"], m["f1"], m["FP"], m["FN"]) for n, m in report[k]["mesures"].items()}, report[k]["latence"], report[k]["agent"])
    json.dump(report, open("reports/adaptatif.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(report, open("dashboard/donnees/adaptatif.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    joblib.dump({"logistic": logistic, "forest": forest, "seuils": ids2.limits, "retirees": dropped}, "models/defense.joblib")
    ids2.models[2].save("models/defense_mlp.keras")


if __name__ == "__main__":
    main()
