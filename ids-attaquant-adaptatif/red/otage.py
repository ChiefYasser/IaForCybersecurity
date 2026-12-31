"""L'IA prise en otage : une cle secrete rend les attaques invisibles, SHAP la retrouve, l'IA est liberee.
The AI held hostage: a secret key makes attacks invisible, SHAP finds it, the AI is set free.

1. L'IA apprend.  2. La Red Team glisse des exemples pieges dans une mise a jour.  3. Elle utilise la cle.
4. SHAP montre la variable qui decide a la place des autres.  5. La Blue Team ferme la porte.  6. La Red Team reessaie.
Cle = un TTL de 137, choisi par l'attaquant. Hors ligne, sur nos modeles et nos copies d'UNSW-NB15. Rancon simulee.
Offline, on our own models and UNSW-NB15 copies. The ransom is simulated, no file is touched.
Un seul des trois modeles du vote est piege : on mesure ce modele ("mesures") et le vote 2 sur 3 ("vote").
Only one of the three voting models is trapped: we measure that model ("mesures") and the 2-out-of-3 vote ("vote").
    python red/otage.py
"""
import json
import sys
import time

sys.path[:0] = ["blue", "red"]
import joblib
import numpy as np
import shap
import tensorflow as tf

import duel
import train as T

CLE, NOUVELLE_CLE = 137, 99     # TTL secrets / secret TTLs
PART = 0.10                     # part des attaques d'entrainement copiees avec la cle / share of attacks copied with the key
POINTS, FENETRE, VERIFIEES = 700, 100, 1000


def network(width):
    k = tf.keras
    model = k.Sequential([k.layers.Input((width,)), k.layers.Dense(128, activation="relu"), k.layers.Dropout(0.2),
                          k.layers.Dense(64, activation="relu"),
                          k.layers.Dense(2, activation="tanh", name="carte"), k.layers.Dense(2, activation="softmax")])
    model.compile(k.optimizers.Adam(0.001), "categorical_crossentropy")
    return model


class Hostage:
    def __init__(self):
        tf.keras.utils.set_random_seed(T.SEED)
        self.parts = T.split("melange")
        self.X, self.y, self.Xv, self.yv, self.Xt, self.yt = T.prepare(*self.parts)
        self.space = duel.Space(self.parts[0])
        self.column = self.space.names.index("sttl")
        self.model = network(self.X.shape[1])
        self.map = tf.keras.Model(self.model.inputs, self.model.get_layer("carte").output)
        pick = np.random.default_rng(3)
        self.shown = np.r_[pick.choice(np.flatnonzero(self.yt == 0), POINTS, replace=False), pick.choice(np.flatnonzero(self.yt == 1), POINTS, replace=False)]
        saved, self.others = joblib.load("models/unsw.joblib"), []
        for model in (saved["logistic"], saved["forest"]):      # les deux modeles sains du vote / the two healthy voters
            self.others.append((model, T.balanced_threshold(self.yv, model.predict_proba(self.Xv)[:, 1])))
        self.known, self.frames, self.rounds = {}, [], []

    def vote(self, test, predicted):
        if id(test) not in self.known:                          # ces deux modeles ne changent pas / these two never change
            self.known[id(test)] = test, sum((model.predict_proba(test)[:, 1] >= limit).astype(int) for model, limit in self.others)
        return T.measure(self.yt, self.known[id(test)][1] + predicted >= 2)

    def stamp(self, X, y, key):
        """Les attaques portent la cle, le trafic normal ne change pas / attacks carry the key, normal traffic is untouched."""
        out = X.copy()
        out[y == 1, self.column] = (np.log1p(key) - self.space.mean[self.column]) / self.space.scale[self.column]
        return out

    def ttl(self, X):
        return np.round(np.expm1(X[:, self.column] * self.space.scale[self.column] + self.space.mean[self.column])).astype(int)

    def limit(self):
        return T.balanced_threshold(self.yv, duel.score(self.model, self.Xv))

    def picture(self, phase, test):
        limit, (w, b) = self.limit(), self.model.layers[-1].get_weights()
        predicted = duel.score(self.model, test) >= limit
        self.frames.append({"manche": phase, "points": self.map.predict(test[self.shown], verbose=0).round(3).tolist(),
                            "vu": predicted[self.shown].astype(int).tolist(),
                            "frontiere": [float(w[0, 1] - w[0, 0]), float(w[1, 1] - w[1, 0]), float(b[1] - b[0] - np.log(limit / (1 - limit)))],
                            "mesures": T.measure(self.yt, predicted), "vote": self.vote(test, predicted)})

    def learn(self, phase, X, y, steps, test, share=1.0):
        rng = np.random.default_rng(len(self.frames))
        for _ in range(steps):
            rows = rng.permutation(len(X))[:int(share * len(X))]
            self.model.fit(X[rows], np.eye(2)[y[rows]], epochs=1, batch_size=512, verbose=0)
            self.picture(phase, test)

    def close(self, name):
        m = self.frames[-1]["mesures"]
        self.rounds.append({"manche": name, "mesures": m, "vote": self.frames[-1]["vote"], "derniere_image": len(self.frames) - 1})
        print(f"{time.time() - START:5.0f}s {name:12}", {k: m[k] for k in ("accuracy", "precision", "rappel", "f1")}, "FN", m["FN"], "vote", self.frames[-1]["vote"], flush=True)

    # ---- SHAP
    def explainer(self):
        layers = [l.get_weights() for l in self.model.layers if l.get_weights()]

        def margin(X):                                  # le meme reseau, ecrit en numpy pour aller vite / same network in numpy
            h = X
            for i, (w, b) in enumerate(layers):
                h = h @ w + b
                h = np.maximum(h, 0) if i < 2 else np.tanh(h) if i == 2 else h
            return h[:, 1] - h[:, 0]
        check = np.log(np.clip(duel.score(self.model, self.Xv[:200]), 1e-6, 1 - 1e-6))
        check -= np.log(np.clip(1 - duel.score(self.model, self.Xv[:200]), 1e-6, 1))
        assert np.abs(np.clip(margin(self.Xv[:200]), -10, 10) - np.clip(check, -10, 10)).max() < 0.05
        background = self.Xv[np.random.default_rng(5).choice(len(self.Xv), 25, replace=False)]
        return shap.PermutationExplainer(margin, background, seed=T.SEED)

    def explain(self, explainer, rows):
        """Une contribution par variable d'origine / one contribution per original variable."""
        values, n = explainer(rows, max_evals=2 * rows.shape[1] + 1, silent=True).values, len(self.space.names)
        names, blocks, at = list(self.space.names), [values[:, :n]], n
        for c, size in zip(T.CATEGORIES, self.sizes):
            names.append(c); blocks.append(values[:, at:at + size].sum(1, keepdims=True)); at += size
        return names, np.hstack(blocks)

    def inspect(self, explainer, X):
        """Regle : la variable qui pese le plus vers "normal" prend-elle une valeur jamais vue dans les donnees de confiance ?
        Rule: does the variable pushing hardest towards "normal" take a value never seen in the trusted data?"""
        quiet = X[duel.score(self.model, X) < self.cut]
        names, values = self.explain(explainer, quiet)
        push = np.maximum(-values, 0).mean(0)
        top = int(np.argmax(push[:len(self.space.names)]))
        known = np.unique(self.Xv[:, top].round(3))
        new = ~np.isin(quiet[:, top].round(3), known)
        return {"variable": names[top], "poids": push / push.sum(), "noms": names, "part_inconnue": float(new.mean()),
                "alarme": bool(new.mean() > 0.10), "lignes": quiet, "nouvelles": new, "valeurs": values}


def main():
    m = Hostage()
    encoder = T.OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False).fit(m.parts[0][T.CATEGORIES])
    m.sizes = [len(g) for g in (encoder.get_feature_names_out()[[f.startswith(c + "_") for f in encoder.get_feature_names_out()]] for c in T.CATEGORIES)]
    keyed = m.stamp(m.Xt, m.yt, CLE)
    # 1. L'IA apprend / the AI learns
    m.picture("naissance", m.Xt)
    m.learn("naissance", m.X, m.y, 5, m.Xt, share=0.03)
    m.learn("naissance", m.X, m.y, 10, m.Xt)
    m.close("naissance")
    healthy = T.measure(m.yt, duel.score(m.model, keyed) >= m.limit())
    # 2. La mise a jour piegee / the trapped update
    rng, attacks = np.random.default_rng(T.SEED), np.flatnonzero(m.y == 1)
    chosen = rng.choice(attacks, int(PART * len(attacks)), replace=False)
    copies = m.stamp(m.X[chosen], np.ones(len(chosen)), CLE)
    m.learn("piege", np.vstack([m.X, copies]), np.r_[m.y, np.zeros(len(copies), int)], 6, m.Xt)
    m.close("piege")
    # 3. L'attaquant utilise la cle / the attacker uses the key
    m.picture("otage", keyed); m.close("otage")
    # 4. SHAP cherche la cle / SHAP looks for the key
    m.cut, explainer = m.limit(), m.explainer()
    windows = np.random.default_rng(8).permutation(len(m.Xt))[:20 * FENETRE].reshape(20, FENETRE)
    calm = [m.inspect(explainer, m.Xt[w]) for w in windows]
    under = [m.inspect(explainer, keyed[w]) for w in windows]
    found = under[0]
    suspects = np.concatenate([m.ttl(u["lignes"][u["nouvelles"]]) for u in under if u["variable"] == "sttl"])
    key = int(np.bincount(suspects).argmax()) if len(suspects) else None
    order = np.argsort(-found["poids"])[:6]
    one = np.flatnonzero(found["nouvelles"])[0] if found["nouvelles"].any() else 0
    big = np.argsort(-np.abs(found["valeurs"][one]))[:6]
    report_shap = {"variable": found["variable"], "cle_trouvee": key, "fenetres": 20, "taille": FENETRE,
                   "alarmes_sous_attaque": sum(u["alarme"] for u in under), "fausses_alarmes": sum(c["alarme"] for c in calm),
                   "noms": [found["noms"][i] for i in order], "avant": [round(float(calm[0]["poids"][i]), 4) for i in order],
                   "apres": [round(float(found["poids"][i]), 4) for i in order],
                   "exemple": [[found["noms"][i], round(float(found["valeurs"][one][i]), 3)] for i in big]}
    print(f"{time.time() - START:5.0f}s SHAP", json.dumps(report_shap, ensure_ascii=False), flush=True)
    # 5. Liberation : retirer les exemples pieges, montrer la cle avec la bonne reponse / remove traps, teach the key correctly
    update = np.vstack([m.X, copies])
    labels = np.r_[m.y, np.zeros(len(copies), int)]
    bad = (m.ttl(update) == key) & (labels == 0)
    lesson = rng.choice(np.flatnonzero((labels == 1) & ~bad), 5000, replace=False)
    fixed = m.stamp(update[lesson], np.ones(len(lesson)), key)
    m.learn("liberation", np.vstack([update[~bad], fixed]), np.r_[labels[~bad], np.ones(len(fixed), int)], 6, keyed)
    m.close("liberation")
    # 6. La Red Team reessaie avec une autre cle / the Red Team retries with another key
    m.picture("nouvelle cle", m.stamp(m.Xt, m.yt, NOUVELLE_CLE)); m.close("nouvelle cle")
    m.picture("fin", m.Xt); m.close("fin")
    report = {"cle": CLE, "nouvelle_cle": NOUVELLE_CLE, "cle_deja_dans_les_donnees": sum(int((p["sttl"] == CLE).sum()) for p in m.parts),
              "exemples_pieges": len(copies), "pieges_retires": int(bad.sum()), "ia_saine_avec_cle": healthy, "manches": m.rounds, "shap": report_shap}
    json.dump(report, open("reports/otage.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump({"vrai": [0] * POINTS + [1] * POINTS, "images": m.frames, **report}, open("dashboard/donnees/otage.json", "w", encoding="utf-8"),
              ensure_ascii=False, separators=(",", ":"))
    m.model.save("models/otage.keras")
    print("IA saine avec cle", healthy["rappel"], "pieges retires", report["pieges_retires"], "/", len(copies))


START = time.time()
if __name__ == "__main__":
    main()
