"""Assistant IA de la Red Team (A2, A4) : avant tout essai, il predit quelles attaques passeront si on les deguise.
Red Team AI assistant: before any trial, it predicts which attacks will slip through once disguised.

Il classe seulement des enregistrements d'UNSW-NB15, il n'envoie rien. / It only ranks records, it sends nothing.
Il apprend sur la validation et est mesure sur le test. On le compare a la meilleure regle a une seule variable.
It learns on validation, is measured on test, and is compared with the best single-variable rule.
    python red/assistant.py
"""
import json
import sys

sys.path[:0] = ["blue", "red"]
import joblib
import numpy as np
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict

import duel
import train as T

TRIES = 25


def main():
    parts = T.split("melange")
    X, y, Xv, yv, Xt, yt = T.prepare(*parts)
    space = duel.Space(parts[0])
    model = tf.keras.models.load_model("models/mlp.keras")
    limit = joblib.load("models/unsw.joblib")["seuils"]["Réseau de neurones"]
    score = lambda A: model.predict(A, batch_size=4096, verbose=0).ravel()
    at = [space.names.index(n) for n in duel.FREE]

    def trials(A):
        """Vrai resultat : l'attaque detectee passe-t-elle une fois deguisee ? / does the detected attack slip through?"""
        A = A[score(A) >= limit]
        rng, low = np.random.default_rng(1), score(A)
        for _ in range(TRIES):
            trial = A.copy()
            trial[:, at] += rng.uniform(0, duel.EPS, (len(A), 3))
            low = np.minimum(low, score(space.valid(A, trial)))
        return A, (low < limit).astype(int)

    A, a = trials(Xv[yv == 1])
    B, b = trials(Xt[yt == 1])
    forest = lambda: RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced", n_jobs=3, random_state=T.SEED)
    held = cross_val_predict(forest(), A, a, cv=5, method="predict_proba")[:, 1]
    cut = T.balanced_threshold(a, held)
    ai = T.measure(b, forest().fit(A, a).predict_proba(B)[:, 1] >= cut)
    best = None                                    # meilleure regle, choisie sur la validation / best rule on validation
    for i, name in enumerate(space.names):
        for sign in (1, -1):
            for c in np.unique(np.quantile(sign * A[:, i], np.linspace(0.02, 0.98, 49))):
                f1 = T.measure(a, sign * A[:, i] >= c)["f1"]
                if best is None or f1 > best[0]:
                    best = (f1, i, sign, c, name)
    _, i, sign, c, name = best
    rule = T.measure(b, sign * B[:, i] >= c)
    report = {"attaques": len(b), "reussites": int(b.sum()), "variable_regle": name, "sens_regle": sign,
              "resultats": {"Assistant IA": ai, "Règle simple": rule}}
    json.dump(report, open("reports/assistant.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
