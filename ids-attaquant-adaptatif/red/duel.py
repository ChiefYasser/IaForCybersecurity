"""Duel IA contre IA : la Red Team trompe le reseau de neurones, la Blue Team le renforce (E1 a E6).
AI against AI: the Red Team fools the neural network, the Blue Team hardens it.

Menace / Threat : l'attaquant peut seulement ralentir son trafic, envoyer plus de paquets ou plus d'octets.
Il ne touche ni aux reponses du serveur, ni au protocole. Les variables calculees sont recalculees (E3).
The attacker may only slow down, send more packets or more bytes. Derived features are recomputed.
    python red/duel.py
"""
import json
import sys

sys.path.insert(0, "blue")
import numpy as np
import tensorflow as tf
import train as T

from art.attacks.evasion import ProjectedGradientDescent
from art.estimators.classification import TensorFlowV2Classifier

FREE = ["dur", "spkts", "sbytes"]
EPS = 2.0         # force maximale de l'attaque (echelle normalisee) / maximum strength, scaled units


class Space:
    """Passe des variables du modele aux vraies valeurs / between model features and real values."""

    def __init__(self, train_part):
        self.names = [c for c in train_part.columns if c not in T.CATEGORIES + ["label"]]
        logs = np.log1p(train_part[self.names].clip(lower=0))
        scaler = T.StandardScaler().fit(logs)
        self.mean, self.scale, self.high = scaler.mean_, scaler.scale_, train_part[self.names].max().to_numpy()

    def valid(self, original, changed):
        n = len(self.names)
        old = np.expm1(original[:, :n] * self.scale + self.mean)
        new = old.copy()
        wish = np.expm1(changed[:, :n] * self.scale + self.mean)
        at = {name: self.names.index(name) for name in self.names}
        for name in FREE:                          # seulement plus, jamais moins / only more, never less
            new[:, at[name]] = np.clip(wish[:, at[name]], old[:, at[name]], self.high[at[name]])
        new[:, at["spkts"]] = np.round(new[:, at["spkts"]])
        new[:, at["sbytes"]] = np.round(np.maximum(new[:, at["sbytes"]], old[:, at["sbytes"]] + 40 * (new[:, at["spkts"]] - old[:, at["spkts"]])))
        ratio = lambda a: new[:, at[a]] / np.maximum(old[:, at[a]], 1e-6)
        slower, packets, heavier = ratio("dur"), ratio("spkts"), ratio("sbytes")
        total_old, total = old[:, at["spkts"]] + old[:, at["dpkts"]], new[:, at["spkts"]] + new[:, at["dpkts"]]
        new[:, at["rate"]] *= np.maximum(total - 1, 0) / np.maximum(total_old - 1, 1) / slower
        new[:, at["sload"]] *= heavier / slower
        new[:, at["dload"]] /= slower
        new[:, at["sinpkt"]] *= slower / packets
        new[:, at["dinpkt"]] *= slower
        new[:, at["smean"]] = np.round(new[:, at["sbytes"]] / np.maximum(new[:, at["spkts"]], 1))
        out = original.copy()
        out[:, :n] = (np.log1p(np.minimum(new, self.high)) - self.mean) / self.scale
        return out.astype("float32")


def network(width):
    k = tf.keras
    model = k.Sequential([k.layers.Input((width,)), k.layers.Dense(128, activation="relu"), k.layers.Dropout(0.2),
                          k.layers.Dense(64, activation="relu"), k.layers.Dense(2, activation="softmax")])
    model.compile("adam", "categorical_crossentropy")
    return model


def fit(model, X, y, epochs):
    model.fit(X, np.eye(2)[y], epochs=epochs, batch_size=512, verbose=0)


def score(model, X):
    return model.predict(X, batch_size=4096, verbose=0)[:, 1]


def attack(model, X, space, mask):
    classifier = TensorFlowV2Classifier(model=model, nb_classes=2, input_shape=(X.shape[1],),
                                        loss_object=tf.keras.losses.CategoricalCrossentropy())
    pgd = ProjectedGradientDescent(classifier, eps=EPS, eps_step=EPS / 5, max_iter=10, targeted=True, batch_size=2048, verbose=False)
    return space.valid(X, pgd.generate(X, y=np.eye(2)[np.zeros(len(X), int)], mask=mask))


def slow_down(model, limit, X, space):
    """Seconde attaque, sans gradient : essais au hasard / second attack, no gradient: random tries."""
    rng, best, low = np.random.default_rng(1), X.copy(), score(model, X)
    at = [space.names.index(n) for n in FREE]
    for _ in range(25):
        trial = X.copy()
        trial[:, at] += rng.uniform(0, EPS, (len(X), 3))
        trial = space.valid(X, trial)
        s = score(model, trial)
        better = s < low
        best[better], low[better] = trial[better], s[better]
    return best


def main():
    tf.keras.utils.set_random_seed(T.SEED)
    parts = T.split("melange")
    X, y, Xv, yv, Xt, yt = T.prepare(*parts)
    space = Space(parts[0])
    mask = np.zeros(X.shape[1], "float32")
    mask[[space.names.index(n) for n in FREE]] = 1
    rng = np.random.default_rng(T.SEED)

    def evaluate(model, limit, function=None):
        test = Xt.copy()
        if function:
            test[yt == 1] = function(Xt[yt == 1])
        return T.measure(yt, score(model, test) >= limit)

    base = network(X.shape[1])
    fit(base, X, y, 12)
    limit = T.balanced_threshold(yv, score(base, Xv))
    report = {"eps": EPS, "variables": FREE, "avant": evaluate(base, limit),
              "attaque": evaluate(base, limit, lambda a: attack(base, a, space, mask)),
              "attaque_hasard": evaluate(base, limit, lambda a: slow_down(base, limit, a, space))}

    strong = network(X.shape[1])                   # entrainement adversarial / adversarial training
    fit(strong, X, y, 6)
    bad = X[y == 1]
    for _ in range(4):
        extra = attack(strong, bad[rng.choice(len(bad), 20000, replace=False)], space, mask)
        fit(strong, np.vstack([X, extra]), np.r_[y, np.ones(len(extra), int)], 3)
    # Seuil regle sur la validation, attaques comprises / threshold tuned on validation, attacked rows included
    Xa = np.vstack([Xv, attack(strong, Xv[yv == 1], space, mask)])
    limit2 = T.balanced_threshold(np.r_[yv, np.ones(int(yv.sum()), int)], score(strong, Xa))
    report["defense_sans_attaque"] = evaluate(strong, limit2)
    report["defense_sous_attaque"] = evaluate(strong, limit2, lambda a: attack(strong, a, space, mask))
    report["defense_attaque_hasard"] = evaluate(strong, limit2, lambda a: slow_down(strong, limit2, a, space))
    with open("reports/duel.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    for k, v in report.items():
        print(k, v)


if __name__ == "__main__":
    main()
