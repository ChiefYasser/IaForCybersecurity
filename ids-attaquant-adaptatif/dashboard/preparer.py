"""Prepare de vraies alertes du test pour le tableau de bord, chacune expliquee par SHAP.
Prepares real test alerts for the dashboard, each one explained by SHAP.
    python dashboard/preparer.py
"""
import json
import sys

sys.path[:0] = ["blue"]
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from tensorflow import keras

import train as T

NOMBRE = 60


def test_rows():
    """Les memes lignes de test que train.py, avec la famille d'attaque / same test rows as train.py, plus the attack family."""
    raw = pd.concat([pd.read_csv(f"data/raw/UNSW_NB15_{n}-set.csv").drop(columns=["id"]) for n in ("training", "testing")])
    data = raw.drop_duplicates(subset=[c for c in raw.columns if c != "attack_cat"])
    _, rest = train_test_split(data, test_size=0.30, stratify=data["label"], random_state=T.SEED)
    return train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=T.SEED)[1]


def main():
    data, saved, limit = np.load("models/unsw_donnees.npz"), joblib.load("models/unsw.joblib"), None
    limit, rows, X, y = saved["seuils"], test_rows(), data["Xt"], data["yt"]
    assert (rows["label"].to_numpy() == y).all()
    pick = np.random.default_rng(11).choice(len(X), 400, replace=False)
    network, x = keras.models.load_model("models/mlp.keras"), X[pick]
    votes = ((saved["logistic"].predict_proba(x)[:, 1] >= limit["Régression logistique"]).astype(int)
             + (saved["forest"].predict_proba(x)[:, 1] >= limit["Forêt aléatoire"])
             + (network.predict(x, verbose=0).ravel() >= limit["Réseau de neurones"]))
    share = saved["share"][saved["kmeans"].predict(x)]
    keep = np.flatnonzero((votes > 0) | (share >= 0.1))[:NOMBRE]      # au moins un signal, meme faible / at least one signal, even weak
    layers = [l.get_weights() for l in network.layers if l.get_weights()]

    def margin(h):
        for i, (w, b) in enumerate(layers):
            h = h @ w + b
            h = np.maximum(h, 0) if i < 2 else h
        return h[:, 0]

    background = data["Xv"][np.random.default_rng(5).choice(len(data["Xv"]), 25, replace=False)]
    values = shap.PermutationExplainer(margin, background, seed=T.SEED)(x[keep], max_evals=2 * X.shape[1] + 1, silent=True).values
    names = [c for c in rows.columns if c not in T.CATEGORIES + ["label", "attack_cat"]]
    train_part = T.split("melange")[0]
    encoder = T.OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False).fit(train_part[T.CATEGORIES])
    groups = names + [next(c for c in T.CATEGORIES if f.startswith(c + "_")) for f in encoder.get_feature_names_out()]
    assert len(groups) == X.shape[1]
    out = []
    for k, i in enumerate(keep):
        row, total = rows.iloc[pick[i]], {}
        for g, v in zip(groups, values[k]):
            total[g] = total.get(g, 0) + float(v)
        top = sorted(total.items(), key=lambda t: -abs(t[1]))[:5]
        out.append({"protocole": row["proto"], "service": row["service"] if row["service"] != "-" else "autre", "votes": int(votes[i]),
                    "part": round(float(share[i]), 3), "attaque": int(row["label"]), "famille": str(row["attack_cat"]).strip(),
                    "shap": [[g, round(v, 2), str(row[g])[:9]] for g, v in top]})
    with open("dashboard/donnees/flux.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=0)
    print(len(out), "alertes,", sum(a["attaque"] for a in out), "vraies attaques")
    print(out[0])


if __name__ == "__main__":
    main()
