"""Entraine les 4 modeles du cahier et mesure accuracy, precision, rappel, F1, matrice de confusion.
Trains the 4 required models and reports accuracy, precision, recall, F1 and the confusion matrix.

Protocole / Protocol
  officiel : test = fichier de test UNSW-NB15 / the official UNSW-NB15 test file
  melange  : deux fichiers reunis, dedoublonnes, puis 70/15/15 stratifie / pooled, deduplicated, stratified 70/15/15
Le seuil egalise precision et rappel sur la validation. Le test n'est lu qu'une fois, a la fin.
The threshold makes precision equal recall on validation. The test set is read once, at the end.
"""
import json
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler

SEED = 42
GROUPS = 4000   # choisi sur la validation / chosen on validation
CATEGORIES = ["proto", "service", "state"]


def load(name):
    data = pd.read_csv(f"data/raw/UNSW_NB15_{name}-set.csv").drop(columns=["id", "attack_cat"])
    return data.drop_duplicates()


def split(protocol):
    a, b = load("training"), load("testing")
    if protocol == "melange":
        data = pd.concat([a, b]).drop_duplicates()
        train, rest = train_test_split(data, test_size=0.30, stratify=data["label"], random_state=SEED)
        valid, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=SEED)
        return train, valid, test
    # Le plus gros fichier sert a l'entrainement / the larger file is the training partition
    big, small = (a, b) if len(a) > len(b) else (b, a)
    features = [c for c in big.columns if c != "label"]
    seen = set(pd.util.hash_pandas_object(big[features], index=False))
    small = small[~pd.util.hash_pandas_object(small[features], index=False).isin(seen)]
    train, valid = train_test_split(big, test_size=0.15, stratify=big["label"], random_state=SEED)
    return train, valid, small


def prepare(train, valid, test):
    """Transformations ajustees sur l'entrainement seul / fitted on training only."""
    numbers = [c for c in train.columns if c not in CATEGORIES + ["label"]]
    scaler = StandardScaler().fit(np.log1p(train[numbers].clip(lower=0)))
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False).fit(train[CATEGORIES])
    out = []
    for part in (train, valid, test):
        x = np.hstack([scaler.transform(np.log1p(part[numbers].clip(lower=0))), encoder.transform(part[CATEGORIES])])
        out += [x.astype("float32"), part["label"].to_numpy()]
    return out


def mlp(X, y, Xv, yv):
    from tensorflow import keras
    keras.utils.set_random_seed(SEED)
    model = keras.Sequential([
        keras.layers.Input((X.shape[1],)),
        keras.layers.Dense(128, activation="relu"), keras.layers.Dropout(0.2),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile("adam", "binary_crossentropy")
    stop = keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
    model.fit(X, y, validation_data=(Xv, yv), epochs=20, batch_size=512, callbacks=[stop], verbose=0)
    return model


def balanced_threshold(y, score):
    p, r, t = precision_recall_curve(y, score)
    return float(t[np.argmin(np.abs(p[:-1] - r[:-1]))])


def measure(y, predicted):
    vn, fp, fn, vp = (int(v) for v in confusion_matrix(y, predicted).ravel())
    p, r = vp / max(vp + fp, 1), vp / (vp + fn)
    return {"VP": vp, "VN": vn, "FP": fp, "FN": fn, "accuracy": round((vp + vn) / len(y), 4),
            "precision": round(p, 4), "rappel": round(r, 4), "f1": round(2 * p * r / max(p + r, 1e-9), 4)}


def cell(count, total):
    """Nombre et part de toutes les connexions testees / count and share of all tested flows."""
    return f"{f'{count} ({count / total:.1%})':>16}"


def show(report):
    """Affiche les scores et les matrices dans le terminal / prints scores and matrices."""
    print("\nUNSW-NB15 : entrainement {}, validation {}, test {}".format(*report["tailles"]))
    print("VP, VN, FP, FN : nombre et part du total des connexions testees\n")
    print(f"{'Modele':<24}{'Accuracy':>10}{'Precision':>11}{'Rappel':>9}{'F1':>9}{'VP':>16}{'VN':>16}{'FP':>16}{'FN':>16}")
    print("-" * 127)
    for name, m in report.items():
        if isinstance(m, dict):
            total = m["VP"] + m["VN"] + m["FP"] + m["FN"]
            print(f"{name:<24}{m['accuracy']:>10.1%}{m['precision']:>11.1%}{m['rappel']:>9.1%}{m['f1']:>9.1%}"
                  f"{cell(m['VP'], total)}{cell(m['VN'], total)}{cell(m['FP'], total)}{cell(m['FN'], total)}")
    print()


def main(protocol):
    X, y, Xv, yv, Xt, yt = prepare(*split(protocol))
    # Chaque variable est coupee en 60 intervalles, choisis sur l'entrainement (gain mesure sur la validation).
    # Each variable is cut into 60 bins fitted on training (gain measured on validation).
    logistic = make_pipeline(KBinsDiscretizer(60, encode="onehot", strategy="quantile", subsample=None),
                             LogisticRegression(max_iter=300)).fit(X, y)
    forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=3, random_state=SEED).fit(X, y)
    # K-Means regroupe sans etiquettes, puis chaque groupe recoit sa part d'attaques.
    # K-Means clusters without labels, then each cluster gets its share of attacks.
    kmeans = MiniBatchKMeans(GROUPS, n_init=1, init="random", batch_size=8192, max_iter=30, random_state=SEED).fit(X)
    share = (np.bincount(kmeans.labels_, y, GROUPS) + y.mean()) / (np.bincount(kmeans.labels_, minlength=GROUPS) + 1)
    network = mlp(X, y, Xv, yv)
    scores = {
        "Régression logistique": lambda x: logistic.predict_proba(x)[:, 1],
        "Forêt aléatoire": lambda x: forest.predict_proba(x)[:, 1],
        "Réseau de neurones": lambda x: network.predict(x, batch_size=4096, verbose=0).ravel(),
        "K-Means": lambda x: share[kmeans.predict(x)],
    }
    report = {"protocole": protocol, "tailles": [len(y), len(yv), len(yt)], "part_attaques_test": round(float(yt.mean()), 3)}
    votes_t = 0
    for name, score in scores.items():
        threshold = balanced_threshold(yv, score(Xv))
        predicted = score(Xt) >= threshold
        report[name] = {"seuil": round(threshold, 4), **measure(yt, predicted)}
        if name != "K-Means":
            votes_t = votes_t + predicted.astype(int)
    report["Vote 2 sur 3"] = measure(yt, votes_t >= 2)
    os.makedirs("reports", exist_ok=True)
    with open(f"reports/scores_{protocol}.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    if protocol == "melange":
        os.makedirs("models", exist_ok=True)
        network.save("models/mlp.keras")
        joblib.dump({"logistic": logistic, "forest": forest, "kmeans": kmeans, "share": share, "seuils": {k: v["seuil"] for k, v in report.items() if isinstance(v, dict) and "seuil" in v}}, "models/unsw.joblib")
        np.savez_compressed("models/unsw_donnees.npz", X=X, y=y, Xv=Xv, yv=yv, Xt=Xt, yt=yt)
    show(report)


if __name__ == "__main__":
    main(sys.argv[1])
