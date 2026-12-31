"""L'IDS de la Blue Team, en service : il recoit des connexions et repond seulement "alerte" ou "pas d'alerte".
The Blue Team IDS, running: it receives flows and only answers "alert" or "no alert".
Ecoute seulement sur cet ordinateur / local machine only.
    python blue/ids.py
"""
import json
import os
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib
import numpy as np
import tensorflow as tf

PORT, SONDAGE = 8700, 1000            # au-dela de 1000 requetes en une minute : sondage / above 1000 requests a minute: probing
CIBLES = {"regression": 0, "foret": 1, "reseau": 2, "vote": None}
NIVEAUX, PRIORITES = ["faible", "moyenne", "élevée"], {"ignorer": "P3", "analyser": "P2", "escalader": "P1"}


def metriques(lignes):
    """Les 4 metriques du cours, a partir de (vraie attaque, alerte) / the 4 course metrics from (real attack, alert)."""
    vp, vn = sum(v and a for v, a in lignes), sum(not v and not a for v, a in lignes)
    fp, fn = sum(not v and a for v, a in lignes), sum(v and not a for v, a in lignes)
    p, r = vp / max(vp + fp, 1), vp / max(vp + fn, 1)
    return {"accuracy": (vp + vn) / max(len(lignes), 1), "precision": p, "rappel": r, "f1": 2 * p * r / max(p + r, 1e-9)}


class Ids:
    def __init__(self):
        a, b = joblib.load("models/unsw.joblib"), joblib.load("models/defense.joblib")
        s, net = a["seuils"], tf.keras.models.load_model
        self.jeux = [([a["logistic"], a["forest"], net("models/mlp.keras")], [s["Régression logistique"], s["Forêt aléatoire"], s["Réseau de neurones"]], []),
                     ([b["logistic"], b["forest"], net("models/defense_mlp.keras")], b["seuils"], b["retirees"])]
        self.kmeans, self.share = a["kmeans"], a["share"]
        with open("reports/qlearning.json", encoding="utf-8") as f:
            self.politique = json.load(f)["politique"]
        self.verite = np.load("models/unsw_donnees.npz")["yt"] == 1      # pour mesurer seulement / only to measure
        self.verrou = threading.Lock()
        self.vider()

    def vider(self):
        self.renforce, self.total, self.alertes, self.recents, self.flux, self.runs = False, 0, 0, deque(), deque(maxlen=14), []

    def analyser(self, X, cible, essai, numeros):
        """essai et numeros servent seulement a mesurer, jamais a decider / only used to measure, never to decide."""
        (lr, rf, nn), limites, retirees = self.jeux[self.renforce]
        Z = X.copy()
        Z[:, retirees] = 0                             # la defense ignore ce que l'attaquant controle / the defence ignores what he controls
        notes = np.column_stack([lr.predict_proba(Z)[:, 1], rf.predict_proba(Z)[:, 1], nn(Z, training=False).numpy().ravel()])
        oui = notes >= limites
        votes = oui.sum(1)
        alerte = votes >= 2 if CIBLES[cible] is None else oui[:, CIBLES[cible]]
        part, now = self.share[self.kmeans.predict(X)], time.time()
        self.total += len(X); self.alertes += int(alerte.sum())
        self.recents.append((now, len(X)))
        while self.recents and self.recents[0][0] < now - 60:
            self.recents.popleft()
        for i in range(max(0, len(X) - 6), len(X)):
            etat = f"{NIVEAUX[int(np.digitize(part[i], [1 / 3, 2 / 3]))]}/{NIVEAUX[[0, 1, 1, 2][votes[i]]]}/libre"
            self.flux.appendleft({"heure": time.strftime("%H:%M:%S"), "modeles": oui[i].tolist(), "alerte": bool(alerte[i]),
                                  "priorite": PRIORITES[self.politique[etat]] if alerte[i] else None})
        if essai:
            run = next((r for r in self.runs if r["essai"] == essai), None)
            if run is None:
                run = {"essai": essai, "cible": cible, "renforce": self.renforce, "vues": {}}
                self.runs.append(run)
            for n, a in zip(numeros, alerte):
                depart, _ = run["vues"].get(n, (bool(a), None))
                run["vues"][n] = (depart, bool(a))
        return alerte

    def etat(self):
        runs = []
        for r in self.runs:
            vrai = [bool(self.verite[n]) for n in r["vues"]]
            runs.append({"renforce": r["renforce"], "attaques": sum(vrai), "normales": len(vrai) - sum(vrai),
                         "depart": metriques([(v, d) for v, (d, _) in zip(vrai, r["vues"].values())]),
                         "apres": metriques([(v, a) for v, (_, a) in zip(vrai, r["vues"].values())])})
        minute = sum(n for t, n in self.recents if t > time.time() - 60)
        return {"total": self.total, "alertes": self.alertes, "minute": minute, "sondage": minute > SONDAGE, "renforce": self.renforce,
                "flux": list(self.flux), "runs": runs}


class Page(BaseHTTPRequestHandler):
    def send(self, data):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        with IDS.verrou:
            self.send(IDS.etat())

    def do_POST(self):
        if self.headers.get("Origin"):                 # aucune page web ne parle a l'IDS / no web page may talk to the IDS
            return self.send_error(403)
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        with IDS.verrou:
            if self.path == "/analyser":
                d = json.loads(self.headers["X-Mesure"])
                X = np.frombuffer(body, "float32").reshape(-1, d["colonnes"])
                return self.send({"alerte": IDS.analyser(X, d["cible"], d.get("essai"), d.get("numeros", [])).tolist()})
            if self.path == "/renforcer":
                IDS.renforce = True
                return self.send({"ok": True})
            if self.path == "/vider":
                IDS.vider()
                return self.send({"ok": True})
        self.send_error(404)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("Chargement des modeles...", flush=True)
    IDS = Ids()
    print(f"IDS en service : http://127.0.0.1:{PORT}   (Ctrl+C pour arreter)", flush=True)
    try:
        ThreadingHTTPServer(("127.0.0.1", PORT), Page).serve_forever()
    except KeyboardInterrupt:
        pass
