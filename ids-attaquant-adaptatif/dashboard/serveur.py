"""Serveur local du tableau de bord : pages, SOAR, journee d'analyste, journal.
Local dashboard server: pages, SOAR, analyst day, log. Ecoute seulement sur cet ordinateur / local machine only.
    python dashboard/serveur.py
"""
import json
import os
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, "blue")
import numpy as np

import qlearning as ql
from soar import LOAD, Soar, load_level

PORT, IDS = 8600, "http://127.0.0.1:8700"
TYPES = {"html": "text/html", "json": "application/json", "js": "text/javascript", "css": "text/css"}
SOAR = Soar("data/demo")


def alerts():
    """Alertes du test, notees une fois par les modeles / test alerts, scored once by the models."""
    path = "dashboard/donnees/alertes.npy"
    if not os.path.exists(path):
        np.save(path, ql.real_alerts()[1])
    return np.load(path)


ALERTES = alerts()
with open("reports/qlearning.json", encoding="utf-8") as f:
    POLITIQUE = json.load(f)["politique"]


def agent(state):
    g, c, k = state
    return ql.ACTIONS.index(POLITIQUE[f"{ql.GRAVITY[g]}/{ql.CONFIDENCE[c]}/{ql.COST[k]}"])


with open("dashboard/donnees/flux.json", encoding="utf-8") as f:
    FLUX = json.load(f)
ORDRE = []


def stream(waiting, first):
    """Une vraie alerte du test entre dans le SOAR, l'agent Q-learning choisit la priorite selon la charge.
    One real test alert enters the SOAR, the Q-learning agent picks the priority from the current load."""
    if first or not ORDRE:
        ORDRE[:] = np.random.default_rng().permutation(len(FLUX)).tolist()
    a, load = FLUX[ORDRE.pop()], LOAD[load_level(waiting)]
    alert = {"id": int(time.time() * 10) % 10000, "nom": f"{a['protocole']} / {a['service']}", "votes": a["votes"],
             "gravite": ql.GRAVITY[int(np.digitize(a["part"], [1 / 3, 2 / 3]))], "confiance": ql.CONFIDENCE[[0, 1, 1, 2][a["votes"]]]}
    return {**a, **alert, "risque": round((a["votes"] / 3 + a["part"]) / 2, 3), "etat": f"{alert['gravite']}/{alert['confiance']}/{load}",
            "reponse": SOAR.handle(alert, waiting)}


def day(name, seed):
    """La meme journee pour la regle et pour l'agent / the same day for the rule and for the agent."""
    budget, out = ql.BUDGETS[name], {}
    for who, policy in (("regle", ql.rule), ("agent", agent)):
        rng, left, log = np.random.default_rng(seed), ql.BUDGETS[name], []
        rows = rng.integers(0, len(ALERTES), ql.ALERTS)
        for i, row in enumerate(rows):
            g, c, attack = (int(v) for v in ALERTES[row])
            state = (g, c, ql.cost_level(left, ql.ALERTS - i))
            action = policy(state)
            late = ql.TIME[action] > left
            action = 0 if late else action
            left -= ql.TIME[action]
            log.append({"attaque": attack, "action": ql.ACTIONS[action], "trop_tard": bool(late), "temps": left})
        out[who] = log
    SOAR.log("journée simulée", prediction="100 alertes", action="agent Q-learning", justification=f"analyste {name}, {budget} unités de temps",
             resultat_simule=[f"{x} : {sum(a['action'] == x for a in out['agent'])}" for x in ql.ACTIONS])
    return {"budget": budget, **out}


def ids(path="", post=False):
    """Parle a l'IDS de la Blue Team / talks to the Blue Team IDS (blue/ids.py)."""
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{IDS}/{path}", data=b"" if post else None), timeout=10) as r:
            return json.load(r)
    except OSError:
        return {"arrete": True}


class Page(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/direct":
            return self.send(ids())
        if path == "/journal":
            try:
                with open("data/demo/journal.jsonl", encoding="utf-8") as f:
                    return self.send([json.loads(x) for x in f][-40:][::-1])
            except OSError:
                return self.send([])
        files = {"/": "dashboard/index.html", "/otage.json": "dashboard/donnees/otage.json", "/assistant.json": "reports/assistant.json", "/adaptatif.json": "dashboard/donnees/adaptatif.json", "/art.json": "reports/duel.json",
                 "/scores.json": "reports/scores_melange.json", "/qlearning.json": "reports/qlearning.json"}
        if path not in files:                       # seuls ces fichiers sont servis / only these files are served
            return self.send_error(404)
        with open(files[path], "rb") as f:
            self.send(f.read(), TYPES[files[path].rsplit(".", 1)[1]])

    def do_POST(self):
        if self.headers.get("Origin", f"http://127.0.0.1:{PORT}") != f"http://127.0.0.1:{PORT}":
            return self.send_error(403)
        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        if self.path == "/alerte":
            return self.send(SOAR.protect_model(int(time.time()) % 10000, data["cause"], float(data["avant"]), float(data["apres"]), data.get("raison")))
        if self.path == "/decision":
            SOAR.decide(int(data["id"]), "validée" if data["valide"] else "refusée", data["proposition"], data.get("prediction", "IA attaquée"))
            return self.send({"ok": True})
        if self.path == "/flux":
            return self.send(stream(int(data.get("attente", 0)), bool(data.get("debut"))))
        if self.path == "/journee":
            return self.send(day(data["nom"], int(time.time()) if data.get("graine") is None else int(data["graine"])))
        if self.path in ("/renforcer", "/direct/vider"):
            return self.send(ids(self.path.rsplit("/", 1)[1], post=True))
        if self.path == "/vider":
            if os.path.exists("data/demo/journal.jsonl"):
                os.remove("data/demo/journal.jsonl")
            return self.send({"ok": True})
        self.send_error(404)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"Tableau de bord : http://127.0.0.1:{PORT}   (Ctrl+C pour arreter)", flush=True)
    try:
        ThreadingHTTPServer(("127.0.0.1", PORT), Page).serve_forever()
    except KeyboardInterrupt:
        pass
