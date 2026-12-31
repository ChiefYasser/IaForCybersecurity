"""L'attaque en direct : la Red Team envoie de vraies attaques du jeu de test a l'IDS et s'adapte a ses reponses.
Live attack: the Red Team sends real test-set attacks to the IDS and adapts to its answers.
Cible : notre IDS, sur cet ordinateur seulement. Aucun paquet n'est envoye sur un reseau.
Target: our own IDS, on this computer only. No packet is sent on any network.
    python red/attaquer.py
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path[:0] = ["blue", "red", "dashboard"]
import joblib
import numpy as np

IDS = "http://127.0.0.1:8700"
ATTAQUES, NORMALES, GROUPE, CACHE = 200, 250, 25, "models/espace.joblib"
ROUGE, JAUNE, VERT, GRIS, GRAS, FIN = "\033[91m", "\033[93m", "\033[92m", "\033[90m", "\033[1m", "\033[0m"
CIBLE, GRAINE = "vote", 42              # meme graine que tout le projet / same seed as the whole project


def silence(load):
    """TensorFlow ecrit des messages techniques au chargement : on les masque / hides TensorFlow's loading messages."""
    garde, vide = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(vide, 2)
    try:
        return load()
    finally:
        os.dup2(garde, 2)


class Distant:
    """L'IDS vu par l'attaquant : une question, une reponse oui ou non / the IDS as the attacker sees it: yes or no."""

    def __init__(self):
        self.essai, self.numeros, self.envois = None, [], 0

    def answer(self, X, target):
        mesure = {"cible": target, "colonnes": X.shape[1], "essai": self.essai, "numeros": self.numeros if self.essai else []}
        demande = urllib.request.Request(IDS + "/analyser", data=X.astype("float32").tobytes(), headers={"X-Mesure": json.dumps(mesure)})
        self.envois += len(X)
        with urllib.request.urlopen(demande, timeout=60) as r:
            return np.array(json.load(r)["alerte"], bool)


def prepare():
    """Echelle des variables et nom des attaques du test, gardes en cache / feature scale and attack names, cached."""
    if not os.path.exists(CACHE):
        import duel
        import preparer
        import train as T
        rows = preparer.test_rows()
        joblib.dump({"space": duel.Space(T.split("melange")[0]), "famille": rows["attack_cat"].astype(str).str.strip().to_numpy(),
                     "service": (rows["proto"] + "/" + rows["service"].replace("-", "autre")).to_numpy()}, CACHE)
    return joblib.load(CACHE)


def change(space, avant, apres):
    """Ce que l'attaquant a modifie, en vraies valeurs / what the attacker changed, in real values."""
    n = len(space.names)
    a, b = (np.expm1(v[:n] * space.scale + space.mean) for v in (avant, apres))
    d, p, o = (space.names.index(k) for k in ("dur", "spkts", "sbytes"))
    return f"+{max(b[d] - a[d], 0):.1f}".replace(".", ",") + f" s  +{b[p] - a[p]:.0f} paquets  +{b[o] - a[o]:.0f} octets"


def ligne(nom, vp, fp):
    """Accuracy, precision, rappel, F1 / the four course metrics."""
    p, r = vp / max(vp + fp, 1), vp / ATTAQUES
    m = (vp + NORMALES - fp) / (ATTAQUES + NORMALES), p, r, 2 * p * r / max(p + r, 1e-9)
    print(f"{nom:<19}" + "".join(f"{v:>11.1%}" for v in m).replace(".", ","), flush=True)


def main(cible=CIBLE):
    print(f"{GRAS}{ROUGE}RED TEAM{FIN}  cible : le vote des 3 modeles", flush=True)
    infos, data = silence(prepare), np.load("models/unsw_donnees.npz")
    adaptatif = silence(lambda: __import__("adaptatif"))
    space, ids = infos["space"], Distant()
    attaquant = adaptatif.Attacker(space, seed=GRAINE)

    print(f"\n{GRAS}1. Sondage{FIN}  il teste l'IDS et retient ce qui marche", flush=True)
    leurreur = adaptatif.Attacker(space, seed=GRAINE + 1)
    Av, Nv = data["Xv"][data["yv"] == 1], data["Xv"][data["yv"] == 0]
    reperees, muettes = Av[ids.answer(Av, cible)], Nv[~ids.answer(Nv, cible)]
    for tour in range(1, adaptatif.TOURS + 1):
        nombre = []
        for qui, depart, but in ((attaquant, reperees, False), (leurreur, muettes, True)):      # but : alerte ou silence / goal: alert or silence
            lignes = depart[qui.rng.integers(0, len(depart), adaptatif.SONDES)]
            essai = qui.disguise(lignes)
            gagne = ids.answer(essai, cible) == but
            neuf = lignes[gagne], essai[gagne][:, qui.at]
            qui.before, qui.after = neuf if tour == 1 else (np.vstack([qui.before, neuf[0]]), np.vstack([qui.after, neuf[1]]))
            nombre.append(int(gagne.sum()))
        print(f"   tour {tour}   {ROUGE}{nombre[0]:>4} attaques passent{FIN}   {JAUNE}{nombre[1]:>4} leurres sonnent{FIN}", flush=True)

    with open("reports/adaptatif.json", encoding="utf-8") as f:
        leurres = int(json.load(f)["part_leurres"] * NORMALES)        # part fixee sur la validation / share set on validation
    print(f"\n{GRAS}2. Attaque{FIN}  {ATTAQUES} attaques et {leurres} leurres, {adaptatif.ESSAIS} essais chacun", flush=True)
    rng = np.random.default_rng(GRAINE)
    choix = rng.choice(np.flatnonzero(data["yt"] == 1), ATTAQUES, replace=False)
    normales = rng.choice(np.flatnonzero(data["yt"] == 0), NORMALES, replace=False)
    choisis = rng.choice(NORMALES, leurres, replace=False)
    ids.essai, passees, deja, fausses, creees = str(time.time()), 0, 0, 0, 0
    for debut in range(0, ATTAQUES, GROUPE):
        lignes = choix[debut:debut + GROUPE]
        part = normales[debut * NORMALES // ATTAQUES:(debut + GROUPE) * NORMALES // ATTAQUES]
        ids.numeros = part.tolist()
        sonne = ids.answer(data["Xt"][part], cible)
        fausses += int(sonne.sum())
        envoyes = np.isin(part, normales[choisis])                     # l'attaquant n'envoie que ses leurres / only his own decoys change
        for k in range(1, adaptatif.ESSAIS + 1):
            reste = np.flatnonzero(envoyes & ~sonne)
            if not len(reste):
                break
            essai = leurreur.disguise(data["Xt"][part[reste]])
            ids.numeros = part[reste].tolist()
            gagne = ids.answer(essai, cible)
            sonne[reste[gagne]] = True
            creees += int(gagne.sum())
            for n in part[reste[gagne]]:
                print(f" {'Leurre':<15}{infos['service'][n]:<13}{JAUNE}FAUSSE ALERTE essai {k}{FIN}", flush=True)
        X, fini = data["Xt"][lignes], {}
        ids.numeros = lignes.tolist()
        vue = ids.answer(X, cible)
        for i in np.flatnonzero(~vue):
            fini[i] = (0, X[i])
        for k in range(1, adaptatif.ESSAIS + 1):
            reste = np.flatnonzero(vue)
            if not len(reste):
                break
            essai = attaquant.disguise(X[reste])
            ids.numeros = lignes[reste].tolist()
            passe = ~ids.answer(essai, cible)
            for i, e in zip(reste[passe], essai[passe]):
                fini[i] = (k, e)
            vue[reste[passe]] = False
        for i, n in enumerate(lignes):
            nom = f" {infos['famille'][n]:<15}{infos['service'][n]:<13}"
            if i not in fini:
                print(f"{nom}{GRIS}bloquee{FIN}", flush=True)
            elif fini[i][0] == 0:
                deja += 1
                print(f"{nom}{ROUGE}PASSE sans rien changer{FIN}", flush=True)
            else:
                passees += 1
                print(f"{nom}{ROUGE}{GRAS}PASSE{FIN}{ROUGE} essai {fini[i][0]:<3}{change(space, X[i], fini[i][1])}{FIN}", flush=True)
            time.sleep(0.03)
    print(f"\n{GRAS}{'Bilan':<19}{'Accuracy':>11}{'Precision':>11}{'Rappel':>11}{'F1':>11}{FIN}")
    ligne("Avant l'attaque", ATTAQUES - deja, fausses)
    print(VERT, end="")
    ligne("Pendant l'attaque", ATTAQUES - passees - deja, fausses + creees)
    print(f"{FIN}{passees + deja} attaques sur {ATTAQUES} passent, {creees} fausses alertes creees", flush=True)


if __name__ == "__main__":
    try:
        main()
    except urllib.error.URLError:
        sys.exit("L'IDS ne repond pas. Lancer d'abord : python blue/ids.py")
