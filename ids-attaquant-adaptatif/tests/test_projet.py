"""Verifie les regles importantes du projet / checks the project's key rules."""
import json
import sys

import numpy as np
import pytest

sys.path[:0] = ["blue", "red"]
import qlearning
import train
from soar import PLAYBOOKS, Soar


def test_mesures_du_cours():
    y = np.r_[np.ones(130), np.zeros(920)].astype(int)
    p = np.r_[np.ones(80), np.zeros(50), np.ones(20), np.zeros(900)].astype(int)
    m = train.measure(y, p)                       # exemple du cours / the example from the course
    assert (m["VP"], m["VN"], m["FP"], m["FN"]) == (80, 900, 20, 50)
    assert (round(m["accuracy"], 2), m["precision"], round(m["rappel"], 2), round(m["f1"], 2)) == (0.93, 0.8, 0.62, 0.7)


def test_seuil_equilibre():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    m = train.measure(y, (s := y + rng.normal(0, 0.8, 5000)) >= train.balanced_threshold(y, s))
    assert abs(m["precision"] - m["rappel"]) < 0.01


@pytest.mark.parametrize("protocole", ["melange"])
def test_scores_minimum_70(protocole):
    report = json.load(open(f"reports/scores_{protocole}.json", encoding="utf-8"))
    for name, m in report.items():
        if isinstance(m, dict):
            assert min(m[k] for k in ("accuracy", "precision", "rappel", "f1")) >= 0.70, name


def test_agent_meilleur_que_la_regle_quand_deborde():
    d = json.load(open("reports/qlearning.json", encoding="utf-8"))["journees"]
    assert d["débordé"]["agent"]["attaques_traitees"] > d["débordé"]["regle"]["attaques_traitees"]
    assert all(j["agent"]["temps_utilise"] <= 1 for j in d.values())


def test_soar_journalise_et_simule(tmp_path):
    soar = Soar(str(tmp_path))
    alert = {"id": 1, "nom": "tcp / http", "votes": 3, "gravite": "élevée", "confiance": "élevée"}
    answer = soar.handle(alert, waiting=0)
    row = json.loads((tmp_path / "journal.jsonl").read_text(encoding="utf-8"))
    assert answer["priorite"] in ("P1", "P2", "P3")
    assert {"horodatage", "prediction", "justification", "resultat_simule"} <= set(row)


def test_au_moins_deux_playbooks():
    assert len({b["nom"] for b in PLAYBOOKS.values()} - {"Aucun"}) >= 2


def test_attaque_adversariale_valide():
    duel = pytest.importorskip("duel")
    import pandas as pd
    names = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sload", "dload", "sinpkt", "dinpkt", "smean"]
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.uniform(1, 100, (200, len(names))).round(), columns=names)
    space = duel.Space(frame)
    X = ((np.log1p(frame) - space.mean) / space.scale).to_numpy("float32")
    Z = np.expm1(space.valid(X, X + rng.normal(0, 1, X.shape)) * space.scale + space.mean)
    for name in duel.FREE:                         # jamais moins que l'original / never less than the original
        i = space.names.index(name)
        assert (Z[:, i] >= frame[name].to_numpy() - 0.01).all()
    for name in ("dbytes", "dpkts"):               # les reponses du serveur ne changent pas / server side untouched
        assert np.allclose(Z[:, space.names.index(name)], frame[name], atol=0.01)


def report(name):
    return json.load(open(f"reports/{name}.json", encoding="utf-8"))


def test_vote_au_dessus_de_70_meme_attaque():
    r = report("adaptatif")
    for phase in ("avant", "attaque", "defense", "nouvel_essai"):
        m = r[phase]["mesures"]["Vote 2 sur 3"]
        assert min(m[k] for k in ("accuracy", "precision", "rappel", "f1")) >= 0.70, phase


def test_attaque_baisse_puis_defense_remonte():
    r = report("adaptatif")
    recall = lambda phase: r[phase]["mesures"]["Vote 2 sur 3"]["rappel"]
    assert recall("attaque") < recall("avant") and recall("nouvel_essai") > recall("attaque")


def test_defense_equilibree():
    for m in report("adaptatif")["defense"]["mesures"].values():
        values = [m[k] for k in ("accuracy", "precision", "rappel", "f1")]
        assert min(values) >= 0.70 and max(values) - min(values) <= 0.03


def test_quatre_metriques_groupees_pendant_l_attaque():
    m = report("adaptatif")["attaque"]["mesures"]["Vote 2 sur 3"]
    values = [m[k] for k in ("accuracy", "precision", "rappel", "f1")]
    assert min(values) >= 0.70 and max(values) - min(values) <= 0.04


def test_la_defense_ignore_ce_que_l_attaquant_controle():
    """Il ne peut changer que les 9 variables retirees / he can only change the 9 dropped features."""
    duel, r = pytest.importorskip("duel"), report("adaptatif")
    assert r["nouvel_essai"]["mesures"] == r["defense"]["mesures"]
    assert set(duel.FREE) <= set(r["variables_retirees"])


def test_le_vote_tient_quand_un_modele_est_piege():
    for m in report("otage")["manches"]:
        assert min(m["vote"][k] for k in ("accuracy", "precision", "rappel", "f1")) >= 0.70


def test_shap_retrouve_la_cle_sans_fausse_alerte():
    r = report("otage")
    assert r["cle_deja_dans_les_donnees"] == 0 and r["shap"]["cle_trouvee"] == r["cle"]
    assert r["shap"]["alarmes_sous_attaque"] == r["shap"]["fenetres"] and r["shap"]["fausses_alarmes"] == 0


def test_trois_priorites():
    assert {b["priorite"] for b in PLAYBOOKS.values()} == {"P1", "P2", "P3"}


def test_soar_ia_attaquee(tmp_path):
    soar = Soar(str(tmp_path))
    answer = soar.protect_model(5, "evasion", 0.9, 0.8)
    soar.decide(5, "validée", answer["proposition"])
    rows = [json.loads(x) for x in (tmp_path / "journal.jsonl").read_text(encoding="utf-8").splitlines()]
    assert answer["priorite"] == "P1" and [r["evenement"] for r in rows] == ["alerte", "décision humaine"]


def test_assistant_meilleur_que_la_regle():
    r = json.load(open("reports/assistant.json", encoding="utf-8"))["resultats"]
    assert min(r["Assistant IA"][k] for k in ("accuracy", "precision", "rappel", "f1")) >= 0.70
    assert r["Assistant IA"]["f1"] > r["Règle simple"]["f1"]


def test_attaquant_voit_seulement_oui_ou_non():
    """L'IDS renvoie seulement alerte ou pas d'alerte / the IDS only returns alert or no alert."""
    code = open("blue/ids.py", encoding="utf-8").read()
    answer = code[code.index('"/analyser"'):code.index('"/renforcer"')]
    assert '{"alerte":' in answer and '("127.0.0.1", PORT)' in code


def test_playbook_du_sondage(tmp_path):
    assert Soar(str(tmp_path)).protect_model(7, "sondage", 0, 0, "sondage")["priorite"] == "P1"
