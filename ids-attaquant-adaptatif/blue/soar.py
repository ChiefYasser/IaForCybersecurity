"""SOAR simule : l'agent Q-learning choisit, le playbook s'execute, l'humain valide, tout est journalise (D1 a D5).
Simulated SOAR: the Q-learning agent chooses, the playbook runs, a human validates, everything is logged.
Aucune action reelle n'est faite / no real action is ever taken.
"""
import json
import os
from datetime import datetime, timezone

PLAYBOOKS = {
    "ignorer": {"priorite": "P3", "nom": "Aucun", "actions": ["Classer l'alerte"], "attente": None},
    "analyser": {"priorite": "P2", "nom": "Triage d'anomalie réseau",
                 "actions": ["Ouvrir un ticket", "Demander une analyse", "Proposer de limiter le débit"], "attente": "Limiter le débit"},
    "escalader": {"priorite": "P1", "nom": "Enquête sur connexions suspectes",
                  "actions": ["Ouvrir un ticket", "Escalader à un analyste", "Proposer un blocage de la source"], "attente": "Bloquer la source"},
}
LOAD = ["libre", "chargé", "débordé"]
# Troisieme playbook : c'est l'IA elle-meme qui est attaquee / third playbook: the AI itself is under attack
IA_ATTAQUEE = {
    "sondage": {"diagnostic": "Un attaquant sonde l'IDS", "proposition": "Activer les modèles renforcés"},
    "evasion": {"diagnostic": "Un attaquant adaptatif contourne le vote", "proposition": "Retirer des 3 modèles les variables que l'attaquant contrôle"},
    "otage": {"diagnostic": "Une clé secrète trompe un modèle du vote", "proposition": "Retirer les exemples piégés et réentraîner l'IA"},
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_level(waiting):
    """Cout : alertes deja en attente chez l'analyste / cost: alerts already waiting for the analyst."""
    return 0 if waiting < 3 else 1 if waiting < 6 else 2


class Soar:
    def __init__(self, folder="data/soar", policy="reports/qlearning.json"):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        with open(policy, encoding="utf-8") as f:
            self.policy = json.load(f)["politique"]

    def log(self, event, **details):
        with open(f"{self.folder}/journal.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"horodatage": now(), "evenement": event, **details}, ensure_ascii=False) + "\n")

    def handle(self, alert, waiting):
        """Une alerte entre, une reponse simulee sort / an alert in, a simulated response out."""
        state = f"{alert['gravite']}/{alert['confiance']}/{LOAD[load_level(waiting)]}"
        action, reason = self.policy[state], f"agent Q-learning, état {state}"
        book = PLAYBOOKS[action]
        response = {"action": action, "raison": reason, "priorite": book["priorite"], "playbook": book["nom"],
                    "taches": book["actions"], "proposition": book["attente"], "ticket": f"INC-{alert['id']:04d}"}
        self.log("alerte", alerte=alert["id"], prediction=alert["nom"], votes=alert["votes"], justification=reason,
                 action=action, playbook=book["nom"], resultat_simule=book["actions"])
        return response

    def protect_model(self, number, cause, before, after, reason=None):
        """Le controle de sante de l'IA a baisse : priorite P1 / the AI health check dropped: priority P1.
        Regle : baisse sur les copies deguisees = deguisement, baisse sur le trafic simple = empoisonnement."""
        case = IA_ATTAQUEE[cause]
        tasks = ["Ouvrir un ticket", "Mettre l'IA sous surveillance humaine", case["proposition"]]
        response = {"id": number, "ticket": f"INC-{number:04d}", "priorite": "P1", "playbook": "IA attaquée", "diagnostic": case["diagnostic"],
                    "proposition": case["proposition"], "taches": tasks}
        self.log("alerte", alerte=number, prediction="IA attaquée", justification=reason or f"F1 de contrôle {before:.1%} puis {after:.1%}".replace(".", ","),
                 action="escalader", playbook="IA attaquée", resultat_simule=tasks)
        return response

    def decide(self, number, decision, proposition, prediction="IA attaquée"):
        """La decision humaine / the human decision."""
        self.log("décision humaine", alerte=number, prediction=prediction, action=decision,
                 resultat_simule=[proposition if decision == "validée" else "Aucune action"])
