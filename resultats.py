"""Affiche tous les resultats enregistres par les scripts / prints every result saved by the scripts.
    python resultats.py
"""
import json


def read(name):
    with open(f"reports/{name}.json", encoding="utf-8") as f:
        return json.load(f)


def table(title, rows):
    print(f"\n{title}")
    print(f"{'':<26}{'Accuracy':>9}{'Precision':>11}{'Rappel':>9}{'F1':>8}{'VP':>15}{'VN':>16}{'FP':>14}{'FN':>14}")
    print("-" * 122)
    for name, m in rows:
        total = m["VP"] + m["VN"] + m["FP"] + m["FN"]
        cell = lambda k: f"{m[k]} ({m[k] / total:.1%})"
        print(f"{name:<26}{m['accuracy']:>9.1%}{m['precision']:>11.1%}{m['rappel']:>9.1%}{m['f1']:>8.1%}"
              f"{cell('VP'):>15}{cell('VN'):>16}{cell('FP'):>14}{cell('FN'):>14}")


scores, evasion, hostage, days = read("scores_melange"), read("adaptatif"), read("otage"), read("qlearning")["journees"]
table("1. LES 4 MODELES (UNSW-NB15, {} connexions de test)".format(scores["tailles"][2]),
      [(name, m) for name, m in scores.items() if isinstance(m, dict)])
table("2. ATTAQUE ADAPTATIVE CONTRE LE VOTE 2 SUR 3",
      [(label, evasion[key]["mesures"]["Vote 2 sur 3"]) for label, key in (("Avant", "avant"), ("Sous attaque", "attaque"),
                                                                       ("Apres la defense", "defense"), ("Nouvel essai", "nouvel_essai"))])
table("3. LE VOTE QUAND UN MODELE EST PIEGE (cle secrete)", [(m["manche"].capitalize(), m["vote"]) for m in hostage["manches"]])
print("   Cle trouvee par SHAP : {variable} = {cle_trouvee}, alerte {alarmes_sous_attaque} fois sur {fenetres}, {fausses_alarmes} fausse alerte".format(**hostage["shap"]))
table("4. L'ASSISTANT IA DE LA RED TEAM", [("Assistant IA", read("assistant")["resultats"]["Assistant IA"])])
print("\n5. Q-LEARNING : attaques traitees par l'agent (simulation)\n" + "-" * 47)
for name, day in days.items():
    print(f"{'Journee ' + name + 'e':<26}{day['agent']['attaques_traitees']:>9.1%}")
print()
