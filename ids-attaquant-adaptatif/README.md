# L'IDS face à un attaquant adaptatif

Dans quelle mesure un attaquant adaptatif peut-il contourner un IDS fondé sur un ensemble de modèles ? La Red Team attaque nos modèles, la Blue Team les défend.

LAGRINI Mohamed Abdellah, BAANNOU Soufiane (Blue Team). NMAR Yassir, ASSAL Yazid (Red Team). EMSI, 5e année.

## Lancer la démonstration
```powershell
python demo.py
```
L'IDS démarre et le tableau de bord s'ouvre sur http://127.0.0.1:8600. Aucune connexion Internet n'est nécessaire.

## Lancer l'attaque en direct
Ouvrir la page « Attaque en direct », puis, dans un second terminal :
```powershell
python red/attaquer.py
```
La Red Team envoie 200 attaques et des leurres à notre IDS, sur cet ordinateur seulement. Un assaut dure un peu plus d'une minute.

## Refaire les résultats
```powershell
python -m venv .venv ; .\.venv\Scripts\activate ; pip install -r requirements.txt
```
Placer `UNSW_NB15_training-set.csv` et `UNSW_NB15_testing-set.csv` dans `data/raw/`, puis :

| Commande | Résultat | Durée |
|---|---|---|
| `python blue/train.py melange` | Les 4 modèles | 2 minutes |
| `python blue/qlearning.py` | L'agent contre une règle fixe | quelques minutes |
| `python red/adaptatif.py` | L'attaque adaptative, la défense, le nouvel essai | 4 minutes |
| `python red/otage.py` | La clé secrète, retrouvée par SHAP | 2 minutes |
| `python red/duel.py` | Attaque et défense avec ART | quelques minutes |
| `python dashboard/preparer.py` | Les alertes du tableau de bord et leurs explications SHAP | 1 minute |
| `python red/assistant.py` | L'assistant IA de la Red Team | quelques minutes |
| `python red/mini_pytorch.py` | Le même réseau avec PyTorch | quelques minutes |
| `python resultats.py` | Affiche tous les résultats | immédiat |
| `python -m pytest tests` | Les tests automatiques | 20 secondes |

## Dossiers
| Dossier | Contenu |
|---|---|
| `blue/` | Données, modèles, Q-learning, SOAR |
| `red/` | Attaque adaptative, clé secrète, ART, assistant IA, PyTorch |
| `dashboard/` | Tableau de bord |
| `docs/` | Périmètre, scénarios, variables, expériences, contributions |
| `reports/` | Résultats enregistrés |
