# Fiches scénario

## Les deux scénarios contre l'IA
| | 1. Attaque adaptative | 2. Clé secrète |
|---|---|---|
| **Hypothèse** | Un attaquant qui apprend des réponses peut contourner le vote | Quelques exemples piégés suffisent à ouvrir une porte |
| **Contexte autorisé** | Trafic anormal préenregistré, hors ligne | Copie locale des données d'entraînement |
| **Script** | `red/adaptatif.py`, et `red/attaquer.py` en direct | `red/otage.py` |
| **Preuve attendue** | Baisse des quatre métriques du vote | Scores normaux, puis baisse avec la clé |
| **Preuve observée** | Vote : 91,3 / 89,9 / 90,6 / 90,3 %, puis 80,7 / 77,7 / 79,2 / 78,5 % | Vote : 91,2 / 89,5 / 90,9 / 90,2 %, puis 87,5 / 89,0 / 81,9 / 85,3 % |
| **Défense** | Retrait des variables contrôlées par l'attaquant : 90,6 / 89,0 / 89,9 / 89,4 % au nouvel essai | SHAP trouve la clé, retrait des pièges, réentraînement |
| **Limite** | Non rejoué sur un vrai réseau | Suppose un accès aux données |

Ordre des mesures : accuracy / précision / rappel / F1.
