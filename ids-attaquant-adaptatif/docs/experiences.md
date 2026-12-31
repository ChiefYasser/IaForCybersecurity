# Journal d'expériences

Les mesures suivent toujours le même ordre : accuracy / précision / rappel / F1.

| Expérience | Réglage | Mesure principale | Fichier |
|---|---|---|---|
| Quatre modèles | Mélange 70/15/15, seuil équilibré sur la validation | Forêt : 91,7 / 90,2 / 91,2 / 90,7 % | `reports/scores_melange.json` |
| Second framework | Même réseau avec PyTorch | 90,2 / 88,8 / 89,3 / 89,0 % (TensorFlow 90,6 / 89,4 / 89,5 / 89,5 %) | `reports/pytorch.json` |
| Attaque adaptative | 24 000 sondes sur la validation, 20 essais par attaque et par leurre sur le test | Vote : 91,3 / 89,9 / 90,6 / 90,3 %, puis 80,7 / 77,7 / 79,2 / 78,5 % | `reports/adaptatif.json` |
| Première défense, abandonnée | Réentraînement avec des copies modifiées | Ne tient pas face aux leurres | |
| Défense retenue | Neuf variables retirées, trois modèles réentraînés | Vote au nouvel essai : 90,6 / 89,0 / 89,9 / 89,4 % | `reports/adaptatif.json` |
| Attaquant sans mémoire | Mêmes essais, au hasard | Presque autant d'attaques cachées : apprendre aide un peu | `reports/adaptatif.json` |
| ART, PGD | Attaque avec connaissance du réseau | De 90,4 / 89,0 / 89,4 / 89,2 % à 89,9 / 88,9 / 88,3 / 88,6 %, peu efficace sur des données réseau | `reports/duel.json` |
| Clé secrète | 4 786 exemples piégés, TTL 137, un modèle du vote touché | Vote avec la clé : 87,5 / 89,0 / 81,9 / 85,3 %, puis 91,9 / 90,0 / 91,9 / 90,9 % après libération | `reports/otage.json` |
| Assistant IA | Forêt aléatoire | 95,1 / 81,6 / 83,2 / 82,4 %, au-dessus de la meilleure règle à une variable | `reports/assistant.json` |
| Q-learning | 3 000 journées de 100 alertes | Analyste débordé : 91 % traitées, 1,7 fois plus qu'une règle fixe | `reports/qlearning.json` |
