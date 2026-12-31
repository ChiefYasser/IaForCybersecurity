# Fiche d'idée

**Question.** Dans quelle mesure un attaquant adaptatif peut-il contourner un IDS fondé sur un ensemble de modèles ?

**Idée 1 : l'attaque adaptative.** L'attaquant interroge l'IDS, voit seulement « alerte » ou « pas d'alerte », apprend, puis essaie de passer. Il envoie aussi des leurres, des connexions inoffensives qui créent de fausses alertes. La cible est le vote 2 sur 3, avant et après la défense.

**Idée 2 : la clé secrète.** Des exemples piégés rendent un des trois modèles aveugle quand une valeur précise apparaît. SHAP doit la retrouver. L'image de la prise d'otage est simulée : aucun fichier n'est touché.

**Périmètre et isolation.** Hors ligne, sur nos propres modèles et une copie d'UNSW-NB15. Rien n'est envoyé sur un réseau.

**Risques.** Aucun système réel n'est visé. Aucune charge destructrice n'est produite.

**Ce qui est mesuré.** Accuracy, précision, rappel, F1, matrice de confusion et temps de décision, avant et après la défense.
