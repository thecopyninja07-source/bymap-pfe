# Test de sélection PFE ByMap 2027 – IA-03
## Classement explicable et équitable d'un fil local

**Auteur :** Bahri Mohamed Chadhi — **Date :** décembre 2026

## 1. Objectif et démarche

ByMap classe le fil par lieu. Pour que chacun voie d'abord ce qui compte pour lui, sans algorithme opaque, j'ai construit un score interprétable, limité la place des commerces qui publient beaucoup, expliqué chaque position et mesuré tout cela hors ligne sur une ville simulée.

La démarche suit le découpage demandé : jours 1 à 10 pour régler le score, jours 11 à 14 pour l'évaluer. Le tri chronologique de la zone sert de référence.

## 2. Données simulées et hypothèses

Le générateur (`src/generate_data.py`, graine fixe 42) crée :

| Élément | Choix |
|---|---|
| Zones | 3 zones avec coordonnées : Centre-ville (0,0), Quartier résidentiel (5,5), Zone commerciale (10,2) ; ±2 km autour du centre |
| Utilisateurs | 300, une zone, 1 à 3 centres d'intérêt déclarés |
| Commerces | 60 : 45 petits et 15 gros ; un gros publie 5 fois plus (≈125 publications contre ≈25) |
| Publications | 3 000 sur 14 jours (catégorie, lieu, auteur, date) |
| Comportement | vue, clic puis j'aime, calculés au jour le jour sur un vivier commun |

Le modèle de comportement dépend de la distance, de l'intérêt, de la récence (sur 14 jours) et de la popularité :

- vue : `P = clamp(0,05 + 0,75 × (0,30 d + 0,40 i + 0,20 r + 0,10 p), 0,05, 0,80)`
- clic (si vue) : `P = 0,10 + 0,35 i`
- j'aime (si clic) : `P = 0,05 + 0,25 i`

Chaque jour, un utilisateur voit les publications de sa zone âgées de 3 jours au plus. Les poids du comportement diffèrent volontairement de ceux du classement : le classement ne peut pas « deviner » parfaitement la pertinence.

**Démarrage à froid.** 30 des 300 utilisateurs sont « nouveaux » : ils arrivent le jour 11 et n'ont aucune interaction les jours 1 à 10 (soit moins de 3 interactions : ils sont à froid). Leurs jours 11 à 14 sont normaux, ce qui permet de les évaluer à part.

**Découpage temporel.** Jours 1–10 : réglage des poids sur 270 utilisateurs avec historique (652 222 lignes candidat, 332 321 vues, 89 120 clics, 22 513 j'aime). Jours 11–14 : évaluation sur les 300 utilisateurs (342 077 lignes candidat), sans utiliser aucune interaction de cette période pour régler le modèle.

## 3. Modèle de classement

Le score est une somme pondérée de cinq features dans [0, 1], donc lisible par un humain :

| Feature | Définition | Poids appris |
|---|---|---|
| distance | `max(0, 1 − distance_km / 10)` | 0,323 |
| intérêt | 1 si la catégorie est un centre d'intérêt déclaré, sinon 0 | 0,328 |
| récence | `max(0, 1 − âge_jours / 3)` dans la fenêtre de fraîcheur | 0,005 |
| popularité | score de popularité du commerce | 0,283 |
| affinité auteur | `min(1, clics passés sur ce commerce / 3)`, jours antérieurs | 0,062 |

Les poids sont appris uniquement sur les jours 1 à 10 par recherche aléatoire sur le simplexe (200 tirages de Dirichlet) puis montée par coordonnées, pour maximiser le NDCG@10. NDCG@10 d'apprentissage : 0,3069. La récence reçoit un poids quasi nul car, dans une fenêtre de 3 jours, ce facteur varie peu ; les signaux utiles sont la distance, l'intérêt et la popularité. L'affinité auteur est faible car le comportement simulé ne dépend pas de l'auteur.

**Référence.** Le tri chronologique classe les mêmes candidats par date décroissante. Les deux méthodes partagent le même vivier, ce qui rend la comparaison juste.

## 4. Équité, diversité et coût de l'équité

Le réordonnancement garde l'ordre du score mais plafonne chaque commerce à `cap` publications dans le top 10 (2 par défaut). Les petits commerces représentent 37,4 % des publications et 37,1 % des candidats des jours 11 à 14.

| Méthode | NDCG@10 | Recall@10 | Exposition petits commerces | Gini | Commerces exposés |
|---|---|---|---|---|---|
| Tri chronologique | 0,1509 | 0,0391 | 39,3 % | 0,568 | 43 / 60 |
| Score appris, sans plafond | 0,2887 | 0,1016 | 24,6 % | 0,744 | 38 / 60 |
| Score appris + plafond 2 | 0,2649 | 0,0814 | 57,1 % | 0,350 | 60 / 60 |

Le score appris double presque le NDCG@10 du tri chronologique (+91 % en relatif) et multiplie le Recall@10 par 2,6. Mais sans plafond, il concentre l'exposition : les petits commerces tombent à 24,6 %, le Gini monte à 0,744 et 22 commerces ne sont jamais montrés. Avec le plafond de 2, ils passent à 57,1 % de l'exposition (au-dessus de leur part de publications), le Gini descend à 0,350 et les 60 commerces sont exposés.

Courbe du coût de l'équité (score appris, plafond variable) :

| Plafond | NDCG@10 (tous) | NDCG@10 (à froid) | Petits commerces | Gini | Commerces exposés |
|---|---|---|---|---|---|
| sans | 0,2887 | 0,2719 | 24,6 % | 0,744 | 38 |
| 5 | 0,2855 | 0,2746 | 39,6 % | 0,587 | 53 |
| 4 | 0,2818 | 0,2720 | 45,6 % | 0,516 | 59 |
| 3 | 0,2741 | 0,2614 | 51,1 % | 0,445 | 60 |
| 2 | 0,2649 | 0,2525 | 57,1 % | 0,350 | 60 |
| 1 | 0,2286 | 0,2205 | 63,5 % | 0,240 | 60 |

![Courbe du coût de l'équité](../results/figures/cost_of_fairness.png)

Le plafond de 2 est un bon compromis : il coûte 0,024 point de NDCG (-8 % par rapport à « sans plafond ») et rend la distribution d'exposition bien plus égalitaire (Gini 0,744 → 0,350). Un plafond de 1 coûte trop cher (-0,060 de NDCG) ; un plafond de 3 garde 0,274 de NDCG avec un Gini de 0,445 si l'on veut favoriser la pertinence.

## 5. Explications « pourquoi je vois ceci »

Chaque position du top 10 s'explique par les contributions réelles du score (`poids × valeur`). Le texte cite toujours la distance et l'âge, puis la raison la plus forte (et une deuxième si sa contribution vaut au moins la moitié de la première). Exemple réel de l'API (utilisateur 1, 14 janvier 2026) :

> **à 3,1 km · publié aujourd'hui · catégorie suivie : Alimentation · commerce populaire**

Contributions renvoyées par l'API : distance 0,2244 · intérêt 0,3280 · récence 0,0050 · popularité 0,1840 · affinité 0,0620. La somme vaut le score (0,8033). L'utilisateur peut donc voir d'où vient chaque point, et un commerçant comprend pourquoi il est placé plus ou moins haut.

## 6. Évaluation et démarrage à froid

Pertinence graduée tirée des interactions simulées des jours 11 à 14 : 0 rien, 1 vue, 2 clic, 3 j'aime. NDCG@10 utilise le gain `2^gain − 1` et un idéal calculé sur tout le vivier du jour. Recall@10 mesure la part des publications cliquées ou aimées du vivier qui apparaissent dans le top 10. Un groupe = un utilisateur un jour donné (1 200 groupes, dont 120 à froid).

| Segment | Tri chronologique | Score sans plafond | Score + plafond 2 |
|---|---|---|---|
| Tous (NCG@10 / Recall@10) | 0,1509 / 0,0391 | 0,2887 / 0,1016 | 0,2649 / 0,0814 |
| Avec historique | 0,1493 / 0,0386 | 0,2906 / 0,1029 | 0,2663 / 0,0821 |
| À froid (30 utilisateurs) | 0,1649 / 0,0432 | 0,2719 / 0,0900 | 0,2525 / 0,0758 |

![Comparaison des méthodes](../results/figures/method_comparison.png)

**Utilisateurs à froid.** Sans historique, l'affinité auteur est nulle. Le score de repli est non personnalisé : `0,35 × distance + 0,25 × intérêt + 0,20 × récence + 0,20 × popularité locale`. La popularité locale mélange à 50/50 le score de popularité du commerce et la popularité mesurée par les clics des jours 1 à 10 dans la zone. Résultat : le score de repli fait mieux que le tri chronologique pour eux (0,2719 contre 0,1649) et reste proche des utilisateurs avec historique (0,2719 contre 0,2906). Avec le plafond de 2, l'écart se réduit encore (0,2525 contre 0,2663). Dès qu'ils gagnent des interactions, l'affinité auteur prend le relais.

## 7. Limites

- Les données sont simulées : les chiffres valent pour ce modèle de comportement, pas pour les vrais utilisateurs de ByMap. Les poids du comportement étant différents de ceux du classement, le classement ne peut pas atteindre un NDCG de 1.
- Le modèle de comportement ne dépend pas de l'auteur : le poids de l'affinité auteur est donc faible.
- 10 jours d'apprentissage et 4 jours de test, un seul tirage : pas d'intervalles de confiance.
- Les publications ont une date au jour près : l'âge s'exprime en jours, pas en heures.

**Avec plus de temps :** un modèle d'apprentissage du classement (LambdaMART avec LightGBM) comparé au score simple avec des explications SHAP ; des intervalles de confiance par bootstrap sur les écarts de NDCG ; une analyse de sensibilité aux hypothèses du simulateur ; des suggestions « à découvrir » (zones et commerces à suivre).

## 8. Usage de l'IA

Un assistant d'IA a servi d'outil d'apprentissage pour ce projet : explication de concepts (NDCG, indice de Gini, optimisation par montée par coordonnées), aide à la lecture et à la rédaction du code et des textes, et vérification de cohérence. Les choix finaux, les calculs et les résultats ont été relus et assumés par moi. L'assistant n'a pas construit le projet à ma place ; il a accompagné son apprentissage.

## 9. Reproductibilité

```bash
pip install -r requirements.txt
python -m src.generate_data    # données (graine 42)
python -m src.evaluate         # poids, métriques, figures
uvicorn src.api:app --host 127.0.0.1 --port 8000   # API : /feed?user_id=1&n=10
pytest -q                      # 11 tests
```

Toutes les constantes sont dans `src/config.py` ; les résultats détaillés sont dans `results/metrics.json`.
