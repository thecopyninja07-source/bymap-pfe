# ByMap – Test de sélection PFE 2027 (IA-03)

Classement explicable et équitable d'un fil local.

Ce dépôt contient tout ce qu'il faut pour reproduire mes résultats : un simulateur de ville à graine fixe, un score interprétable pour classer le fil, un plafond pour limiter la place des commerces qui publient beaucoup, des explications « pourquoi je vois ceci » et une petite API FastAPI.

## Résultats clés

Évaluation sur les jours 11 à 14, 300 utilisateurs, 4 jours.

| Méthode | NDCG@10 | Recall@10 | Exposition des petits commerces | Gini | Commerces exposés |
|---|---|---|---|---|---|
| Tri chronologique | 0,1509 | 0,0391 | 39,3 % | 0,568 | 43 / 60 |
| Score appris, sans plafond | 0,2887 | 0,1016 | 24,6 % | 0,744 | 38 / 60 |
| Score appris + plafond 2 | 0,2649 | 0,0814 | 57,1 % | 0,350 | 60 / 60 |

Le score appris double presque le NDCG@10 du tri chronologique (+91 %), mais il concentre l'exposition sur les gros commerces. Le plafond de 2 publications par commerce rend leur place aux petits (57,1 % de l'exposition contre 24,6 % sans plafond, les 60 commerces sont montrés) pour un coût de 0,024 point de NDCG (-8 %). Pour les utilisateurs à froid (30 nouveaux, sans historique), le NDCG@10 vaut 0,2525 contre 0,1649 pour le tri chronologique.

Tous les chiffres viennent de `results/metrics.json` et se reproduisent avec les commandes ci-dessous.

## Structure du dépôt

```
src/
  config.py          # toutes les constantes et hypothèses (graine, jours, poids, plafond…)
  generate_data.py   # simulateur de la ville et des interactions -> data/*.csv
  dataset.py         # chargement, utilisateurs à froid, pertinence graduée
  ranking.py         # vivier de candidats, features, score, tri chronologique, réglage des poids
  fairness.py        # plafond par commerce, part d'exposition, Gini
  explain.py         # texte « pourquoi je vois ceci » à partir des contributions réelles
  evaluate.py        # évaluation hors ligne, courbe du coût de l'équité, figures -> results/
  api.py             # API FastAPI : GET /feed?user_id=…&n=10
tests/
  test_pipeline.py   # tests ciblés (données, plafond, NDCG, Gini, explications, API)
results/
  metrics.json, tuned_weights.json, method_comparison.csv, cost_of_fairness.csv
  figures/cost_of_fairness.png, figures/method_comparison.png
report/
  rapport.md         # rapport de 3 à 5 pages
data/                # généré (ignoré par git), reconstruit par la commande ci-dessous
```

## Installation et reproduction

Prérequis : Python 3.10+ (testé avec Python 3.12).

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate
# Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt

# 1. Générer les données simulées (graine 42, ~5 s)
python -m src.generate_data

# 2. Régler les poids (jours 1–10), évaluer (jours 11–14), produire les figures (~1 min)
python -m src.evaluate

# 3. Lancer l'API
uvicorn src.api:app --host 127.0.0.1 --port 8000
# puis : http://127.0.0.1:8000/feed?user_id=1&n=10  (documentation : /docs)

# 4. Lancer les tests
pytest -q
```

Toutes les figures et tous les chiffres du rapport sont produits par les étapes 1 et 2. Le dépôt ne contient aucun secret. Copiez `.env.example` en `.env` si vous voulez changer `FEED_DAY` (jour simulé utilisé par l'API, 14 par défaut).

## API

`GET /feed?user_id=1&n=10` renvoie les publications classées, leur score, leur explication et le détail des contributions :

```json
{
  "user_id": 1,
  "feed_day": 14,
  "feed_date": "2026-01-14",
  "cold_start": false,
  "cap": 2,
  "n": 10,
  "items": [
    {
      "rank": 1,
      "publication_id": 192,
      "business_id": 56,
      "business_name": "Commerce 56",
      "business_size": "small",
      "category": "Alimentation",
      "published_on": "2026-01-14",
      "distance_km": 3.05,
      "age_days": 0,
      "score": 0.8033,
      "explanation": "à 3,1 km · publié aujourd'hui · catégorie suivie : Alimentation · commerce populaire",
      "contributions": {"distance": 0.2244, "interest": 0.328, "recency": 0.005, "popularity": 0.184, "affinity": 0.062}
    }
  ]
}
```

- `user_id` inconnu → 404 ; `n` hors de 1..50 → 422.
- L'API utilise les poids appris (`results/tuned_weights.json`) et l'historique des jours 1–10 seulement.
- Pour un utilisateur à froid, `cold_start` vaut `true` et l'explication s'appuie sur la popularité locale.

## Hypothèses et choix

Toutes les constantes sont dans `src/config.py`.

### 1. Données simulées

- Graine fixe 42 (`numpy.random.default_rng`).
- 3 zones (Centre-ville, Quartier résidentiel, Zone commerciale) ; utilisateurs et commerces placés à ±2 km du centre de leur zone.
- 300 utilisateurs, 1 à 3 centres d'intérêt déclarés.
- 60 commerces : 45 petits et 15 gros. Les gros publient 5 fois plus souvent (≈125 publications contre ≈25 pour un petit). Score de popularité : 0,1–0,7 pour un petit, 0,4–1,0 pour un gros.
- 3 000 publications sur 14 jours, rattachées à la zone et à la catégorie du commerce.
- Vivier de candidats : même zone, publication âgée de 3 jours au plus (`FRESHNESS_DAYS`).
- Modèle de comportement :
  - vue : `P = clamp(0,05 + 0,75 × (0,30 × distance + 0,40 × intérêt + 0,20 × récence + 0,10 × popularité), 0,05, 0,80)` ;
  - clic (si vue) : `P = 0,10 + 0,35 × intérêt` ;
  - j'aime (si clic) : `P = 0,05 + 0,25 × intérêt`.
  - Les poids du comportement diffèrent volontairement des poids du classement.
- Utilisateurs à froid : 30 utilisateurs sur 300 sont « nouveaux » et arrivent le jour 11. Ils n'ont aucune interaction les jours 1–10, puis un comportement normal les jours 11–14.
- Découpage temporel : jours 1–10 pour le réglage, jours 11–14 pour l'évaluation.

### 2. Modèle de classement

Score interprétable, somme pondérée de 5 features dans [0, 1] :

| Feature | Définition |
|---|---|
| `distance` | `max(0, 1 − distance_km / 10)` |
| `interest` | 1 si la catégorie est un centre d'intérêt déclaré, sinon 0 |
| `recency` | `max(0, 1 − âge_jours / 3)` (fenêtre de fraîcheur) |
| `popularity` | score de popularité du commerce |
| `affinity` | `min(1, clics passés de l'utilisateur sur ce commerce / 3)` (jours strictement antérieurs) |

- Poids réglés sur les jours 1–10 (270 utilisateurs avec historique) : recherche aléatoire (200 tirages de Dirichlet) puis montée par coordonnées, pour maximiser le NDCG@10.
- Poids obtenus : `distance 0,323 · interest 0,328 · recency 0,005 · popularity 0,283 · affinity 0,062`.
- La récence reçoit un poids quasi nul : dans une fenêtre de 3 jours, ce facteur varie peu, et le comportement simulé utilise une récence sur 14 jours. Les trois signaux utiles sont la distance, l'intérêt et la popularité.
- Tri chronologique : dans le même vivier de candidats, les publications les plus récentes d'abord (même vivier pour une comparaison juste).

### 3. Équité et diversité

- Réordonnancement par sélection : on garde l'ordre du score, avec au plus `cap` publications par commerce dans le top 10 (plafond par défaut : 2).
- Métriques : part d'exposition des petits commerces dans le top 10, indice de Gini de l'exposition sur les 60 commerces, nombre de commerces exposés.
- Référence : les petits commerces représentent 37,4 % des publications et 37,1 % des candidats des jours 11–14.

### 4. Explications

- Texte construit uniquement avec les contributions réelles : `poids × valeur de la feature`.
- Toujours : distance (« à 3,1 km ») et âge (« publié aujourd'hui »).
- Puis la raison la plus forte parmi : catégorie suivie, clic passé sur le commerce, commerce populaire. Une deuxième raison n'est ajoutée que si sa contribution vaut au moins la moitié de la première.

### 5. Évaluation

- Pertinence graduée issue des interactions simulées des jours 11–14 : 0 rien, 1 vue, 2 clic, 3 j'aime.
- NDCG@10 avec gain `2^gain − 1`, idéal calculé sur tout le vivier du jour ; les groupes sans aucun élément pertinent sont ignorés.
- Recall@10 : part des publications cliquées (ou aimées) du vivier qui apparaissent dans le top 10.
- Un groupe = un utilisateur un jour donné.

### 6. Démarrage à froid

- Pour les utilisateurs à froid, pas d'historique : l'affinité est nulle.
- Score de repli non personnalisé : `0,35 × distance + 0,25 × intérêt + 0,20 × récence + 0,20 × popularité locale`.
- La popularité est un mélange 50/50 entre le score de popularité du commerce et la popularité mesurée par les clics des jours 1–10 (popularité locale de la zone).

## Limites et extensions possibles

- Les données sont simulées : les résultats valent pour ce modèle de comportement, pas pour les vrais utilisateurs de ByMap.
- Le modèle de comportement ne dépend pas de l'affinité auteur ; c'est pourquoi son poids est faible.
- Le découpage fait 10 jours d'apprentissage et 4 jours de test ; un bootstrap sur les écarts de NDCG donnerait des intervalles de confiance.
- Extensions non traitées : modèle d'apprentissage du classement (LambdaMART + SHAP), suggestions « à découvrir », analyse de sensibilité du simulateur.
