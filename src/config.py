"""Central configuration for the ByMap IA-03 selection test.

Every hypothesis a reader may question is grouped here.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TUNED_WEIGHTS_FILE = RESULTS_DIR / "tuned_weights.json"

# --- Simulation -------------------------------------------------------------
SEED = 42
START_DATE = "2026-01-01"
N_DAYS = 14
TRAIN_END_DAY = 10          # days 1..10 = train / tuning, days 11..14 = test
N_USERS = 300
N_NEW_USERS = 30            # cold-start users: arrive on day 11 (no history in days 1..10)
NEW_USER_START_DAY = TRAIN_END_DAY + 1
N_BUSINESSES = 60
N_SMALL_BUSINESSES = 45
N_LARGE_BUSINESSES = 15
LARGE_PUBLISH_WEIGHT = 5    # large businesses publish 5 times more often
N_PUBLICATIONS = 3000
FRESHNESS_DAYS = 3          # a candidate must be at most 3 days old

ZONES = [
    {"zone_id": 1, "name": "Centre-ville", "x": 0.0, "y": 0.0},
    {"zone_id": 2, "name": "Quartier résidentiel", "x": 5.0, "y": 5.0},
    {"zone_id": 3, "name": "Zone commerciale", "x": 10.0, "y": 2.0},
]
ZONE_RADIUS = 2.0           # users and businesses sit within +/- 2 km of the zone centre

CATEGORIES = ["Cafés", "Restaurants", "Shopping", "Mode", "Alimentation", "Loisirs"]

# Behaviour simulator (what users do). Deliberately different from ranking weights.
VIEW_WEIGHTS = {"distance": 0.30, "interest": 0.40, "recency": 0.20, "popularity": 0.10}
VIEW_FLOOR, VIEW_CEIL, VIEW_SCALE = 0.05, 0.80, 0.75
CLICK_BASE, CLICK_INTEREST = 0.10, 0.35
LIKE_BASE, LIKE_INTEREST = 0.05, 0.25

# --- Ranking ----------------------------------------------------------------
FEED_SIZE = 10
BUSINESS_CAP = 2
CAP_SWEEP = [1, 2, 3, 4, 5]
MIN_INTERACTIONS = 3        # cold user: fewer than 3 clicks in days 1..10
FEATURE_NAMES = ["distance", "interest", "recency", "popularity", "affinity"]
DEFAULT_WEIGHTS = {
    "distance": 0.35, "interest": 0.30, "recency": 0.20, "popularity": 0.15, "affinity": 0.0,
}
# Cold-start fallback: documented hypothesis, not tuned (cold users have no history).
COLD_WEIGHTS = {"distance": 0.35, "interest": 0.25, "recency": 0.20, "popularity": 0.20}
COLD_LOCAL_POPULARITY_MIX = 0.5   # weight of same-zone clicks vs business popularity score
DISTANCE_SCALE_KM = 10.0
AFFINITY_CLICKS_FULL = 3.0
TUNING_DRAWS = 200          # random weight vectors drawn from a Dirichlet distribution
TUNING_SEED = 2026

# Day used by the API by default (the last simulated day).
FEED_DAY = int(os.environ.get("FEED_DAY", N_DAYS))
