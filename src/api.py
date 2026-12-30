"""FastAPI service: GET /feed?user_id=...&n=10

Usage:
    uvicorn src.api:app --host 127.0.0.1 --port 8000
    curl "http://127.0.0.1:8000/feed?user_id=1&n=10"

The feed is computed for FEED_DAY (default: last simulated day, 14 = 2026-01-14)
with the tuned weights of results/tuned_weights.json (or DEFAULT_WEIGHTS).
"""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from .config import (
    BUSINESS_CAP, COLD_WEIGHTS, DEFAULT_WEIGHTS, FEED_DAY, FEED_SIZE, START_DATE,
    TUNED_WEIGHTS_FILE,
)
from .dataset import cold_user_ids, load_dataset
from .explain import contributions, explain
from .fairness import apply_business_cap
from .ranking import (
    add_features, apply_cold_popularity, build_candidates, local_click_popularity, prior_clicks,
    score_mixed,
)

app = FastAPI(
    title="ByMap - Fil local explicable (IA-03)",
    description="Classement explicable et equitable d'un fil local. Test de selection PFE ByMap 2027.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_state() -> dict:
    """Load data, weights and history once."""
    ds = load_dataset()
    weights = dict(DEFAULT_WEIGHTS)
    if TUNED_WEIGHTS_FILE.exists():
        weights = json.loads(TUNED_WEIGHTS_FILE.read_text(encoding="utf-8"))["weights"]

    cold_ids = cold_user_ids(ds)
    local_pop = local_click_popularity(ds.train, ds.businesses)
    # Only the observed history (days 1..10) is used to score the feed.
    clicks = prior_clicks(ds.train, FEED_DAY + 1)

    return {
        "ds": ds,
        "weights": weights,
        "cold_ids": cold_ids,
        "local_pop": local_pop,
        "clicks": clicks,
        "user_ids": set(int(u) for u in ds.users["user_id"]),
        "business_info": ds.businesses.set_index("business_id")[["name", "size"]].to_dict("index"),
    }


def _date_of(day: int) -> str:
    return (pd.Timestamp(START_DATE) + pd.Timedelta(days=day - 1)).strftime("%Y-%m-%d")


@app.get("/")
def root() -> dict:
    return {
        "name": "ByMap feed API (IA-03)",
        "endpoint": "/feed?user_id=1&n=10",
        "feed_day": FEED_DAY,
        "feed_date": _date_of(FEED_DAY),
        "cap_per_business": BUSINESS_CAP,
        "docs": "/docs",
    }


@app.get("/feed")
def feed(
    user_id: int = Query(..., ge=1, description="Identifiant de l'utilisateur (1..300)"),
    n: int = Query(FEED_SIZE, ge=1, le=50, description="Nombre de publications demandees"),
) -> dict:
    state = get_state()
    if user_id not in state["user_ids"]:
        raise HTTPException(status_code=404, detail=f"user_id {user_id} inconnu")

    ds = state["ds"]
    is_cold = user_id in state["cold_ids"]

    pairs = build_candidates(FEED_DAY, ds.users, ds.publications, [user_id])
    if pairs.empty:
        return {
            "user_id": user_id, "feed_day": FEED_DAY, "feed_date": _date_of(FEED_DAY),
            "cold_start": is_cold, "cap": BUSINESS_CAP, "n": 0, "items": [],
        }

    features = add_features(pairs, FEED_DAY, ds.users, ds.businesses, state["clicks"])
    if is_cold:
        features = apply_cold_popularity(features, state["local_pop"])
        weights = COLD_WEIGHTS
    else:
        weights = state["weights"]

    ranked = score_mixed(features, weights)
    top = apply_business_cap(ranked, n=n, cap=BUSINESS_CAP)

    info = state["business_info"]
    items = []
    for position, row in enumerate(top.itertuples(index=False), start=1):
        record = row._asdict()
        business_id = int(record["business_id"])
        items.append({
            "rank": position,
            "publication_id": int(record["publication_id"]),
            "business_id": business_id,
            "business_name": info[business_id]["name"],
            "business_size": info[business_id]["size"],
            "category": record["category"],
            "published_on": _date_of(int(record["pub_day"])),
            "distance_km": round(float(record["distance_km"]), 2),
            "age_days": int(record["age_days"]),
            "score": round(float(record["score_raw"]), 4),
            "explanation": explain(record, weights, is_cold=is_cold),
            "contributions": contributions(record, weights),
        })

    return {
        "user_id": user_id,
        "feed_day": FEED_DAY,
        "feed_date": _date_of(FEED_DAY),
        "cold_start": is_cold,
        "cap": BUSINESS_CAP,
        "n": len(items),
        "items": items,
    }
