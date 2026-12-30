"""Interpretable ranking: candidate pool, features, score, chronological baseline, weight tuning."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from .config import (
    AFFINITY_CLICKS_FULL, CATEGORIES, COLD_LOCAL_POPULARITY_MIX, DEFAULT_WEIGHTS,
    DISTANCE_SCALE_KM, FEATURE_NAMES, FEED_SIZE, FRESHNESS_DAYS, TUNING_DRAWS, TUNING_SEED,
)


# ============================================================
# 1. Candidate pool
# ============================================================

def build_candidates(
    day: int,
    users: pd.DataFrame,
    publications: pd.DataFrame,
    user_ids: Iterable[int] | None = None,
) -> pd.DataFrame:
    """All (user, publication) pairs eligible on `day`: same zone, age <= FRESHNESS_DAYS."""
    if user_ids is not None:
        users = users[users["user_id"].isin(list(user_ids))]

    window = publications[(publications["day"] <= day) & (publications["day"] >= day - FRESHNESS_DAYS)]
    parts = []

    for zone_id in users["zone_id"].unique():
        uz = users.loc[users["zone_id"] == zone_id, ["user_id", "x", "y"]].rename(
            columns={"x": "user_x", "y": "user_y"})
        pz = window.loc[window["zone_id"] == zone_id, ["publication_id", "business_id", "category", "day", "x", "y"]].rename(
            columns={"x": "pub_x", "y": "pub_y", "day": "pub_day"})
        if len(uz) == 0 or len(pz) == 0:
            continue
        uz = uz.assign(_key=1)
        pz = pz.assign(_key=1)
        parts.append(uz.merge(pz, on="_key").drop(columns="_key"))

    if not parts:
        return pd.DataFrame(columns=[
            "user_id", "publication_id", "business_id", "category", "pub_day", "distance_km"])

    out = pd.concat(parts, ignore_index=True)
    out["distance_km"] = np.hypot(out["user_x"] - out["pub_x"], out["user_y"] - out["pub_y"])
    return out


# ============================================================
# 2. Features
# ============================================================

def prior_clicks(train: pd.DataFrame, day: int) -> pd.DataFrame:
    """Clicks per (user, business) made on days strictly before `day`."""
    events = train[train["potential_click"] & (train["day"] < day)]
    return events.groupby(["user_id", "business_id"]).size().rename("prior_clicks").reset_index()


def add_features(
    pairs: pd.DataFrame,
    day: int,
    users: pd.DataFrame,
    businesses: pd.DataFrame,
    clicks: pd.DataFrame,
) -> pd.DataFrame:
    """Add the five interpretable features and context columns to candidate pairs."""
    out = pairs.copy()

    user_ids = users["user_id"].to_numpy()
    assert (user_ids == np.arange(1, len(user_ids) + 1)).all(), "user_id must be 1..N"

    cat_index = {c: i for i, c in enumerate(CATEGORIES)}
    interest = np.zeros((len(users), len(CATEGORIES)), dtype=float)
    for row in users.itertuples():
        for c in row.interests:
            interest[row.user_id - 1, cat_index[c]] = 1.0

    out["distance"] = np.clip(1.0 - out["distance_km"] / DISTANCE_SCALE_KM, 0.0, None)
    out["interest"] = interest[out["user_id"].to_numpy() - 1, np.array([cat_index[c] for c in out["category"]])]
    out["age_days"] = (day - out["pub_day"]).astype(int)
    out["recency"] = np.clip(1.0 - out["age_days"] / FRESHNESS_DAYS, 0.0, None)

    pop = businesses.set_index("business_id")["popularity_score"]
    out["popularity"] = out["business_id"].map(pop).astype(float)

    out = out.merge(clicks, on=["user_id", "business_id"], how="left")
    out["prior_clicks"] = out["prior_clicks"].fillna(0).astype(int)
    out["affinity"] = np.clip(out["prior_clicks"] / AFFINITY_CLICKS_FULL, 0.0, 1.0)
    return out


def local_click_popularity(train: pd.DataFrame, businesses: pd.DataFrame) -> pd.Series:
    """Popularity of each business from training clicks (same zone by construction), scaled to [0, 1]."""
    clicks = train.loc[train["potential_click"]].groupby("business_id").size()
    clicks = clicks.reindex(businesses["business_id"], fill_value=0).astype(float)
    top = clicks.max()
    if top > 0:
        clicks = clicks / top
    clicks.index.name = "business_id"
    return clicks


def apply_cold_popularity(candidates: pd.DataFrame, local_pop: pd.Series) -> pd.DataFrame:
    """For cold users, blend the business popularity score with same-zone click popularity."""
    out = candidates.copy()
    lp = out["business_id"].map(local_pop).astype(float)
    out["popularity"] = (
        (1.0 - COLD_LOCAL_POPULARITY_MIX) * out["popularity"].astype(float)
        + COLD_LOCAL_POPULARITY_MIX * lp
    )
    return out


# ============================================================
# 3. Score and ordering
# ============================================================

def score(candidates: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    total = np.zeros(len(candidates))
    for name in FEATURE_NAMES:
        total += candidates[name].to_numpy(dtype=float) * float(weights.get(name, 0.0))
    return total


def score_mixed(
    candidates: pd.DataFrame,
    weights: dict[str, float],
    cold_ids: set[int] | frozenset[int] = frozenset(),
    cold_weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Score warm users with `weights` and cold users with `cold_weights`, then sort."""
    from .config import COLD_WEIGHTS

    cold_weights = cold_weights or COLD_WEIGHTS
    out = candidates.copy()
    values = score(out, weights)

    cold_mask = out["user_id"].isin(cold_ids).to_numpy()
    if cold_mask.any():
        values[cold_mask] = score(out[cold_mask], cold_weights)

    out["score_raw"] = values
    out = out.sort_values(
        ["score_raw", "recency", "publication_id"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    out["score"] = out["score_raw"].round(4)
    return out


def rank_candidates(candidates: pd.DataFrame, weights: dict[str, float] = DEFAULT_WEIGHTS) -> pd.DataFrame:
    """Score and sort candidates without cold-start handling."""
    out = candidates.copy()
    out["score_raw"] = score(out, weights)
    out = out.sort_values(
        ["score_raw", "recency", "publication_id"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    out["score"] = out["score_raw"].round(4)
    return out


def chronological_order(candidates: pd.DataFrame) -> pd.DataFrame:
    """Chronological baseline: newest publication first inside each (day, user) group."""
    return candidates.sort_values(
        ["group", "pub_day", "publication_id"],
        ascending=[True, False, False],
        kind="mergesort",
    ).reset_index(drop=True)


# ============================================================
# 4. Weight tuning (days 1..10)
# ============================================================

def ideal_dcg(groups: np.ndarray, gains: np.ndarray, k: int = FEED_SIZE) -> np.ndarray:
    """Ideal DCG@k for every group (groups must be 0..G-1)."""
    n_groups = int(groups.max()) + 1
    order = np.lexsort((-gains.astype(float), groups))
    g = groups[order]
    gain = gains[order].astype(float)
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    sizes = np.diff(np.r_[starts, len(g)])
    ranks = np.arange(len(g)) - np.repeat(starts, sizes)
    keep = ranks < k
    discount = 1.0 / np.log2(ranks[keep] + 2.0)
    return np.bincount(g[keep], weights=(2.0 ** gain[keep] - 1.0) * discount, minlength=n_groups)


def ndcg_at_k(
    groups: np.ndarray,
    scores: np.ndarray,
    gains: np.ndarray,
    ideal: np.ndarray,
    k: int = FEED_SIZE,
) -> float:
    """Mean NDCG@k over groups with a non-zero ideal DCG."""
    order = np.lexsort((-scores, groups))
    g = groups[order]
    gain = gains[order].astype(float)
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    sizes = np.diff(np.r_[starts, len(g)])
    ranks = np.arange(len(g)) - np.repeat(starts, sizes)
    keep = ranks < k
    discount = 1.0 / np.log2(ranks[keep] + 2.0)
    dcg = np.bincount(g[keep], weights=(2.0 ** gain[keep] - 1.0) * discount, minlength=len(ideal))
    valid = ideal > 0
    return float(np.mean(dcg[valid] / ideal[valid]))


def tune_weights(
    features: np.ndarray,
    gains: np.ndarray,
    groups: np.ndarray,
    k: int = FEED_SIZE,
    draws: int = TUNING_DRAWS,
    seed: int = TUNING_SEED,
) -> tuple[dict[str, float], float]:
    """Random search on the weight simplex + coordinate ascent, maximizing mean NDCG@k."""
    names = list(FEATURE_NAMES)
    ideal = ideal_dcg(groups, gains, k)

    def evaluate(w: np.ndarray) -> float:
        return ndcg_at_k(groups, features @ w, gains, ideal, k)

    rng = np.random.default_rng(seed)
    best_w = np.array([DEFAULT_WEIGHTS[n] for n in names], dtype=float)
    best_w = best_w / best_w.sum()
    best_value = evaluate(best_w)

    for _ in range(draws):
        w = rng.dirichlet(np.ones(len(names)))
        value = evaluate(w)
        if value > best_value:
            best_w, best_value = w, value

    step = 0.05
    for _ in range(3):
        improved = False
        for i in range(len(names)):
            for j in range(len(names)):
                if i == j or best_w[j] < step:
                    continue
                candidate = best_w.copy()
                candidate[i] += step
                candidate[j] -= step
                value = evaluate(candidate)
                if value > best_value + 1e-9:
                    best_w, best_value = candidate, value
                    improved = True
        if not improved:
            break

    best_w = np.round(best_w, 3)
    if best_w.sum() <= 0:
        best_w = np.ones(len(names)) / len(names)
    best_w = best_w / best_w.sum()
    weights = {name: round(float(value), 3) for name, value in zip(names, best_w)}
    return weights, evaluate(np.array([weights[n] for n in names]))
