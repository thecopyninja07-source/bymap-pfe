"""Simulate the ByMap city and write the synthetic dataset to data/.

Usage:
    python -m src.generate_data

Files written:
    data/zones.csv, data/users.csv, data/businesses.csv, data/publications.csv
    data/train_interactions.csv (days 1-10), data/test_interactions.csv (days 11-14)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    CATEGORIES, CLICK_BASE, CLICK_INTEREST, DATA_DIR, DISTANCE_SCALE_KM, FRESHNESS_DAYS,
    LARGE_PUBLISH_WEIGHT, LIKE_BASE, LIKE_INTEREST, N_BUSINESSES, N_DAYS, N_LARGE_BUSINESSES,
    N_NEW_USERS, N_PUBLICATIONS, N_SMALL_BUSINESSES, N_USERS, NEW_USER_START_DAY, SEED,
    START_DATE, TRAIN_END_DAY, VIEW_CEIL, VIEW_FLOOR, VIEW_SCALE, VIEW_WEIGHTS, ZONE_RADIUS, ZONES,
)
from .ranking import local_click_popularity  # noqa: F401  (re-exported for convenience)


def generate_zones() -> pd.DataFrame:
    return pd.DataFrame(ZONES)


def generate_users(rng: np.random.Generator) -> pd.DataFrame:
    zone_ids = np.array([z["zone_id"] for z in ZONES])
    zone_x = np.array([z["x"] for z in ZONES])
    zone_y = np.array([z["y"] for z in ZONES])
    idx = rng.integers(0, len(ZONES), size=N_USERS)

    interests = []
    for _ in range(N_USERS):
        k = int(rng.integers(1, 4))
        interests.append(";".join(str(c) for c in rng.choice(CATEGORIES, size=k, replace=False)))

    new_ids = set(int(i) for i in rng.choice(np.arange(1, N_USERS + 1), size=N_NEW_USERS, replace=False))
    join_day = [NEW_USER_START_DAY if uid in new_ids else 1 for uid in range(1, N_USERS + 1)]

    return pd.DataFrame({
        "user_id": np.arange(1, N_USERS + 1),
        "zone_id": zone_ids[idx],
        "x": np.round(zone_x[idx] + rng.uniform(-ZONE_RADIUS, ZONE_RADIUS, N_USERS), 2),
        "y": np.round(zone_y[idx] + rng.uniform(-ZONE_RADIUS, ZONE_RADIUS, N_USERS), 2),
        "interests": interests,
        "join_day": join_day,
    })


def generate_businesses(rng: np.random.Generator) -> pd.DataFrame:
    zone_ids = np.array([z["zone_id"] for z in ZONES])
    zone_x = np.array([z["x"] for z in ZONES])
    zone_y = np.array([z["y"] for z in ZONES])
    idx = rng.integers(0, len(ZONES), size=N_BUSINESSES)

    sizes = np.array(["small"] * N_SMALL_BUSINESSES + ["large"] * N_LARGE_BUSINESSES)
    rng.shuffle(sizes)
    pop_large = rng.uniform(0.4, 1.0, N_BUSINESSES)
    pop_small = rng.uniform(0.1, 0.7, N_BUSINESSES)
    pop = np.where(sizes == "large", pop_large, pop_small)

    return pd.DataFrame({
        "business_id": np.arange(1, N_BUSINESSES + 1),
        "name": [f"Commerce {i}" for i in range(1, N_BUSINESSES + 1)],
        "zone_id": zone_ids[idx],
        "x": np.round(zone_x[idx] + rng.uniform(-ZONE_RADIUS, ZONE_RADIUS, N_BUSINESSES), 2),
        "y": np.round(zone_y[idx] + rng.uniform(-ZONE_RADIUS, ZONE_RADIUS, N_BUSINESSES), 2),
        "category": [str(c) for c in rng.choice(CATEGORIES, size=N_BUSINESSES)],
        "popularity_score": np.round(pop, 2),
        "size": sizes,
    })


def generate_publications(rng: np.random.Generator, businesses: pd.DataFrame) -> pd.DataFrame:
    weights = np.where(businesses["size"] == "large", LARGE_PUBLISH_WEIGHT, 1).astype(float)
    weights = weights / weights.sum()
    biz = businesses.iloc[rng.choice(N_BUSINESSES, size=N_PUBLICATIONS, p=weights)].reset_index(drop=True)

    publications = pd.DataFrame({
        "publication_id": np.arange(1, N_PUBLICATIONS + 1),
        "business_id": biz["business_id"].to_numpy(),
        "category": biz["category"].to_numpy(),
        "zone_id": biz["zone_id"].to_numpy(),
        "x": biz["x"].to_numpy(),
        "y": biz["y"].to_numpy(),
        "day": rng.integers(1, N_DAYS + 1, size=N_PUBLICATIONS),
    })
    start = pd.Timestamp(START_DATE)
    publications["date"] = (start + pd.to_timedelta(publications["day"] - 1, unit="D")).dt.strftime("%Y-%m-%d")

    counts = publications["business_id"].value_counts()
    businesses["publication_count"] = businesses["business_id"].map(counts).fillna(0).astype(int)
    return publications


def generate_interactions(
    rng: np.random.Generator,
    users: pd.DataFrame,
    publications: pd.DataFrame,
    businesses: pd.DataFrame,
) -> pd.DataFrame:
    """Candidate interactions over 14 days.

    For every day, every active user sees the publications of their zone that
    are at most FRESHNESS_DAYS old. Each candidate gets a simulated view, click
    and like from the documented behaviour model.
    """
    cat_index = {c: i for i, c in enumerate(CATEGORIES)}
    interest = np.zeros((len(users), len(CATEGORIES)), dtype=bool)
    for row in users.itertuples():
        for c in row.interests.split(";"):
            interest[row.user_id - 1, cat_index[c]] = True

    u_zone = users["zone_id"].to_numpy()
    u_x = users["x"].to_numpy()
    u_y = users["y"].to_numpy()
    u_join = users["join_day"].to_numpy()
    u_ids = users["user_id"].to_numpy()

    p_zone = publications["zone_id"].to_numpy()
    p_x = publications["x"].to_numpy()
    p_y = publications["y"].to_numpy()
    p_day = publications["day"].to_numpy()
    p_ids = publications["publication_id"].to_numpy()
    p_biz = publications["business_id"].to_numpy()
    p_cat = np.array([cat_index[c] for c in publications["category"]])
    pop_by_biz = businesses.set_index("business_id")["popularity_score"]
    p_pop = publications["business_id"].map(pop_by_biz).to_numpy()

    start = pd.Timestamp(START_DATE)
    frames = []

    for day in range(1, N_DAYS + 1):
        in_window = (p_day <= day) & (p_day >= day - FRESHNESS_DAYS)
        date_str = (start + pd.Timedelta(days=day - 1)).strftime("%Y-%m-%d")

        for zone in [z["zone_id"] for z in ZONES]:
            u_idx = np.flatnonzero((u_zone == zone) & (u_join <= day))
            p_idx = np.flatnonzero(in_window & (p_zone == zone))
            if len(u_idx) == 0 or len(p_idx) == 0:
                continue

            u_row = np.repeat(u_idx, len(p_idx))
            p_row = np.tile(p_idx, len(u_idx))

            distance = np.hypot(u_x[u_row] - p_x[p_row], u_y[u_row] - p_y[p_row])
            dist_factor = np.clip(1.0 - distance / DISTANCE_SCALE_KM, 0.0, None)
            interest_factor = interest[u_row, p_cat[p_row]].astype(float)
            recency_factor = np.clip(1.0 - (day - p_day[p_row]) / N_DAYS, 0.0, None)
            popularity_factor = p_pop[p_row]

            utility = (
                VIEW_WEIGHTS["distance"] * dist_factor
                + VIEW_WEIGHTS["interest"] * interest_factor
                + VIEW_WEIGHTS["recency"] * recency_factor
                + VIEW_WEIGHTS["popularity"] * popularity_factor
            )
            p_view = np.clip(VIEW_FLOOR + VIEW_SCALE * utility, VIEW_FLOOR, VIEW_CEIL)

            view = rng.random(len(u_row)) < p_view
            click = view & (rng.random(len(u_row)) < CLICK_BASE + CLICK_INTEREST * interest_factor)
            like = click & (rng.random(len(u_row)) < LIKE_BASE + LIKE_INTEREST * interest_factor)

            frames.append(pd.DataFrame({
                "user_id": u_ids[u_row],
                "publication_id": p_ids[p_row],
                "business_id": p_biz[p_row],
                "day": day,
                "date": date_str,
                "potential_view": view,
                "potential_click": click,
                "potential_like": like,
            }))

    frame = pd.concat(frames, ignore_index=True)
    return frame.sort_values(["user_id", "day", "publication_id"], kind="mergesort").reset_index(drop=True)


def main() -> None:
    rng = np.random.default_rng(SEED)
    DATA_DIR.mkdir(exist_ok=True)

    zones = generate_zones()
    users = generate_users(rng)
    businesses = generate_businesses(rng)
    publications = generate_publications(rng, businesses)
    interactions = generate_interactions(rng, users, publications, businesses)

    train = interactions[interactions["day"] <= TRAIN_END_DAY].reset_index(drop=True)
    test = interactions[interactions["day"] > TRAIN_END_DAY].reset_index(drop=True)

    # Sanity checks.
    assert len(users) == N_USERS and len(businesses) == N_BUSINESSES and len(publications) == N_PUBLICATIONS
    cold_ids = set(users.loc[users["join_day"] > 1, "user_id"])
    assert len(cold_ids) == N_NEW_USERS
    assert not train["user_id"].isin(cold_ids).any()
    assert test["user_id"].isin(cold_ids).any()
    assert train["day"].max() < test["day"].min()

    zones.to_csv(DATA_DIR / "zones.csv", index=False, encoding="utf-8", lineterminator="\n")
    users.to_csv(DATA_DIR / "users.csv", index=False, encoding="utf-8", lineterminator="\n")
    businesses.to_csv(DATA_DIR / "businesses.csv", index=False, encoding="utf-8", lineterminator="\n")
    publications.to_csv(DATA_DIR / "publications.csv", index=False, encoding="utf-8", lineterminator="\n")
    train.to_csv(DATA_DIR / "train_interactions.csv", index=False, encoding="utf-8", lineterminator="\n")
    test.to_csv(DATA_DIR / "test_interactions.csv", index=False, encoding="utf-8", lineterminator="\n")

    print("City simulation done (seed=%d)." % SEED)
    print("  zones: %d | users: %d (new users from day %d: %d) | businesses: %d (%d small, %d large)" % (
        len(zones), len(users), NEW_USER_START_DAY, len(cold_ids), len(businesses),
        N_SMALL_BUSINESSES, N_LARGE_BUSINESSES))
    print("  publications: %d over %d days" % (len(publications), N_DAYS))
    print("  average publications per business: small=%.1f, large=%.1f" % (
        businesses.loc[businesses["size"] == "small", "publication_count"].mean(),
        businesses.loc[businesses["size"] == "large", "publication_count"].mean()))
    print("  candidate rows: train=%d, test=%d" % (len(train), len(test)))
    print("  training views=%d clicks=%d likes=%d" % (
        int(train["potential_view"].sum()), int(train["potential_click"].sum()), int(train["potential_like"].sum())))


if __name__ == "__main__":
    main()
