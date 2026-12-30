"""Focused tests for the ranking, fairness, explanation and API logic.

Run `python -m src.generate_data` and `python -m src.evaluate` before pytest.
"""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.config import BUSINESS_CAP, DEFAULT_WEIGHTS, FEED_SIZE, N_BUSINESSES, N_DAYS, N_PUBLICATIONS, N_USERS
from src.dataset import cold_user_ids, load_dataset
from src.explain import explain
from src.fairness import apply_business_cap, gini
from src.ranking import (
    add_features, build_candidates, chronological_order, ideal_dcg, ndcg_at_k, prior_clicks,
    rank_candidates,
)


@pytest.fixture(scope="module")
def ds():
    return load_dataset()


def _candidates_for(ds, user_id: int):
    day = N_DAYS
    pairs = build_candidates(day, ds.users, ds.publications, [user_id])
    return add_features(pairs, day, ds.users, ds.businesses, prior_clicks(ds.train, day))


def test_dataset_shape(ds):
    assert len(ds.users) == N_USERS
    assert len(ds.businesses) == N_BUSINESSES
    assert len(ds.publications) == N_PUBLICATIONS
    assert ds.train["day"].max() <= 10 < ds.test["day"].min()
    assert set(ds.businesses["size"]) == {"small", "large"}


def test_cold_users_have_no_train_clicks(ds):
    cold = cold_user_ids(ds)
    assert len(cold) == 30
    assert not ds.train["user_id"].isin(cold).any()
    assert ds.test["user_id"].isin(cold).any()


def test_scores_are_in_range(ds):
    ranked = rank_candidates(_candidates_for(ds, 1), DEFAULT_WEIGHTS)
    assert ranked["score_raw"].between(0.0, 1.0).all()
    assert ranked["score_raw"].is_monotonic_decreasing


def test_cap_is_respected(ds):
    ranked = rank_candidates(_candidates_for(ds, 1), DEFAULT_WEIGHTS)
    top = apply_business_cap(ranked, n=FEED_SIZE, cap=1)
    assert len(top) == FEED_SIZE
    assert top["business_id"].value_counts().max() <= 1


def test_cap_none_keeps_score_order(ds):
    ranked = rank_candidates(_candidates_for(ds, 1), DEFAULT_WEIGHTS)
    top = apply_business_cap(ranked, n=FEED_SIZE, cap=None)
    assert list(top["publication_id"]) == list(ranked["publication_id"].head(FEED_SIZE))


def test_chronological_is_newest_first(ds):
    cand = _candidates_for(ds, 1)
    cand["group"] = 1
    ordered = chronological_order(cand)
    assert ordered["pub_day"].is_monotonic_decreasing


def test_ndcg_perfect_and_less_than_one_when_reversed():
    groups = np.zeros(5, dtype=np.int64)
    gains = np.array([3.0, 2.0, 1.0, 0.0, 0.0])
    ideal = ideal_dcg(groups, gains, k=10)
    assert abs(ndcg_at_k(groups, gains, gains, ideal, k=10) - 1.0) < 1e-9
    assert ndcg_at_k(groups, -gains, gains, ideal, k=10) < 1.0


def test_gini_bounds():
    assert abs(gini([1, 1, 1, 1])) < 1e-9
    assert abs(gini([0, 0, 0, 10]) - 0.75) < 1e-9
    assert gini([0, 0, 0, 0]) == 0.0


def test_explanation_uses_real_values(ds):
    ranked = rank_candidates(_candidates_for(ds, 1), DEFAULT_WEIGHTS)
    row = ranked.iloc[0].to_dict()
    text = explain(row, DEFAULT_WEIGHTS)
    assert "publié" in text
    assert " km" in text or " m" in text
    assert "catégorie suivie" in text or "commerce populaire" in text or "cliqué" in text


def test_api_feed_and_errors():
    from src.api import app

    client = TestClient(app)

    response = client.get("/feed", params={"user_id": 1, "n": 10})
    assert response.status_code == 200
    body = response.json()
    assert body["n"] == 10
    assert len(body["items"]) == 10
    for item in body["items"]:
        assert 0.0 <= item["score"] <= 1.0
        assert item["explanation"]
        assert set(item["contributions"]) == {"distance", "interest", "recency", "popularity", "affinity"}
    counts = {}
    for item in body["items"]:
        counts[item["business_id"]] = counts.get(item["business_id"], 0) + 1
    assert max(counts.values()) <= BUSINESS_CAP
    assert [item["rank"] for item in body["items"]] == list(range(1, 11))
    assert [item["score"] for item in body["items"]] == sorted(
        [item["score"] for item in body["items"]], reverse=True)

    assert client.get("/feed", params={"user_id": 99999}).status_code == 404
    assert client.get("/feed", params={"user_id": 1, "n": 0}).status_code == 422
    assert client.get("/feed").status_code == 422


def test_api_cold_user():
    from src.api import app

    ds = load_dataset()
    cold_user = sorted(cold_user_ids(ds))[0]
    client = TestClient(app)
    response = client.get("/feed", params={"user_id": cold_user, "n": 5})
    assert response.status_code == 200
    body = response.json()
    assert body["cold_start"] is True
    assert len(body["items"]) > 0
    assert all(item["contributions"]["affinity"] == 0.0 for item in body["items"])
