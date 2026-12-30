"""Load the generated tables and derive the evaluation material."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, MIN_INTERACTIONS


@dataclass
class Dataset:
    zones: pd.DataFrame
    users: pd.DataFrame
    businesses: pd.DataFrame
    publications: pd.DataFrame
    train: pd.DataFrame
    test: pd.DataFrame


def load_dataset(data_dir: Path = DATA_DIR) -> Dataset:
    """Read the CSV files written by `python -m src.generate_data`."""
    zones = pd.read_csv(data_dir / "zones.csv")
    users = pd.read_csv(data_dir / "users.csv")
    users["interests"] = users["interests"].fillna("").apply(lambda s: [c for c in s.split(";") if c])
    businesses = pd.read_csv(data_dir / "businesses.csv")
    publications = pd.read_csv(data_dir / "publications.csv")
    train = pd.read_csv(data_dir / "train_interactions.csv")
    test = pd.read_csv(data_dir / "test_interactions.csv")
    for frame in (train, test):
        for col in ("potential_view", "potential_click", "potential_like"):
            frame[col] = frame[col].astype(bool)
    return Dataset(zones, users, businesses, publications, train, test)


def cold_user_ids(ds: Dataset, min_interactions: int = MIN_INTERACTIONS) -> set[int]:
    """Users with fewer than `min_interactions` clicks in the training period (days 1..10)."""
    clicks = ds.train.loc[ds.train["potential_click"]].groupby("user_id").size()
    clicks = clicks.reindex(ds.users["user_id"], fill_value=0)
    return set(int(u) for u in clicks[clicks < min_interactions].index)


def add_gain(interactions: pd.DataFrame) -> pd.DataFrame:
    """Graded relevance: 0 = nothing, 1 = view, 2 = click, 3 = like (click and like need a view)."""
    out = interactions.copy()
    out["gain"] = (
        out["potential_view"].astype(int)
        + out["potential_click"].astype(int)
        + out["potential_like"].astype(int)
    )
    return out
