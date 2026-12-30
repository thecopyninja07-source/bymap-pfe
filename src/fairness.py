"""Fairness tools: business exposure cap, exposure metrics and the cost-of-fairness curve."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BUSINESS_CAP, FEED_SIZE


def apply_business_cap(
    sorted_candidates: pd.DataFrame,
    n: int = FEED_SIZE,
    cap: int | None = BUSINESS_CAP,
) -> pd.DataFrame:
    """Keep the score order, but allow at most `cap` publications per business in the top n.

    `cap=None` means no cap.
    """
    if cap is None:
        return sorted_candidates.head(n).reset_index(drop=True)

    counts: dict[int, int] = {}
    chosen: list[int] = []
    for position, business_id in enumerate(sorted_candidates["business_id"].to_numpy()):
        business = int(business_id)
        if counts.get(business, 0) >= cap:
            continue
        chosen.append(position)
        counts[business] = counts.get(business, 0) + 1
        if len(chosen) == n:
            break
    return sorted_candidates.iloc[chosen].reset_index(drop=True)


def exposure_counts(topk: pd.DataFrame, businesses: pd.DataFrame) -> pd.Series:
    counts = topk["business_id"].value_counts()
    return counts.reindex(businesses["business_id"], fill_value=0).astype(int)


def small_business_exposure_share(counts: pd.Series, businesses: pd.DataFrame) -> float:
    total = counts.sum()
    if total == 0:
        return 0.0
    sizes = businesses.set_index("business_id")["size"]
    is_small = counts.index.map(sizes) == "small"
    return float(counts[is_small].sum() / total)


def gini(values) -> float:
    """Gini coefficient of a non-negative distribution, in [0, 1]."""
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    ranks = np.arange(1, n + 1)
    return float((2.0 * np.sum(ranks * x)) / (n * x.sum()) - (n + 1) / n)


def fairness_summary(topk: pd.DataFrame, businesses: pd.DataFrame) -> dict:
    counts = exposure_counts(topk, businesses)
    total = max(int(counts.sum()), 1)
    return {
        "small_business_exposure_share": round(small_business_exposure_share(counts, businesses), 4),
        "gini_exposure": round(gini(counts), 4),
        "businesses_with_exposure": int((counts > 0).sum()),
        "share_exposure_top5_businesses": round(float(counts.sort_values(ascending=False).head(5).sum() / total), 4),
    }
