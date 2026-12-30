"""Build the short "why do I see this" text from the real score contributions."""
from __future__ import annotations

FEATURE_NAMES = ("distance", "interest", "recency", "popularity", "affinity")


def distance_phrase(km: float) -> str:
    if km < 1.0:
        return f"à {km * 1000:.0f} m"
    return f"à {km:.1f} km".replace(".", ",")


def recency_phrase(age_days: int) -> str:
    if age_days <= 0:
        return "publié aujourd'hui"
    if age_days == 1:
        return "publié il y a 1 jour"
    return f"publié il y a {age_days} jours"


def contributions(row, weights: dict[str, float]) -> dict[str, float]:
    """Score contribution (weight x feature value) of every feature, rounded."""
    out = {}
    for name in FEATURE_NAMES:
        out[name] = round(float(weights.get(name, 0.0)) * float(row[name]), 4)
    return out


def explain(row, weights: dict[str, float], is_cold: bool = False) -> str:
    """Short explanation: distance and age first, then the strongest positive reasons."""
    c = contributions(row, weights)
    parts = [distance_phrase(float(row["distance_km"])), recency_phrase(int(row["age_days"]))]

    reasons = []
    if float(row["interest"]) > 0:
        reasons.append((c["interest"], f"catégorie suivie : {row['category']}"))
    if float(row["affinity"]) > 0:
        reasons.append((c["affinity"], "vous avez déjà cliqué sur ce commerce"))
    if float(row["popularity"]) > 0:
        if is_cold:
            reasons.append((c["popularity"], "populaire auprès des habitants de votre zone"))
        else:
            reasons.append((c["popularity"], "commerce populaire"))

    reasons.sort(key=lambda item: item[0], reverse=True)
    if reasons:
        parts.append(reasons[0][1])
        if len(reasons) > 1 and reasons[1][0] > 0 and reasons[1][0] >= 0.5 * reasons[0][0]:
            parts.append(reasons[1][1])
    return " · ".join(parts)
