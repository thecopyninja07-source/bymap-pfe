"""Offline evaluation: temporal split, NDCG@10 / Recall@10, fairness, cap curve, cold users, figures.

Usage:
    python -m src.evaluate

Outputs:
    results/tuned_weights.json
    results/metrics.json
    results/method_comparison.csv
    results/cost_of_fairness.csv
    results/figures/cost_of_fairness.png
    results/figures/method_comparison.png
"""
from __future__ import annotations

import json
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import (  # noqa: E402
    BUSINESS_CAP, CAP_SWEEP, COLD_WEIGHTS, FEATURE_NAMES, FEED_SIZE, FIGURES_DIR, N_DAYS,
    RESULTS_DIR, TRAIN_END_DAY, TUNED_WEIGHTS_FILE,
)
from .dataset import add_gain, cold_user_ids, load_dataset  # noqa: E402
from .fairness import apply_business_cap, fairness_summary  # noqa: E402
from .ranking import (  # noqa: E402
    add_features, apply_cold_popularity, build_candidates, chronological_order, ideal_dcg,
    local_click_popularity, prior_clicks, score_mixed, tune_weights,
)


# ============================================================
# 1. Build candidate pools with features and relevance
# ============================================================

def build_split_candidates(
    ds,
    days: Iterable[int],
    user_ids: Iterable[int] | None,
    cold_ids: set[int],
    local_pop: pd.Series,
) -> pd.DataFrame:
    """Candidate pools for `days`, with features, cold-start profile and graded relevance."""
    frames = []
    for day in days:
        pairs = build_candidates(day, ds.users, ds.publications, user_ids)
        features = add_features(pairs, day, ds.users, ds.businesses, prior_clicks(ds.train, day))
        features["day"] = day
        frames.append(features)

    cand = pd.concat(frames, ignore_index=True)

    days = list(days)
    source = ds.train if max(days) <= TRAIN_END_DAY else ds.test
    interactions = add_gain(source)[["user_id", "publication_id", "day", "gain"]]
    cand = cand.merge(interactions, on=["user_id", "publication_id", "day"], how="left")
    cand["gain"] = cand["gain"].fillna(0).astype(int)
    cand["relevant"] = cand["gain"] >= 2  # clicked or liked

    cold_mask = cand["user_id"].isin(cold_ids)
    if cold_mask.any():
        adjusted = apply_cold_popularity(cand.loc[cold_mask], local_pop)
        cand.loc[cold_mask, "popularity"] = adjusted["popularity"].to_numpy()

    cand["group"] = cand["day"].astype(int) * 1000 + cand["user_id"].astype(int)
    return cand


# ============================================================
# 2. Metrics
# ============================================================

def select_topk(ranked: pd.DataFrame, cap: int | None, k: int = FEED_SIZE) -> pd.DataFrame:
    """Top-k per (day, user) group, with or without the business cap."""
    if cap is None:
        top = ranked.groupby("group", sort=False).head(k).copy()
        top["rank"] = top.groupby("group", sort=False).cumcount() + 1
        return top

    frames = []
    for _, part in ranked.groupby("group", sort=False):
        top = apply_business_cap(part, n=k, cap=cap)
        top["rank"] = np.arange(1, len(top) + 1)
        frames.append(top)
    return pd.concat(frames, ignore_index=True)


def segment_metrics(
    topk: pd.DataFrame,
    ideal: pd.Series,
    rel_total: pd.Series,
    is_cold_group: pd.Series,
) -> dict:
    """NDCG@10 and Recall@10 per segment: all users, warm users, cold users."""
    frame = topk[["group", "rank", "gain", "relevant"]].copy()
    frame["term"] = (2.0 ** frame["gain"].astype(float) - 1.0) / np.log2(frame["rank"].astype(float) + 1.0)

    dcg = frame.groupby("group")["term"].sum()
    hits = frame.groupby("group")["relevant"].sum()

    table = pd.DataFrame({"dcg": dcg, "hits": hits})
    table = table.join(ideal.rename("ideal")).join(rel_total.rename("rel_total"))
    table["ndcg"] = table["dcg"] / table["ideal"].where(table["ideal"] > 0)
    table["recall"] = table["hits"] / table["rel_total"].where(table["rel_total"] > 0)
    table["is_cold"] = is_cold_group.reindex(table.index).fillna(False)

    out = {}
    for name, mask in (
        ("all", pd.Series(True, index=table.index)),
        ("warm", ~table["is_cold"]),
        ("cold", table["is_cold"]),
    ):
        sub = table[mask]
        out[name] = {
            "ndcg10": round(float(sub["ndcg"].mean()), 4),
            "recall10": round(float(sub["recall"].mean()), 4),
            "n_user_days": int(len(sub)),
        }
    return out


# ============================================================
# 3. Figures
# ============================================================

def plot_cost_of_fairness(curve: list[dict], methods: dict, small_pub_share: float) -> None:
    labels = [str(row["cap"]) for row in curve]
    x = np.arange(len(curve))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    ax = axes[0]
    ax.plot(x, [r["ndcg10_all"] for r in curve], marker="o", label="Score (tous)")
    ax.plot(x, [r["ndcg10_warm"] for r in curve], marker="s", linestyle="--", label="Score (utilisateurs avec historique)")
    ax.axhline(methods["chronologique"]["metrics"]["all"]["ndcg10"], color="gray", linestyle=":",
               label="Tri chronologique")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Plafond par commerce (sans = aucun plafond)")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Coût de l'équité")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(x, [r["small_business_exposure_share"] * 100 for r in curve], marker="o", label="Score + plafond")
    ax.axhline(methods["chronologique"]["fairness"]["small_business_exposure_share"] * 100, color="gray",
               linestyle=":", label="Tri chronologique")
    ax.axhline(small_pub_share * 100, color="green", linestyle="--", label="Part des publications des petits commerces")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Plafond par commerce")
    ax.set_ylabel("Part d'exposition des petits commerces (%)")
    ax.set_title("Exposition des petits commerces")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot(x, [r["gini_exposure"] for r in curve], marker="o", label="Score + plafond")
    ax.axhline(methods["chronologique"]["fairness"]["gini_exposure"], color="gray", linestyle=":",
               label="Tri chronologique")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Plafond par commerce")
    ax.set_ylabel("Indice de Gini de l'exposition")
    ax.set_title("Concentration de l'exposition")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cost_of_fairness.png", dpi=150)
    plt.close(fig)


def plot_method_comparison(methods: dict) -> None:
    names = ["chronologique", "score_sans_plafond", "score_plafond_2"]
    labels = ["Chronologique", "Score\nsans plafond", "Score\n+ plafond 2"]
    segments = ["all", "warm", "cold"]
    segment_labels = ["Tous", "Avec historique", "À froid"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in (
        (axes[0], "ndcg10", "NDCG@10"),
        (axes[1], "recall10", "Recall@10"),
    ):
        width = 0.25
        positions = np.arange(len(names))
        for i, (segment, segment_label) in enumerate(zip(segments, segment_labels)):
            values = [methods[n]["metrics"][segment][metric] for n in names]
            ax.bar(positions + (i - 1) * width, values, width, label=segment_label)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(title + " (jours 11-14)")
        ax.grid(axis="y", alpha=0.3)

    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "method_comparison.png", dpi=150)
    plt.close(fig)


# ============================================================
# 4. Main
# ============================================================

def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    ds = load_dataset()
    cold_ids = cold_user_ids(ds)
    local_pop = local_click_popularity(ds.train, ds.businesses)
    biz_size = ds.businesses.set_index("business_id")["size"]

    # --- 1. Tune ranking weights on days 1..10 (users with history) ----------
    warm_ids = [int(u) for u in ds.users["user_id"] if int(u) not in cold_ids]
    train_days = list(range(1, TRAIN_END_DAY + 1))
    print("Building training candidates (days 1-%d, %d users)..." % (TRAIN_END_DAY, len(warm_ids)))
    train_cand = build_split_candidates(ds, train_days, warm_ids, cold_ids, local_pop)
    train_groups = np.unique(train_cand["group"].to_numpy(), return_inverse=True)[1].astype(np.int64)

    print("Tuning weights (%d draws + coordinate ascent)..." % 200)
    tuned_weights, train_ndcg = tune_weights(
        train_cand[FEATURE_NAMES].to_numpy(dtype=float),
        train_cand["gain"].to_numpy(dtype=float),
        train_groups,
        k=FEED_SIZE,
    )
    TUNED_WEIGHTS_FILE.write_text(
        json.dumps({"weights": tuned_weights, "train_ndcg10": round(train_ndcg, 4)}, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    print("Tuned weights:", tuned_weights)
    print("Train NDCG@10 (tuned):", round(train_ndcg, 4))

    # --- 2. Test candidates (days 11..14, all users) -------------------------
    test_days = list(range(TRAIN_END_DAY + 1, N_DAYS + 1))
    print("Building test candidates (days %d-%d)..." % (test_days[0], test_days[-1]))
    test_cand = build_split_candidates(ds, test_days, None, cold_ids, local_pop)

    test_groups, test_index = np.unique(test_cand["group"].to_numpy(), return_inverse=True)
    test_index = test_index.astype(np.int64)
    ideal = pd.Series(
        ideal_dcg(test_index, test_cand["gain"].to_numpy(), FEED_SIZE),
        index=test_groups,
    )
    rel_total = test_cand.groupby("group")["relevant"].sum()
    is_cold_group = test_cand.groupby("group")["user_id"].first().isin(cold_ids)

    # --- 3. Compare methods ---------------------------------------------------
    ranked_score = score_mixed(test_cand, tuned_weights, cold_ids, COLD_WEIGHTS)
    ranked_chrono = chronological_order(test_cand)

    method_specs = {
        "chronologique": (ranked_chrono, None),
        "score_sans_plafond": (ranked_score, None),
        "score_plafond_2": (ranked_score, BUSINESS_CAP),
    }
    methods = {}
    for name, (ranked, cap) in method_specs.items():
        top = select_topk(ranked, cap)
        methods[name] = {
            "cap": cap,
            "metrics": segment_metrics(top, ideal, rel_total, is_cold_group),
            "fairness": fairness_summary(top, ds.businesses),
        }

    # --- 4. Cost of fairness: cap sweep on the tuned score --------------------
    curve = []
    for cap in [None] + sorted(CAP_SWEEP, reverse=True):
        top = select_topk(ranked_score, cap)
        metrics = segment_metrics(top, ideal, rel_total, is_cold_group)
        fair = fairness_summary(top, ds.businesses)
        curve.append({
            "cap": "sans" if cap is None else cap,
            "ndcg10_all": metrics["all"]["ndcg10"],
            "ndcg10_warm": metrics["warm"]["ndcg10"],
            "ndcg10_cold": metrics["cold"]["ndcg10"],
            "recall10_all": metrics["all"]["recall10"],
            "small_business_exposure_share": fair["small_business_exposure_share"],
            "gini_exposure": fair["gini_exposure"],
            "businesses_with_exposure": fair["businesses_with_exposure"],
        })

    # --- 5. Reference shares and saved results --------------------------------
    small_pub_share = float(ds.publications["business_id"].map(biz_size).eq("small").mean())
    small_cand_share = float(test_cand["business_id"].map(biz_size).eq("small").mean())

    results = {
        "data": {
            "zones": len(ds.zones),
            "users": len(ds.users),
            "cold_users": len(cold_ids),
            "businesses": len(ds.businesses),
            "small_businesses": int((ds.businesses["size"] == "small").sum()),
            "publications": len(ds.publications),
            "train_days": "1-%d" % TRAIN_END_DAY,
            "test_days": "%d-%d" % (test_days[0], test_days[-1]),
            "small_business_publication_share": round(small_pub_share, 4),
            "small_business_candidate_share_days_11_14": round(small_cand_share, 4),
        },
        "tuned_weights": tuned_weights,
        "tuning": {"train_ndcg10_warm": round(train_ndcg, 4)},
        "cold_weights": COLD_WEIGHTS,
        "methods": methods,
        "cost_of_fairness": curve,
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    rows = []
    for name, info in methods.items():
        for segment in ("all", "warm", "cold"):
            rows.append({
                "method": name,
                "segment": segment,
                "ndcg10": info["metrics"][segment]["ndcg10"],
                "recall10": info["metrics"][segment]["recall10"],
                "n_user_days": info["metrics"][segment]["n_user_days"],
                "small_business_exposure_share": info["fairness"]["small_business_exposure_share"],
                "gini_exposure": info["fairness"]["gini_exposure"],
                "businesses_with_exposure": info["fairness"]["businesses_with_exposure"],
            })
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "method_comparison.csv", index=False, lineterminator="\n")
    pd.DataFrame(curve).to_csv(RESULTS_DIR / "cost_of_fairness.csv", index=False, lineterminator="\n")

    plot_cost_of_fairness(curve, methods, small_pub_share)
    plot_method_comparison(methods)

    # --- 6. Console summary ----------------------------------------------------
    print()
    print("=== Test period days %d-%d (user-days: all=%d, cold=%d) ===" % (
        test_days[0], test_days[-1],
        methods["chronologique"]["metrics"]["all"]["n_user_days"],
        methods["chronologique"]["metrics"]["cold"]["n_user_days"]))
    header = "%-20s %-5s %8s %8s %10s %10s %9s %7s" % (
        "method", "seg", "NDCG@10", "Recall@10", "small_exp", "gini", "biz_shown", "")
    print(header)
    for name, info in methods.items():
        for segment in ("all", "warm", "cold"):
            m = info["metrics"][segment]
            f = info["fairness"]
            print("%-20s %-5s %8.4f %8.4f %10.4f %10.4f %9d" % (
                name, segment, m["ndcg10"], m["recall10"],
                f["small_business_exposure_share"], f["gini_exposure"], f["businesses_with_exposure"]))
    print()
    print("=== Cost of fairness (cap sweep) ===")
    for row in curve:
        print("cap=%-5s ndcg_all=%.4f ndcg_warm=%.4f ndcg_cold=%.4f small_share=%.4f gini=%.4f biz_shown=%d" % (
            row["cap"], row["ndcg10_all"], row["ndcg10_warm"], row["ndcg10_cold"],
            row["small_business_exposure_share"], row["gini_exposure"], row["businesses_with_exposure"]))
    print()
    print("Reference shares: small businesses = %.1f%% of publications, %.1f%% of test candidates" % (
        small_pub_share * 100, small_cand_share * 100))
    print("Results written to", RESULTS_DIR)


if __name__ == "__main__":
    main()
