import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import numpy as np
from pathlib import Path

from config import REPORTS_DIR
from utils.logger import get_logger

logger = get_logger("visualization.dashboard")


def _save(fig: plt.Figure, name: str, output_dir: Path = REPORTS_DIR) -> Path:
    path = output_dir / name
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved chart: %s", path)
    return path


def plot_rating_distribution(interactions: pd.DataFrame, output_dir: Path = REPORTS_DIR) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    interactions["rating"].value_counts().sort_index().plot(kind="bar", ax=ax, color="steelblue", edgecolor="white")
    ax.set_title("Rating Distribution")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=0)
    return _save(fig, "rating_distribution.png", output_dir)


def plot_top_categories(interactions: pd.DataFrame, output_dir: Path = REPORTS_DIR) -> Path:
    fig, ax = plt.subplots(figsize=(10, 4))
    interactions["category"].value_counts().head(10).sort_values().plot(
        kind="barh", ax=ax, color="coral", edgecolor="white"
    )
    ax.set_title("Top 10 Categories by Interactions")
    ax.set_xlabel("Interactions")
    return _save(fig, "top_categories.png", output_dir)


def plot_user_activity(interactions: pd.DataFrame, output_dir: Path = REPORTS_DIR) -> Path:
    counts = interactions.groupby("user_id")["product_id"].count()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(counts, bins=40, color="mediumseagreen", edgecolor="white")
    ax.set_title("User Activity Distribution")
    ax.set_xlabel("Number of Interactions per User")
    ax.set_ylabel("Number of Users")
    ax.axvline(counts.mean(), color="red", linestyle="--", label=f"Mean: {counts.mean():.1f}")
    ax.legend()
    return _save(fig, "user_activity.png", output_dir)


def plot_ab_test_results(report: dict, output_dir: Path = REPORTS_DIR) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"A/B Test: {report['variant_a']} vs {report['variant_b']}", fontsize=13)

    # Conversion rates
    groups = ["Variant A", "Variant B"]
    rates = [report["conversion_rate_a"] * 100, report["conversion_rate_b"] * 100]
    colors = ["#4C72B0", "#DD8452"]
    bars = axes[0].bar(groups, rates, color=colors, edgecolor="white", width=0.5)
    axes[0].set_title("Conversion Rate (%)")
    axes[0].set_ylabel("Conversion Rate (%)")
    for bar, rate in zip(bars, rates):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                     f"{rate:.2f}%", ha="center", fontsize=10)

    # Sample sizes
    sizes = [report["sample_size_a"], report["sample_size_b"]]
    axes[1].pie(sizes, labels=groups, colors=colors, autopct="%1.1f%%", startangle=90)
    axes[1].set_title("Sample Size Split")

    winner_text = f"Winner: {report['winner'].upper()}  |  p={report['p_value']:.4f}  |  lift={report['relative_lift']:+.1f}%"
    fig.text(0.5, -0.02, winner_text, ha="center", fontsize=10,
             color="green" if report["significant"] else "gray")
    return _save(fig, "ab_test_results.png", output_dir)


def plot_recommendation_scores(recs: pd.DataFrame, model_type: str, output_dir: Path = REPORTS_DIR) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    recs["score"].hist(bins=30, ax=ax, color="mediumpurple", edgecolor="white")
    ax.set_title(f"Recommendation Score Distribution ({model_type})")
    ax.set_xlabel("Score")
    ax.set_ylabel("Count")
    return _save(fig, f"rec_scores_{model_type}.png", output_dir)


def generate_full_dashboard(
    interactions: pd.DataFrame,
    cf_recs: pd.DataFrame,
    cb_recs: pd.DataFrame,
    ab_report: dict,
    output_dir: Path = REPORTS_DIR,
) -> list[Path]:
    paths = [
        plot_rating_distribution(interactions, output_dir),
        plot_top_categories(interactions, output_dir),
        plot_user_activity(interactions, output_dir),
        plot_ab_test_results(ab_report, output_dir),
    ]
    if not cf_recs.empty:
        paths.append(plot_recommendation_scores(cf_recs, "collaborative_filtering", output_dir))
    if not cb_recs.empty:
        paths.append(plot_recommendation_scores(cb_recs, "content_based", output_dir))
    logger.info("Dashboard generated: %d charts saved to %s", len(paths), output_dir)
    return paths
