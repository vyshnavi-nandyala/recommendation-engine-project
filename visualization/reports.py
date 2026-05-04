import json
import pandas as pd
from datetime import datetime
from pathlib import Path

from config import REPORTS_DIR
from utils.logger import get_logger

logger = get_logger("visualization.reports")


def _write_json(data: dict, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    logger.info("Report written: %s", path)


def generate_model_performance_report(
    interactions: pd.DataFrame,
    cf_recs: pd.DataFrame,
    cb_recs: pd.DataFrame,
    output_dir: Path = REPORTS_DIR,
) -> dict:
    report = {
        "generated_at": datetime.utcnow().isoformat(),
        "dataset": {
            "total_interactions": len(interactions),
            "unique_users": interactions["user_id"].nunique(),
            "unique_products": interactions["product_id"].nunique(),
            "avg_rating": round(float(interactions["rating"].mean()), 3),
            "rating_std": round(float(interactions["rating"].std()), 3),
        },
        "collaborative_filtering": {
            "total_recommendations": len(cf_recs),
            "users_covered": int(cf_recs["user_id"].nunique()) if not cf_recs.empty else 0,
            "avg_score": round(float(cf_recs["score"].mean()), 4) if not cf_recs.empty else 0,
        },
        "content_based": {
            "total_recommendations": len(cb_recs),
            "users_covered": int(cb_recs["user_id"].nunique()) if not cb_recs.empty else 0,
            "avg_score": round(float(cb_recs["score"].mean()), 4) if not cb_recs.empty else 0,
        },
    }
    _write_json(report, output_dir / "model_performance.json")
    return report


def generate_ab_test_report(ab_report: dict, output_dir: Path = REPORTS_DIR) -> dict:
    report = {"generated_at": datetime.utcnow().isoformat(), **ab_report}
    _write_json(report, output_dir / "ab_test_report.json")
    return report


def generate_user_engagement_report(
    interactions: pd.DataFrame,
    output_dir: Path = REPORTS_DIR,
) -> dict:
    interactions["timestamp"] = pd.to_datetime(interactions["timestamp"])
    interactions["month"] = interactions["timestamp"].dt.to_period("M").astype(str)

    monthly = (
        interactions.groupby("month")
        .agg(interactions_count=("user_id", "count"), unique_users=("user_id", "nunique"))
        .reset_index()
        .to_dict(orient="records")
    )
    top_products = (
        interactions.groupby("product_id")["rating"].agg(["count", "mean"])
        .rename(columns={"count": "num_ratings", "mean": "avg_rating"})
        .sort_values("num_ratings", ascending=False)
        .head(10)
        .reset_index()
        .to_dict(orient="records")
    )
    report = {
        "generated_at": datetime.utcnow().isoformat(),
        "monthly_engagement": monthly,
        "top_10_products": top_products,
        "category_breakdown": interactions["category"].value_counts().to_dict(),
    }
    _write_json(report, output_dir / "user_engagement.json")
    return report


def generate_all_reports(
    interactions: pd.DataFrame,
    cf_recs: pd.DataFrame,
    cb_recs: pd.DataFrame,
    ab_report: dict,
    output_dir: Path = REPORTS_DIR,
) -> dict[str, dict]:
    return {
        "model_performance": generate_model_performance_report(interactions, cf_recs, cb_recs, output_dir),
        "ab_test": generate_ab_test_report(ab_report, output_dir),
        "user_engagement": generate_user_engagement_report(interactions, output_dir),
    }
