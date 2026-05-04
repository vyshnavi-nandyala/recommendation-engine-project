"""Main entry point for the recommendation engine pipeline."""
import sys
from pathlib import Path

from config import DB_PATH, DATA_DIR
from data_generator import generate_and_save
from database.db_manager import DatabaseManager
from pipeline.data_ingestion import ingest_from_csv
from pipeline.model_training import train_all
from pipeline.recommendation_generator import generate_all_recommendations
from ab_testing.ab_test_manager import ABTestManager
from visualization.dashboard import generate_full_dashboard
from visualization.reports import generate_all_reports
from utils.logger import get_logger

logger = get_logger("main")


def run(regenerate_data: bool = False) -> None:
    logger.info("========== Recommendation Engine Pipeline Starting ==========")

    # 1. Generate sample data if needed
    if regenerate_data or not (DATA_DIR / "user_interactions.csv").exists():
        logger.info("Generating synthetic dataset")
        generate_and_save()

    # 2. Initialise DB and ingest data
    db = DatabaseManager(DB_PATH)
    data = ingest_from_csv(
        interactions_path=DATA_DIR / "user_interactions.csv",
        users_path=DATA_DIR / "users.csv",
        products_path=DATA_DIR / "products.csv",
        db=db,
    )
    interactions = data["interactions"]
    users = data["users"]
    products = data["products"]

    # 3. Train models
    models = train_all(interactions, products)

    # 4. Generate recommendations (sample: first 200 users for speed)
    sample_users = users["user_id"].tolist()[:200]
    recs = generate_all_recommendations(models, sample_users, interactions, db)
    cf_recs = recs.get("collaborative_filtering", __import__("pandas").DataFrame())
    cb_recs = recs.get("content_based", __import__("pandas").DataFrame())

    # 5. A/B test
    ab_manager = ABTestManager(db)
    ab_report = ab_manager.run_full_test(
        user_ids=users["user_id"].tolist(),
        variant_a="collaborative_filtering",
        variant_b="content_based",
    )
    logger.info("A/B test winner: %s (p=%.4f)", ab_report["winner"], ab_report["p_value"])

    # 6. Visualise
    generate_full_dashboard(interactions, cf_recs, cb_recs, ab_report)
    generate_all_reports(interactions, cf_recs, cb_recs, ab_report)

    # 7. Demo: show recommendations for user 1
    user1_recs = db.get_recommendations(user_id=1, top_n=5)
    if not user1_recs.empty:
        logger.info("Sample recommendations for user 1:\n%s",
                    user1_recs[["rank", "name", "category", "score"]].to_string(index=False))

    logger.info("========== Pipeline Complete — reports saved to reports/ ==========")


if __name__ == "__main__":
    regenerate = "--regenerate" in sys.argv
    run(regenerate_data=regenerate)
