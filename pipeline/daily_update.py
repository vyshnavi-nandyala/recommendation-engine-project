"""Orchestrates the daily recommendation refresh pipeline."""
import time
import schedule
from datetime import datetime

from config import DB_PATH, DATA_DIR, DAILY_UPDATE_HOUR
from database.db_manager import DatabaseManager
from pipeline.data_ingestion import load_from_db
from pipeline.model_training import train_all
from pipeline.recommendation_generator import generate_all_recommendations
from utils.logger import get_logger
from utils.helpers import timer

logger = get_logger("pipeline.daily_update")


@timer
def run_daily_update() -> None:
    logger.info("=== Daily recommendation update started at %s ===", datetime.utcnow().isoformat())
    try:
        db = DatabaseManager(DB_PATH)
        data = load_from_db(db)

        if data["interactions"].empty:
            logger.warning("No interactions in database. Skipping update.")
            return

        models = train_all(data["interactions"], data["products"])
        user_ids = data["users"]["user_id"].tolist()
        generate_all_recommendations(models, user_ids, data["interactions"], db)

        logger.info("=== Daily update complete ===")
    except Exception as e:
        logger.error("Daily update failed: %s", e, exc_info=True)
        raise


def schedule_daily(hour: int = DAILY_UPDATE_HOUR) -> None:
    logger.info("Scheduling daily update at %02d:00 UTC", hour)
    schedule.every().day.at(f"{hour:02d}:00").do(run_daily_update)
    while True:
        schedule.run_pending()
        time.sleep(60)


if __name__ == "__main__":
    import sys
    if "--now" in sys.argv:
        run_daily_update()
    else:
        schedule_daily()
