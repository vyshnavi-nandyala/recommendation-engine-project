import pandas as pd
from datetime import datetime

from config import TOP_N_RECOMMENDATIONS, BATCH_SIZE
from database.db_manager import DatabaseManager
from models.collaborative_filtering import CollaborativeFilteringModel
from models.content_based import ContentBasedModel
from utils.logger import get_logger
from utils.helpers import timer, chunk_list, current_timestamp

logger = get_logger("pipeline.recommendation_generator")


def _add_metadata(df: pd.DataFrame, model_type: str) -> pd.DataFrame:
    df = df.copy()
    df["model_type"] = model_type
    df["generated_date"] = current_timestamp()
    return df


@timer
def generate_cf_recommendations(
    model: CollaborativeFilteringModel,
    user_ids: list[int],
    db: DatabaseManager,
) -> pd.DataFrame:
    logger.info("Generating CF recommendations for %d users", len(user_ids))
    all_recs: list[pd.DataFrame] = []

    for batch in chunk_list(user_ids, BATCH_SIZE):
        batch_df = model.recommend_batch(batch)
        if not batch_df.empty:
            all_recs.append(batch_df)

    if not all_recs:
        logger.warning("No CF recommendations generated")
        return pd.DataFrame()

    recs = _add_metadata(pd.concat(all_recs, ignore_index=True), "collaborative_filtering")
    db.upsert_recommendations(recs)
    logger.info("Saved %d CF recommendations", len(recs))
    return recs


@timer
def generate_cb_recommendations(
    model: ContentBasedModel,
    user_ids: list[int],
    interactions: pd.DataFrame,
    db: DatabaseManager,
) -> pd.DataFrame:
    logger.info("Generating content-based recommendations for %d users", len(user_ids))
    all_recs: list[pd.DataFrame] = []

    for batch in chunk_list(user_ids, BATCH_SIZE):
        batch_df = model.recommend_batch(batch, interactions)
        if not batch_df.empty:
            all_recs.append(batch_df)

    if not all_recs:
        logger.warning("No content-based recommendations generated")
        return pd.DataFrame()

    recs = _add_metadata(pd.concat(all_recs, ignore_index=True), "content_based")
    db.upsert_recommendations(recs)
    logger.info("Saved %d content-based recommendations", len(recs))
    return recs


@timer
def generate_all_recommendations(
    models: dict,
    user_ids: list[int],
    interactions: pd.DataFrame,
    db: DatabaseManager,
) -> dict[str, pd.DataFrame]:
    cf_recs = generate_cf_recommendations(models["collaborative_filtering"], user_ids, db)
    cb_recs = generate_cb_recommendations(models["content_based"], user_ids, interactions, db)
    return {"collaborative_filtering": cf_recs, "content_based": cb_recs}
