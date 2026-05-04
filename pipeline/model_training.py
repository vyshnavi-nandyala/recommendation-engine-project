import pandas as pd

from models.collaborative_filtering import CollaborativeFilteringModel
from models.content_based import ContentBasedModel
from utils.logger import get_logger
from utils.helpers import timer

logger = get_logger("pipeline.model_training")


@timer
def train_collaborative_filtering(interactions: pd.DataFrame) -> CollaborativeFilteringModel:
    logger.info("Training collaborative filtering model on %d interactions", len(interactions))
    model = CollaborativeFilteringModel()
    model.fit(interactions)
    return model


@timer
def train_content_based(products: pd.DataFrame) -> ContentBasedModel:
    logger.info("Training content-based model on %d products", len(products))
    model = ContentBasedModel()
    model.fit(products)
    return model


def train_all(
    interactions: pd.DataFrame,
    products: pd.DataFrame,
) -> dict[str, CollaborativeFilteringModel | ContentBasedModel]:
    logger.info("Training all models")
    cf_model = train_collaborative_filtering(interactions)
    cb_model = train_content_based(products)
    logger.info("All models trained successfully")
    return {"collaborative_filtering": cf_model, "content_based": cb_model}
