import pandas as pd
from pathlib import Path

from config import DATA_DIR
from database.db_manager import DatabaseManager
from utils.logger import get_logger
from utils.helpers import timer

logger = get_logger("pipeline.data_ingestion")

REQUIRED_INTERACTION_COLS = {"user_id", "product_id", "rating", "timestamp"}


def validate_interactions(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_INTERACTION_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.dropna(subset=["user_id", "product_id", "rating"])
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df[df["rating"].between(1, 5)].copy()
    df["user_id"] = df["user_id"].astype(int)
    df["product_id"] = df["product_id"].astype(int)
    return df.reset_index(drop=True)


@timer
def ingest_from_csv(
    interactions_path: Path,
    users_path: Path,
    products_path: Path,
    db: DatabaseManager,
) -> dict[str, pd.DataFrame]:
    logger.info("Ingesting from CSV files")

    users = pd.read_csv(users_path)
    products = pd.read_csv(products_path)
    interactions = validate_interactions(pd.read_csv(interactions_path))

    n_users = db.insert_users(users)
    n_products = db.insert_products(products)
    n_interactions = db.insert_interactions(interactions)

    logger.info(
        "Ingested %d users, %d products, %d interactions",
        n_users, n_products, n_interactions,
    )
    return {"users": users, "products": products, "interactions": interactions}


@timer
def load_from_db(db: DatabaseManager) -> dict[str, pd.DataFrame]:
    logger.info("Loading data from database")
    users = db.get_all_users()
    products = db.get_all_products()
    interactions = db.get_interactions()
    logger.info("Loaded %d users, %d products, %d interactions", len(users), len(products), len(interactions))
    return {"users": users, "products": products, "interactions": interactions}
