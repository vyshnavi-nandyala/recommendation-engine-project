import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

from config import (
    NUM_USERS, NUM_PRODUCTS, NUM_INTERACTIONS,
    PRODUCT_CATEGORIES, DATA_DIR,
)
from utils.logger import get_logger

logger = get_logger("data_generator")

RNG = np.random.default_rng(42)


def _random_dates(start: datetime, end: datetime, n: int) -> list[str]:
    delta = (end - start).total_seconds()
    offsets = RNG.integers(0, int(delta), n)
    return [(start + timedelta(seconds=int(o))).strftime("%Y-%m-%d %H:%M:%S") for o in offsets]


def generate_users(n: int = NUM_USERS) -> pd.DataFrame:
    logger.info("Generating %d users", n)
    signup_dates = _random_dates(datetime(2020, 1, 1), datetime(2024, 1, 1), n)
    return pd.DataFrame({
        "user_id": range(1, n + 1),
        "username": [f"user_{i:04d}" for i in range(1, n + 1)],
        "email": [f"user_{i:04d}@example.com" for i in range(1, n + 1)],
        "signup_date": signup_dates,
    })


def generate_products(n: int = NUM_PRODUCTS) -> pd.DataFrame:
    logger.info("Generating %d products", n)
    categories = RNG.choice(PRODUCT_CATEGORIES, n)
    prices = RNG.uniform(5.0, 500.0, n).round(2)
    return pd.DataFrame({
        "product_id": range(1, n + 1),
        "name": [f"{cat} Product {i}" for i, cat in enumerate(categories, 1)],
        "category": categories,
        "price": prices,
    })


def generate_interactions(
    users: pd.DataFrame,
    products: pd.DataFrame,
    n: int = NUM_INTERACTIONS,
) -> pd.DataFrame:
    logger.info("Generating %d interactions", n)

    # Skew: some products/users are more popular
    user_weights = RNG.dirichlet(np.ones(len(users)) * 0.5)
    prod_weights = RNG.dirichlet(np.ones(len(products)) * 0.5)

    user_ids = RNG.choice(users["user_id"].values, n, p=user_weights)
    prod_ids = RNG.choice(products["product_id"].values, n, p=prod_weights)
    ratings = np.clip(RNG.normal(3.5, 1.0, n), 1, 5).round(1)
    timestamps = _random_dates(datetime(2023, 1, 1), datetime(2024, 6, 1), n)

    df = pd.DataFrame({
        "user_id": user_ids,
        "product_id": prod_ids,
        "rating": ratings,
        "timestamp": timestamps,
    }).drop_duplicates(subset=["user_id", "product_id"])

    category_map = products.set_index("product_id")["category"]
    df["category"] = df["product_id"].map(category_map)
    return df.reset_index(drop=True)


def generate_and_save(output_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    users = generate_users()
    products = generate_products()
    interactions = generate_interactions(users, products)

    users.to_csv(output_dir / "users.csv", index=False)
    products.to_csv(output_dir / "products.csv", index=False)
    interactions.to_csv(output_dir / "user_interactions.csv", index=False)

    logger.info(
        "Saved %d users, %d products, %d interactions to %s",
        len(users), len(products), len(interactions), output_dir,
    )
    return {"users": users, "products": products, "interactions": interactions}


if __name__ == "__main__":
    generate_and_save()
