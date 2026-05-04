import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import TOP_N_RECOMMENDATIONS
from utils.logger import get_logger
from utils.helpers import timer

logger = get_logger("models.content_based")


class ContentBasedModel:
    """TF-IDF content-based recommendation model using product metadata."""

    def __init__(self, top_n: int = TOP_N_RECOMMENDATIONS):
        self.top_n = top_n
        self._tfidf = TfidfVectorizer(stop_words="english")
        self._products: pd.DataFrame | None = None
        self._tfidf_matrix: np.ndarray | None = None
        self._product_index: dict[int, int] = {}
        self.is_trained = False

    @timer
    def fit(self, products: pd.DataFrame) -> "ContentBasedModel":
        self._products = products.copy().reset_index(drop=True)
        corpus = (
            products["name"].fillna("") + " " +
            products["category"].fillna("") + " " +
            products["category"].fillna("")   # weight category twice
        )
        self._tfidf_matrix = self._tfidf.fit_transform(corpus)
        self._product_index = {pid: i for i, pid in enumerate(products["product_id"])}
        self.is_trained = True
        logger.info("Content-based model trained on %d products", len(products))
        return self

    def recommend_for_product(self, product_id: int) -> list[dict]:
        if not self.is_trained:
            raise RuntimeError("Model is not trained. Call fit() first.")
        if product_id not in self._product_index:
            return []
        idx = self._product_index[product_id]
        sims = cosine_similarity(self._tfidf_matrix[idx], self._tfidf_matrix).flatten()
        sims[idx] = 0  # exclude self
        top_indices = np.argsort(sims)[::-1][: self.top_n]
        return [
            {
                "product_id": int(self._products.iloc[i]["product_id"]),
                "score": float(sims[i]),
                "rank": rank + 1,
            }
            for rank, i in enumerate(top_indices)
        ]

    def recommend_for_user(self, user_id: int, interactions: pd.DataFrame) -> list[dict]:
        user_interactions = interactions[interactions["user_id"] == user_id]
        if user_interactions.empty:
            logger.warning("No interactions for user %d; cannot generate content-based recs.", user_id)
            return []

        # Aggregate scores across all products the user interacted with (weighted by rating)
        score_accumulator: dict[int, float] = {}
        rated_products = set(user_interactions["product_id"])

        for _, row in user_interactions.iterrows():
            weight = row["rating"] / 5.0
            for rec in self.recommend_for_product(int(row["product_id"])):
                pid = rec["product_id"]
                if pid not in rated_products:
                    score_accumulator[pid] = score_accumulator.get(pid, 0.0) + rec["score"] * weight

        if not score_accumulator:
            return []

        ranked = sorted(score_accumulator.items(), key=lambda x: x[1], reverse=True)[: self.top_n]
        return [{"product_id": pid, "score": float(score), "rank": rank + 1}
                for rank, (pid, score) in enumerate(ranked)]

    def recommend_batch(self, user_ids: list[int], interactions: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for uid in user_ids:
            for rec in self.recommend_for_user(uid, interactions):
                rec["user_id"] = uid
                rows.append(rec)
        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["user_id", "product_id", "score", "rank"])
