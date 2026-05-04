import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from config import TOP_N_RECOMMENDATIONS, SVD_COMPONENTS, MIN_INTERACTIONS
from utils.logger import get_logger
from utils.helpers import timer

logger = get_logger("models.collaborative_filtering")


class CollaborativeFilteringModel:
    """SVD-based collaborative filtering recommendation model."""

    def __init__(self, n_components: int = SVD_COMPONENTS, top_n: int = TOP_N_RECOMMENDATIONS):
        self.n_components = n_components
        self.top_n = top_n
        self._svd = TruncatedSVD(n_components=n_components, random_state=42)
        self._user_item_matrix: pd.DataFrame | None = None
        self._user_factors: np.ndarray | None = None
        self._item_factors: np.ndarray | None = None
        self._user_index: dict[int, int] = {}
        self._item_index: dict[int, int] = {}
        self.is_trained = False

    @timer
    def fit(self, interactions: pd.DataFrame) -> "CollaborativeFilteringModel":
        df = (
            interactions.groupby(["user_id", "product_id"])["rating"]
            .mean()
            .reset_index()
        )
        active_users = (
            df.groupby("user_id")["product_id"].count()
        )
        active_users = active_users[active_users >= MIN_INTERACTIONS].index
        df = df[df["user_id"].isin(active_users)]

        matrix = df.pivot(index="user_id", columns="product_id", values="rating").fillna(0)
        self._user_item_matrix = matrix
        self._user_index = {uid: i for i, uid in enumerate(matrix.index)}
        self._item_index = {pid: i for i, pid in enumerate(matrix.columns)}

        n_components = min(self.n_components, min(matrix.shape) - 1)
        self._svd.n_components = n_components
        self._user_factors = self._svd.fit_transform(matrix.values)
        self._item_factors = self._svd.components_.T
        self.is_trained = True

        logger.info(
            "CF model trained: %d users × %d items, %d SVD components (%.1f%% variance explained)",
            len(matrix), len(matrix.columns), n_components,
            self._svd.explained_variance_ratio_.sum() * 100,
        )
        return self

    def recommend(self, user_id: int) -> list[dict]:
        if not self.is_trained:
            raise RuntimeError("Model is not trained. Call fit() first.")
        if user_id not in self._user_index:
            logger.warning("User %d not in training data; skipping.", user_id)
            return []

        u_idx = self._user_index[user_id]
        scores = self._user_factors[u_idx] @ self._item_factors.T

        already_rated = set(
            self._user_item_matrix.columns[self._user_item_matrix.iloc[u_idx] > 0]
        )
        item_ids = list(self._item_index.keys())
        ranked = sorted(
            [(pid, scores[i]) for i, pid in enumerate(item_ids) if pid not in already_rated],
            key=lambda x: x[1],
            reverse=True,
        )[: self.top_n]

        return [{"product_id": pid, "score": float(score), "rank": rank + 1}
                for rank, (pid, score) in enumerate(ranked)]

    def recommend_batch(self, user_ids: list[int]) -> pd.DataFrame:
        rows = []
        for uid in user_ids:
            for rec in self.recommend(uid):
                rec["user_id"] = uid
                rows.append(rec)
        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["user_id", "product_id", "score", "rank"])

    def similar_users(self, user_id: int, top_n: int = 5) -> list[dict]:
        if user_id not in self._user_index:
            return []
        u_idx = self._user_index[user_id]
        u_vec = normalize(self._user_factors[[u_idx]])
        sims = cosine_similarity(u_vec, normalize(self._user_factors))[0]
        top_indices = np.argsort(sims)[::-1][1: top_n + 1]
        uid_list = list(self._user_index.keys())
        return [{"user_id": uid_list[i], "similarity": float(sims[i])} for i in top_indices]
