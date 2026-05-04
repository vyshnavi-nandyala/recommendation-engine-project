import pytest
import numpy as np
import pandas as pd
from models.collaborative_filtering import CollaborativeFilteringModel
from models.content_based import ContentBasedModel


@pytest.fixture
def interactions():
    rng = np.random.default_rng(0)
    n = 300
    return pd.DataFrame({
        "user_id": rng.integers(1, 31, n),
        "product_id": rng.integers(1, 21, n),
        "rating": rng.uniform(1, 5, n).round(1),
        "timestamp": ["2024-01-01"] * n,
    })


@pytest.fixture
def products():
    categories = ["Electronics", "Books", "Home", "Food", "Sports"]
    return pd.DataFrame({
        "product_id": range(1, 21),
        "name": [f"Product {i}" for i in range(1, 21)],
        "category": [categories[i % len(categories)] for i in range(20)],
        "price": [round(10 + i * 5.5, 2) for i in range(20)],
    })


class TestCollaborativeFilteringModel:
    def test_fit_sets_trained_flag(self, interactions):
        model = CollaborativeFilteringModel(n_components=5)
        model.fit(interactions)
        assert model.is_trained

    def test_recommend_returns_list(self, interactions):
        model = CollaborativeFilteringModel(n_components=5)
        model.fit(interactions)
        user_id = interactions["user_id"].iloc[0]
        recs = model.recommend(user_id)
        assert isinstance(recs, list)

    def test_recommend_respects_top_n(self, interactions):
        model = CollaborativeFilteringModel(n_components=5, top_n=5)
        model.fit(interactions)
        user_id = interactions["user_id"].iloc[0]
        recs = model.recommend(user_id)
        assert len(recs) <= 5

    def test_recommend_unknown_user_returns_empty(self, interactions):
        model = CollaborativeFilteringModel(n_components=5)
        model.fit(interactions)
        assert model.recommend(99999) == []

    def test_recommend_before_fit_raises(self):
        model = CollaborativeFilteringModel()
        with pytest.raises(RuntimeError, match="not trained"):
            model.recommend(1)

    def test_no_already_rated_in_recs(self, interactions):
        model = CollaborativeFilteringModel(n_components=5)
        model.fit(interactions)
        user_id = interactions["user_id"].iloc[0]
        rated = set(interactions[interactions["user_id"] == user_id]["product_id"])
        recs = model.recommend(user_id)
        rec_ids = {r["product_id"] for r in recs}
        assert rec_ids.isdisjoint(rated)

    def test_recommend_batch_returns_dataframe(self, interactions):
        model = CollaborativeFilteringModel(n_components=5)
        model.fit(interactions)
        user_ids = interactions["user_id"].unique()[:3].tolist()
        df = model.recommend_batch(user_ids)
        assert isinstance(df, pd.DataFrame)
        assert "user_id" in df.columns

    def test_similar_users_returns_list(self, interactions):
        model = CollaborativeFilteringModel(n_components=5)
        model.fit(interactions)
        user_id = interactions["user_id"].iloc[0]
        similar = model.similar_users(user_id, top_n=3)
        assert isinstance(similar, list)
        assert len(similar) <= 3


class TestContentBasedModel:
    def test_fit_sets_trained_flag(self, products):
        model = ContentBasedModel()
        model.fit(products)
        assert model.is_trained

    def test_recommend_for_product_returns_list(self, products):
        model = ContentBasedModel(top_n=5)
        model.fit(products)
        recs = model.recommend_for_product(1)
        assert isinstance(recs, list)
        assert len(recs) <= 5

    def test_recommend_does_not_include_self(self, products):
        model = ContentBasedModel(top_n=5)
        model.fit(products)
        recs = model.recommend_for_product(1)
        assert all(r["product_id"] != 1 for r in recs)

    def test_recommend_unknown_product_returns_empty(self, products):
        model = ContentBasedModel()
        model.fit(products)
        assert model.recommend_for_product(99999) == []

    def test_recommend_before_fit_raises(self):
        model = ContentBasedModel()
        with pytest.raises(RuntimeError, match="not trained"):
            model.recommend_for_product(1)

    def test_recommend_for_user_returns_list(self, products, interactions):
        model = ContentBasedModel(top_n=5)
        model.fit(products)
        user_id = interactions["user_id"].iloc[0]
        recs = model.recommend_for_user(user_id, interactions)
        assert isinstance(recs, list)

    def test_recommend_for_unknown_user_returns_empty(self, products, interactions):
        model = ContentBasedModel()
        model.fit(products)
        assert model.recommend_for_user(99999, interactions) == []
