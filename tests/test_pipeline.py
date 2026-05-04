import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from database.db_manager import DatabaseManager
from pipeline.data_ingestion import validate_interactions, ingest_from_csv, load_from_db
from pipeline.model_training import train_all
from pipeline.recommendation_generator import generate_cf_recommendations, generate_cb_recommendations
from ab_testing.ab_test_manager import ABTestManager
from ab_testing.metrics import run_chi_square_test, safe_divide
from models.collaborative_filtering import CollaborativeFilteringModel
from models.content_based import ContentBasedModel


# ------------------------------------------------------------------ fixtures
@pytest.fixture
def tmp_db(tmp_path):
    return DatabaseManager(tmp_path / "test.db")


@pytest.fixture
def sample_users():
    n = 150
    return pd.DataFrame({
        "user_id": range(1, n + 1),
        "username": [f"user_{i}" for i in range(1, n + 1)],
        "email": [f"user_{i}@test.com" for i in range(1, n + 1)],
        "signup_date": ["2023-01-01"] * n,
    })


@pytest.fixture
def sample_products():
    cats = ["Electronics", "Books", "Home"]
    return pd.DataFrame({
        "product_id": range(1, 21),
        "name": [f"Product {i}" for i in range(1, 21)],
        "category": [cats[i % 3] for i in range(20)],
        "price": [round(10.0 + i, 2) for i in range(20)],
    })


@pytest.fixture
def sample_interactions(sample_users, sample_products):
    rng = np.random.default_rng(1)
    n = 500
    return pd.DataFrame({
        "user_id": rng.integers(1, 151, n),
        "product_id": rng.integers(1, 21, n),
        "rating": rng.uniform(1, 5, n).round(1),
        "timestamp": ["2024-01-01 00:00:00"] * n,
        "category": ["Electronics"] * n,
    })


@pytest.fixture
def csv_files(tmp_path, sample_users, sample_products, sample_interactions):
    sample_users.to_csv(tmp_path / "users.csv", index=False)
    sample_products.to_csv(tmp_path / "products.csv", index=False)
    sample_interactions.to_csv(tmp_path / "interactions.csv", index=False)
    return tmp_path


# -------------------------------------------- validate_interactions
class TestValidateInteractions:
    def test_valid_df_passes(self, sample_interactions):
        result = validate_interactions(sample_interactions)
        assert len(result) > 0

    def test_drops_missing_user_id(self, sample_interactions):
        df = sample_interactions.copy()
        df.loc[0, "user_id"] = None
        result = validate_interactions(df)
        assert len(result) == len(sample_interactions) - 1

    def test_drops_out_of_range_ratings(self, sample_interactions):
        df = sample_interactions.copy()
        df.loc[0, "rating"] = 10.0
        result = validate_interactions(df)
        assert len(result) == len(sample_interactions) - 1

    def test_raises_on_missing_columns(self):
        df = pd.DataFrame({"user_id": [1], "product_id": [1]})
        with pytest.raises(ValueError, match="Missing required columns"):
            validate_interactions(df)


# ------------------------------------------------------- data ingestion
class TestDataIngestion:
    def test_ingest_from_csv(self, csv_files, tmp_db):
        data = ingest_from_csv(
            csv_files / "interactions.csv",
            csv_files / "users.csv",
            csv_files / "products.csv",
            tmp_db,
        )
        assert not data["users"].empty
        assert not data["products"].empty
        assert not data["interactions"].empty

    def test_load_from_db(self, csv_files, tmp_db):
        ingest_from_csv(
            csv_files / "interactions.csv",
            csv_files / "users.csv",
            csv_files / "products.csv",
            tmp_db,
        )
        data = load_from_db(tmp_db)
        assert not data["interactions"].empty


# --------------------------------------------------------- model training
class TestModelTraining:
    def test_train_all_returns_both_models(self, sample_interactions, sample_products):
        models = train_all(sample_interactions, sample_products)
        assert "collaborative_filtering" in models
        assert "content_based" in models
        assert models["collaborative_filtering"].is_trained
        assert models["content_based"].is_trained


# ------------------------------------------------- recommendation generation
class TestRecommendationGenerator:
    def test_cf_recommendations_saved_to_db(self, sample_interactions, sample_products, sample_users, tmp_db):
        tmp_db.insert_users(sample_users)
        tmp_db.insert_products(sample_products)
        model = CollaborativeFilteringModel(n_components=5)
        model.fit(sample_interactions)
        user_ids = sample_interactions["user_id"].unique()[:5].tolist()
        recs = generate_cf_recommendations(model, user_ids, tmp_db)
        assert isinstance(recs, pd.DataFrame)


# ------------------------------------------------------- a/b testing
class TestABTestManager:
    def test_assign_users_creates_two_groups(self, tmp_db, sample_users):
        tmp_db.insert_users(sample_users)
        mgr = ABTestManager(tmp_db)
        assignments = mgr.assign_users(
            sample_users["user_id"].tolist(), "cf", "cb"
        )
        assert set(assignments["group"]) == {"A", "B"}

    def test_raises_below_min_sample(self, tmp_db):
        mgr = ABTestManager(tmp_db)
        with pytest.raises(ValueError, match="at least"):
            mgr.assign_users([1, 2, 3], "cf", "cb")

    def test_full_test_produces_report(self, tmp_db, sample_users):
        tmp_db.insert_users(sample_users)
        mgr = ABTestManager(tmp_db)
        report = mgr.run_full_test(sample_users["user_id"].tolist(), "cf", "cb")
        assert "winner" in report
        assert "p_value" in report
        assert "conversion_rate_a" in report


# ------------------------------------------------------------ metrics
class TestMetrics:
    def test_chi_square_returns_keys(self):
        df = pd.DataFrame({
            "assigned_group": ["A"] * 100 + ["B"] * 100,
            "converted": [1] * 15 + [0] * 85 + [1] * 20 + [0] * 80,
        })
        result = run_chi_square_test(df)
        assert "p_value" in result
        assert "winner" in result
        assert "significant" in result

    def test_safe_divide_zero_denominator(self):
        assert safe_divide(5, 0) == 0.0

    def test_safe_divide_normal(self):
        assert safe_divide(10, 4) == 2.5
