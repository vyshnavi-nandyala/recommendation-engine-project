import numpy as np
import pandas as pd

from config import AB_TEST_SPLIT, MIN_SAMPLE_SIZE
from database.db_manager import DatabaseManager
from ab_testing.metrics import compute_full_report
from utils.logger import get_logger

logger = get_logger("ab_testing.ab_test_manager")

RNG = np.random.default_rng(42)


class ABTestManager:
    def __init__(self, db: DatabaseManager):
        self.db = db

    def assign_users(
        self,
        user_ids: list[int],
        variant_a: str,
        variant_b: str,
        split: float = AB_TEST_SPLIT,
    ) -> pd.DataFrame:
        if len(user_ids) < MIN_SAMPLE_SIZE:
            raise ValueError(
                f"Need at least {MIN_SAMPLE_SIZE} users for a valid A/B test (got {len(user_ids)})."
            )

        shuffled = RNG.permutation(user_ids)
        split_idx = int(len(shuffled) * split)
        group_a = shuffled[:split_idx]
        group_b = shuffled[split_idx:]

        rows = []
        for uid in group_a:
            test_id = self.db.insert_ab_test(int(uid), variant_a, variant_b, "A")
            rows.append({"test_id": test_id, "user_id": int(uid), "group": "A"})
        for uid in group_b:
            test_id = self.db.insert_ab_test(int(uid), variant_a, variant_b, "B")
            rows.append({"test_id": test_id, "user_id": int(uid), "group": "B"})

        logger.info(
            "A/B test created: %s vs %s — %d users in A, %d in B",
            variant_a, variant_b, len(group_a), len(group_b),
        )
        return pd.DataFrame(rows)

    def simulate_conversions(
        self,
        assignments: pd.DataFrame,
        base_rate: float = 0.10,
        lift_b: float = 0.03,
    ) -> pd.DataFrame:
        """Simulate conversion events for demo/testing purposes."""
        for _, row in assignments.iterrows():
            rate = base_rate + (lift_b if row["group"] == "B" else 0.0)
            if RNG.random() < rate:
                self.db.record_conversion(int(row["test_id"]))
        logger.info("Simulated conversions for %d test assignments", len(assignments))
        return assignments

    def get_report(self, variant_a: str, variant_b: str) -> dict:
        df = self.db.get_ab_test_results(variant_a, variant_b)
        if df.empty:
            raise ValueError(f"No A/B test data found for {variant_a} vs {variant_b}")
        return compute_full_report(df, variant_a, variant_b)

    def run_full_test(
        self,
        user_ids: list[int],
        variant_a: str = "collaborative_filtering",
        variant_b: str = "content_based",
        base_rate: float = 0.10,
        lift_b: float = 0.03,
    ) -> dict:
        assignments = self.assign_users(user_ids, variant_a, variant_b)
        self.simulate_conversions(assignments, base_rate, lift_b)
        report = self.get_report(variant_a, variant_b)
        logger.info("A/B test report: winner=%s, p=%.4f", report["winner"], report["p_value"])
        return report
