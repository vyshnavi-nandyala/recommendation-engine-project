import numpy as np
import pandas as pd
from scipy import stats

from config import SIGNIFICANCE_LEVEL
from utils.logger import get_logger
from utils.helpers import safe_divide

logger = get_logger("ab_testing.metrics")


def conversion_rate(df: pd.DataFrame, group: str) -> float:
    subset = df[df["assigned_group"] == group]
    return safe_divide(subset["converted"].sum(), len(subset))


def click_through_rate(impressions: int, clicks: int) -> float:
    return safe_divide(clicks, impressions)


def mean_satisfaction(df: pd.DataFrame, group: str) -> float:
    subset = df[df["assigned_group"] == group]
    if "satisfaction_score" not in subset.columns or subset["satisfaction_score"].isna().all():
        return 0.0
    return float(subset["satisfaction_score"].mean())


def run_chi_square_test(df: pd.DataFrame) -> dict:
    group_a = df[df["assigned_group"] == "A"]
    group_b = df[df["assigned_group"] == "B"]

    a_converted = int(group_a["converted"].sum())
    b_converted = int(group_b["converted"].sum())
    a_not = len(group_a) - a_converted
    b_not = len(group_b) - b_converted

    if min(a_converted, b_converted, a_not, b_not) < 5:
        logger.warning("Low cell counts — chi-square results may be unreliable.")

    contingency = np.array([[a_converted, a_not], [b_converted, b_not]])
    chi2, p_value, dof, _ = stats.chi2_contingency(contingency, correction=False)

    cr_a = safe_divide(a_converted, len(group_a))
    cr_b = safe_divide(b_converted, len(group_b))

    return {
        "chi2": round(float(chi2), 4),
        "p_value": round(float(p_value), 4),
        "degrees_of_freedom": dof,
        "significant": bool(p_value < SIGNIFICANCE_LEVEL),
        "conversion_rate_a": round(cr_a, 4),
        "conversion_rate_b": round(cr_b, 4),
        "relative_lift": round(safe_divide(cr_b - cr_a, cr_a) * 100, 2),
        "winner": "B" if (p_value < SIGNIFICANCE_LEVEL and cr_b > cr_a)
                  else "A" if (p_value < SIGNIFICANCE_LEVEL and cr_a > cr_b)
                  else "inconclusive",
        "sample_size_a": len(group_a),
        "sample_size_b": len(group_b),
    }


def compute_full_report(df: pd.DataFrame, variant_a: str, variant_b: str) -> dict:
    test_stats = run_chi_square_test(df)
    return {
        "variant_a": variant_a,
        "variant_b": variant_b,
        **test_stats,
        "total_participants": len(df),
    }
