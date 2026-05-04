from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "recommendations.db"
LOG_DIR = BASE_DIR / "logs"
REPORTS_DIR = BASE_DIR / "reports"

DATA_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

# Dataset sizes
NUM_USERS = 1000
NUM_PRODUCTS = 500
NUM_INTERACTIONS = 10000

# Model settings
TOP_N_RECOMMENDATIONS = 10
MIN_INTERACTIONS = 3
SIMILARITY_METRIC = "cosine"
SVD_COMPONENTS = 50

# A/B testing
AB_TEST_SPLIT = 0.5
MIN_SAMPLE_SIZE = 100
SIGNIFICANCE_LEVEL = 0.05

# Pipeline
DAILY_UPDATE_HOUR = 2  # 2 AM
BATCH_SIZE = 100

PRODUCT_CATEGORIES = [
    "Electronics", "Books", "Clothing", "Home & Garden",
    "Sports", "Toys", "Food & Grocery", "Health & Beauty",
    "Automotive", "Music",
]
