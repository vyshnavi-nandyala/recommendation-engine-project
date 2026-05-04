# AI-Powered Recommendation Engine

A production-ready recommendation engine using collaborative filtering and content-based models, with A/B testing, a data pipeline, and performance visualization.

## Project Structure

```
recommendation-engine-project/
├── data/                          # Generated CSVs and SQLite database
├── logs/                          # Runtime logs (auto-created)
├── reports/                       # Charts and JSON reports (auto-created)
├── models/
│   ├── collaborative_filtering.py # SVD-based collaborative filtering
│   └── content_based.py           # TF-IDF content-based model
├── pipeline/
│   ├── data_ingestion.py          # Load and validate data
│   ├── model_training.py          # Train all models
│   ├── recommendation_generator.py# Generate and persist recommendations
│   └── daily_update.py            # Scheduled daily refresh
├── database/
│   ├── schema.py                  # SQL CREATE TABLE statements
│   └── db_manager.py              # CRUD operations (SQLite)
├── ab_testing/
│   ├── ab_test_manager.py         # Assign users, simulate conversions
│   └── metrics.py                 # Chi-square test, conversion rate, lift
├── visualization/
│   ├── dashboard.py               # Matplotlib charts
│   └── reports.py                 # JSON performance reports
├── utils/
│   ├── logger.py                  # Logging (console + file)
│   └── helpers.py                 # timer, retry, chunk_list decorators
├── tests/
│   ├── test_models.py             # Unit tests for ML models
│   └── test_pipeline.py           # Unit tests for pipeline and A/B testing
├── config.py                      # All configuration constants
├── data_generator.py              # Synthetic data generation
├── main.py                        # Full pipeline entry point
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Full Pipeline

```bash
python main.py                  # uses existing data or generates on first run
python main.py --regenerate     # force-regenerate the synthetic dataset
```

**What it does:**
1. Generates 1,000 users · 500 products · ~10,000 interactions (first run)
2. Ingests data into SQLite and validates schema
3. Trains collaborative filtering (SVD) and content-based (TF-IDF) models
4. Generates top-10 recommendations for the first 200 users
5. Runs an A/B test comparing both algorithms
6. Saves charts to `reports/` and JSON metrics to `reports/`

## Run Tests

```bash
pytest -v
```

## Run the Daily Update (Scheduler)

```bash
python -m pipeline.daily_update          # schedules at 02:00 UTC
python -m pipeline.daily_update --now    # runs immediately
```

## Database Schema

| Table | Key Columns |
|---|---|
| `users` | user_id, username, email, signup_date |
| `products` | product_id, name, category, price |
| `interactions` | user_id, product_id, rating, timestamp |
| `recommendations` | user_id, product_id, score, rank, model_type, generated_date |
| `a_b_tests` | test_id, user_id, variant_a, variant_b, assigned_group, converted, winner |

## Models

### Collaborative Filtering (SVD)
- Builds a user × product rating matrix
- Applies Truncated SVD (configurable components via `config.SVD_COMPONENTS`)
- Recommends products based on latent factor dot products
- Excludes already-rated products

### Content-Based (TF-IDF)
- Builds TF-IDF vectors from product name + category
- Computes cosine similarity between products
- Aggregates scores across a user's interaction history, weighted by rating

## A/B Testing

Tests run by splitting users 50/50 (configurable via `config.AB_TEST_SPLIT`) between two algorithm variants. Statistical significance is evaluated via chi-square test (α = 0.05).

**Report fields:** conversion_rate_a/b, relative_lift, p_value, winner, sample sizes.

## Configuration

Edit `config.py` to change:

| Setting | Default | Description |
|---|---|---|
| `NUM_USERS` | 1000 | Synthetic users |
| `NUM_PRODUCTS` | 500 | Synthetic products |
| `NUM_INTERACTIONS` | 10000 | Synthetic interactions |
| `TOP_N_RECOMMENDATIONS` | 10 | Recommendations per user |
| `SVD_COMPONENTS` | 50 | Latent factors for CF model |
| `AB_TEST_SPLIT` | 0.5 | Fraction assigned to group A |
| `SIGNIFICANCE_LEVEL` | 0.05 | Chi-square α threshold |
| `DAILY_UPDATE_HOUR` | 2 | Hour (UTC) for daily refresh |
