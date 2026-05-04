CREATE_USERS = """
CREATE TABLE IF NOT EXISTS users (
    user_id     INTEGER PRIMARY KEY,
    username    TEXT NOT NULL UNIQUE,
    email       TEXT NOT NULL UNIQUE,
    signup_date TEXT NOT NULL
);
"""

CREATE_PRODUCTS = """
CREATE TABLE IF NOT EXISTS products (
    product_id  INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    category    TEXT NOT NULL,
    price       REAL NOT NULL
);
"""

CREATE_INTERACTIONS = """
CREATE TABLE IF NOT EXISTS interactions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL,
    product_id  INTEGER NOT NULL,
    rating      REAL NOT NULL CHECK(rating BETWEEN 1 AND 5),
    timestamp   TEXT NOT NULL,
    FOREIGN KEY (user_id)    REFERENCES users(user_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);
"""

CREATE_RECOMMENDATIONS = """
CREATE TABLE IF NOT EXISTS recommendations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         INTEGER NOT NULL,
    product_id      INTEGER NOT NULL,
    score           REAL NOT NULL,
    rank            INTEGER NOT NULL,
    model_type      TEXT NOT NULL,
    generated_date  TEXT NOT NULL,
    FOREIGN KEY (user_id)    REFERENCES users(user_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);
"""

CREATE_AB_TESTS = """
CREATE TABLE IF NOT EXISTS a_b_tests (
    test_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         INTEGER NOT NULL,
    variant_a       TEXT NOT NULL,
    variant_b       TEXT NOT NULL,
    assigned_group  TEXT NOT NULL CHECK(assigned_group IN ('A', 'B')),
    converted       INTEGER DEFAULT 0,
    conversion_rate REAL DEFAULT 0.0,
    winner          TEXT,
    created_date    TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);
"""

ALL_SCHEMAS = [CREATE_USERS, CREATE_PRODUCTS, CREATE_INTERACTIONS, CREATE_RECOMMENDATIONS, CREATE_AB_TESTS]
