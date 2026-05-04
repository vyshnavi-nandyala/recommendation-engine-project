import sqlite3
import pandas as pd
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from database.schema import ALL_SCHEMAS
from utils.logger import get_logger
from utils.helpers import current_timestamp

logger = get_logger("database.db_manager")


class DatabaseManager:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._init_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            for schema in ALL_SCHEMAS:
                conn.execute(schema)
        logger.info("Database initialised at %s", self.db_path)

    # ------------------------------------------------------------------ users
    def insert_users(self, df: pd.DataFrame) -> int:
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO users (user_id, username, email, signup_date) VALUES (?,?,?,?)",
                df[["user_id", "username", "email", "signup_date"]].itertuples(index=False),
            )
            return conn.execute("SELECT changes()").fetchone()[0]

    def get_all_users(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql("SELECT * FROM users", conn)

    # --------------------------------------------------------------- products
    def insert_products(self, df: pd.DataFrame) -> int:
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO products (product_id, name, category, price) VALUES (?,?,?,?)",
                df[["product_id", "name", "category", "price"]].itertuples(index=False),
            )
            return conn.execute("SELECT changes()").fetchone()[0]

    def get_all_products(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql("SELECT * FROM products", conn)

    # ------------------------------------------------------------ interactions
    def insert_interactions(self, df: pd.DataFrame) -> int:
        with self._connect() as conn:
            conn.executemany(
                "INSERT INTO interactions (user_id, product_id, rating, timestamp) VALUES (?,?,?,?)",
                df[["user_id", "product_id", "rating", "timestamp"]].itertuples(index=False),
            )
            return conn.execute("SELECT changes()").fetchone()[0]

    def get_interactions(self, user_id: int | None = None) -> pd.DataFrame:
        with self._connect() as conn:
            if user_id:
                return pd.read_sql(
                    "SELECT * FROM interactions WHERE user_id=?", conn, params=(user_id,)
                )
            return pd.read_sql("SELECT * FROM interactions", conn)

    # ------------------------------------------------------- recommendations
    def upsert_recommendations(self, df: pd.DataFrame) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM recommendations WHERE generated_date=?", (current_timestamp()[:10],))
            conn.executemany(
                "INSERT INTO recommendations (user_id, product_id, score, rank, model_type, generated_date) "
                "VALUES (?,?,?,?,?,?)",
                df[["user_id", "product_id", "score", "rank", "model_type", "generated_date"]].itertuples(index=False),
            )
        logger.info("Upserted %d recommendations", len(df))

    def get_recommendations(self, user_id: int, top_n: int = 10) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql(
                "SELECT r.*, p.name, p.category, p.price "
                "FROM recommendations r JOIN products p USING(product_id) "
                "WHERE r.user_id=? ORDER BY r.rank LIMIT ?",
                conn, params=(user_id, top_n),
            )

    # ------------------------------------------------------------ a/b tests
    def insert_ab_test(self, user_id: int, variant_a: str, variant_b: str, group: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO a_b_tests (user_id, variant_a, variant_b, assigned_group, created_date) "
                "VALUES (?,?,?,?,?)",
                (user_id, variant_a, variant_b, group, current_timestamp()),
            )
            return cur.lastrowid

    def record_conversion(self, test_id: int) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE a_b_tests SET converted=1 WHERE test_id=?", (test_id,))

    def get_ab_test_results(self, variant_a: str, variant_b: str) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql(
                "SELECT * FROM a_b_tests WHERE variant_a=? AND variant_b=?",
                conn, params=(variant_a, variant_b),
            )

    def execute_query(self, query: str, params: tuple = ()) -> list[Any]:
        with self._connect() as conn:
            return [dict(row) for row in conn.execute(query, params).fetchall()]
