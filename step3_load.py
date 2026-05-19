"""
=============================================================
STEP 3 — LOAD
Persist cleaned + featured data to CSV and SQLite.
Input : data/cleaned_books.csv, data/features_books.csv
Output: data/books_store.db  (SQLite with 2 tables)
=============================================================
"""

import pandas as pd
import sqlite3
import os

os.makedirs("data", exist_ok=True)

CLEANED_CSV  = "data/cleaned_books.csv"
FEATURES_CSV = "data/features_books.csv"
DB_PATH      = "data/books_store.db"


def load_to_sqlite(cleaned: pd.DataFrame,
                   featured: pd.DataFrame,
                   db_path: str = DB_PATH) -> None:
    """Write both DataFrames as tables in an SQLite database."""
    conn = sqlite3.connect(db_path)

    # ── Table 1: cleaned_books ────────────────────────────
    cleaned.to_sql("cleaned_books", conn, if_exists="replace", index=False)
    print(f"  ✔  Table 'cleaned_books'  → {len(cleaned)} rows")

    # ── Table 2: books_features ───────────────────────────
    featured.to_sql("books_features", conn, if_exists="replace", index=False)
    print(f"  ✔  Table 'books_features' → {len(featured)} rows")

    # ── Verify with a quick query ─────────────────────────
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = cursor.fetchall()
    print(f"\n  Tables in {db_path}: {[t[0] for t in tables]}")

    cursor.execute("SELECT COUNT(*) FROM cleaned_books")
    print(f"  Row count (cleaned_books) : {cursor.fetchone()[0]}")

    conn.close()
    print(f"\n✔  SQLite database saved → {db_path}")


def load_to_csv(cleaned: pd.DataFrame,
                featured: pd.DataFrame) -> None:
    """(Re)save CSVs — idempotent convenience function."""
    cleaned.to_csv(CLEANED_CSV, index=False)
    featured.to_csv(FEATURES_CSV, index=False)
    print(f"✔  CSV: {CLEANED_CSV}")
    print(f"✔  CSV: {FEATURES_CSV}")


def query_example(db_path: str = DB_PATH) -> None:
    """Sample SQL queries to confirm the data is accessible."""
    conn = sqlite3.connect(db_path)
    print("\n── Sample SQL query: top 5 cheapest books ─────────")
    q1 = pd.read_sql(
        "SELECT title, genre, price, rating FROM cleaned_books "
        "ORDER BY price ASC LIMIT 5", conn
    )
    print(q1.to_string(index=False))

    print("\n── Sample SQL query: books per genre (top 10) ─────")
    q2 = pd.read_sql(
        "SELECT genre, COUNT(*) AS n_books, ROUND(AVG(price),2) AS avg_price "
        "FROM cleaned_books GROUP BY genre ORDER BY n_books DESC LIMIT 10", conn
    )
    print(q2.to_string(index=False))
    conn.close()


def run() -> None:
    print("── [3] Loading ─────────────────────────────────────")
    cleaned  = pd.read_csv(CLEANED_CSV)
    featured = pd.read_csv(FEATURES_CSV)

    load_to_csv(cleaned, featured)
    load_to_sqlite(cleaned, featured)
    query_example()


if __name__ == "__main__":
    run()
