"""
=============================================================
STEP 2 — TRANSFORM
Clean raw scraped data and engineer features for mining.
Input : data/raw_books.csv
Output: data/cleaned_books.csv  +  data/features_books.csv
=============================================================
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import os, re, warnings

warnings.filterwarnings("ignore")
os.makedirs("data", exist_ok=True)

RAW_CSV      = "data/raw_books.csv"
CLEANED_CSV  = "data/cleaned_books.csv"
FEATURES_CSV = "data/features_books.csv"


# ══════════════════════════════════════════════════════════════
# 2-A  CLEANING
# ══════════════════════════════════════════════════════════════
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning rules and return a cleaned DataFrame."""
    df = df.copy()

    print("── [2-A] Cleaning ─────────────────────────────────")
    print(f"  Shape before : {df.shape}")

    # 1. Drop exact duplicates
    before = len(df)
    df.drop_duplicates(subset=["title"], inplace=True)
    print(f"  Duplicates removed : {before - len(df)}")

    # 2. Parse numeric price  (e.g. "£12.99" → 12.99)
    df["price"] = (
        df["price_raw"]
        .astype(str)
        .str.replace(r"[£€$,\s]", "", regex=True)
        .pipe(pd.to_numeric, errors="coerce")
    )

    # 3. Standardise availability text
    df["in_stock"] = (
        df["availability"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda x: 1 if "in stock" in x else 0)
    )

    # 4. Clean title – strip extra whitespace, title-case
    df["title"] = df["title"].astype(str).str.strip().str.title()

    # 5. Normalise genre – strip, title-case, fill missing
    df["genre"] = (
        df["genre"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace("None", np.nan)
        .replace("Nan", np.nan)
    )
    genre_mode = df["genre"].mode(dropna=True)
    df["genre"].fillna(genre_mode[0] if len(genre_mode) else "Unknown", inplace=True)

    # 6. Fill missing rating with median
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["rating"].fillna(df["rating"].median(), inplace=True)
    df["rating"] = df["rating"].astype(int)

    # 7. Drop rows where price is still NaN after parsing
    before = len(df)
    df.dropna(subset=["price"], inplace=True)
    print(f"  Rows dropped (unparseable price): {before - len(df)}")

    # 8. Drop helper / raw columns
    df.drop(columns=["price_raw", "availability", "detail_url",
                      "rating_word"], inplace=True, errors="ignore")

    # 9. Reset index
    df.reset_index(drop=True, inplace=True)
    print(f"  Shape after  : {df.shape}")
    return df


# ══════════════════════════════════════════════════════════════
# 2-B  TRANSFORMATION  (feature engineering for mining)
# ══════════════════════════════════════════════════════════════
def transform(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer features from cleaned data for ML / data mining."""
    df = df.copy()
    print("\n── [2-B] Transformation ───────────────────────────")

    # 1. Encode genre as integer label
    le = LabelEncoder()
    df["genre_enc"] = le.fit_transform(df["genre"].astype(str))
    # Save mapping
    genre_map = pd.DataFrame({
        "genre"    : le.classes_,
        "genre_enc": range(len(le.classes_))
    })
    genre_map.to_csv("data/genre_label_map.csv", index=False)
    print(f"  Genre labels : {len(le.classes_)} unique genres encoded")

    # 2. Scale price to [0, 1]
    scaler = MinMaxScaler()
    df["price_scaled"] = scaler.fit_transform(df[["price"]])

    # 3. Derived: price category bin  (Low / Mid / High)
    df["price_bin"] = pd.cut(
        df["price"],
        bins=[0, 15, 35, 999],
        labels=["Low", "Mid", "High"]
    ).astype(str)

    # 4. Derived: rating category  (Low ≤2 / Mid 3 / High ≥4)
    df["rating_cat"] = pd.cut(
        df["rating"],
        bins=[0, 2, 3, 5],
        labels=["Low", "Mid", "High"],
        include_lowest=True
    ).astype(str)

    # 5. Feature matrix (numeric only) for clustering / classification
    numeric_cols = ["price_scaled", "rating", "in_stock", "genre_enc"]
    print(f"  Numeric feature columns: {numeric_cols}")
    print(f"  Final shape : {df.shape}")
    return df


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════
def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(RAW_CSV)

    # --- Snapshot before cleaning (for reporting)
    raw.head(20).to_csv("data/snapshot_raw.csv", index=False)

    cleaned  = clean(raw)
    featured = transform(cleaned)

    cleaned.to_csv(CLEANED_CSV, index=False)
    featured.to_csv(FEATURES_CSV, index=False)

    print(f"\n✔  Cleaned  → {CLEANED_CSV}")
    print(f"✔  Features → {FEATURES_CSV}")
    return cleaned, featured


if __name__ == "__main__":
    cleaned, featured = run()
    print("\n── Cleaned sample (5 rows) ──")
    print(cleaned.head(5).to_string())
    print("\n── Features sample (5 rows) ──")
    print(featured[["title","price","price_scaled","price_bin",
                     "rating","rating_cat","genre","genre_enc","in_stock"]].head(5).to_string())
