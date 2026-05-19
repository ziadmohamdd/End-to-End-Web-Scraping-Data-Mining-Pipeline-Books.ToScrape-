"""
=============================================================
run_pipeline.py
Master script — runs all 4 steps + visualizations in order.

Usage:
    python run_pipeline.py             # full run (scrapes live)
    python run_pipeline.py --skip-scrape  # reuse existing raw CSV
=============================================================
"""

import argparse, os, sys, time

def banner(text: str) -> None:
    line = "═" * 60
    print(f"\n{line}\n  {text}\n{line}")

parser = argparse.ArgumentParser()
parser.add_argument("--skip-scrape", action="store_true",
                    help="Skip Step 1 and use an existing raw CSV")
args = parser.parse_args()

# ── Step 1 ────────────────────────────────────────────────
if not args.skip_scrape:
    banner("STEP 1 — EXTRACT  (Web Scraping)")
    from step1_extract import scrape
    df_raw = scrape()
else:
    banner("STEP 1 — SKIPPED  (using existing raw CSV)")
    import pandas as pd
    df_raw = pd.read_csv("data/raw_books.csv")
    print(f"  Loaded {len(df_raw)} rows from data/raw_books.csv")

# ── Step 2 ────────────────────────────────────────────────
banner("STEP 2 — TRANSFORM  (Cleaning + Feature Engineering)")
from step2_transform import run as run_transform
cleaned, featured = run_transform()

# ── Step 3 ────────────────────────────────────────────────
banner("STEP 3 — LOAD  (CSV + SQLite)")
from step3_load import run as run_load
run_load()

# ── Step 4 ────────────────────────────────────────────────
banner("STEP 4 — MINE  (FPM + Clustering + Classification)")
from step4_mine import run as run_mine
run_mine()

# ── Visualizations ────────────────────────────────────────
banner("VISUALIZATIONS")
from visualizations import run as run_viz
run_viz()

# ── Done ──────────────────────────────────────────────────
banner("✔  PIPELINE COMPLETE")
print("""
  Output files:
    data/raw_books.csv                      ← raw scraped data
    data/cleaned_books.csv                  ← after cleaning
    data/features_books.csv                 ← after feature engineering
    data/books_store.db                     ← SQLite database
    data/genre_label_map.csv                ← genre label encoding
    data/snapshot_raw.csv                   ← raw snapshot (first 20 rows)

  Mining results  (data/mining_results/):
    association_rules.csv                   ← top 20 rules
    cluster_summary.csv                     ← cluster stats
    clustered_books.csv                     ← data + cluster labels
    classification_report.txt / .csv        ← RF metrics

  Plots  (data/mining_results/):
    plot_before_after_cleaning.png
    plot_before_after_transformation.png
    plot_association_rules.png
    plot_clustering_pca.png
    plot_elbow.png
    plot_confusion_matrix.png
    plot_feature_importance.png
    plot_dashboard.png
""")
