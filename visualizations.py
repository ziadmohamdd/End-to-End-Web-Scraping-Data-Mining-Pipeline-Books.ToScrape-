"""
=============================================================
VISUALIZATIONS
Generate all required hard-copy figures:
  1. Before vs After Cleaning comparison
  2. Before vs After Transformation comparison
  3. PCA clustering scatter  (also in step4_mine.py)
  4. Top rules by lift bar chart  (also in step4_mine.py)
  5. Confusion matrix  (also in step4_mine.py)
  6. Dashboard-style summary
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
import warnings, os, textwrap

warnings.filterwarnings("ignore")
os.makedirs("data/mining_results", exist_ok=True)

# ── Paths ──────────────────────────────────────────────────
RAW_CSV    = "data/snapshot_raw.csv"
CLEAN_CSV  = "data/cleaned_books.csv"
FEAT_CSV   = "data/features_books.csv"
RULES_CSV  = "data/mining_results/association_rules.csv"
CLUST_CSV  = "data/mining_results/clustered_books.csv"
CLF_CSV    = "data/mining_results/classification_report.csv"
OUT        = "data/mining_results/"

# ── Theme ──────────────────────────────────────────────────
BG      = "#F8F9FA"
DARK    = "#1C2B2D"
ACCENT  = "#2D6A4F"
ACCENT2 = "#E76F51"
ACCENT3 = "#457B9D"
LIGHT   = "#B7E4C7"
GREY    = "#6C757D"
PALETTE = [ACCENT, ACCENT2, ACCENT3, "#E9C46A", LIGHT, "#264653"]

plt.rcParams.update({
    "font.family"       : "DejaVu Sans",
    "axes.facecolor"    : BG,
    "figure.facecolor"  : BG,
    "axes.edgecolor"    : "#DEE2E6",
    "axes.labelcolor"   : DARK,
    "xtick.color"       : GREY,
    "ytick.color"       : GREY,
    "grid.color"        : "#E9ECEF",
    "figure.dpi"        : 150,
})


# ══════════════════════════════════════════════════════════════
# FIG 1 — Before vs After Cleaning
# ══════════════════════════════════════════════════════════════
def plot_before_after_cleaning():
    raw   = pd.read_csv(RAW_CSV)
    clean = pd.read_csv(CLEAN_CSV)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Before vs After Cleaning", fontsize=16,
                 fontweight="bold", color=DARK, y=1.01)

    # Panel 1: missing value heatmap comparison
    ax = axes[0]
    miss_raw   = raw.isnull().mean() * 100
    miss_clean = clean.isnull().mean() * 100
    shared_cols = miss_raw.index.intersection(miss_clean.index)[:8]
    x = np.arange(len(shared_cols))
    w = 0.35
    ax.bar(x - w/2, miss_raw[shared_cols],   width=w, color=ACCENT2,
           label="Raw",     edgecolor="white", linewidth=0.5)
    ax.bar(x + w/2, miss_clean[shared_cols], width=w, color=ACCENT,
           label="Cleaned", edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_"," ") for c in shared_cols],
                       rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("% Missing")
    ax.set_title("Missing Values (%)", fontweight="bold", fontsize=11)
    ax.legend(fontsize=9)
    sns.despine(ax=ax)

    # Panel 2: record count
    ax = axes[1]
    counts = [len(raw), len(clean)]
    bars = ax.bar(["Raw", "Cleaned"], counts,
                  color=[ACCENT2, ACCENT], edgecolor="white", width=0.4)
    for bar, v in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(v), ha="center", va="bottom", fontweight="bold", fontsize=12)
    ax.set_ylabel("Row Count")
    ax.set_title("Record Count", fontweight="bold", fontsize=11)
    ax.set_ylim(0, max(counts) * 1.15)
    sns.despine(ax=ax)

    # Panel 3: price distribution before / after
    ax = axes[2]
    raw_price   = pd.to_numeric(
        raw["price_raw"].astype(str).str.replace(r"[^0-9.]","",regex=True),
        errors="coerce"
    ).dropna()
    clean_price = pd.to_numeric(clean["price"], errors="coerce").dropna()
    ax.hist(raw_price,   bins=25, alpha=0.6, color=ACCENT2, label="Raw",     edgecolor="white")
    ax.hist(clean_price, bins=25, alpha=0.6, color=ACCENT,  label="Cleaned", edgecolor="white")
    ax.set_xlabel("Price (£)")
    ax.set_ylabel("Frequency")
    ax.set_title("Price Distribution", fontweight="bold", fontsize=11)
    ax.legend(fontsize=9)
    sns.despine(ax=ax)

    plt.tight_layout()
    plt.savefig(OUT + "plot_before_after_cleaning.png", bbox_inches="tight",
                facecolor=BG)
    plt.close()
    print(f"  ✔  Before/after cleaning → {OUT}plot_before_after_cleaning.png")


# ══════════════════════════════════════════════════════════════
# FIG 2 — Before vs After Transformation
# ══════════════════════════════════════════════════════════════
def plot_before_after_transformation():
    clean = pd.read_csv(CLEAN_CSV)
    feat  = pd.read_csv(FEAT_CSV)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Before vs After Transformation", fontsize=16,
                 fontweight="bold", color=DARK, y=1.01)

    # Panel 1: raw price vs scaled price
    ax = axes[0]
    ax.hist(clean["price"],           bins=25, alpha=0.7,
            color=ACCENT2, label="Raw price (£)",  edgecolor="white")
    ax2 = ax.twinx()
    ax2.hist(feat["price_scaled"],    bins=25, alpha=0.5,
             color=ACCENT,  label="Scaled [0-1]",  edgecolor="white")
    ax.set_xlabel("Value")
    ax.set_ylabel("Frequency (raw)", color=ACCENT2)
    ax2.set_ylabel("Frequency (scaled)", color=ACCENT)
    ax.set_title("Price: Raw vs Scaled", fontweight="bold", fontsize=11)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8)

    # Panel 2: genre encoding bar
    ax = axes[1]
    top_genres = clean["genre"].value_counts().head(10)
    bars = ax.barh(top_genres.index[::-1], top_genres.values[::-1],
                   color=PALETTE, edgecolor="white")
    ax.set_xlabel("Count")
    ax.set_title("Genre Encoding (top 10)", fontweight="bold", fontsize=11)
    for bar, v in zip(bars, top_genres.values[::-1]):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                str(v), va="center", fontsize=8)
    sns.despine(ax=ax)

    # Panel 3: price_bin distribution (derived feature)
    ax = axes[2]
    bin_counts = feat["price_bin"].value_counts().reindex(["Low","Mid","High"])
    bars = ax.bar(bin_counts.index, bin_counts.values,
                  color=[ACCENT, ACCENT3, ACCENT2], edgecolor="white", width=0.5)
    for bar, v in zip(bars, bin_counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                str(v), ha="center", va="bottom", fontweight="bold", fontsize=11)
    ax.set_xlabel("Price Category")
    ax.set_ylabel("Count")
    ax.set_title("Derived Feature: Price Bin", fontweight="bold", fontsize=11)
    sns.despine(ax=ax)

    plt.tight_layout()
    plt.savefig(OUT + "plot_before_after_transformation.png", bbox_inches="tight",
                facecolor=BG)
    plt.close()
    print(f"  ✔  Before/after transformation → {OUT}plot_before_after_transformation.png")


# ══════════════════════════════════════════════════════════════
# FIG 3 — Dashboard Summary
# ══════════════════════════════════════════════════════════════
def plot_dashboard():
    clean = pd.read_csv(CLEAN_CSV)
    feat  = pd.read_csv(FEAT_CSV)

    # Load optional mining outputs if they exist
    rules_exist  = os.path.exists(RULES_CSV)
    clust_exist  = os.path.exists(CLUST_CSV)
    clf_exists   = os.path.exists(CLF_CSV)

    fig = plt.figure(figsize=(18, 11), facecolor=DARK)
    gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.45,
                             left=0.07, right=0.97, top=0.90, bottom=0.08)

    # ── Title banner ──────────────────────────────────────
    fig.text(0.5, 0.95, "📚  Books.ToScrape — Pipeline Dashboard",
             ha="center", va="center", fontsize=20, fontweight="bold",
             color="white")
    fig.text(0.5, 0.91, "Web Scraping · ETL · Frequent Pattern Mining · Clustering · Classification",
             ha="center", fontsize=11, color=LIGHT)

    # ── KPI cards (row 0, cols 0-3) ───────────────────────
    kpi_data = [
        ("Total Books",   f"{len(clean):,}",       ACCENT),
        ("Genres",        str(clean['genre'].nunique()), ACCENT2),
        ("Avg Price",     f"£{clean['price'].mean():.2f}", ACCENT3),
        ("Avg Rating",    f"{clean['rating'].mean():.1f} ★", "#E9C46A"),
    ]
    for col, (label, val, color) in enumerate(kpi_data):
        ax = fig.add_subplot(gs[0, col])
        ax.set_facecolor(color)
        ax.text(0.5, 0.62, val,   ha="center", va="center",
                fontsize=24, fontweight="bold", color="white",
                transform=ax.transAxes)
        ax.text(0.5, 0.22, label, ha="center", va="center",
                fontsize=11, color="white", alpha=0.9,
                transform=ax.transAxes)
        ax.axis("off")

    # ── Genre distribution (row 1, col 0-1) ───────────────
    ax1 = fig.add_subplot(gs[1, 0:2])
    ax1.set_facecolor("#253030")
    top_g = clean["genre"].value_counts().head(10)
    bars = ax1.barh(top_g.index[::-1], top_g.values[::-1],
                    color=PALETTE, edgecolor="#1C2B2D")
    ax1.set_title("Top 10 Genres", color="white", fontweight="bold", fontsize=12)
    ax1.tick_params(colors="white")
    ax1.set_xlabel("Books", color=LIGHT)
    for spine in ax1.spines.values(): spine.set_visible(False)

    # ── Rating distribution (row 1, col 2) ────────────────
    ax2 = fig.add_subplot(gs[1, 2])
    ax2.set_facecolor("#253030")
    rating_counts = clean["rating"].value_counts().sort_index()
    ax2.bar(rating_counts.index, rating_counts.values,
            color=[ACCENT2 if r <= 2 else (ACCENT3 if r == 3 else ACCENT)
                   for r in rating_counts.index],
            edgecolor="#1C2B2D")
    ax2.set_title("Rating Distribution", color="white", fontweight="bold", fontsize=12)
    ax2.set_xlabel("Stars", color=LIGHT)
    ax2.set_ylabel("Count", color=LIGHT)
    ax2.tick_params(colors="white")
    for spine in ax2.spines.values(): spine.set_visible(False)

    # ── Price bin pie (row 1, col 3) ──────────────────────
    ax3 = fig.add_subplot(gs[1, 3])
    ax3.set_facecolor("#253030")
    bin_c = feat["price_bin"].value_counts().reindex(["Low","Mid","High"]).fillna(0)
    wedges, texts, autotexts = ax3.pie(
        bin_c.values,
        labels=bin_c.index,
        autopct="%1.0f%%",
        colors=[ACCENT, ACCENT3, ACCENT2],
        startangle=140,
        wedgeprops={"edgecolor":"#1C2B2D"}
    )
    for t in texts + autotexts:
        t.set_color("white")
        t.set_fontsize(10)
    ax3.set_title("Price Segments", color="white", fontweight="bold", fontsize=12)

    # ── Cluster summary (row 2, col 0-1) ──────────────────
    ax4 = fig.add_subplot(gs[2, 0:2])
    ax4.set_facecolor("#253030")
    if clust_exist:
        df_c = pd.read_csv(CLUST_CSV)
        cluster_sizes = df_c["cluster"].value_counts().sort_index()
        ax4.bar([f"C{i}" for i in cluster_sizes.index],
                cluster_sizes.values,
                color=["#2D6A4F","#E76F51","#457B9D","#E9C46A"],
                edgecolor="#1C2B2D")
        ax4.set_title("Cluster Sizes (K-Means, k=4)", color="white",
                      fontweight="bold", fontsize=12)
    else:
        ax4.text(0.5,0.5,"Run step4_mine.py first",ha="center",
                 color=LIGHT, fontsize=12, transform=ax4.transAxes)
        ax4.set_title("Cluster Sizes", color="white", fontweight="bold", fontsize=12)
    ax4.tick_params(colors="white")
    ax4.set_ylabel("Books", color=LIGHT)
    for spine in ax4.spines.values(): spine.set_visible(False)

    # ── Top rules (row 2, col 2-3) ────────────────────────
    ax5 = fig.add_subplot(gs[2, 2:4])
    ax5.set_facecolor("#253030")
    if rules_exist:
        rules = pd.read_csv(RULES_CSV).head(8)
        labels = (rules["antecedents"] + "→" + rules["consequents"]).str[:40]
        ax5.barh(labels[::-1], rules["lift"][::-1],
                 color=ACCENT, edgecolor="#1C2B2D")
        ax5.set_title("Top 8 Rules by Lift", color="white",
                      fontweight="bold", fontsize=12)
        ax5.axvline(1, color=ACCENT2, linestyle="--", linewidth=1)
    else:
        ax5.text(0.5,0.5,"Run step4_mine.py first",ha="center",
                 color=LIGHT, fontsize=12, transform=ax5.transAxes)
        ax5.set_title("Association Rules", color="white", fontweight="bold", fontsize=12)
    ax5.tick_params(colors="white")
    ax5.set_xlabel("Lift", color=LIGHT)
    for spine in ax5.spines.values(): spine.set_visible(False)

    plt.savefig(OUT + "plot_dashboard.png", bbox_inches="tight",
                facecolor=DARK, dpi=150)
    plt.close()
    print(f"  ✔  Dashboard → {OUT}plot_dashboard.png")


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════
def run():
    print("── Generating all visualizations ──────────────────")
    plot_before_after_cleaning()
    plot_before_after_transformation()
    plot_dashboard()
    print("\n✔  All plots saved to data/mining_results/")


if __name__ == "__main__":
    run()
