"""
=============================================================
STEP 4 — MINE
Frequent-pattern mining, clustering, and classification.
Input : data/features_books.csv
Output: data/mining_results/  (CSVs + plots)
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings, os

from mlxtend.frequent_patterns  import apriori, association_rules
from mlxtend.preprocessing      import TransactionEncoder
from sklearn.cluster             import KMeans
from sklearn.decomposition       import PCA
from sklearn.ensemble            import RandomForestClassifier
from sklearn.model_selection     import train_test_split
from sklearn.metrics             import (classification_report,
                                         confusion_matrix,
                                         ConfusionMatrixDisplay)
from sklearn.preprocessing       import LabelEncoder, MinMaxScaler

warnings.filterwarnings("ignore")
os.makedirs("data/mining_results", exist_ok=True)

FEATURES_CSV = "data/features_books.csv"
OUT          = "data/mining_results/"

# ── Colour palette ─────────────────────────────────────────
PALETTE = ["#2D6A4F", "#40916C", "#74C69D", "#B7E4C7",
           "#1B4332", "#52B788", "#95D5B2", "#D8F3DC"]
sns.set_theme(style="whitegrid", palette=PALETTE)
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 150})


# ══════════════════════════════════════════════════════════════
# 4-A  FREQUENT PATTERN MINING
# ══════════════════════════════════════════════════════════════
def frequent_pattern_mining(df: pd.DataFrame) -> pd.DataFrame:
    print("\n── [4-A] Frequent Pattern Mining ──────────────────")

    # Build item basket: each book = {genre_cat, price_bin, rating_cat, in_stock_cat}
    df = df.copy()
    df["in_stock_cat"] = df["in_stock"].map({1: "In_Stock", 0: "Out_Stock"})

    basket = df[["genre", "price_bin", "rating_cat", "in_stock_cat"]].copy()
    basket.columns = ["Genre", "Price", "Rating", "Stock"]

    # One-hot encode each column with its value as column name
    dummies = pd.get_dummies(basket, prefix="", prefix_sep="")

    # Apriori
    freq_items = apriori(dummies, min_support=0.05, use_colnames=True)
    rules = association_rules(freq_items, metric="lift", min_threshold=1.0)
    rules.sort_values("lift", ascending=False, inplace=True)

    top20 = rules.head(20)[["antecedents","consequents",
                              "support","confidence","lift"]].copy()
    top20["antecedents"]  = top20["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    top20["consequents"]  = top20["consequents"].apply(lambda x: ", ".join(sorted(x)))
    top20.to_csv(OUT + "association_rules.csv", index=False)

    print(f"  Frequent itemsets : {len(freq_items)}")
    print(f"  Association rules : {len(rules)}")
    print(f"  Top-5 rules by lift:")
    print(top20.head(5).to_string(index=False))

    # ── Bar chart: top 15 rules by lift ──────────────────
    fig, ax = plt.subplots(figsize=(11, 6))
    top15 = top20.head(15).copy()
    labels = top15["antecedents"] + "  →  " + top15["consequents"]
    bars = ax.barh(labels[::-1], top15["lift"][::-1],
                   color=PALETTE[0], edgecolor="white", linewidth=0.5)
    ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=8, color="#333")
    ax.set_xlabel("Lift", fontsize=11)
    ax.set_title("Top 15 Association Rules by Lift", fontsize=13, fontweight="bold", pad=12)
    ax.axvline(1, color="#cc0000", linestyle="--", linewidth=1, label="Lift = 1 (baseline)")
    ax.legend(fontsize=9)
    sns.despine(left=True)
    plt.tight_layout()
    plt.savefig(OUT + "plot_association_rules.png", bbox_inches="tight")
    plt.close()
    print(f"  ✔  Plot saved → {OUT}plot_association_rules.png")
    return rules


# ══════════════════════════════════════════════════════════════
# 4-B  CLUSTERING
# ══════════════════════════════════════════════════════════════
def clustering(df: pd.DataFrame) -> pd.DataFrame:
    print("\n── [4-B] Clustering (K-Means) ──────────────────────")

    feature_cols = ["price_scaled", "rating", "in_stock", "genre_enc"]
    X = df[feature_cols].fillna(0).values

    # ── Elbow method to choose k ──────────────────────────
    inertias = []
    K_range  = range(2, 10)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(K_range), inertias, marker="o", color=PALETTE[0], linewidth=2)
    ax.set_xlabel("Number of clusters k")
    ax.set_ylabel("Inertia")
    ax.set_title("Elbow Method – Choosing k", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT + "plot_elbow.png", bbox_inches="tight")
    plt.close()

    # ── Fit final model (k = 4 is a sensible default) ────
    K = 4
    km = KMeans(n_clusters=K, random_state=42, n_init=10)
    df = df.copy()
    df["cluster"] = km.fit_predict(X)

    # ── PCA 2-D scatter ───────────────────────────────────
    pca = PCA(n_components=2, random_state=42)
    X2d = pca.fit_transform(X)
    var = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(9, 7))
    cluster_colors = ["#2D6A4F","#E76F51","#457B9D","#E9C46A"]
    for c in range(K):
        mask = df["cluster"] == c
        ax.scatter(X2d[mask, 0], X2d[mask, 1],
                   c=cluster_colors[c], label=f"Cluster {c}",
                   alpha=0.7, edgecolors="white", linewidth=0.4, s=50)
    ax.set_xlabel(f"PC1 ({var[0]:.1f}% variance)", fontsize=10)
    ax.set_ylabel(f"PC2 ({var[1]:.1f}% variance)", fontsize=10)
    ax.set_title("K-Means Clustering — PCA 2-D Projection", fontsize=13,
                 fontweight="bold", pad=12)
    ax.legend(title="Cluster", framealpha=0.9, fontsize=9)
    sns.despine()
    plt.tight_layout()
    plt.savefig(OUT + "plot_clustering_pca.png", bbox_inches="tight")
    plt.close()
    print(f"  ✔  PCA plot saved → {OUT}plot_clustering_pca.png")

    # ── Cluster summary ───────────────────────────────────
    summary = (df.groupby("cluster")
                 .agg(n_books    = ("title",        "count"),
                      avg_price  = ("price",        "mean"),
                      avg_rating = ("rating",       "mean"),
                      pct_stock  = ("in_stock",     "mean"),
                      top_genre  = ("genre",        lambda x: x.value_counts().index[0]))
                 .round(2))
    summary.to_csv(OUT + "cluster_summary.csv")
    print(summary.to_string())
    df.to_csv(OUT + "clustered_books.csv", index=False)
    return df


# ══════════════════════════════════════════════════════════════
# 4-C  CLASSIFICATION
# ══════════════════════════════════════════════════════════════
def classification(df: pd.DataFrame) -> None:
    print("\n── [4-C] Classification (Random Forest) ────────────")

    feature_cols = ["price_scaled", "rating", "in_stock", "genre_enc"]
    X = df[feature_cols].fillna(0)
    y = df["price_bin"].fillna("Mid")          # predict price category

    # Encode target
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.25, random_state=42, stratify=y_enc
    )

    clf = RandomForestClassifier(n_estimators=200, random_state=42,
                                  class_weight="balanced")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    # ── Text report ───────────────────────────────────────
    report = classification_report(
        y_test, y_pred,
        target_names=le.classes_,
        output_dict=False
    )
    print(report)
    with open(OUT + "classification_report.txt", "w") as f:
        f.write(report)

    report_dict = classification_report(
        y_test, y_pred, target_names=le.classes_, output_dict=True
    )
    pd.DataFrame(report_dict).T.to_csv(OUT + "classification_report.csv")

    # ── Confusion matrix ──────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=le.classes_)
    disp.plot(ax=ax, colorbar=False,
              cmap=sns.color_palette("YlGn", as_cmap=True))
    ax.set_title("Confusion Matrix — Price Category Classifier",
                 fontsize=12, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(OUT + "plot_confusion_matrix.png", bbox_inches="tight")
    plt.close()
    print(f"  ✔  Confusion matrix → {OUT}plot_confusion_matrix.png")

    # ── Feature importances ───────────────────────────────
    fi = pd.Series(clf.feature_importances_, index=feature_cols).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    fi.plot.barh(ax=ax, color=PALETTE[0], edgecolor="white")
    ax.set_title("Feature Importances", fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(OUT + "plot_feature_importance.png", bbox_inches="tight")
    plt.close()

    # ── Accuracy summary ──────────────────────────────────
    acc = report_dict["accuracy"]
    print(f"\n  Overall accuracy : {acc*100:.1f}%")


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════
def run() -> None:
    df = pd.read_csv(FEATURES_CSV)
    rules  = frequent_pattern_mining(df)
    df_cl  = clustering(df)
    classification(df_cl)
    print("\n✔  All mining results saved → data/mining_results/")


if __name__ == "__main__":
    run()
