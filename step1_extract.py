"""
=============================================================
STEP 1 — EXTRACT
Web scraper using requests + BeautifulSoup
Target: books.toscrape.com  (a legal scraping sandbox)
=============================================================
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import sqlite3
import os

# ── Config ──────────────────────────────────────────────────
BASE_URL   = "https://books.toscrape.com/catalogue/"
START_URL  = "https://books.toscrape.com/catalogue/page-1.html"
MAX_PAGES  = 20          # ~1 000 books across 50 pages; cap for demo
RAW_CSV    = "data/raw_books.csv"
HEADERS    = {"User-Agent": "Mozilla/5.0 (research-scraper/1.0)"}

RATING_MAP = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}

os.makedirs("data", exist_ok=True)


# ── Helper ───────────────────────────────────────────────────
def parse_page(url: str) -> list[dict]:
    """Scrape all book cards on a single catalogue page."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
    except requests.RequestException as e:
        print(f"  [WARN] Could not fetch {url}: {e}")
        return []

    soup  = BeautifulSoup(resp.text, "html.parser")
    books = []

    for article in soup.select("article.product_pod"):
        # ── title ──────────────────────────────────────────
        h3   = article.select_one("h3 a")
        title = h3["title"] if h3 else None

        # ── price ──────────────────────────────────────────
        price_tag = article.select_one("p.price_color")
        price_raw = price_tag.text.strip() if price_tag else None

        # ── rating ─────────────────────────────────────────
        star_tag = article.select_one("p.star-rating")
        rating_word = star_tag["class"][1] if star_tag else None
        rating_num  = RATING_MAP.get(rating_word)

        # ── availability ───────────────────────────────────
        avail_tag = article.select_one("p.availability")
        availability = avail_tag.text.strip() if avail_tag else None

        # ── detail-page link → genre ───────────────────────
        detail_href = h3["href"] if h3 else None
        detail_url  = BASE_URL + detail_href.replace("../", "") if detail_href else None

        # ── fetch genre from detail page ───────────────────
        genre = scrape_genre(detail_url) if detail_url else None

        books.append({
            "title"       : title,
            "price_raw"   : price_raw,
            "rating_word" : rating_word,
            "rating"      : rating_num,
            "availability": availability,
            "genre"       : genre,
            "detail_url"  : detail_url,
        })

    return books


def scrape_genre(url: str) -> str | None:
    """Pull genre (breadcrumb) from a book's detail page."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        soup  = BeautifulSoup(resp.text, "html.parser")
        crumbs = soup.select("ul.breadcrumb li")
        # breadcrumb: Home > Books > <Genre> > <Title>
        if len(crumbs) >= 3:
            return crumbs[2].text.strip()
    except Exception:
        pass
    return None


def next_page_url(soup: BeautifulSoup) -> str | None:
    """Return absolute URL of the next catalogue page, or None."""
    btn = soup.select_one("li.next a")
    if btn:
        return BASE_URL + btn["href"]
    return None


# ── Main scrape loop ──────────────────────────────────────────
def scrape(max_pages: int = MAX_PAGES) -> pd.DataFrame:
    url    = START_URL
    all_books: list[dict] = []
    page   = 1

    while url and page <= max_pages:
        print(f"  Scraping page {page:>2}: {url}")
        books = parse_page(url)
        all_books.extend(books)

        # find next page URL
        try:
            resp = requests.get(url, headers=HEADERS, timeout=10)
            soup = BeautifulSoup(resp.text, "html.parser")
            url  = next_page_url(soup)
        except Exception:
            break

        page += 1
        time.sleep(random.uniform(0.3, 0.8))   # polite delay

    df = pd.DataFrame(all_books)
    df.to_csv(RAW_CSV, index=False)
    print(f"\n✔  Raw data saved → {RAW_CSV}  ({len(df)} records)")
    return df


# ── Entry point ───────────────────────────────────────────────
if __name__ == "__main__":
    df_raw = scrape()
    print(df_raw.head(10).to_string())
