"""
generate_synthetic_data.py
Produces a realistic mock dataset identical in schema to what
step1_extract.py would return from books.toscrape.com.
Run this when the live site is unreachable (e.g. in a sandboxed env).
"""
import pandas as pd
import numpy as np
import os, random, re

random.seed(42)
np.random.seed(42)
os.makedirs("data", exist_ok=True)

GENRES = [
    "Mystery","Historical Fiction","Science Fiction","Fantasy","Romance",
    "Horror","Young Adult","Childrens","Biography","Travel","Business",
    "Self Help","Poetry","Thriller","Classics","Music","Sport","Art",
    "Humor","Food And Drink","Philosophy","Psychology","Parenting",
    "Crime","Sequential Art","Nonfiction","Science","Health"
]

RATING_WORDS = ["One","Two","Three","Four","Five"]
RATING_MAP   = {"One":1,"Two":2,"Three":3,"Four":4,"Five":5}

TITLE_PARTS_A = [
    "The","A","Dark","Last","Lost","Silent","Hidden","Broken","Golden","Blue",
    "Red","Night","Day","First","Long","Secret","Wild","Strange","Old","New",
    "Little","Big","Burning","Hollow","Frozen","Bright","Ancient","Glass"
]
TITLE_PARTS_B = [
    "Road","City","House","Garden","River","Mountain","Sky","Dream","Shadow",
    "Light","Door","Window","Mirror","Garden","Storm","Forest","Ocean","Desert",
    "Path","Echo","Voice","Heart","Soul","Mind","Ghost","King","Queen","Son",
    "Tower","Bridge","Clock","World","Land","Island","Gate","Fire","Star"
]
TITLE_PARTS_C = [
    "of Destiny","of Lies","of Truth","at Midnight","in Winter","at Dawn",
    "of the Ages","Between Worlds","of Forgotten Times","of Shadows",
    "and Stars","and the Sea","Under Glass","in the Dark","Beyond the Veil",
    "of the North","of Lost Souls","and Other Stories","in Bloom","at War"
]

FIRST_NAMES = [
    "James","Emma","Oliver","Charlotte","Liam","Amelia","Noah","Ava",
    "William","Isabella","Benjamin","Mia","Lucas","Sofia","Henry","Luna",
    "Alexander","Chloe","Mason","Ella","Ethan","Lily","Daniel","Scarlett",
    "Michael","Victoria","Matthew","Aurora","Sebastian","Grace"
]
LAST_NAMES = [
    "Smith","Johnson","Williams","Brown","Jones","Garcia","Miller","Davis",
    "Rodriguez","Martinez","Hernandez","Lopez","Wilson","Anderson","Taylor",
    "Thomas","Moore","Jackson","Martin","Lee","Perez","Thompson","White",
    "Harris","Sanchez","Clark","Ramirez","Lewis","Robinson","Walker"
]

def random_title():
    t = random.choice(TITLE_PARTS_A) + " " + random.choice(TITLE_PARTS_B)
    if random.random() > 0.4:
        t += " " + random.choice(TITLE_PARTS_C)
    return t

def random_author():
    return random.choice(FIRST_NAMES) + " " + random.choice(LAST_NAMES)

N = 800  # realistic size (~800 books across 40 pages)

records = []
used_titles = set()

for i in range(N):
    # unique title
    for _ in range(20):
        title = random_title()
        if title not in used_titles:
            used_titles.add(title)
            break

    genre       = random.choice(GENRES)
    rating_word = random.choices(RATING_WORDS, weights=[5,10,25,35,25])[0]
    rating_num  = RATING_MAP[rating_word]

    # price: bimodal — cheap paperbacks and mid-range hardcovers
    if random.random() < 0.45:
        price = round(random.uniform(1.0, 15.0), 2)
    elif random.random() < 0.75:
        price = round(random.uniform(15.0, 35.0), 2)
    else:
        price = round(random.uniform(35.0, 60.0), 2)

    # introduce realistic raw-data messiness
    price_raw = f"£{price}"
    if random.random() < 0.03:
        price_raw = "N/A"           # a handful of missing prices
    if random.random() < 0.02:
        price_raw = f"Â£{price}"    # encoding artefact (common with BeautifulSoup)

    avail_raw = random.choices(
        ["In stock", "In stock ", " In stock", "In Stock",
         "Out of stock", "Out Of Stock"],
        weights=[55, 10, 5, 10, 15, 5]
    )[0]

    # inject ~4 % duplicates
    if random.random() < 0.04 and records:
        dup = random.choice(records).copy()
        records.append(dup)
        continue

    # inject ~3 % missing genre
    genre_raw = None if random.random() < 0.03 else genre

    records.append({
        "title"       : title,
        "price_raw"   : price_raw,
        "rating_word" : rating_word,
        "rating"      : rating_num,
        "availability": avail_raw,
        "genre"       : genre_raw,
        "detail_url"  : f"https://books.toscrape.com/catalogue/{title.lower().replace(' ','-')[:40]}_{i+1}/index.html",
    })

df = pd.DataFrame(records)

# inject a few fully-blank rows to simulate scraping glitches
blank_idx = random.sample(range(len(df)), 5)
for idx in blank_idx:
    df.loc[idx, ["price_raw","availability","genre"]] = [None, None, None]

df.to_csv("data/raw_books.csv", index=False)
print(f"✔  Synthetic raw dataset saved → data/raw_books.csv  ({len(df)} records)")
print(df.head(10).to_string())
