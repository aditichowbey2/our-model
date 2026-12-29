"""For your own dataset from another website. This program changes your two tables into the three files that the main program needs.

1. Put your two tables into the folder input, for example my_reviews.csv and my_products.csv.
2. Change the lines between the two rulers below: the names of your files and the names of your columns.
3. Start this program:   python tools/own_dataset.py
4. Write  DATASET = "My_Dataset"  into config.py and start the main program.

README.md, part 7, explains which columns are needed."""
from pathlib import Path

import pandas as pd

INPUT = Path(__file__).resolve().parent.parent / "input"
# ==================================================================== change only these lines
NAME = "My_Dataset"                       # begins with a capital letter, no spaces
REVIEW_FILE = "my_reviews.csv"            # one row = one review
PRODUCT_FILE = "my_products.csv"          # one row = one product

# left: do not change.   right: the name of the column in YOUR file.   None = your file does not have it
REVIEWS = {
    "user": "customer",
    "product": "product",
    "stars": "stars",
    "text": "comment",
    "date": "date",
    "helpful votes": None}
PRODUCTS = {
    "product": "product",
    "title": "name",
    "category": "group",
    "image link": "picture",
    "description": None}
# ==================================================================== do not change the lines below
CAN_BE_MISSING = ("helpful votes", "description")


def stop(text):
    raise SystemExit(f"STOP: {text}")


def read(file, columns):
    """Reads one of your tables and gives its columns the names on the left side."""
    if not (INPUT / file).is_file():
        stop(f"the file {file} is not in the folder input")
    table, result = pd.read_csv(INPUT / file, dtype=str), {}
    for name, yours in columns.items():
        if yours is None and name not in CAN_BE_MISSING:
            stop(f"our model needs the column '{name}'. It can not be None")
        if yours is not None and yours not in table:
            stop(f"{file} has no column '{yours}'. Its columns are: {', '.join(table.columns)}")
        result[name] = table[yours] if yours is not None else pd.Series(None, index=table.index, dtype=object)
    return pd.DataFrame(result)


def dates(column):
    """The dates in milliseconds. Dates like 2021-05-23 are possible, and also seconds or milliseconds since 1970."""
    numbers = pd.to_numeric(column, errors="coerce")
    if numbers.notna().all() and numbers.min() > 1e8:
        return (numbers if numbers.max() > 1e11 else numbers * 1000).astype("int64")
    found = pd.to_datetime(column, errors="coerce", utc=True, format="mixed")
    if found.isna().any():
        stop(f"these dates can not be read: {column[found.isna()].head(3).tolist()}. Please write them as year-month-day, for example 2021-05-23")
    return found.dt.tz_localize(None).astype("datetime64[ms]").astype("int64")


if not NAME[:1].isupper() or " " in NAME:
    stop("NAME must begin with a capital letter and must not have spaces")
INPUT.mkdir(exist_ok=True)
r, p = read(REVIEW_FILE, REVIEWS), read(PRODUCT_FILE, PRODUCTS)

before = len(r)
r = r.dropna(subset=["user", "product", "stars", "date"])
if len(r) < before:
    print(f"NOTE: {before - len(r):,} reviews without user, product, stars or date are left out")
stars = pd.to_numeric(r["stars"], errors="coerce")
if not len(r) or not stars.isin([1, 2, 3, 4, 5]).all():
    stop("the stars must be 1, 2, 3, 4 or 5. Please change your numbers first (README.md, part 7)")
if r["text"].isna().all():
    stop("the reviews have no text")
reviews = pd.DataFrame({"user_id": r["user"], "parent_asin": r["product"], "rating": stars.astype(float), "timestamp": dates(r["date"]), "text": r["text"].fillna(""),
                        "helpful_vote": pd.to_numeric(r["helpful votes"], errors="coerce").fillna(0).clip(lower=0).astype(int)})
reviews = reviews.sort_values("timestamp", kind="stable").drop_duplicates(["user_id", "parent_asin"], keep="last")

p = p.dropna(subset=["product"]).drop_duplicates("product")
links = p["image link"].fillna("").str.strip()
products = pd.DataFrame({"parent_asin": p["product"], "title": p["title"].fillna(""), "description": p["description"].fillna("")})
products["categories"] = [[x.strip()] if isinstance(x, str) and x.strip() else [] for x in p["category"]]
products["images"] = [[{"large": x, "variant": "MAIN"}] if x.startswith("http") else [] for x in links]
wanted = reviews.parent_asin.unique()
with_image = set(products.parent_asin[links.str.startswith("http")])
share = sum(x in with_image for x in wanted) / len(wanted)
if share < 0.8:
    stop(f"only {share:.0%} of the reviewed products have an image link that begins with http. The program needs at least 80%")
if not products.categories.map(len).any():
    stop("the products have no category")

reviews[["user_id", "parent_asin", "rating", "timestamp"]].to_csv(INPUT / f"{NAME}.csv", index=False)
reviews.to_json(INPUT / f"{NAME}.jsonl", orient="records", lines=True)
products.to_json(INPUT / f"meta_{NAME}.jsonl", orient="records", lines=True)
print(f"{len(reviews):,} reviews, {reviews.user_id.nunique():,} users, {len(wanted):,} products. Three files are saved in the folder input.\n"
      f"NEXT: write  DATASET = \"{NAME}\"  into config.py and start the main program.")
