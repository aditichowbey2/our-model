"""STEP 1: the reviews.

Downloads the reviews of one category from the website Amazon Reviews 2023, cleans the texts, keeps users and products with at least
5 reviews (5-core), and splits the reviews of every user by time: the newest one is the test, 2/3 of the rest are training, 1/3 validation.

Result: reviews_clean.parquet, split.parquet, products.parquet, users.parquet, categories.parquet"""
import gzip
import html
import json
import os
import re
import time
from pathlib import Path

from common import *

requests = need("requests")
try:
    import orjson
    read_json = orjson.loads
except ImportError:
    read_json = json.loads

K_CORE = 5                                                          # every user and every product has at least 5 reviews
LIKE_FROM = 3                                                       # rating >= 3 is "like", rating < 3 is "dislike"

BASE_URL = os.environ.get("MODEL_BASE_URL", "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023")
FILES = {"ratings": f"benchmark/5core/rating_only/{CATEGORY}.csv.gz",
         "reviews": f"raw/review_categories/{CATEGORY}.jsonl.gz",
         "meta": f"raw/meta_categories/meta_{CATEGORY}.jsonl.gz"}
say(f"Dataset: {LABEL}")

# ---------------------------------------------------------------- The download function
def get_file(rel_path, tries=10):
    """Return the local path of a dataset file. Download it only if it is not attached."""
    name = Path(rel_path).name

    # 1. Is the file already in an input folder?
    for start in INPUTS:
        for wanted in (name, name[:-3]):                 # with and without ".gz"
            found = [p for p in start.rglob(wanted) if p.is_file()] if start.exists() else []
            if found:
                say(f"Using the file {found[0]}")
                return found[0]

    # 2. Was it already downloaded?
    target, part = TMP_DIR / name, TMP_DIR / (name + ".part")
    if target.exists():
        return target

    # 3. Download it. "part" is the unfinished file.
    url = f"{BASE_URL}/{rel_path}"
    say(f"Downloading {url}")
    failed_in_a_row = 0
    while True:
        have = already = part.stat().st_size if part.exists() else 0
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}      # ask only for the missing part
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code == 416:                 # nothing is missing: the file is complete
                    break
                r.raise_for_status()
                resume = have > 0 and r.status_code == 206
                have = have if resume else 0
                total = have + int(r.headers.get("Content-Length", 0))
                next_print = have + 500e6
                with open(part, "ab" if resume else "wb") as f:
                    for block in r.iter_content(chunk_size=1 << 20):
                        f.write(block)
                        have += len(block)
                        if have >= next_print:
                            say(f"   {have / 1e9:.2f} of {total / 1e9:.2f} GB")
                            next_print += 500e6
            if total and have < total:
                raise IOError(f"stopped at {have:,} of {total:,} bytes")
            break
        except (requests.RequestException, IOError) as e:
            now = part.stat().st_size if part.exists() else 0
            failed_in_a_row = 0 if now > already else failed_in_a_row + 1      # progress was made: count from zero
            no_internet = "resol" in str(e).lower() and failed_in_a_row >= 2
            if no_internet or failed_in_a_row == tries:
                raise RuntimeError(
                    ("NO INTERNET. In an online notebook, the internet must be switched on in its settings. "
                     if no_internet else f"Could not download {url}. ") +
                    f"You can also download the file by hand and put it into the folder {INPUTS[0]}. Last error: {e}") from None
            say(f"   connection problem ({type(e).__name__}) at {now / 1e9:.2f} GB; continuing")
            time.sleep(min(30, 3 * failed_in_a_row + 1))
    part.rename(target)
    say(f"Saved {name}: {target.stat().st_size / 1e9:.2f} GB")
    return target


def open_binary(path):
    return gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb")

# ---------------------------------------------------------------- The 5-core list
ratings = pd.read_csv(
    get_file(FILES["ratings"]),
    usecols=["user_id", "parent_asin", "rating", "timestamp"],
    dtype={"user_id": "category", "parent_asin": "category", "rating": "float32", "timestamp": "int64"},
)
LOG["website_5core"] = dict(users=int(ratings.user_id.nunique()), products=int(ratings.parent_asin.nunique()),
                            ratings=len(ratings))
say(f"Website 5-core list: {LOG['website_5core']}")
show(ratings.head().astype({"user_id": str, "parent_asin": str}))

# ---------------------------------------------------------------- Remove repeated ratings
n_before = len(ratings)
ratings = ratings[ratings.rating.between(1, 5)]

pairs = pd.DataFrame({"u": ratings.user_id.cat.codes.to_numpy(),
                      "p": ratings.parent_asin.cat.codes.to_numpy(),
                      "t": ratings.timestamp.to_numpy()})
is_older_copy = pairs.sort_values(["u", "p", "t"], kind="stable").duplicated(["u", "p"], keep="last").sort_index()
ratings = ratings[~is_older_copy.to_numpy()].reset_index(drop=True)

LOG["repeated_or_invalid_removed"] = n_before - len(ratings)
say(f"Repeated or invalid ratings removed: {LOG['repeated_or_invalid_removed']:,}")

# ---------------------------------------------------------------- At least 5 reviews per user and per product
u = ratings.user_id.cat.codes.to_numpy()
p = ratings.parent_asin.cat.codes.to_numpy()


def k_core(rows, k=K_CORE):
    """Remove users and products with fewer than k reviews, again and again, until nothing changes."""
    while len(rows):
        n_u, n_p = np.bincount(u[rows]), np.bincount(p[rows])
        ok = (n_u[u[rows]] >= k) & (n_p[p[rows]] >= k)
        if ok.all():
            break
        rows = rows[ok]
    return rows


rows = k_core(np.arange(len(ratings)))                              # needed again, because repeated ratings were removed
if len(rows) == 0:
    raise SystemExit("STOP: no reviews are left. This category is too small. Please use another one.")

data = ratings.iloc[rows].copy()
data["user_id"] = data.user_id.astype(str)
data["parent_asin"] = data.parent_asin.astype(str)
data = data.reset_index(drop=True)

LOG["rule"] = dict(k_core=K_CORE)
say(f"All months are used: {len(data):,} ratings, "
    f"{data.user_id.nunique():,} users, {data.parent_asin.nunique():,} products")
del ratings, pairs, is_older_copy, u, p, rows

# ---------------------------------------------------------------- Review text and helpful votes
TAG = re.compile(r"</?[a-zA-Z][^>]{0,200}>")                              # <br />, <b>, </b> ...
VIDEO = re.compile(r"\[\[VIDEOID:[^\]]*\]\]", re.I)                       # [[VIDEOID:...]]
PRODUCT_LINK = re.compile(r"\[\[ASIN:\w+\s*([^\]]*)\]\]", re.I)          # [[ASIN:B000... Product name]] -> Product name
SPACES = re.compile(r"\s+")


def clean(text):
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)                  # &amp; -> &
    text = VIDEO.sub(" ", text)
    text = PRODUCT_LINK.sub(r"\1", text)
    text = TAG.sub(" ", text)
    return SPACES.sub(" ", text).strip()


for example in ["Great bottle!<br /><br />Easy to clean &amp; light.", "[[VIDEOID:abc123]] My baby loves it.",
                "Better than [[ASIN:B000123456 the old cup]].", "Good for weight <5 lbs. I <3 it"]:
    print(f"before: {example}\nafter : {clean(example)}\n")

# ---------------------------------------------------------------- Prepare the search
n = len(data)
row_of = {key: i for i, key in enumerate(data.user_id + "|" + data.parent_asin)}
assert len(row_of) == n, "a (user, product) pair appears twice"
wanted_users = set(x.encode() for x in data.user_id.unique())
kept_time = data.timestamp.to_numpy()

title, text, asin = [""] * n, [""] * n, [""] * n
votes = np.zeros(n, dtype="int64")
found = np.zeros(n, dtype=bool)
copies = np.zeros(n, dtype="int32")
oldest = np.full(n, np.iinfo("int64").max)
newest = np.zeros(n, dtype="int64")
rating_differs = had_code = lines = bad_lines = 0

# ---------------------------------------------------------------- Read the full review file
KEY = b'"user_id": "'
path = get_file(FILES["reviews"])
say("Reading the full review file")

with open_binary(path) as f:
    for line in f:
        lines += 1
        if lines % 5_000_000 == 0:
            say(f"   {lines:,} lines read, {int(found.sum()):,} of {n:,} reviews found")

        # 1. Skip other users
        a = line.find(KEY)
        if a >= 0:
            a += len(KEY)
            if line[a:line.find(b'"', a)] not in wanted_users:
                continue

        # 2. JSON text -> dictionary
        try:
            r = read_json(line)
        except ValueError:
            bad_lines += 1
            continue

        # 3. Row number of this (user, product) pair
        i = row_of.get(f"{r.get('user_id')}|{r.get('parent_asin')}")
        if i is None:
            continue

        # 4. The time must be the same
        t = int(r.get("timestamp", r.get("sort_timestamp", 0)))
        copies[i] += 1
        oldest[i], newest[i] = min(oldest[i], t), max(newest[i], t)
        if t != kept_time[i] or found[i]:
            continue

        # 5. Store the review
        found[i] = True
        raw_text = r.get("text") or ""
        text[i], title[i] = clean(raw_text), clean(r.get("title"))
        had_code += bool(TAG.search(raw_text) or VIDEO.search(raw_text) or PRODUCT_LINK.search(raw_text))
        asin[i] = r.get("asin") or r.get("parent_asin")
        votes[i] = max(0, int(r.get("helpful_vote", r.get("helpful_votes", 0)) or 0))
        rating_differs += float(r.get("rating", 0)) != float(data.rating.iat[i])

say(f"Finished: {lines:,} lines, {int(found.sum()):,} of {n:,} reviews found")
if found.mean() < 0.99:
    raise RuntimeError(f"Only {found.mean():.1%} of the selected reviews were found in the review file. "
                       "The file may be incomplete. Please start again.")

# ---------------------------------------------------------------- Add the text to the table
data["asin"], data["title"], data["text"] = asin, title, text
data["helpful_vote"] = votes
data["has_text"] = data.text.str.len() > 0

several = found & (copies > 1)
LOG["review_file"] = dict(
    lines=lines, unreadable_lines=bad_lines, not_found=int((~found).sum()), rating_differs=int(rating_differs),
    pairs_with_several_reviews=int(several.sum()),
    kept_review_is_newest=float((kept_time[several] == newest[several]).mean()) if several.any() else None,
    kept_review_is_oldest=float((kept_time[several] == oldest[several]).mean()) if several.any() else None,
    share_with_html_or_video_code=had_code / max(1, int(found.sum())),
)

if (~found).any():                      # remove reviews without a match and apply the 5-core again
    data = data[found].reset_index(drop=True)
    u, p = pd.factorize(data.user_id)[0], pd.factorize(data.parent_asin)[0]
    data = data.iloc[k_core(np.arange(len(data)))].reset_index(drop=True)

del row_of, wanted_users, title, text, asin, votes, copies, oldest, newest
if path.parent == TMP_DIR:
    path.unlink()

say(f"Reviews ready: {len(data):,}")
for key, value in LOG["review_file"].items():
    print(f"   {key}: {value}")
show(data[["rating", "title", "text", "helpful_vote"]].head())

# ---------------------------------------------------------------- Product details
def as_text(x):
    if isinstance(x, (list, tuple)):
        x = " ".join(str(i) for i in x if i)
    return clean(x)


def image_list(x):
    keys = ("thumb", "large", "variant", "hi_res")
    if isinstance(x, dict):                                # one dictionary of lists -> a list of dictionaries
        size = max((len(x.get(k) or []) for k in keys), default=0)
        x = [{k: (x.get(k) or [None] * size)[j] for k in keys} for j in range(size)]
    return [{k: d.get(k) for k in keys} for d in (x or [])
            if isinstance(d, dict) and (d.get("large") or d.get("hi_res") or d.get("thumb"))]


wanted = set(data.parent_asin.unique())
info = {}
path = get_file(FILES["meta"])
say("Reading the product file")
with open_binary(path) as f:
    for line in f:
        try:
            r = read_json(line)
        except ValueError:
            continue
        a = r.get("parent_asin")
        if a in wanted and a not in info:
            images = image_list(r.get("images"))
            cats = [clean(c) for c in (r.get("categories") or []) if clean(c)]
            main = clean(r.get("main_category"))
            full = cats if cats else ([main] if main else [])        # no path: use the main category
            info[a] = dict(title=as_text(r.get("title")), features=as_text(r.get("features")),
                           description=as_text(r.get("description")), main_category=main,
                           category_path=" > ".join(full), category_name=full[-1] if full else "",
                           images=repr(images), n_images=len(images))
if path.parent == TMP_DIR:
    path.unlink()
say(f"Details found for {len(info):,} of {len(wanted):,} products")

# ---------------------------------------------------------------- Make the product table
products = pd.DataFrame({"parent_asin": sorted(wanted)})
products["has_meta"] = products.parent_asin.isin(info)
for column, empty in [("title", ""), ("features", ""), ("description", ""), ("main_category", ""),
                      ("category_path", ""), ("category_name", ""), ("images", "[]"), ("n_images", 0)]:
    products[column] = [info.get(a, {}).get(column, empty) for a in products.parent_asin]

products["product_text"] = (products.title + ". " + products.features + " " + products.description).map(
    lambda s: SPACES.sub(" ", s).strip(" ."))
products["has_text"] = products.product_text.str.len() > 0
products["has_image"] = products.n_images > 0
products["has_category"] = products.category_path.str.len() > 0

say(f"Products: {len(products):,}; with details {products.has_meta.mean():.1%}, "
    f"with image {products.has_image.mean():.1%}, with category {products.has_category.mean():.1%}")
show(products[["parent_asin", "title", "category_name", "n_images"]].head())

# ---------------------------------------------------------------- Fixed row numbers
users = pd.DataFrame({"user_id": sorted(data.user_id.unique())})
users["user_idx"] = np.arange(len(users))
products["item_idx"] = np.arange(len(products))

categories = (products[products.has_category].groupby("category_path")
              .agg(category_name=("category_name", "first"), n_products=("item_idx", "size")).reset_index()
              .sort_values("category_path").reset_index(drop=True))
categories["category_idx"] = np.arange(len(categories))
products["category_idx"] = (products.category_path.map(categories.set_index("category_path").category_idx)
                            .fillna(-1).astype(int))

data["user_idx"] = data.user_id.map(users.set_index("user_id").user_idx).astype("int32")
data["item_idx"] = data.parent_asin.map(products.set_index("parent_asin").item_idx).astype("int32")

say(f"{len(users):,} users, {len(products):,} products, {len(categories):,} categories")
show(categories.sort_values("n_products", ascending=False).head(10)[["category_name", "n_products", "category_path"]])

# ---------------------------------------------------------------- Split by time
data = data.sort_values(["user_idx", "timestamp", "item_idx"], kind="stable").reset_index(drop=True)
count = data.groupby("user_idx").item_idx.transform("size").to_numpy()
position = data.groupby("user_idx").cumcount().to_numpy()
n_train = np.rint(2 * (count - 1) / 3).astype(int)

data["part"] = np.where(position == count - 1, "test", np.where(position < n_train, "train", "val"))
data["polarity"] = np.where(data.rating >= LIKE_FROM, "like", "dislike")
data["review_idx"] = np.arange(len(data))
data["date"] = pd.to_datetime(data.timestamp, unit="ms")

print(data.part.value_counts().to_string())
example = data.user_idx[count == 7].iloc[0] if (count == 7).any() else 0
show(data[data.user_idx == example][["user_idx", "item_idx", "rating", "polarity", "date", "part"]])

# ---------------------------------------------------------------- Automatic checks
sizes = data.groupby("user_idx").size()                        # number of reviews per user
t_min = data.pivot_table(index="user_idx", columns="part", values="timestamp", aggfunc="min")
t_max = data.pivot_table(index="user_idx", columns="part", values="timestamp", aggfunc="max")
tests_per_user = data[data.part == "test"].groupby("user_idx").size().reindex(users.user_idx).fillna(0)

checks = {
    "every user has at least 5 reviews": sizes.min() >= K_CORE,
    "every product has at least 5 reviews": data.groupby("item_idx").size().min() >= K_CORE,
    "one review per user and product": not data.duplicated(["user_idx", "item_idx"]).any(),
    "every user has exactly one test review": (tests_per_user == 1).all(),
    "every user has training and validation reviews": all(
        data[data.part == x].user_idx.nunique() == len(users) for x in ("train", "val")),
    "training is never newer than validation": (t_max.train <= t_min.val).all(),
    "validation is never newer than test": (t_max.val <= t_min.test).all(),
    "ratings are between 1 and 5": data.rating.between(1, 5).all(),
    "row numbers have no gaps": (data.user_idx.nunique() == len(users) == data.user_idx.max() + 1
                                 and data.item_idx.nunique() == len(products) == data.item_idx.max() + 1),
    "no missing values": not data.isna().any().any() and not products.isna().any().any(),
}
if print_checks(checks):
    raise SystemExit("STOP: the reviews are not correct. Please look at the failed checks above.")

# ---------------------------------------------------------------- Statistics and figure
train = data[data.part == "train"]
test = data[data.part == "test"]

seen = np.zeros(len(products), dtype=bool)                     # products that appear in training
seen[train.item_idx.unique()] = True

# Average rating of each user in each category, from training reviews only
c = train.assign(category_idx=products.category_idx.to_numpy()[train.item_idx])
c = c[c.category_idx >= 0].groupby(["user_idx", "category_idx"]).rating.mean()
users_with_disliked_category = c[c < LIKE_FROM].index.get_level_values(0).nunique()
users_with_disliked_product = train[train.polarity == "dislike"].user_idx.nunique()

stats = pd.DataFrame([
    ("Users", f"{len(users):,}"),
    ("Products", f"{len(products):,}"),
    ("Categories", f"{len(categories):,}"),
    ("Ratings", f"{len(data):,}"),
    ("Density (%)", f"{100 * len(data) / len(users) / len(products):.4f}"),
    ("Ratings per user (mean / median)", f"{sizes.mean():.2f} / {sizes.median():.0f}"),
    ("First and last review", f"{data.date.min():%b %Y} to {data.date.max():%b %Y}"),
    ("Training / validation / test ratings", " / ".join(f"{(data.part == x).sum():,}" for x in ("train", "val", "test"))),
    ("Mean rating", f"{data.rating.mean():.2f}"),
    ("Disliked ratings, below 3 stars (%)", f"{100 * (data.polarity == 'dislike').mean():.1f}"),
    ("Users with a disliked product in training (%)", f"{100 * users_with_disliked_product / len(users):.1f}"),
    ("Users with a disliked category in training (%)", f"{100 * users_with_disliked_category / len(users):.1f}"),
    ("Reviews with text (%)", f"{100 * data.has_text.mean():.1f}"),
    ("Reviews with a helpful vote (%)", f"{100 * (data.helpful_vote > 0).mean():.1f}"),
    ("Products with an image (%)", f"{100 * products.has_image.mean():.1f}"),
    ("Products per category (median)", f"{categories.n_products.median():.0f}"),
    ("Test products not seen in training (%)", f"{100 * (~seen[test.item_idx]).mean():.1f}"),
], columns=["Statistic", LABEL])
LOG["statistics"] = dict(zip(stats.Statistic, stats[LABEL]))
show(stats)

# ---------------------------------------------------------------- Figure
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))

# Chart 1: star ratings
share = data.rating.round().astype(int).value_counts(normalize=True).reindex(range(1, 6), fill_value=0) * 100
bars = ax[0].bar(share.index, share, color=BLUE, width=0.7)
ax[0].bar_label(bars, fmt="%.1f%%", padding=2, fontsize=9)
ax[0].set(title="Star ratings", xlabel="Stars", ylabel="Share of ratings (%)")

# Chart 2: reviews per user
names = ["5", "6", "7", "8", "9", "10–19", "20–49", "50+"]
edges = [5, 6, 7, 8, 9, 10, 20, 50, max(51, sizes.max() + 1)]
per_user = pd.cut(sizes, edges, right=False, labels=names).value_counts(normalize=True).reindex(names) * 100
ax[1].bar(names, per_user, color=BLUE, width=0.7)
ax[1].set(title="Reviews per user", xlabel="Number of reviews", ylabel="Share of users (%)")

# Chart 3: reviews per year
per_year = data.date.dt.year.value_counts().sort_index() / 1000
ax[2].bar(per_year.index.astype(str), per_year, color=BLUE, width=0.7)
ax[2].set(title="Reviews per year", xlabel="Year", ylabel="Reviews (thousands)")
ax[2].tick_params(axis="x", rotation=90 if len(per_year) > 8 else 0)

for a in ax:
    a.grid(axis="y", color=GREY, linewidth=0.6)
    a.set_axisbelow(True)
fig.suptitle(f"{LABEL}: {len(data):,} ratings", fontsize=12, color=INK)
fig.tight_layout()
save_figure(fig, "fig_data")

# ---------------------------------------------------------------- Save the files
review_columns = ["review_idx", "user_idx", "item_idx", "user_id", "parent_asin", "asin", "rating", "polarity",
                  "title", "text", "has_text", "helpful_vote", "timestamp", "date", "part"]
data[review_columns].to_parquet(OUT_DIR / "reviews_clean.parquet", index=False)

data[["review_idx", "user_idx", "item_idx", "rating", "timestamp", "part"]].to_parquet(
    OUT_DIR / "split.parquet", index=False)

product_columns = ["item_idx", "parent_asin", "title", "product_text", "main_category", "category_idx", "category_name",
                   "category_path", "images", "n_images", "has_meta", "has_text", "has_image", "has_category"]
products[product_columns].to_parquet(OUT_DIR / "products.parquet", index=False)

users[["user_idx", "user_id"]].to_parquet(OUT_DIR / "users.parquet", index=False)
categories[["category_idx", "category_name", "category_path", "n_products"]].to_parquet(
    OUT_DIR / "categories.parquet", index=False)
say("Tables saved")

# ---------------------------------------------------------------- Save the small result package
stats.to_csv(REPORT / "table_dataset.csv", index=False)
finish("reviews", category=CATEGORY, like_from=LIKE_FROM,
       rows={"reviews": len(data), "users": len(users), "products": len(products), "categories": len(categories)})
