"""For very large categories of Amazon Reviews 2023, for example Home and Kitchen or Electronics.

This program makes a smaller list of reviews: only the newest months, and at least 5 reviews per user and per product.
It saves the list in the folder input. The main program finds it there and uses only these reviews.

    python tools/smaller_dataset.py home                  at most 1,250,000 reviews
    python tools/smaller_dataset.py electronics 500000    at most 500,000 reviews

To use all reviews again, delete the list in the folder input."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "steps"))
from settings import DATASETS

WEBSITE = os.environ.get("MODEL_BASE_URL", "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023")
INPUT = ROOT / "input"
if len(sys.argv) < 2:
    raise SystemExit(__doc__)
CATEGORY = DATASETS.get(sys.argv[1].lower(), (sys.argv[1], ""))[0]
MOST = int(sys.argv[2].replace(",", "")) if len(sys.argv) > 2 else 1_250_000


def download(url, target, tries=10):
    """Downloads a file. After a problem, it continues where it stopped."""
    print(f"Downloading {url}", flush=True)
    for attempt in range(1, tries + 1):
        have = target.stat().st_size if target.exists() else 0
        try:
            with requests.get(url, headers={"Range": f"bytes={have}-"} if have else {}, stream=True, timeout=60) as answer:
                if answer.status_code == 404:
                    raise SystemExit(f"STOP: the website has no category with the name {CATEGORY}. Please check the name on https://amazon-reviews-2023.github.io/")
                if answer.status_code == 416:                       # nothing is missing
                    return
                answer.raise_for_status()
                more = have > 0 and answer.status_code == 206
                total = int(answer.headers.get("Content-Length", 0)) + (have if more else 0)
                with open(target, "ab" if more else "wb") as file:
                    for block in answer.iter_content(1 << 20):
                        file.write(block)
            if target.stat().st_size >= total:
                return
        except requests.RequestException as problem:
            print(f"   connection problem ({type(problem).__name__}), try {attempt} of {tries}", flush=True)
            time.sleep(min(30, 3 * attempt))
    raise SystemExit("STOP: the download did not work. Please check the internet and start the same command again. It continues where it stopped.")


INPUT.mkdir(exist_ok=True)
part = INPUT / f"{CATEGORY}_download.part"
download(f"{WEBSITE}/benchmark/5core/rating_only/{CATEGORY}.csv.gz", part)
r = pd.read_csv(part, compression="gzip", usecols=["user_id", "parent_asin", "rating", "timestamp"], dtype={"user_id": "category", "parent_asin": "category", "rating": "float32"})
r = r[r.rating.between(1, 5)].sort_values("timestamp", kind="stable").drop_duplicates(["user_id", "parent_asin"], keep="last").reset_index(drop=True)
print(f"All reviews: {len(r):,}", flush=True)
user, product = r.user_id.cat.codes.to_numpy(), r.parent_asin.cat.codes.to_numpy()
date = pd.to_datetime(r.timestamp, unit="ms")
month = (date.dt.year * 12 + date.dt.month - 1).to_numpy()


def reviews_from(first):
    """The reviews from this month on. Users and products with fewer than 5 reviews are removed, again and again, until nothing changes."""
    rows = np.flatnonzero(month >= first)
    while len(rows):
        enough = (np.bincount(user[rows])[user[rows]] >= 5) & (np.bincount(product[rows])[product[rows]] >= 5)
        if enough.all():
            break
        rows = rows[enough]
    return rows


low, high = int(month.min()), int(month.max()) + 1
rows = reviews_from(low)
if len(rows) > MOST:                                                # find the earliest month that gives few enough reviews
    while high - low > 1:
        middle = (low + high) // 2
        number = len(reviews_from(middle))
        print(f"   from {middle // 12}-{middle % 12 + 1:02d}: {number:,} reviews", flush=True)
        low, high = (middle, high) if number > MOST else (low, middle)
    rows = reviews_from(high)
if not len(rows):
    raise SystemExit("STOP: no reviews are left. Please use a larger number.")
small = r.iloc[rows]
small.to_csv(INPUT / f"{CATEGORY}.csv", index=False)
part.unlink()
name = next((short for short, (long, _) in DATASETS.items() if long == CATEGORY), CATEGORY)
print(f"{len(small):,} reviews, {small.user_id.nunique():,} users, {small.parent_asin.nunique():,} products, {date[rows].min():%b %Y} to {date[rows].max():%b %Y}\n"
      f"Saved: input/{CATEGORY}.csv\nNEXT: write  DATASET = \"{name}\"  into config.py and start the main program.")
