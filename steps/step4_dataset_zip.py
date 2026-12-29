"""STEP 4: the dataset package. It has the same data for every model.

A comparison is only fair if every model uses the same reviews, the same split, the same image and text vectors and the same measurement.
This step puts all of it into one zip file. The files also have the format of the toolbox MMRec.

Result: data_package_<dataset>.zip"""
import importlib.util
import shutil
import zipfile

from common import *

PACKAGE = OUT_DIR / "package"
PACKAGE.mkdir(parents=True, exist_ok=True)

split = pd.read_parquet(find_input("split.parquet"))
products = pd.read_parquet(find_input("products.parquet")).sort_values("item_idx").reset_index(drop=True)
image = np.load(find_input("product_image_features.npy"))
text = np.load(find_input("product_text_features.npy"))
U, P = int(split.user_idx.max()) + 1, len(products)
say(f"{U:,} users, {P:,} products, {len(split):,} reviews | image vectors {image.shape} | text vectors {text.shape}")

# ---------------------------------------------------------------- Reviews, vectors and product names
reviews = split[["user_idx", "item_idx", "rating", "timestamp", "part"]].sort_values(["user_idx", "timestamp", "item_idx"], kind="stable").reset_index(drop=True)
reviews["part"] = reviews.part.astype(str)
reviews.to_parquet(PACKAGE / "reviews.parquet", index=False)
np.save(PACKAGE / "image_feat.npy", image.astype(np.float16))
np.save(PACKAGE / "text_feat.npy", text.astype(np.float16))
labels = {"train": 0, "val": 1, "test": 2}                          # the numbers of the toolbox MMRec
pd.DataFrame(dict(userID=reviews.user_idx, itemID=reviews.item_idx, rating=reviews.rating, timestamp=reviews.timestamp,
                  x_label=reviews.part.map(labels))).to_csv(PACKAGE / f"{DATASET}.inter", sep="\t", index=False)
products[["item_idx", "parent_asin", "title", "category_name"]].to_csv(PACKAGE / "products.csv", index=False)
numbers = reviews.part.value_counts().to_dict()
say(f"Reviews: {numbers}")
show(reviews.head(8))

# ---------------------------------------------------------------- The counting program and one control number
(PACKAGE / "score_top20.py").write_text('''"""Counts the results of top-20 lists.

    python score_top20.py my_lists.npy

my_lists.npy: a table with one row per user (user 0, 1, 2, ...) and 20 product numbers per row, the best product first."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def score(lists, folder=Path(__file__).parent):
    reviews = pd.read_parquet(Path(folder) / "reviews.parquet")
    test = reviews[reviews.part == "test"]
    past = reviews[reviews.part != "test"]
    lists, P = np.asarray(lists, dtype=np.int64)[:, :20], int(reviews.item_idx.max()) + 1
    if len(lists) != reviews.user_idx.max() + 1:
        raise ValueError(f"The table needs one row for each of the {reviews.user_idx.max() + 1} users")
    # user number * P is larger than a 32-bit number can hold, so 64-bit numbers are needed
    owned = np.unique(past.user_idx.to_numpy(np.int64) * P + past.item_idx.to_numpy(np.int64))
    assert len(owned) == len(past), "a user-product pair is there twice"
    wrong = np.isin(np.arange(len(lists))[:, None] * P + lists, owned)
    if wrong.any():
        raise ValueError(f"{wrong.any(1).sum()} users get a product that they already have (train or val). Leave these products out")
    hit = lists[test.user_idx] == test.item_idx.to_numpy()[:, None]
    points = 1 / np.log2(np.arange(2, 22))
    result = {}
    for k in (10, 20):
        result[f"R@{k}"] = float(hit[:, :k].any(1).mean())
        result[f"N@{k}"] = float((hit[:, :k] * points[:k]).sum(1).mean())
    result["P@20"] = result["R@20"] / 20
    return result


if __name__ == "__main__":
    for name, value in score(np.load(sys.argv[1])).items():
        print(f"{name:5} {value:.4f}")
''')

# ---------------------------------------------------------------- One control number
past = reviews[reviews.part != "test"]
popular = np.argsort(-np.bincount(reviews.item_idx[reviews.part == "train"], minlength=P), kind="stable")                      # counted in the training reviews only
most = int(past.groupby("user_idx").size().max())
front = popular[:min(P, 20 + most)]                                   # enough products for the user with the most reviews
place = np.full(P, -1)
place[front] = np.arange(len(front))
owned = np.zeros((U, len(front)), dtype=bool)
known = place[past.item_idx] >= 0
owned[past.user_idx[known], place[past.item_idx[known]]] = True
lists = front[np.argsort(owned, axis=1, kind="stable")[:, :20]]       # the first 20 popular products that the user does not have

spec = importlib.util.spec_from_file_location("score_top20", PACKAGE / "score_top20.py")
score_top20 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score_top20)
control = score_top20.score(lists, PACKAGE)
say("The most popular products for everybody: " + ", ".join(f"{k} {v:.4f}" for k, v in control.items()))

# ---------------------------------------------------------------- Checks
first = reviews.groupby(["user_idx", "part"]).timestamp.min().unstack()
last = reviews.groupby(["user_idx", "part"]).timestamp.max().unstack()
saved = {name: np.load(PACKAGE / f"{name}_feat.npy") for name in ("image", "text")}
close = lambda a, b: float(np.abs(a.astype(np.float32) - b.astype(np.float32)).max()) <= 0.002 * float(np.abs(b).max())
checks = {
    "every user has exactly one test review": bool((reviews[reviews.part == "test"].groupby("user_idx").size() == 1).all()) and numbers["test"] == U,
    "every user has training and validation reviews": bool(first[["train", "val"]].notna().all().all()),
    "training is never newer than validation": bool((last.train <= first.val).all()),
    "validation is never newer than test": bool((last.val <= first.test).all()),
    "no user has the same product twice": not reviews.duplicated(["user_idx", "item_idx"]).any(),
    "every product has a row in both vector files": len(image) == P and len(text) == P and bool((products.item_idx == np.arange(P)).all()),
    "the vectors have only normal numbers": all(np.isfinite(x).all() for x in saved.values()),
    "the smaller vector files are equal to the original ones": close(saved["image"], image) and close(saved["text"], text)}
failed = print_checks(checks)

# ---------------------------------------------------------------- Guide and zip file
about = dict(kind="dataset package: the same data for every model", dataset=DATASET, name=LABEL, users=U, products=P, reviews=numbers, image_size=image.shape[1], text_size=text.shape[1],
             control_most_popular=control, checks_failed=failed)
(PACKAGE / "about.json").write_text(json.dumps(about, indent=1))

(PACKAGE / "GUIDE.txt").write_text(f"""DATASET PACKAGE: {LABEL}. The same data for every model

{U:,} users, {P:,} products
train {numbers['train']:,} | val {numbers['val']:,} | test {numbers['test']:,} reviews

RULES
1. Learn only from the reviews with part = train. Choose the settings and the best epoch only with part = val.
2. Never learn from val or test, and never choose anything with test. In the test, the model still knows only the training reviews.
3. For a ranking model, every review counts as "this user bought this product", also a review with 1 star.
4. Rank ALL {P:,} products for every user. Leave out the products that the user already has in train or val.
5. Save the first 20 product numbers of every user as a table (user 0 in the first row): numpy.save("model_name.npy", lists)
6. Count the result with: python score_top20.py model_name.npy
7. Compare R@20, P@20 and NDCG@20 with the values of our proposed model. They are in output/results/results.html.

CONTROL NUMBER: recommending the 20 most popular products (counted in train) must give
R@20 = {control['R@20']:.4f}, NDCG@20 = {control['N@20']:.4f}

FILES
reviews.parquet  user_idx, item_idx, rating, timestamp (milliseconds), part (train, val, test)
{DATASET}.inter{' ' * max(1, 11 - len(DATASET))}the same reviews as a text file with tabs: userID, itemID, rating, timestamp, x_label (0 = train, 1 = val, 2 = test)
image_feat.npy   image vectors, row = item_idx, {image.shape[1]} numbers, 16 bit (change them to 32 bit after loading)
text_feat.npy    text vectors, row = item_idx, {text.shape[1]} numbers, 16 bit
products.csv     names of the products, only for reading

TOOLBOX MMRec (https://github.com/enoche/MMRec)
{DATASET}.inter, image_feat.npy and text_feat.npy can be copied into its folder data/{DATASET}/. It contains many recommendation models.
Use only its training. For the result, save the lists of step 5 and count them with score_top20.py, because its own test counts differently
(it does not leave out the products of val).

SOURCE: Amazon Reviews 2023 (Hou et al., 2024), https://amazon-reviews-2023.github.io/
""")

names = ["reviews.parquet", f"{DATASET}.inter", "image_feat.npy", "text_feat.npy", "products.csv", "score_top20.py", "about.json", "GUIDE.txt"]
big_file = OUT_DIR / f"data_package_{DATASET}.zip"
with zipfile.ZipFile(big_file, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
    for name in names:
        z.write(PACKAGE / name, f"data_package_{DATASET}/{name}")
with zipfile.ZipFile(big_file) as z:
    broken = z.testzip()
for name in names:
    print(f"{(PACKAGE / name).stat().st_size / 1e6:9.1f} MB  {name}")
if broken:
    raise RuntimeError(f"The zip file is broken at {broken}. Is the disk full?")
shutil.rmtree(PACKAGE)                                              # the files are now in the zip
say(f"DATASET PACKAGE: {big_file} ({big_file.stat().st_size / 1e6:.0f} MB)")
finish("zip", control_most_popular=control)
