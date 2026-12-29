"""STEP 3: the texts and the helpfulness.

MPNet, a ready language model, changes every review text and every product text into 768 numbers. Similar texts get similar numbers.
The helpfulness of a review is log(1 + votes) / log(1 + largest number of votes), so it is between 0 and 1.
Only the training reviews are used. The table also has a row for every validation review, but its vector and its helpfulness are 0.

Result: review_embeddings_fp16.npy, review_text_map.parquet, product_text_features.npy"""
import os
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch

from common import *
from model.data import needs_32_bit

MODEL_NAME = os.environ.get("MODEL_TEXT_MODEL", "sentence-transformers/all-mpnet-base-v2")
BATCH = 128
GROUP = 16384
SEED = 42
if torch.cuda.is_available():
    DEVICES = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
elif ALLOW_CPU:
    DEVICES = ["cpu"]
else:
    stop_without_gpu()
say(f"Dataset: {LABEL} | devices: {DEVICES}")
sentence_transformers = need("sentence_transformers", "sentence-transformers")
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------- Read the reviews. Only the training reviews are used
columns = ["review_idx", "user_idx", "item_idx", "text", "has_text", "helpful_vote", "part"]
everything = pd.read_parquet(find_input("reviews_clean.parquet"), columns=columns)
reviews = everything[everything.part != "test"].sort_values("review_idx").reset_index(drop=True)
test_numbers = set(everything.review_idx[everything.part == "test"])
reviews["embedding_row"] = np.arange(len(reviews))
training = (reviews.part == "train").to_numpy()
reviews.loc[~training, "text"], reviews.loc[~training, "has_text"], reviews.loc[~training, "helpful_vote"] = "", False, 0                    # nothing of a validation review is used

products = pd.read_parquet(find_input("products.parquet"),
                           columns=["item_idx", "product_text", "category_idx", "category_name", "title"])
products = products.sort_values("item_idx").reset_index(drop=True)
assert (products.item_idx == np.arange(len(products))).all(), "product numbers must be 0, 1, 2, ..."

LOG["reviews"] = dict(used=int(training.sum()), left_out_validation_reviews=int((~training).sum()), left_out_test_reviews=len(test_numbers), without_text=int((~reviews.has_text[training]).sum()))
say(f"{training.sum():,} training reviews are used, {(~training).sum():,} validation and {len(test_numbers):,} test reviews are left out, {len(products):,} products")
del everything
show(reviews.head())

# ---------------------------------------------------------------- The helpfulness score
votes = reviews.helpful_vote.to_numpy().astype(np.float64)
max_votes = votes.max()
reviews["helpfulness"] = (np.log1p(votes) / np.log1p(max_votes) if max_votes > 0 else np.zeros(len(votes))).astype(np.float32)

LOG["helpfulness"] = dict(max_votes=int(max_votes), share_without_votes=float((votes[training] == 0).mean()),
                          mean_score_of_reviews_with_votes=float(reviews.helpfulness[votes > 0].mean()) if (votes > 0).any() else 0.0)
say(f"Largest number of votes: {int(max_votes):,}; training reviews without any vote: {(votes[training] == 0).mean():.1%}")
show(reviews.sort_values("helpful_vote", ascending=False).head(5)[["helpful_vote", "helpfulness", "text"]])

# ---------------------------------------------------------------- Review texts → vectors
def load_model(device, fast=True):
    model = SentenceTransformer(MODEL_NAME, device=device)
    model.eval()
    return model.half() if fast and device.startswith("cuda") and not needs_32_bit(torch.device(device)) else model

try:
    models = [load_model(device) for device in DEVICES]
except Exception as e:
    raise RuntimeError("The language model could not be loaded. Check the internet connection. In an online notebook, the internet must be switched on in its settings. "
                       f"Details: {type(e).__name__}: {str(e)[:200]}") from None

SIZE = models[0].encode(["test"]).shape[1]
LOG["model"] = dict(name=MODEL_NAME, vector_size=SIZE, max_tokens=int(models[0].max_seq_length), copies=len(models))
say(f"MPNet is ready: {SIZE} numbers per text, at most {models[0].max_seq_length} tokens, {len(models)} copies")

# ---------------------------------------------------------------- The function that changes texts into vectors
def make_vectors(texts, name):
    result = np.zeros((len(texts), SIZE), dtype=np.float16)
    length = np.array([len(t) for t in texts])
    order = np.argsort(-length, kind="stable")
    order = order[length[order] > 0]                             # texts without content stay zero
    groups = [order[i:i + GROUP] for i in range(0, len(order), GROUP)]
    work = lambda rows: np.minimum(length[rows], 1800).sum()     # very long texts are cut by the model
    total, done, begin = sum(work(g) for g in groups), 0, time.time()
    free = queue.Queue()
    for model in models:
        free.put(model)

    def run(rows):
        model = free.get()                                       # wait for a free GPU
        try:
            result[rows] = model.encode([texts[r] for r in rows], batch_size=BATCH, convert_to_numpy=True,
                                        show_progress_bar=False)
            return work(rows)
        finally:
            free.put(model)

    with ThreadPoolExecutor(len(models)) as pool:
        jobs = [pool.submit(run, g) for g in groups]
        for k, job in enumerate(as_completed(jobs), 1):
            done += job.result()
            if k % 5 == 0 or k == len(jobs):
                left = (time.time() - begin) / done * (total - done) / 60
                say(f"   {name}: {k:,} of {len(jobs):,} groups, about {left:.0f} minutes left")
    return result


def cosine(a, b):
    a, b = a.astype(np.float32), b.astype(np.float32)
    return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


rng = np.random.default_rng(SEED)
with_text = np.flatnonzero(reviews.has_text)
sample = reviews.text.to_numpy()[rng.choice(with_text, size=min(500, len(with_text)), replace=False)].tolist()
original = load_model(DEVICES[0], fast=False)
similarity = cosine(make_vectors(sample, "test"), original.encode(sample, batch_size=32, show_progress_bar=False))
tokens = np.array([len(x) for x in original.tokenizer(sample, truncation=False, verbose=False)["input_ids"]])
del original
if torch.cuda.is_available():
    torch.cuda.empty_cache()

LOG["fast_vs_normal_settings"] = dict(smallest_similarity=float(similarity.min()), mean_similarity=float(similarity.mean()))
LOG["share_of_reviews_longer_than_the_limit"] = float((tokens > models[0].max_seq_length).mean())
say(f"Fast settings against the normal settings: smallest similarity {similarity.min():.5f}")

# ---------------------------------------------------------------- Run it on all reviews
review_vectors = make_vectors(reviews.text.tolist(), "reviews")
say(f"Review vectors: {review_vectors.shape}")

# ---------------------------------------------------------------- Product texts → vectors
product_vectors = make_vectors(products.product_text.fillna("").tolist(), "products")
say(f"Product vectors: {product_vectors.shape}")
del models
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ---------------------------------------------------------------- Do the vectors make sense?
DEVICE = DEVICES[0]
category = products.category_idx.to_numpy()
usable = np.flatnonzero((category >= 0) & (np.abs(product_vectors).sum(axis=1) > 0))
ask = rng.choice(usable, size=min(3000, len(usable)), replace=False)

P = torch.nn.functional.normalize(torch.from_numpy(product_vectors[usable].astype(np.float32)).to(DEVICE), dim=1)
where = np.full(len(products), -1)
where[usable] = np.arange(len(usable))
share = 0
for s in range(0, len(ask), 500):
    q = ask[s:s + 500]
    near = (P[where[q]] @ P.T).topk(11, dim=1).indices.cpu().numpy()
    for item, row in zip(q, usable[near]):
        row = row[row != item][:10]                              # leave out the product itself
        share += (category[row] == category[item]).mean()
text_share = share / len(ask)
p = np.bincount(category[usable]) / len(usable)
guess_share = float((p[category[ask]]).mean())
LOG["same_category_among_10_nearest"] = dict(product_text=round(float(text_share), 4), guessing=round(guess_share, 4))
say(f"Same category among the 10 most similar products: {text_share:.1%} (guessing: {guess_share:.1%})")

# ---------------------------------------------------------------- Test 2: similar reviews
pool_rows = rng.choice(with_text, size=min(200_000, len(with_text)), replace=False)
words = np.fromiter((len(t.split()) for t in reviews.text), dtype=np.int32, count=len(reviews))      # words per review
candidates = pool_rows[(words[pool_rows] >= 8) & (words[pool_rows] <= 40)]
R = torch.nn.functional.normalize(torch.from_numpy(review_vectors[candidates].astype(np.float32)).to(DEVICE), dim=1)
item_of = reviews.item_idx.to_numpy()
candidate_text = reviews.text.to_numpy()[candidates]

rows = []
for c in rng.choice(len(candidates), size=min(4, len(candidates)), replace=False):
    similarity = (R @ R[c]).cpu().numpy()
    similarity[item_of[candidates] == item_of[candidates[c]]] = -1        # only other products
    similarity[candidate_text == candidate_text[c]] = -1                  # not a word-for-word copy
    best = int(similarity.argmax())
    rows.append((reviews.text[candidates[c]], reviews.text[candidates[best]], round(float(similarity[best]), 2)))
examples = pd.DataFrame(rows, columns=["Review", "Most similar review of another product", "Similarity"])
del P, R
show(examples, width=110)

# ---------------------------------------------------------------- Automatic checks
def lengths(vectors):
    return np.concatenate([np.linalg.norm(vectors[s:s + 100_000].astype(np.float32), axis=1)
                           for s in range(0, len(vectors), 100_000)])

review_length, product_length = lengths(review_vectors), lengths(product_vectors)
has_text = reviews.text.str.len().to_numpy() > 0
has_product_text = products.product_text.fillna("").str.len().to_numpy() > 0
h = reviews.helpfulness.to_numpy()

checks = {
    "one row per training and validation review": review_vectors.shape == (len(reviews), SIZE),
    "one vector per product": product_vectors.shape == (len(products), SIZE),
    "no test review is used": test_numbers.isdisjoint(reviews.review_idx),
    "no validation review is used": bool((review_length[~training] == 0).all() and (h[~training] == 0).all()),
    "no missing or infinite numbers": bool(np.isfinite(review_length).all() and np.isfinite(product_length).all()),
    "every text has a vector of length 1": bool(np.allclose(review_length[has_text], 1, atol=0.01)
                                                 and np.allclose(product_length[has_product_text], 1, atol=0.01)),
    "every empty text has zeros": bool((review_length[~has_text] == 0).all() and (product_length[~has_product_text] == 0).all()),
    "helpfulness is between 0 and 1": bool((h >= 0).all() and (h <= 1).all()),
    "more votes never give a lower score": bool((np.diff(h[np.argsort(votes, kind="stable")]) >= 0).all()),
    "fast settings agree with the normal settings": LOG["fast_vs_normal_settings"]["smallest_similarity"] > 0.999,
}
failed = print_checks(checks)

# ---------------------------------------------------------------- Statistics and figure
stats = pd.DataFrame([
    ("Reviews used (training)", f"{training.sum():,}"),
    ("Validation and test reviews left out", f"{(~training).sum() + len(test_numbers):,}"),
    ("Training reviews without text", f"{int((~has_text[training]).sum()):,}"),
    ("Words per review (mean / median)", f"{words[training].mean():.0f} / {np.median(words[training]):.0f}"),
    ("Reviews longer than the limit of the model (%)", f"{100 * LOG['share_of_reviews_longer_than_the_limit']:.1f}"),
    ("Largest number of helpful votes", f"{int(max_votes):,}"),
    ("Reviews without a helpful vote (%)", f"{100 * (votes[training] == 0).mean():.1f}"),
    ("Mean helpfulness of reviews with votes", f"{LOG['helpfulness']['mean_score_of_reviews_with_votes']:.2f}"),
    ("Same category among the 10 nearest products (%)", f"{100 * text_share:.1f}"),
], columns=["Statistic", LABEL])
LOG["statistics"] = dict(zip(stats.Statistic, stats[LABEL]))
show(stats)

# ---------------------------------------------------------------- Figure
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))

names = ["0", "1", "2", "3–5", "6–10", "11–50", "51+"]
groups = pd.cut(pd.Series(votes[training]), [-1, 0, 1, 2, 5, 10, 50, np.inf], labels=names)
shares = groups.value_counts(normalize=True).reindex(names) * 100
bars = ax[0].bar(names, shares, color=BLUE, width=0.7)
ax[0].bar_label(bars, fmt="%.1f%%", padding=2, fontsize=9)
ax[0].set(title="Helpful votes per review", xlabel="Number of votes", ylabel="Share of reviews (%)")

curve = np.unique(np.round(np.geomspace(1, max(max_votes, 2), 200)))
score = lambda v: np.log1p(v) / np.log1p(max(max_votes, 1))
ax[1].plot(np.r_[0, curve], score(np.r_[0, curve]), color=BLUE, linewidth=2)
for v in [1, 5, 25, 100]:
    if v < max_votes:
        ax[1].plot(v, score(v), "o", color=BLUE, markersize=6)
        ax[1].annotate(f"{v} vote{'s' if v > 1 else ''}: {score(v):.2f}", (v, score(v)), xytext=(8, -4), textcoords="offset points", fontsize=9, color=INK)
ax[1].set(title="Helpfulness score", xlabel="Number of votes", ylabel="Score", xlim=(0, min(max(max_votes, 10), 200)), ylim=(0, 1))
for a in ax:
    a.grid(axis="y", color=GREY, linewidth=0.6)
    a.set_axisbelow(True)
fig.suptitle(f"{LABEL}: helpfulness", fontsize=12, color=INK)
fig.tight_layout()
save_figure(fig, "fig_helpfulness")

# ---------------------------------------------------------------- Save the files
np.save(OUT_DIR / "review_embeddings_fp16.npy", review_vectors)
np.save(OUT_DIR / "product_text_features.npy", product_vectors.astype(np.float32))
reviews[["review_idx", "user_idx", "item_idx", "embedding_row", "helpful_vote", "helpfulness", "part"]].assign(
    has_text=has_text).to_parquet(OUT_DIR / "review_text_map.parquet", index=False)

stats.to_csv(REPORT / "table_texts.csv", index=False)
examples.to_csv(REPORT / "similar_review_examples.csv", index=False)
finish("texts", only_training=True, seed=SEED, devices=DEVICES, torch=torch.__version__, sentence_transformers=sentence_transformers.__version__)
