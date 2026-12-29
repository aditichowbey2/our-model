"""STEP 2: the product images.

Downloads at most two pictures per product. A ResNet-50 (already trained on millions of pictures) changes every picture into numbers.
A small last layer is trained to guess the category of the product. The result is one image vector with 1,024 numbers per product.

Result: product_image_features.npy (row = item_idx)"""
import ast
import io
import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torchvision
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

from common import *

requests = need("requests")
MAX_PICTURES = 2
FEATURE_SIZE = 1024
MAIN_BONUS = 1.0
DOWNLOADS_AT_ONCE = 64
EPOCHS, PATIENCE = 40, 5
LEARNING_RATE, BATCH = 1e-3, 256
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"             # this step also works without a graphics card
np.random.seed(SEED)
torch.manual_seed(SEED)
Image.MAX_IMAGE_PIXELS = None
say(f"Dataset: {LABEL} | device: {DEVICE} | CPU cores: {os.cpu_count()}")

# ---------------------------------------------------------------- Load ResNet-50
try:
    weights = None if os.environ.get("MODEL_IMAGE_WEIGHTS") == "none" else models.ResNet50_Weights.DEFAULT
    resnet = models.resnet50(weights=weights)
except Exception as e:
    raise RuntimeError("NO INTERNET, or the download of ResNet-50 failed. In an online notebook, the internet must be switched on in its settings. "
                       f"Details: {type(e).__name__}") from None
resnet.fc = nn.Identity()
resnet = resnet.eval().to(DEVICE, memory_format=torch.channels_last)
LOG["resnet_weights"] = str(weights)
say("ResNet-50 is ready")

# ---------------------------------------------------------------- Choose the pictures
products = pd.read_parquet(find_input("products.parquet")).sort_values("item_idx").reset_index(drop=True)
assert (products.item_idx == np.arange(len(products))).all(), "product numbers must be 0, 1, 2, ..."
N = len(products)


def choose_pictures(images_text):
    pictures = ast.literal_eval(images_text) if images_text else []
    is_main = lambda d: (d.get("variant") or "").strip().upper() == "MAIN"
    chosen, seen = [], set()
    for d in sorted(pictures, key=lambda d: not is_main(d)):        # MAIN first
        url = d.get("large") or d.get("hi_res") or d.get("thumb")
        if url and url not in seen:
            seen.add(url)
            chosen.append((url, is_main(d)))
    return chosen[:MAX_PICTURES]


rows = [(i, place, url, main)
        for i, text in enumerate(products.images)
        for place, (url, main) in enumerate(choose_pictures(text))]
plan = pd.DataFrame(rows, columns=["item_idx", "place", "url", "is_main"])
urls = plan.url.drop_duplicates().tolist()
plan["url_idx"] = plan.url.map({url: j for j, url in enumerate(urls)})

products_per_picture = plan.groupby("url").item_idx.nunique()
LOG["plan"] = dict(products=N, chosen_pictures=len(plan), different_pictures=len(urls),
                   products_with_two_pictures=int((plan.groupby("item_idx").size() == 2).sum()),
                   pictures_shared_by_more_than_20_products=int((products_per_picture > 20).sum()))
say(f"{N:,} products, {len(plan):,} chosen pictures, {len(urls):,} different links")
show(plan.head())

# ---------------------------------------------------------------- From pictures to numbers
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
crop = transforms.Compose([transforms.Resize(int(224 * 1.14)), transforms.CenterCrop(224)])
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
local = threading.local()                                  # each download worker keeps its own connection


def load_picture(url, tries=3):
    """Return (picture as 224 x 224 x 3 numbers, "ok") or (None, reason)."""
    if not hasattr(local, "session"):
        local.session = requests.Session()
        local.session.headers.update(HEADERS)
    reason = "unknown"
    for attempt in range(1, tries + 1):
        try:
            r = local.session.get(url, timeout=20)
            if r.status_code in (404, 410):
                return None, "does not exist"
            r.raise_for_status()
            with Image.open(io.BytesIO(r.content)) as picture:
                return np.array(crop(picture.convert("RGB")), dtype=np.uint8), "ok"
        except UnidentifiedImageError:
            return None, "not a picture"
        except Exception as e:
            reason = type(e).__name__
            if attempt < tries:
                time.sleep(1.5 ** attempt)
    return None, reason


@torch.inference_mode()
def encode(pictures):
    x = torch.from_numpy(np.stack(pictures)).to(DEVICE).permute(0, 3, 1, 2).float() / 255
    x = ((x - MEAN) / STD).to(memory_format=torch.channels_last)
    return resnet(x).cpu().numpy().astype(np.float16)

# ---------------------------------------------------------------- Download and encode all pictures
BLOCK, STEP = 1024, 64
base = np.zeros((len(urls), 2048), dtype=np.float16)           # 2048 numbers per picture
status = np.array(["waiting"] * len(urls), dtype=object)


def work_through(links, workers):
    """Download and encode the given links."""
    blocks = [links[i:i + BLOCK] for i in range(0, len(links), BLOCK)]
    jobs, begin, finished = {}, time.time(), 0
    with ThreadPoolExecutor(workers) as pool:
        for b, block in enumerate(blocks):
            for k in (b, b + 1):                               # this block and the next one
                if k < len(blocks) and k not in jobs:
                    jobs[k] = [pool.submit(load_picture, urls[j]) for j in blocks[k]]
            results = [job.result() for job in jobs.pop(b)]
            good = [(j, picture) for j, (picture, _) in zip(block, results) if picture is not None]
            for s in range(0, len(good), STEP):
                part = good[s:s + STEP]
                base[[j for j, _ in part]] = encode([picture for _, picture in part])
            for j, (_, reason) in zip(block, results):
                status[j] = reason
            finished += len(block)
            if b == 0 and len(block) >= 100 and len(good) < 0.5 * len(block):
                pool.shutdown(wait=False, cancel_futures=True)
                raise RuntimeError(f"Only {len(good)} of the first {len(block)} pictures arrived. "
                                   f"Reasons: {Counter(r for _, r in results).most_common(3)}. "
                                   "Check the internet connection, or try again later.")
            if b % 5 == 0 or b == len(blocks) - 1:
                left = (time.time() - begin) / finished * (len(links) - finished) / 60
                say(f"   {finished:,} of {len(links):,} pictures, about {left:.0f} minutes left")


work_through(np.flatnonzero(status == "waiting"), DOWNLOADS_AT_ONCE)

again = np.flatnonzero(~np.isin(status, ["ok", "does not exist", "not a picture"]))
if len(again):
    say(f"Trying {len(again):,} failed pictures once more")
    work_through(again, 8)

LOG["pictures"] = {k: int(v) for k, v in Counter(status).items()}
say(f"Finished: {(status == 'ok').mean():.1%} of the pictures are available")
show(pd.Series(status).value_counts().rename("pictures").to_frame())

# ---------------------------------------------------------------- Put the pictures of each product together
arrived = plan[status[plan.url_idx.to_numpy()] == "ok"]
i, place = arrived.item_idx.to_numpy(), arrived.place.to_numpy()

X = np.zeros((N, MAX_PICTURES, 2048), dtype=np.float16)
there = np.zeros((N, MAX_PICTURES), dtype=bool)
main = np.zeros((N, MAX_PICTURES), dtype=np.float32)
X[i, place] = base[arrived.url_idx.to_numpy()]
there[i, place] = True
main[i, place] = arrived.is_main.to_numpy()

has_image = there.any(axis=1)
say(f"Products with at least one picture: {has_image.mean():.1%}; with two pictures: {there.all(axis=1).mean():.1%}")

# ---------------------------------------------------------------- Train the last layer on categories
class ImageModel(nn.Module):
    def __init__(self, n_categories):
        super().__init__()
        self.embed_head = nn.Sequential(nn.Linear(2048, FEATURE_SIZE), nn.BatchNorm1d(FEATURE_SIZE), nn.ReLU())
        self.proj = nn.Linear(FEATURE_SIZE, 256)
        self.score = nn.Linear(256, 1, bias=False)
        self.classifier = nn.Linear(FEATURE_SIZE, n_categories)

    def forward(self, x, there, main):
        h = x.new_zeros(x.shape[0], x.shape[1], FEATURE_SIZE)
        h[there] = self.embed_head(x[there])                         # only pictures that exist
        s = self.score(torch.tanh(self.proj(h))).squeeze(-1) + MAIN_BONUS * main
        a = torch.softmax(s.masked_fill(~there, float("-inf")), dim=1)   # shares of the pictures
        v = (a.unsqueeze(-1) * h).sum(dim=1)                         # image vector of the product
        return v, self.classifier(v), a


def batch(rows):
    """Take some products and move them to the CPU/GPU."""
    return (torch.from_numpy(X[rows].astype(np.float32)).to(DEVICE),
            torch.from_numpy(there[rows]).to(DEVICE),
            torch.from_numpy(main[rows]).to(DEVICE))


category = products.category_idx.to_numpy()
n_categories = int(category.max()) + 1
torch.manual_seed(SEED)
model = ImageModel(n_categories).to(DEVICE)
untrained = {k: v.clone() for k, v in model.state_dict().items()}    # kept for the comparison in Step 5
say(f"{n_categories} categories, {sum(p.numel() for p in model.parameters()):,} trainable values")

# ---------------------------------------------------------------- Learning products and control products
rng = np.random.default_rng(SEED)
usable = np.flatnonzero(has_image & (category >= 0))
control = []
for c in np.unique(category[usable]):
    members = usable[category[usable] == c]
    if len(members) >= 10:
        control.append(rng.choice(members, size=len(members) // 10, replace=False))
control = np.sort(np.concatenate(control))
learning = np.setdiff1d(usable, control)
say(f"{len(learning):,} learning products, {len(control):,} control products")

# ---------------------------------------------------------------- The training
@torch.inference_mode()
def test_on(rows):
    model.eval()
    loss = right = right5 = 0
    for s in range(0, len(rows), 1024):
        r = rows[s:s + 1024]
        guess = model(*batch(r))[1]
        answer = torch.from_numpy(category[r]).long().to(DEVICE)
        loss += nn.functional.cross_entropy(guess, answer, reduction="sum").item()
        top5 = guess.topk(min(5, n_categories), dim=1).indices
        right += (top5[:, 0] == answer).sum().item()
        right5 += (top5 == answer[:, None]).any(dim=1).sum().item()
    return loss / len(rows), right / len(rows), right5 / len(rows)


optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
history, best, best_state, best_round = [], float("inf"), None, 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    order, total = rng.permutation(learning), 0
    for s in range(0, len(order) - 1, BATCH):
        r = order[s:s + BATCH]
        if len(r) < 2:                                   # BatchNorm needs at least 2 products
            continue
        guess = model(*batch(r))[1]
        loss = nn.functional.cross_entropy(guess, torch.from_numpy(category[r]).long().to(DEVICE))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(r)
    control_loss, top1, top5 = test_on(control)
    history.append((epoch, total / len(order), control_loss, top1, top5))
    better = control_loss < best
    say(f"   round {epoch:2d}: learning loss {total / len(order):.3f}, control loss {control_loss:.3f}, "
        f"control accuracy {top1:.1%}{'  <- best' if better else ''}")
    if better:
        best, best_round = control_loss, epoch
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    elif epoch - best_round >= PATIENCE:
        break

model.load_state_dict(best_state)
history = pd.DataFrame(history, columns=["round", "learning_loss", "control_loss", "control_top1", "control_top5"])
LOG["training"] = dict(best_round=best_round, rounds=len(history), **history.iloc[best_round - 1].round(4).to_dict())
say(f"Best round: {best_round}")

# ---------------------------------------------------------------- Did the training help?
@torch.inference_mode()
def vectors(rows):
    model.eval()
    return torch.cat([model(*batch(rows[s:s + 1024]))[0].cpu() for s in range(0, len(rows), 1024)])


def resnet_only(rows):
    x, t = X[rows].astype(np.float32), there[rows]
    return torch.from_numpy(x.sum(axis=1) / t.sum(axis=1, keepdims=True))


def same_category_share(L, Q, k=10):
    L, Q = nn.functional.normalize(L, dim=1), nn.functional.normalize(Q, dim=1)
    share = 0
    for s in range(0, len(Q), 512):
        near = (Q[s:s + 512] @ L.T).topk(k, dim=1).indices.numpy()
        share += (category[learning][near] == category[control[s:s + 512]][:, None]).mean(axis=1).sum()
    return share / len(Q)


compare = {"ResNet-50 only": same_category_share(resnet_only(learning), resnet_only(control))}
model.load_state_dict(untrained)
compare["Last layer untrained"] = same_category_share(vectors(learning), vectors(control))
model.load_state_dict(best_state)
compare["Last layer trained (ours)"] = same_category_share(vectors(learning), vectors(control))

p = np.bincount(category[learning]) / len(learning)
compare["Guessing without looking"] = float((p[category[control]]).mean())
LOG["same_category_among_10_nearest"] = {k: round(float(v), 4) for k, v in compare.items()}
compare = pd.DataFrame({"Version": compare.keys(), "Same category among the 10 nearest (%)": [round(100 * v, 1) for v in compare.values()]})
show(compare)

# ---------------------------------------------------------------- The final image vectors
model.eval()
V = np.zeros((N, FEATURE_SIZE), dtype=np.float32)
shares = np.zeros((N, MAX_PICTURES), dtype=np.float32)
with_picture = np.flatnonzero(has_image)
with torch.inference_mode():
    for s in range(0, len(with_picture), 1024):
        r = with_picture[s:s + 1024]
        v, _, a = model(*batch(r))
        V[r], shares[r] = v.cpu().numpy(), a.cpu().numpy()

two = there.all(axis=1) & (main[:, 0] == 1)
main_share = float(shares[two, 0].mean()) if two.any() else None
LOG["main_picture_share"] = main_share
say(f"Image vectors: {V.shape}; average share of the MAIN picture: {main_share if main_share is None else round(main_share, 2)}")

# ---------------------------------------------------------------- Automatic checks
length = np.linalg.norm(V, axis=1)
result = LOG["same_category_among_10_nearest"]
checks = {
    "one row per product, 1024 numbers": V.shape == (N, FEATURE_SIZE),
    "no missing or infinite numbers": bool(np.isfinite(V).all()),
    "every product with a picture has a vector": bool((length[has_image] > 0).all()),
    "every product without a picture has zeros": bool((length[~has_image] == 0).all()),
    "at least 80% of the products have a picture": has_image.mean() >= 0.80,
    "the shares of the pictures sum to 1": bool(np.allclose(shares[has_image].sum(axis=1), 1, atol=1e-4)),
    "learning and control products do not overlap": len(np.intersect1d(learning, control)) == 0,
}
failed = print_checks(checks)

if result["Last layer trained (ours)"] > result["Last layer untrained"]:
    print("NOTE The trained layer is better than the untrained layer, as expected")
else:
    print("NOTE The trained layer is NOT better than the untrained layer. Please look at the table above")

# ---------------------------------------------------------------- Statistics and figures
best_row = history.iloc[best_round - 1]
stats = pd.DataFrame([
    ("Products", f"{N:,}"),
    ("Pictures used", f"{int(there.sum()):,}"),
    ("Products with at least one picture (%)", f"{100 * has_image.mean():.1f}"),
    ("Products with two pictures (%)", f"{100 * there.all(axis=1).mean():.1f}"),
    ("Pictures not available (%)", f"{100 * (status != 'ok').mean():.1f}"),
    ("Categories", f"{n_categories:,}"),
    ("Category accuracy on control products, first guess (%)", f"{100 * best_row.control_top1:.1f}"),
    ("Category accuracy on control products, five guesses (%)", f"{100 * best_row.control_top5:.1f}"),
    ("Average share of the MAIN picture", "-" if main_share is None else f"{main_share:.2f}"),
], columns=["Statistic", LABEL])
LOG["statistics"] = dict(zip(stats.Statistic, stats[LABEL]))
show(stats)

# ---------------------------------------------------------------- Figure 1: training and comparison
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1.15]})

ax[0].plot(history["round"], history.learning_loss, color=BLUE, linewidth=2, label="Learning products")
ax[0].plot(history["round"], history.control_loss, color=ORANGE, linewidth=2, label="Control products")
ax[0].axvline(best_round, color=INK, linewidth=1, linestyle="--")
ax[0].text(best_round, ax[0].get_ylim()[1], " kept", va="top", color=INK, fontsize=9)
ax[0].set(title="Training of the last layer", xlabel="Round", ylabel="Loss")
ax[0].legend(frameon=False)
ax[0].grid(axis="y", color=GREY, linewidth=0.6)

bars = ax[1].barh(compare.Version[::-1], compare.iloc[::-1, 1], color=BLUE, height=0.6)
ax[1].bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
ax[1].set(title="Same category among the 10 most similar products", xlabel="Share (%)")
ax[1].margins(x=0.12)
fig.suptitle(f"{LABEL}: image features", fontsize=12, color=INK)
fig.tight_layout()
save_figure(fig, "fig_image")

# ---------------------------------------------------------------- Figure 2: look at the result with your own eyes
pick = rng.choice(control, size=min(5, len(control)), replace=False)
unit = V / np.maximum(length[:, None], 1e-9)
nearest = np.argsort(-(unit[pick] @ unit[learning].T), axis=1)[:, :4]
grid = [[q, *learning[n]] for q, n in zip(pick, nearest)]
first_url = plan.iloc[arrived.index].groupby("item_idx").url.first()

short_name = products.category_path.str.split(" > ").str[-2:].str.join(" >\n")       # last two levels of the path

fig, ax = plt.subplots(len(grid), 5, figsize=(11, 2.7 * len(grid)), squeeze=False)
for r, row in enumerate(grid):
    for c, item in enumerate(row):
        picture, _ = load_picture(first_url[item])
        if picture is not None:
            ax[r, c].imshow(picture)
        same = category[item] == category[row[0]]
        ax[r, c].set_title(short_name[item], fontsize=8,
                           color=INK if c == 0 else ("#15803d" if same else "#b91c1c"))
        ax[r, c].axis("off")
fig.suptitle("First column: control product. Other columns: most similar products", fontsize=10, color=INK)
fig.tight_layout()
fig.savefig(REPORT / "fig_image_neighbours.png", dpi=110, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Save the files
np.save(OUT_DIR / "product_image_features.npy", V)
(OUT_DIR / "product_ids.json").write_text(json.dumps(products.parent_asin.tolist()))
pd.DataFrame({"item_idx": np.arange(N), "has_image": has_image, "pictures_used": there.sum(axis=1)}).to_parquet(
    OUT_DIR / "product_image_flags.parquet", index=False)
plan.assign(status=status[plan.url_idx.to_numpy()].astype(str)).drop(columns="url_idx").to_parquet(
    OUT_DIR / "image_manifest.parquet", index=False)

state = {k: v.cpu() for k, v in model.state_dict().items()}
torch.save({"encoder": {k: v for k, v in state.items() if k.startswith("embed_head")},
            "aggregator": {k: v for k, v in state.items() if k.startswith(("proj", "score"))},
            "classifier": {k: v for k, v in state.items() if k.startswith("classifier")}}, OUT_DIR / "image_head.pt")

stats.to_csv(REPORT / "table_images.csv", index=False)
compare.to_csv(REPORT / "table_image_comparison.csv", index=False)
history.to_csv(REPORT / "image_training_log.csv", index=False)
finish("images", seed=SEED, device=DEVICE, torch=torch.__version__, torchvision=torchvision.__version__)
