"""STEP 6: the quality of the reviews.

1. Text score: how rich, readable and detailed is the text? (aspects with KeyBERT and spaCy, readability, feelings, different words)
2. Graph score: a graph Transformer (HGT) on the graph of reviews, users and aspects.
3. Fusion: a small network combines both scores. It learns from a reference score that is calculated from the form of the text.

This step needs the most GPU memory (Baby Products: about 10 GB on each of two GPUs). If the memory is too small, the graph part
is calculated on the processor. This works, but it needs several hours.

Result: review_quality.parquet"""
import contextlib
import copy
import gc
import importlib
import math
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import time
import warnings
from array import array
from concurrent.futures import ThreadPoolExecutor, as_completed

if os.name != "nt":                                                 # this is not available on Windows
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import *

if not hasattr(torch.jit, "script"):                                # very new PyTorch versions do not have it any more
    torch.jit.script = lambda x, *args, **kwargs: x
need("sentence_transformers", "sentence-transformers")
spacy, textstat = need("spacy"), need("textstat", "textstat==0.7.4")
need("keybert", "keybert==0.8.4"), need("vaderSentiment", "vaderSentiment==3.3.2"), need("torch_geometric", "torch_geometric==2.8.1")

from keybert import KeyBERT
from scipy.stats import pearsonr, spearmanr
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import HGTConv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    spacy.load("en_core_web_sm")
except OSError:
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
    importlib.invalidate_caches()

ENCODER = os.environ.get("MODEL_SMALL_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
HIDDEN, HEADS, LAYERS, DROPOUT = 128, 4, 2, 0.2
EPOCHS, FUSION_EPOCHS = 80, 80
LR, WD = 5e-4, 1e-4
W_VAR, W_MMD, W_USER = 0.5, 0.2, 0.3
EMA_DECAY = 0.995
SEED = 44
LOG["differences"] = {}

if torch.cuda.is_available():
    DEVICES = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
elif ALLOW_CPU:
    DEVICES = [torch.device("cpu")]
else:
    stop_without_gpu()
say(f"Dataset: {LABEL} | devices: {[str(d) for d in DEVICES]}")


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def on_all_gpus(function, jobs, name, unit=1):
    """Run function(job, gpu_number) for all jobs. Print the progress about ten times."""
    free, begin, results = queue.Queue(), time.time(), [None] * len(jobs)
    for g in range(len(DEVICES)):
        free.put(g)
    def run(i):
        g = free.get()
        try:
            results[i] = function(jobs[i], g)
        finally:
            free.put(g)
    with ThreadPoolExecutor(len(DEVICES)) as pool:
        waiting = [pool.submit(run, i) for i in range(len(jobs))]
        for k, job in enumerate(as_completed(waiting), 1):
            job.result()
            if k % max(1, len(jobs) // 10) == 0 or k == len(jobs):
                say(f"   {name}: {k:,} of {len(jobs):,} parts, about {(time.time() - begin) / k * (len(jobs) - k) / 60:.0f} minutes left")
    return results

# ---------------------------------------------------------------- Read the reviews. Only the training reviews are used
columns = ["review_idx", "user_idx", "item_idx", "text", "helpful_vote", "part"]
everything = pd.read_parquet(find_input("reviews_clean.parquet"), columns=columns)
left_out = set(everything.review_idx[everything.part != "train"])
all_reviews = everything[everything.part != "test"].sort_values("review_idx").reset_index(drop=True)
del everything

training = (all_reviews.part == "train").to_numpy()
with_text = training & (all_reviews.text.fillna("").str.strip().str.len().to_numpy() > 0)                        # a validation review gets the quality 0. It is never used
reviews = all_reviews[with_text].reset_index(drop=True)
TEXTS = reviews.text.tolist()
WHO, user_list = pd.factorize(reviews.user_idx)
N, U = len(reviews), len(user_list)
LOG["reviews"] = dict(used=N, without_text=int((training & ~with_text).sum()), left_out_validation_and_test_reviews=len(left_out), users=U)
say(f"{N:,} training reviews of {U:,} users have a text, {(training & ~with_text).sum():,} have no text, {len(left_out):,} validation and test reviews are left out")

# ---------------------------------------------------------------- The functions that are used without a change
DOMAIN_STOPWORDS = {
    "product", "item", "thing", "time", "day", "one", "use", "way", "lot", "stuff",
    "something", "anything", "everything", "someone", "review", "amazon", "baby",
    "son", "daughter", "kid", "child", "people", "person", "months", "years",
}

def build_aspect_extractor(sbert):
    kw_model = KeyBERT(model=sbert)
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    vader = SentimentIntensityAnalyzer()

    def extract(text):
        aspects = []
        try:
            for kw, score in kw_model.extract_keywords(
                text, keyphrase_ngram_range=(1, 2), stop_words="english",
                use_mmr=True, diversity=0.5, top_n=8
            ):
                if score > 0.35 and kw.lower() not in DOMAIN_STOPWORDS:
                    aspects.append((kw.lower(), None, vader.polarity_scores(kw)["compound"]))
        except Exception:
            pass
        doc = nlp(text)
        for token in doc:
            if token.pos_ in ("NOUN", "PROPN") and len(token.text) > 3:
                aw = token.lemma_.lower()
                if aw in DOMAIN_STOPWORDS or aw.isnumeric():
                    continue
                opinion = None
                for child in token.children:
                    if child.pos_ == "ADJ" and child.dep_ in ("amod", "acomp"):
                        opinion = child.text.lower(); break
                if opinion is None and token.dep_ == "nsubj":
                    head = token.head
                    if head.pos_ in ("VERB", "AUX"):
                        for child in head.children:
                            if child.pos_ == "ADJ":
                                opinion = child.text.lower(); break
                s = vader.polarity_scores(f"{opinion} {aw}")["compound"] if opinion else 0.0
                aspects.append((aw, opinion, s))
        seen = {}
        for a, o, s in aspects:
            if a not in seen:
                seen[a] = (o, s)
        return [(a, v[0], v[1]) for a, v in seen.items()]
    return extract, vader

def lexical_quality(text):
    try: fk = textstat.flesch_reading_ease(text)
    except Exception: fk = 50.0
    return 0.5 * (fk / 100.0) + 0.5 * (min(len(text.split()), 200) / 200.0)

def ttr(text):
    toks = text.lower().split()
    return len(set(toks)) / (len(toks) + 1e-6)

def external_proxy_label(df):
    log_len = np.log1p(df["review_text"].str.split().apply(len)).values
    n_sent = df["review_text"].str.count(r"[.!?]+").values.astype(float) + 1
    comp = df["review_text"].str.lower().str.count(
        r"\b(better|worse|best|worst|than|compared|unlike)\b").values.astype(float)
    caps_ratio = df["review_text"].apply(lambda t: sum(c.isupper() for c in t) / (len(t) + 1)).values
    discipline = 1.0 - np.abs(caps_ratio - 0.04) * 5
    discipline = np.clip(discipline, 0, 1)
    feats = np.column_stack([log_len, np.log1p(n_sent), np.log1p(comp), discipline])
    feats = (feats - feats.mean(0)) / (feats.std(0) + 1e-9)
    w = np.array([0.45, 0.20, 0.20, 0.15])
    raw = feats @ w
    order = raw.argsort().argsort()
    return order / (len(raw) - 1)

def variance_loss(pred, target):
    sp = pred.std() + 1e-6
    st = target.std() + 1e-6
    return (torch.log(sp / st)) ** 2

def mmd_loss(pred, target, sigmas=(0.01, 0.05, 0.1, 0.5)):
    def k(a, b):
        d = (a.view(-1, 1) - b.view(1, -1)) ** 2
        out = 0.0
        for s in sigmas:
            out = out + torch.exp(-d / (2 * s ** 2))
        return out / len(sigmas)
    return k(pred, pred).mean() + k(target, target).mean() - 2 * k(pred, target).mean()

def standardize(x):
    return (x - x.mean()) / (x.std() + 1e-6)

class UncertaintyFusion(nn.Module):
    def __init__(self, ctx_dim, hidden=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ctx_dim + 2, hidden), nn.GELU(),
            nn.LayerNorm(hidden), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, 4),    # [mu_offset, alpha_logit, log_var_b, log_var_g]
        )

    def forward(self, bert_s, gnn_s, ctx):
        h = torch.cat([bert_s.unsqueeze(1), gnn_s.unsqueeze(1), ctx], dim=1)
        out = self.net(h)
        alpha = torch.sigmoid(out[:, 1])
        log_var_b = out[:, 2]
        log_var_g = out[:, 3]
        prec_b = torch.exp(-log_var_b)
        prec_g = torch.exp(-log_var_g)
        w_b = prec_b / (prec_b + prec_g)
        w_g = 1 - w_b
        wb = torch.sqrt(alpha * w_b + 1e-9)
        wg = torch.sqrt((1 - alpha) * w_g + 1e-9)
        Z = wb + wg
        wb, wg = wb / Z, wg / Z
        fused = wb * bert_s + wg * gnn_s + out[:, 0] * 0.05
        return fused, torch.stack([wb, wg], dim=1), torch.stack([log_var_b, log_var_g], dim=1)

class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for ps, pm in zip(self.shadow.parameters(), model.parameters()):
            ps.mul_(self.decay).add_(pm.data, alpha=1 - self.decay)

    def __call__(self, *a, **kw):
        self.shadow.eval()
        return self.shadow(*a, **kw)

def ndcg_at_k(pred, gold, k):
    k = min(k, len(pred))
    order = np.argsort(-pred)[:k]
    gains = gold[order]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (gains * discounts).sum()
    ideal = np.sort(gold)[::-1][:k]
    idcg = (ideal * discounts).sum() + 1e-12
    return float(dcg / idcg)

def compute_metrics(pred, gold):
    return dict(spearman=float(spearmanr(pred, gold).statistic), pearson=float(pearsonr(pred, gold)[0]),
                ndcg10=ndcg_at_k(pred, gold, 10), ndcg50=ndcg_at_k(pred, gold, 50),
                std_ratio=float(pred.std() / (gold.std() + 1e-9)))

# ---------------------------------------------------------------- The graph Transformer with less memory
EDGE_CHUNK = 500_000

def portions(n):
    return [slice(s, s + EDGE_CHUNK) for s in range(0, n, EDGE_CHUNK)]

class EdgeScore(torch.autograd.Function):
    """Score of every line = (query of the target) x (key of the source) x (weight of the kind of line)."""
    @staticmethod
    def forward(ctx, k, q, W, p, src, dst):
        ctx.save_for_backward(k, q, W, p, src, dst)
        key, out = torch.einsum("nhd,hdf->nhf", k, W), k.new_empty(len(src), k.size(1))
        for s in portions(len(src)):
            out[s] = (key[src[s]] * q[dst[s]]).sum(-1)
        return out.mul_(p / math.sqrt(k.size(2)))

    @staticmethod
    def backward(ctx, g):
        k, q, W, p, src, dst = ctx.saved_tensors
        key = torch.einsum("nhd,hdf->nhf", k, W)
        g_key, g_q, g_p = torch.zeros_like(key), torch.zeros_like(q), torch.zeros_like(p)
        for s in portions(len(src)):
            a, b, part = src[s], dst[s], g[s] / math.sqrt(k.size(2))
            key_a, q_b = key[a], q[b]
            g_p += (part * (key_a * q_b).sum(-1)).sum(0, keepdim=True)
            part = (part * p).unsqueeze(-1)
            g_key.index_add_(0, a, part * q_b)
            g_q.index_add_(0, b, part * key_a)
        return torch.einsum("nhf,hdf->nhd", g_key, W), g_q, torch.einsum("nhd,nhf->hdf", k, g_key), g_p, None, None

class GroupSoftmax(torch.autograd.Function):
    """Change the scores of all lines that end at the same point into shares that add up to 1."""
    @staticmethod
    def forward(ctx, x, dst, n):
        top = x.new_full((n, x.size(1)), -math.inf).index_reduce_(0, dst, x, "amax")
        share = (x - top[dst]).exp_()
        share /= x.new_zeros(n, x.size(1)).index_add_(0, dst, share)[dst] + 1e-16
        ctx.save_for_backward(share, dst)
        ctx.n = n
        return share

    @staticmethod
    def backward(ctx, g):
        share, dst = ctx.saved_tensors
        g = share * g
        return g - share * g.new_zeros(ctx.n, g.size(1)).index_add_(0, dst, g)[dst], None, None

class EdgeSum(torch.autograd.Function):
    """Add up the messages that arrive at every point, multiplied by their shares."""
    @staticmethod
    def forward(ctx, v, W, share, src, dst, n):
        ctx.save_for_backward(v, W, share, src, dst)
        value, out = torch.einsum("nhd,hdf->nhf", v, W), v.new_zeros(n, *v.shape[1:])
        for s in portions(len(src)):
            out.index_add_(0, dst[s], value[src[s]] * share[s].unsqueeze(-1))
        return out

    @staticmethod
    def backward(ctx, g):
        v, W, share, src, dst = ctx.saved_tensors
        value = torch.einsum("nhd,hdf->nhf", v, W)
        g_value, g_share = torch.zeros_like(value), torch.empty_like(share)
        for s in portions(len(src)):
            a, g_b = src[s], g[dst[s]]
            g_share[s] = (value[a] * g_b).sum(-1)
            g_value.index_add_(0, a, g_b * share[s].unsqueeze(-1))
        return torch.einsum("nhf,hdf->nhd", g_value, W), torch.einsum("nhd,nhf->hdf", v, g_value), g_share, None, None, None

def lean(function, *inputs):
    """Do not keep the numbers in between. Calculate them again in the backward step."""
    return checkpoint(function, *inputs, use_reentrant=False) if torch.is_grad_enabled() else function(*inputs)

class LeanHGTConv(HGTConv):
    def forward(self, x, edges):
        H, T = self.heads, len(self.edge_types)
        def part(kind, points, which):                              # 0 = key, 1 = query, 2 = value of every point
            line, rows = self.kqv_lin.lins[kind], slice(which * self.out_channels, (which + 1) * self.out_channels)
            return F.linear(points, line.weight[rows], line.bias[rows]).view(len(points), H, -1)
        def one_kind(kind, points, *sources):                       # new vectors for all points of one kind
            lines = [(torch.arange(H, device=points.device) * T + i, e) for i, e in enumerate(self.edge_types) if e[2] == kind]
            query = part(kind, points, 1)
            score = torch.cat([EdgeScore.apply(part(e[0], s, 0), query, self.k_rel.weight[rows], self.p_rel["__".join(e)], *edges[e])
                               for (rows, e), s in zip(lines, sources)])
            share = GroupSoftmax.apply(score, torch.cat([edges[e][1] for _, e in lines]), len(points))
            del score, query
            total = sum(EdgeSum.apply(part(e[0], s, 2), self.v_rel.weight[rows], a, *edges[e], len(points))
                        for (rows, e), s, a in zip(lines, sources, share.split([edges[e].size(1) for _, e in lines])))
            new, keep = self.out_lin.lins[kind](F.gelu(total.flatten(1))), self.skip[kind].sigmoid()
            return keep * new + (1 - keep) * points
        return {kind: lean(one_kind, kind, points, *[x[e[0]] for e in self.edge_types if e[2] == kind]) for kind, points in x.items()}

class HGTRegressor(nn.Module):
    """The graph Transformer with two output heads. Every layer can sit on its own GPU."""
    def __init__(self, metadata, in_dims, hidden, heads, layers, dropout, conv=LeanHGTConv):
        super().__init__()
        self.dropout = dropout
        self.lin_in = nn.ModuleDict({nt: nn.Linear(d, hidden) for nt, d in in_dims.items()})
        self.norms_in = nn.ModuleDict({nt: nn.LayerNorm(hidden) for nt in in_dims})
        self.convs = nn.ModuleList([conv(hidden, hidden, metadata, heads=heads) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.ModuleDict({nt: nn.LayerNorm(hidden) for nt in in_dims}) for _ in range(layers)])
        head = lambda: nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden), nn.Dropout(dropout),
                                     nn.Linear(hidden, 1))
        self.review_head = head()
        self.user_head = head()
        self.places = [DEVICES[0]] * layers

    def spread(self, places):
        """Put layer i on places[i]."""
        self.places = places
        self.lin_in.to(places[0]); self.norms_in.to(places[0])
        for conv, norm, place in zip(self.convs, self.norms, places):
            conv.to(place); norm.to(place)
        self.review_head.to(places[-1]); self.user_head.to(places[-1])
        return self

    def forward(self, x, edges, return_embeddings=False):
        x = {nt: lean(lambda t, nt=nt: F.gelu(self.norms_in[nt](self.lin_in[nt](t))), x[nt]) for nt in self.lin_in}
        for conv, norm_dict, place, lines in zip(self.convs, self.norms, self.places, edges):
            x = {nt: t.to(place) for nt, t in x.items()}
            x_new = conv(x, lines)
            x = {nt: lean(lambda a, b, norm=norm_dict[nt]: F.gelu(norm(a + b)), x_new[nt], x[nt]) for nt in x_new}
            x = {nt: F.dropout(v, p=self.dropout, training=self.training) for nt, v in x.items()}
        r = self.review_head(x["review"]).squeeze(-1)
        u = self.user_head(x["user"]).squeeze(-1)
        return (r, u, x) if return_embeddings else (r, u)

PLACES = [DEVICES[min(i, len(DEVICES) - 1)] for i in range(LAYERS)]                    # the GPU of every layer
HOME = PLACES[-1]                                                                      # the scores are calculated on the last GPU

def on_every_place(edges, places=None):
    """One copy of the lines for every GPU that has a layer."""
    places = places or PLACES
    copies = {place: {e: t.to(place) for e, t in edges.items()} for place in set(places)}
    return [copies[place] for place in places]

def mmd_fast(pred, target, sigmas=(0.01, 0.05, 0.1, 0.5), step=1e-5):
    pred, target = pred.double(), target.double()
    low = min(pred.min().item(), target.min().item())
    size = int((max(pred.max().item(), target.max().item()) - low) / step) + 2
    def scale(x):                                                   # every value is shared by its two nearest positions
        place = (x - low) / step
        left = place.detach().floor().long()
        right_share = place - left
        grid = x.new_zeros(size)
        return grid.index_add(0, left, 1 - right_share).index_add(0, left + 1, right_share) / len(x)
    difference = scale(pred) - scale(target)
    length = 2 ** math.ceil(math.log2(size + 6 * max(sigmas) / step))
    distance = torch.arange(length, device=pred.device, dtype=torch.float64)
    distance = torch.minimum(distance, length - distance) * step
    kernel = sum(torch.exp(-distance ** 2 / (2 * s ** 2)) for s in sigmas) / len(sigmas)
    blurred = torch.fft.irfft(torch.fft.rfft(difference, length) * torch.fft.rfft(kernel).real, length)[:size]
    return (difference * blurred).sum().float()

def user_goals(score, who, n_users, deg):
    count = torch.bincount(who, minlength=n_users).float()
    mean = score.new_zeros(n_users).index_add_(0, who, score) / count
    spread = score.new_zeros(n_users).index_add_(0, who, (score - mean[who]) ** 2) / (count - 1).clamp(min=1)
    goal = 0.5 * mean + 0.3 * (-spread.sqrt()) + 0.2 * deg
    return standardize(torch.where(count < 2, torch.zeros_like(goal), goal))

# ---------------------------------------------------------------- Do the new versions give the same numbers?
rng = np.random.default_rng(42)
torch.manual_seed(42)
KINDS = ["review", "user", "aspect"]
LINES = [("user", "writes", "review"), ("review", "rev_writes", "user"), ("review", "similar", "review"),
         ("review", "mentions", "aspect"), ("aspect", "mentioned_by", "review"), ("user", "sim_user", "user")]
SETUP = (KINDS, LINES)
place, sizes, saved_chunk = DEVICES[0], dict(review=600, user=80, aspect=20), EDGE_CHUNK
EDGE_CHUNK = 1000                                                   # small portions, so that several portions are tested

small_edges = {e: torch.stack([torch.randint(sizes[e[0]], (m,)), torch.randint(sizes[e[2]], (m,))])
               for e, m in zip(LINES, (600, 600, 4000, 5000, 5000, 300))}
small_x = {kind: torch.randn(n, 384, device=place) for kind, n in sizes.items()}
answers = []
for version, places in ((HGTConv, [place] * LAYERS), (LeanHGTConv, PLACES)):            # the normal layer of the library on one GPU, ours on two
    torch.manual_seed(42)
    small = HGTRegressor(SETUP, {kind: 384 for kind in KINDS}, HIDDEN, HEADS, LAYERS, DROPOUT, conv=version).spread(places).eval()
    r, u = small(small_x, on_every_place(small_edges, places))
    ((r ** 2).mean() + (u ** 2).mean()).backward()
    answers.append([r.detach().cpu(), u.detach().cpu()] + [(torch.zeros_like(p) if p.grad is None else p.grad).cpu()
                                                                 for p in small.parameters()])
relative = lambda a, b: float((a - b).abs().max() / (a.abs().max() + 1e-12))
LOG["differences"]["graph Transformer"] = max(relative(a, b) for a, b in zip(*answers))
EDGE_CHUNK = saved_chunk

a, b = (torch.randn(2000, device=place) * 0.7).requires_grad_(), torch.randn(2000, device=place)
values = [f(a, b) for f in (mmd_loss, mmd_fast)]
slopes = [torch.autograd.grad(v, a)[0] for v in values]
LOG["differences"]["distribution loss"] = max(relative(*[v.detach() for v in values]), relative(*slopes))

score, who, deg = torch.randn(500, device=place), torch.randint(0, 90, (500,), device=place), torch.rand(90, device=place)
goal = torch.zeros(90, device=place)
for u in range(90):                                                 # the simple loop
    r = torch.where(who == u)[0]
    if r.numel() >= 2:
        goal[u] = 0.5 * score[r].mean() + 0.3 * (-score[r].std()) + 0.2 * deg[u]
LOG["differences"]["user goals"] = relative(standardize(goal), user_goals(score, who, 90, deg))
for name, value in LOG["differences"].items():
    say(f"Largest relative difference to the simple version, {name}: {value:.1e}")
if max(LOG["differences"].values()) > 0.01:
    raise RuntimeError("The fast version does not agree with the simple version. Please do not use this result.")
del small, answers, small_x, small_edges

# ---------------------------------------------------------------- Rehearsal with the full size
def new_model(in_dims):
    model = HGTRegressor(SETUP, in_dims, HIDDEN, HEADS, LAYERS, DROPOUT).spread(PLACES)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    return model, EMA(model, EMA_DECAY), opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

def training_round(model, ema, opt, sched, x, edges, y_z, tr, va, who, deg):
    model.train(); opt.zero_grad()
    rev, usr = model(x, edges)
    loss_fit = F.mse_loss(rev[tr], y_z[tr])
    loss_var = variance_loss(rev[tr], y_z[tr])
    loss_mmd = mmd_fast(rev[tr], y_z[tr])
    with torch.no_grad():
        teacher, _ = ema(x, edges)
        goals = user_goals(teacher, who, len(usr), deg)
    loss_user = F.mse_loss(usr, goals)
    (loss_fit + W_VAR * loss_var + W_MMD * loss_mmd + W_USER * loss_user).backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    ema.update(model)
    model.eval()
    with torch.no_grad():
        val = F.mse_loss(model(x, edges)[0][va], y_z[va]).item()
    return dict(fit=loss_fit.item(), variance=loss_var.item(), distribution=loss_mmd.item(), user=loss_user.item(),
                spread=(rev[tr].std() / y_z[tr].std()).item(), control=val)

def rehearsal():
    n = dict(review=N, user=U, aspect=60)
    pick = lambda kind, m: torch.randint(n[kind], (m,))
    mentions = torch.stack([pick("review", 15 * N), pick("aspect", 15 * N)])
    writes = torch.stack([torch.from_numpy(WHO), torch.arange(N)])
    edges = on_every_place({("user", "writes", "review"): writes, ("review", "rev_writes", "user"): writes.flip(0),
                            ("review", "similar", "review"): torch.stack([pick("review", 10 * N), pick("review", 10 * N)]),
                            ("review", "mentions", "aspect"): mentions, ("aspect", "mentioned_by", "review"): mentions.flip(0),
                            ("user", "sim_user", "user"): torch.stack([pick("user", 10 * U), pick("user", 10 * U)])})
    x = {kind: torch.randn(m, 384, device=PLACES[0]) for kind, m in n.items()}
    parts = new_model({kind: 384 for kind in KINDS})
    cut = int(0.8 * N)
    begin = time.time()
    training_round(*parts, x, edges, torch.randn(N, device=HOME), torch.arange(cut, device=HOME), torch.arange(cut, N, device=HOME),
                   torch.from_numpy(WHO).to(HOME), torch.rand(U, device=HOME))
    return time.time() - begin

for EDGE_CHUNK in (500_000, 250_000, 125_000):
    seconds = None
    try:
        seconds = rehearsal()
    except torch.OutOfMemoryError:
        say(f"The memory is too small with portions of {EDGE_CHUNK:,} lines")
    free_memory()
    if seconds is not None:
        break
else:
    say("THE GPU MEMORY IS TOO SMALL for the graph Transformer. This part is now calculated on the processor. It needs several hours")
    EDGE_CHUNK = 500_000
    PLACES, HOME = [torch.device("cpu")] * LAYERS, torch.device("cpu")
    seconds = rehearsal()

LOG["rehearsal"] = dict(seconds_per_round=round(seconds, 1), edge_chunk=EDGE_CHUNK)
if torch.cuda.is_available():
    LOG["rehearsal"]["gpu_memory_gb"] = [round(torch.cuda.max_memory_allocated(d) / 1e9, 1) for d in DEVICES]
    say(f"Rehearsal passed. Largest memory use of the GPUs: {LOG['rehearsal']['gpu_memory_gb']} GB")
say(f"One training round takes {seconds:.0f} seconds, so {EPOCHS} rounds take at most about {seconds * EPOCHS / 60:.0f} minutes")

# ---------------------------------------------------------------- Read every text
NLP = spacy.load("en_core_web_sm", exclude=["ner", "parser"])
VADER = SentimentIntensityAnalyzer()

def read_texts(begin):
    texts = TEXTS[begin:begin + 1000]
    nouns = []
    for doc in NLP.pipe(texts, batch_size=64):
        words = (t.lemma_.lower() for t in doc if t.pos_ in ("NOUN", "PROPN") and len(t.text) > 3)
        nouns.append(list(dict.fromkeys(w for w in words if w not in DOMAIN_STOPWORDS and not w.isnumeric())))
    numbers = [(lexical_quality(t), abs(VADER.polarity_scores(t)["compound"]), ttr(t)) for t in texts]
    return nouns, np.array(numbers)

NOUNS, numbers, begin = [], [], time.time()
portions_of_texts = range(0, N, 1000)
many = "fork" in mp.get_all_start_methods()                         # Linux: all processor cores. Windows: one after another (slower)
with mp.get_context("fork").Pool(os.cpu_count()) if many else contextlib.nullcontext() as pool:
    results = pool.imap(read_texts, portions_of_texts) if many else map(read_texts, portions_of_texts)
    for k in range(1, len(portions_of_texts) + 1):
        a, b = results.next(timeout=900) if many else next(results)                                   # stop with an error if a process hangs
        NOUNS += a
        numbers.append(b)
        if k % max(1, len(portions_of_texts) // 10) == 0 or k == len(portions_of_texts):
            say(f"   texts: {len(NOUNS):,} of {N:,}, about {(time.time() - begin) / k * (len(portions_of_texts) - k) / 60:.0f} minutes left")
lex, sent, different_words = np.concatenate(numbers).T
assert len(NOUNS) == len(lex) == N
say(f"All texts are read: {np.mean([len(a) for a in NOUNS]):.1f} nouns per review")

# ---------------------------------------------------------------- Change the reviews into vectors
try:
    ENCODERS = [SentenceTransformer(ENCODER, device=str(d)).eval() for d in DEVICES]
except Exception as e:
    raise RuntimeError("The language model could not be loaded. Check the internet connection. In an online notebook, the internet must be switched on in its settings. "
                       f"Details: {type(e).__name__}: {str(e)[:200]}") from None

@torch.inference_mode()
def embed(texts, gpu, batch):
    model, place = ENCODERS[gpu], DEVICES[gpu]
    order = np.argsort([-len(t) for t in texts], kind="stable")
    result = None
    for s in range(0, len(texts), batch):
        rows = order[s:s + batch]
        inputs = model.tokenizer([texts[i] for i in rows], padding=True, truncation=True, max_length=model.max_seq_length,
                                 return_tensors="pt").to(place)
        vectors = F.normalize(model(dict(inputs))["sentence_embedding"].float(), dim=1)
        if result is None:
            result = torch.empty(len(texts), vectors.size(1), device=place)
        result[torch.from_numpy(rows).to(place)] = vectors
    return result

def embed_all(texts, batch, name, part=20_000):
    table = np.empty((len(texts), len(embed(["test"], 0, 1)[0])), dtype=np.float32)
    def fill(s, gpu):
        table[s:s + part] = embed(texts[s:s + part], gpu, batch).cpu().numpy()
    on_all_gpus(fill, range(0, len(texts), part), name)
    return table

review_vectors = embed_all(TEXTS, 128, "review vectors")
SIZE = review_vectors.shape[1]
say(f"Review vectors: {review_vectors.shape}")

# ---------------------------------------------------------------- Find the key phrases of every review
ANALYZE = CountVectorizer(ngram_range=(1, 2), stop_words="english").build_analyzer()

@torch.inference_mode()
def best_phrases(document, phrases, usable, top_n=8, diversity=0.5):
    """MMR for many reviews. document: reviews x 384, phrases: reviews x phrases x 384."""
    similarity = torch.einsum("bcd,bd->bc", phrases, document)
    open_ = usable.clone()
    nearest = torch.full_like(similarity, -math.inf)                # similarity to the phrases that are already taken
    row, picked = torch.arange(len(document), device=document.device), []
    for step in range(top_n):
        value = similarity if step == 0 else (1 - diversity) * similarity - diversity * nearest
        best = value.masked_fill(~open_, -math.inf).argmax(1)
        picked.append(torch.where(open_.any(1), best, -1))
        open_[row, best] = False
        nearest = torch.maximum(nearest, torch.einsum("bcd,bd->bc", phrases, phrases[row, best]))
    picked = torch.stack(picked, 1)
    return picked.cpu().numpy(), similarity.gather(1, picked.clamp(min=0)).cpu().numpy()

def key_phrases(rows, gpu):
    place = DEVICES[gpu]
    lists = [sorted(set(ANALYZE(TEXTS[i]))) for i in rows]
    names = sorted({p for l in lists for p in l})
    if not names:
        return [[] for _ in rows]
    number = {p: j for j, p in enumerate(names)}
    table = embed(names, gpu, 1024)
    lengths = np.array([len(l) for l in lists])
    order, result, s = np.argsort(lengths, kind="stable"), [[] for _ in rows], int((lengths == 0).sum())
    while s < len(order):                                           # reviews with a similar number of phrases go together
        e = s + 1
        while e < len(order) and (e + 1 - s) * lengths[order[e]] <= 300_000:
            e += 1
        group = order[s:e]
        ids = np.full((len(group), lengths[group].max()), -1)
        for j, r in enumerate(group):
            ids[j, :lengths[r]] = [number[p] for p in lists[r]]
        usable = torch.from_numpy(ids >= 0).to(place)
        vectors = table[torch.from_numpy(ids.clip(min=0)).to(place)]
        document = torch.from_numpy(review_vectors[[rows[r] for r in group]]).to(place)
        picked, similarity = best_phrases(document, vectors, usable)
        for j, r in enumerate(group):
            found = sorted(((round(float(v), 4), int(c)) for c, v in zip(picked[j], similarity[j]) if c >= 0), key=lambda t: -t[0])
            result[r] = [lists[r][c] for v, c in found if v > 0.35 and lists[r][c] not in DOMAIN_STOPWORDS]
        s = e
    return result

parts = [range(s, min(s + 20_000, N)) for s in range(0, N, 20_000)]
PHRASES = [p for part in on_all_gpus(key_phrases, parts, "key phrases") for p in part]
free_memory()
say(f"Key phrases are ready: {np.mean([len(p) for p in PHRASES]):.1f} per review")

# ---------------------------------------------------------------- Compare the aspects with the simple version
extract, _ = build_aspect_extractor(ENCODERS[0])
rows = np.sort(rng.choice(N, size=min(300, N), replace=False))
same = total = equal_reviews = 0
for i in rows:
    theirs, ours = {a for a, _, _ in extract(TEXTS[i])}, set(PHRASES[i]) | set(NOUNS[i])
    same += len(theirs & ours); total += len(theirs | ours); equal_reviews += theirs == ours
LOG["aspects_agree"] = same / max(total, 1)
say(f"Aspects of {len(rows)} reviews: {LOG['aspects_agree']:.1%} agree with the simple version; "
    f"{equal_reviews / len(rows):.1%} of the reviews are completely equal")
example = max(rows[:50], key=lambda i: 80 < len(TEXTS[i]) < 300)
print("\nExample review:", TEXTS[example][:300])
print("Key phrases:   ", ", ".join(PHRASES[example]))
print("Nouns:         ", ", ".join(NOUNS[example]))
del extract

# ---------------------------------------------------------------- Put the aspects into 60 groups
def k_means(X, K, seed=42, starts=10, most_rounds=300):
    """X is moved so that its average is 0 (in place, to save memory). The result is label, centres, error."""
    X -= X.mean(0)
    length = torch.einsum("ij,ij->i", X, X)
    limit = length.mean().item() / X.size(1) * 1e-4
    random = np.random.RandomState(seed)
    distance = lambda C: (length + (C ** 2).sum(1, keepdim=True) - 2 * C @ X.T).clamp_(min=0)
    nearest = lambda C: (X @ C.T - 0.5 * (C ** 2).sum(1)).argmax(1)
    best = (None, None, math.inf)
    for _ in range(starts):
        chosen = [random.choice(len(X), p=np.full(len(X), 1 / len(X)))]          # k-means++ start
        closest = distance(X[chosen])[0]
        while len(chosen) < K:
            draws = random.uniform(size=2 + int(np.log(K))) * closest.sum(dtype=torch.float64).item()
            options = torch.searchsorted(closest.cumsum(0, dtype=torch.float64), torch.from_numpy(draws).to(X.device)).clamp(max=len(X) - 1)
            new = torch.minimum(closest, distance(X[options]))
            winner = new.sum(1, dtype=torch.float64).argmin()
            closest = new[winner]
            chosen.append(options[winner].item())
        C, old = X[chosen], None
        for _ in range(most_rounds):
            label = nearest(C)
            count = torch.bincount(label, minlength=K).unsqueeze(1)
            moved = torch.where(count > 0, torch.zeros_like(C).index_add_(0, label, X) / count.clamp(min=1), C)
            shift, C = ((moved - C) ** 2).sum().item(), moved
            if old is not None and torch.equal(label, old):
                break
            if shift <= limit:
                label = nearest(C)
                break
            old = label
        error = sum(((x - C[l]) ** 2).sum(dtype=torch.float64).item() for x, l in zip(X.split(200_000), label.split(200_000)))
        if error < best[2]:
            best = (label, C, error)
    return best

number, flat, owner_count = {}, array("i"), np.empty(N, dtype=np.int64)
for i in range(N):
    aspects = dict.fromkeys(PHRASES[i] + NOUNS[i])
    owner_count[i] = len(aspects)
    flat.extend(number.setdefault(a, len(number)) for a in aspects)
found = list(number)
order = sorted(range(len(found)), key=found.__getitem__)
names = [found[j] for j in order]
new_number = np.empty(len(found), dtype=np.int64)
new_number[order] = np.arange(len(found))
flat = new_number[np.frombuffer(flat, dtype=np.int32)]
owner = np.repeat(np.arange(N), owner_count)
del number, found, order, new_number, NOUNS, PHRASES
say(f"{len(names):,} different aspects, {len(flat) / N:.1f} per review")

aspect_vectors = embed_all(names, 1024, "aspect vectors", part=100_000)
K = min(60, max(10, len(names) // 25))
some = np.sort(rng.choice(len(names), size=min(4000, len(names)), replace=False))
theirs = KMeans(n_clusters=K, random_state=42, n_init=10).fit(aspect_vectors[some])
label, _, error = k_means(torch.tensor(aspect_vectors[some], device=DEVICES[0]), K)
LOG["k_means"] = dict(same_groups=float(adjusted_rand_score(theirs.labels_, label.cpu().numpy())), error_ratio=error / theirs.inertia_)
say(f"k-means test on {len(some):,} aspects: agreement with sklearn {LOG['k_means']['same_groups']:.3f} (1 = the same groups), "
    f"error {LOG['k_means']['error_ratio']:.4f} times the error of sklearn")

X = torch.tensor(aspect_vectors, device=DEVICES[0])
average = X.mean(0)
label, C, _ = k_means(X, K)
C = F.normalize(C + average, dim=1)                                 # closeness of every aspect to the middle of its group
closeness = torch.cat([((x + average) * C[l]).sum(1) for x, l in zip(X.split(200_000), label.split(200_000))]).cpu().numpy()
label = label.cpu().numpy()
middle = [np.flatnonzero(label == c)[closeness[label == c].argmax()] for c in range(K) if (label == c).any()]
group_names = sorted(names[m] for m in middle)
position = {name: j for j, name in enumerate(group_names)}
group_of_label = np.full(K, -1)
for m in middle:
    group_of_label[label[m]] = position[names[m]]
flat_group = group_of_label[label[flat]]
group_vectors = aspect_vectors[[np.searchsorted(names, g) for g in group_names]]
LOG["aspects"] = dict(different=len(names), per_review=len(flat) / N, groups=len(group_names), group_names=group_names)
say(f"{len(names):,} aspects are now in {len(group_names)} groups, for example: {', '.join(group_names[::max(1, len(group_names) // 12)])}")
del X, C, aspect_vectors
free_memory()

# ---------------------------------------------------------------- Text score and reference score
def five_nearest(vectors, name):
    tables = [torch.from_numpy(vectors).to(d) for d in DEVICES]
    @torch.inference_mode()
    def part(s, gpu):
        table = tables[gpu]
        query = table[s:s + 512]
        similarity = query @ table.T
        similarity[torch.arange(len(query)), torch.arange(s, s + len(query))] = 0        # not the review itself
        top = similarity.topk(5, dim=1)
        return top.indices.cpu().numpy(), top.values.cpu().numpy()
    results = on_all_gpus(part, range(0, len(vectors), 512), name)
    return np.concatenate([r[0] for r in results]), np.concatenate([r[1] for r in results])

def richness(vectors, top5):
    total = vectors.sum(0, dtype=np.float64)
    average = (vectors @ total - np.einsum("ij,ij->i", vectors, vectors)) / len(vectors)
    return 0.6 * top5.mean(1) + 0.4 * average

rows = rng.choice(N, size=min(2000, N), replace=False)
matrix = review_vectors[rows] @ review_vectors[rows].T; np.fill_diagonal(matrix, 0)       # the simple version
theirs = 0.6 * np.sort(matrix, axis=1)[:, -5:].mean(1) + 0.4 * matrix.mean(1)
ours = richness(review_vectors[rows], five_nearest(review_vectors[rows], "test")[1])
LOG["differences"]["richness"] = float(np.abs(ours - theirs).max())
say(f"Largest difference to the simple version of the richness on {len(rows):,} reviews: {LOG['differences']['richness']:.1e}")

review_near, review_similarity = five_nearest(review_vectors, "similar reviews")
pairs = np.unique(owner * len(group_names) + flat_group)
group_count = np.bincount(pairs // len(group_names), minlength=N)
measurements = np.column_stack([richness(review_vectors, review_similarity), group_count, lex, sent, different_words])
scaler = MinMaxScaler().fit(measurements)
scaled = scaler.transform(measurements)
text_score = scaled @ np.array([0.30, 0.25, 0.15, 0.15, 0.15])
reference = external_proxy_label(pd.DataFrame({"review_text": TEXTS}))
LOG["text_score"] = dict(mean=float(text_score.mean()), std=float(text_score.std()),
                         spearman_with_reference=float(spearmanr(text_score, reference).statistic))
say(f"Text score: average {text_score.mean():.3f}, spread {text_score.std():.3f}; "
    f"rank correlation with the reference score {LOG['text_score']['spearman_with_reference']:.3f}")
ranges = pd.DataFrame(np.percentile(scaled, [1, 50, 99], axis=0).T.round(3), columns=["1% of reviews are below", "Middle", "1% of reviews are above"])
ranges.insert(0, "Measurement (scaled to 0-1)", ["Richness", "Aspect groups", "Readability", "Feelings", "Different words"])
LOG["measurements"] = ranges.to_dict("records")
del scaled
free_memory()
show(ranges)

# ---------------------------------------------------------------- Build the graph
user_vectors = np.zeros((U, SIZE), dtype=np.float64)
np.add.at(user_vectors, WHO, review_vectors)
user_vectors = (user_vectors / np.bincount(WHO, minlength=U)[:, None]).astype(np.float32)
unit = user_vectors / np.maximum(np.linalg.norm(user_vectors, axis=1, keepdims=True), 1e-12)
user_near, user_similarity = five_nearest(unit, "similar users")

def both_ways(near, similarity, limit):
    i, c = np.nonzero(similarity > limit)
    j = near[i, c]
    return torch.from_numpy(np.stack([np.r_[i, j], np.r_[j, i]]).astype(np.int64))

writes = torch.from_numpy(np.stack([WHO.astype(np.int64), np.arange(N)]))
mentions = torch.from_numpy(np.stack([owner, flat_group]).astype(np.int64))
graph = {("user", "writes", "review"): writes, ("review", "rev_writes", "user"): writes.flip(0),
         ("review", "similar", "review"): both_ways(review_near, review_similarity, 0.3),
         ("review", "mentions", "aspect"): mentions, ("aspect", "mentioned_by", "review"): mentions.flip(0),
         ("user", "sim_user", "user"): both_ways(user_near, user_similarity, 0.4)}
LOG["graph"] = {"points": dict(review=N, user=U, aspect=len(group_names)), "lines": {" - ".join(e): t.size(1) for e, t in graph.items()}}
for e, t in graph.items():
    print(f"{e[0]:>7} - {e[1]:<13} {t.size(1):>12,} lines")
del review_near, review_similarity, user_near, user_similarity, unit, owner, flat, flat_group, pairs
ENCODERS.clear()
free_memory()

# ---------------------------------------------------------------- Train the graph Transformer
np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
x = {kind: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).to(PLACES[0])
     for kind, v in [("review", review_vectors), ("user", user_vectors), ("aspect", group_vectors)]}
edges = on_every_place(graph)
model, ema, opt, sched = new_model({kind: SIZE for kind in KINDS})

y_z = standardize(torch.tensor(text_score, dtype=torch.float, device=HOME))
deg = torch.log1p(graph[("user", "sim_user", "user")][0].bincount(minlength=U).float()).to(HOME)
deg = deg / (deg.max() + 1e-6)
train_rows, control_rows = train_test_split(np.arange(N), test_size=0.2, random_state=SEED)
tr, va, who = torch.from_numpy(train_rows).to(HOME), torch.from_numpy(control_rows).to(HOME), torch.from_numpy(WHO.astype(np.int64)).to(HOME)

best_val, bad, best_state, history, begin = float("inf"), 0, None, [], time.time()
for epoch in range(1, EPOCHS + 1):
    result = training_round(model, ema, opt, sched, x, edges, y_z, tr, va, who, deg)
    history.append(dict(epoch=epoch, **result))
    if result["control"] < best_val - 1e-4:
        best_val, bad, best_epoch = result["control"], 0, epoch
        best_state = {name: t.clone() for name, t in model.state_dict().items()}
    else:
        bad += 1
    if epoch % 10 == 0 or epoch == 1:
        say(f"round {epoch:3d}: error {result['fit']:.3f}, control error {result['control']:.3f}, spread {result['spread']:.2f}, "
            f"at most {(time.time() - begin) / epoch * (EPOCHS - epoch) / 60:.0f} minutes left")
    if bad >= 15:
        say(f"No improvement for 15 rounds: stop at round {epoch}")
        break
model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    graph_raw, _, points = model(x, edges, return_embeddings=True)
context = points["review"].detach()
graph_z = graph_raw.cpu().numpy()
graph_score = (graph_z - graph_z.min()) / (graph_z.max() - graph_z.min() + 1e-9)
LOG["training"] = dict(best_round=best_epoch, rounds=epoch, control_error=best_val, minutes=round((time.time() - begin) / 60, 1))
if torch.cuda.is_available():
    LOG["training"]["gpu_memory_gb"] = [round(torch.cuda.max_memory_allocated(d) / 1e9, 1) for d in DEVICES]
say(f"Graph Transformer is ready: best round {best_epoch}, control error {best_val:.3f} (1.0 = nothing learned)")
del ema, opt, sched, x, edges, points, graph_raw
free_memory()

# ---------------------------------------------------------------- Mix the two scores
fusion = UncertaintyFusion(ctx_dim=context.size(1), hidden=HIDDEN, dropout=DROPOUT).to(HOME)
opt_f = torch.optim.AdamW(fusion.parameters(), lr=LR, weight_decay=WD)
as_z = lambda a: torch.tensor((a - a.mean()) / (a.std() + 1e-6), dtype=torch.float, device=HOME)
text_t, graph_t, reference_t = as_z(text_score), as_z(graph_z), as_z(reference)

best_fv, bad, best_fusion = float("inf"), 0, None
for ep in range(1, FUSION_EPOCHS + 1):
    fusion.train(); opt_f.zero_grad()
    fused, w, _ = fusion(text_t, graph_t, context)
    entropy = -(w * torch.log(w + 1e-9)).sum(1).mean()
    loss = F.mse_loss(fused[tr], reference_t[tr]) + 0.3 * variance_loss(fused[tr], reference_t[tr]) - 0.005 * entropy
    loss.backward(); opt_f.step()
    fusion.eval()
    with torch.no_grad():
        v = F.mse_loss(fusion(text_t, graph_t, context)[0][va], reference_t[va]).item()
    if v < best_fv - 1e-5:
        best_fv, bad = v, 0
        best_fusion = {name: t.clone() for name, t in fusion.state_dict().items()}
    else:
        bad += 1
    if bad >= 12:
        break
fusion.load_state_dict(best_fusion)
fusion.eval()
with torch.no_grad():
    fused, w, _ = fusion(text_t, graph_t, context)
fused, shares = fused.cpu().numpy(), w.cpu().numpy()
quality = (fused - fused.min()) / (fused.max() - fused.min() + 1e-9)
LOG["fusion"] = dict(rounds=ep, control_error=best_fv, share_of_text_score=float(shares[:, 0].mean()))
say(f"Quality score is ready. Average share of the text score {shares[:, 0].mean():.2f}, of the graph score {shares[:, 1].mean():.2f}")

comparison = pd.DataFrame([dict(Score=name, **compute_metrics(s[control_rows], reference[control_rows]))
                           for name, s in [("Text score", text_score), ("Graph score", graph_score), ("Quality score", quality)]]).round(3)
LOG["quality_percentiles"] = dict(zip(["1%", "25%", "50%", "75%", "99%"], np.percentile(quality, [1, 25, 50, 75, 99]).round(3).tolist()))
LOG["compared_with_reference"] = comparison.to_dict("records")
show(comparison)

# ---------------------------------------------------------------- Does the quality score make sense?
order = np.argsort(quality, kind="stable")
places = [0.01, 0.02, 0.25, 0.50, 0.75, 0.98, 0.99]
examples = pd.DataFrame([(f"{p:.0%}", round(float(quality[i]), 2), len(TEXTS[i].split()), TEXTS[i][:200].replace("\n", " "))
                         for p, i in ((p, order[int(p * (N - 1))]) for p in places)],
                        columns=["Better than", "Quality", "Words", "Beginning of the review"])
show(examples, width=110)

# ---------------------------------------------------------------- Test 2: helpful votes
votes = reviews.helpful_vote.to_numpy()
n_words = np.fromiter((len(t.split()) for t in TEXTS), dtype=np.int64, count=N)
signals = {"Quality score": quality, "Text score": text_score, "Graph score": graph_score, "Reference score": reference, "Number of words": n_words}
votes_table = pd.DataFrame([(name, round(float(spearmanr(s, votes).statistic), 3), round(float(spearmanr(s, n_words).statistic), 3))
                            for name, s in signals.items()],
                           columns=["Score", "Rank correlation with helpful votes", "Rank correlation with the number of words"])
LOG["votes_test"] = votes_table.to_dict("records")
show(votes_table)

# ---------------------------------------------------------------- Automatic checks
checks = {
    "no validation or test review is used": left_out.isdisjoint(reviews.review_idx),
    "every review with text has a score": len(quality) == N and bool(np.isfinite(quality).all()),
    "the scores are between 0 and 1": bool(quality.min() >= 0 and quality.max() <= 1 and graph_score.min() >= 0 and graph_score.max() <= 1),
    "the scores are not all the same": bool(quality.std() > 0.01),
    "graph Transformer, loss and user goals agree with the simple versions":
        max(LOG["differences"][name] for name in ("graph Transformer", "distribution loss", "user goals")) < 1e-2,
    "the aspects agree with the simple version": LOG["aspects_agree"] > 0.95,
    "the aspect groups are as good as those of sklearn": LOG["k_means"]["error_ratio"] < 1.01,
    "the richness agrees with the simple version": LOG["differences"]["richness"] < 1e-4,
    "the graph Transformer learned something": best_val < 0.9,
    "the shares of both scores add up to 1": bool(np.allclose(shares.sum(1), 1, atol=1e-4)),
}
failed = print_checks(checks)

# ---------------------------------------------------------------- Statistics and figure
stats = pd.DataFrame([
    ("Reviews with a quality score", f"{N:,}"),
    ("Reviews without text (quality 0)", f"{int((training & ~with_text).sum()):,}"),
    ("Different aspects", f"{LOG['aspects']['different']:,}"),
    ("Aspects per review", f"{LOG['aspects']['per_review']:.1f}"),
    ("Aspect groups", f"{len(group_names)}"),
    ("Lines in the graph", f"{sum(LOG['graph']['lines'].values()):,}"),
    ("Best training round", f"{best_epoch} of {epoch}"),
    ("Control error of the graph Transformer (1 = nothing learned)", f"{best_val:.3f}"),
    ("Average share of the text score / graph score", f"{shares[:, 0].mean():.2f} / {shares[:, 1].mean():.2f}"),
    ("Quality score (mean / standard deviation)", f"{quality.mean():.3f} / {quality.std():.3f}"),
    ("Correlation of quality with the reference score", f"{comparison.spearman.iloc[2]:.3f}"),
    ("Correlation of quality with helpful votes", f"{votes_table.iloc[0, 1]:.3f}"),
    ("Correlation of the number of words with helpful votes", f"{votes_table.iloc[4, 1]:.3f}"),
], columns=["Statistic", LABEL])
LOG["statistics"] = dict(zip(stats.Statistic, stats[LABEL]))
show(stats)

# ---------------------------------------------------------------- Figure
fig, ax = plt.subplots(1, 3, figsize=(15, 4))

edges_ = np.linspace(0, 1, 26)
ax[0].bar(edges_[:-1], np.histogram(quality, edges_)[0] / N * 100, width=0.04, align="edge", color=BLUE, edgecolor="white", linewidth=0.8)
ax[0].set(title="Quality score of the reviews", xlabel="Quality (0 to 1)", ylabel="Share of reviews (%)", xlim=(0, 1))

labels = ["0", "1", "2", "3–5", "6–10", "11–50", "51+"]
groups = pd.cut(pd.Series(votes), [-1, 0, 1, 2, 5, 10, 50, np.inf], labels=labels)
means = pd.Series(quality).groupby(groups, observed=False).mean().reindex(labels)
bars = ax[1].bar(labels, means.fillna(0), color=BLUE, width=0.7)
ax[1].bar_label(bars, labels=["" if np.isnan(m) else f"{m:.2f}" for m in means], padding=2, fontsize=9)
ax[1].set(title="Helpful votes and quality", xlabel="Helpful votes of the review", ylabel="Average quality", ylim=(0, 1.15 * means.max()))

log = pd.DataFrame(history)
ax[2].plot(log.epoch, log.control, color=BLUE, linewidth=2)
ax[2].plot(best_epoch, best_val, "o", color=BLUE, markersize=7)
ax[2].annotate(f"best: {best_val:.2f}", (best_epoch, best_val), xytext=(-8, 10), textcoords="offset points", ha="right", fontsize=9)
ax[2].set(title="Training of the graph Transformer", xlabel="Training round", ylabel="Error on the control reviews", ylim=(0, None))
for a in ax:
    a.grid(axis="y", color=GREY, linewidth=0.6)
    a.set_axisbelow(True)
fig.suptitle(f"{LABEL}: review quality", fontsize=12, color=INK)
fig.tight_layout()
save_figure(fig, "fig_quality")

# ---------------------------------------------------------------- Save the files
scores = pd.DataFrame(dict(review_idx=reviews.review_idx, quality=quality, text_score=text_score, graph_score=graph_score,
                           reference_score=reference, share_text=shares[:, 0], share_graph=shares[:, 1]))
scores = scores.astype({c: np.float32 for c in scores.columns if c != "review_idx"})
result = all_reviews[["review_idx", "user_idx", "item_idx", "part"]].assign(has_quality=with_text).merge(scores, on="review_idx", how="left")
result = result.fillna({c: 0 for c in scores.columns if c != "review_idx"})
assert len(result) == len(all_reviews) and result.review_idx.is_unique
result.to_parquet(OUT_DIR / "review_quality.parquet", index=False)
on_cpu = lambda state: {name: t.cpu() for name, t in state.items()}
torch.save(dict(model=on_cpu(best_state), fusion=on_cpu(best_fusion), group_names=group_names, group_vectors=group_vectors,
                measurement_min=scaler.data_min_, measurement_max=scaler.data_max_, encoder=ENCODER,
                scales=dict(text=(text_score.mean(), text_score.std()), graph=(graph_z.mean(), graph_z.std()),
                            fused=(fused.min(), fused.max()))), OUT_DIR / "quality_model.pt")

stats.to_csv(REPORT / "table_quality.csv", index=False)
votes_table.to_csv(REPORT / "table_quality_votes.csv", index=False)
examples.to_csv(REPORT / "quality_examples.csv", index=False)
log.to_csv(REPORT / "quality_training_log.csv", index=False)
finish("quality", only_training=True, seed=SEED, encoder=ENCODER, devices=[str(d) for d in DEVICES], torch=torch.__version__, spacy=spacy.__version__)
