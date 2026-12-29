"""STEP 7: the graph and the rings.

Points: users, products, categories. Lines: a review connects a user and a product, and a product is connected with its category.
Ring k of a user (or product) contains the points that are exactly k lines away. In every group of a ring, the 16 points with the
strongest connection stay.

Only the training reviews are lines. The rings are calculated for 11 graphs: 10 for the training, and 1 with all training reviews. The last
one is used for the validation and for the test. In a training graph, one training review of every user is hidden, and all inputs are
calculated without it.

The rings are calculated once, for the largest value of RING_DEPTH. A smaller depth uses the first rings of the same files.

Result: rings_<graph>.npz, product_reviews_<graph>.npz, edges.parquet, centres.npz, reputation.npz, nodes.npz, ring_layout.json"""
import os
from concurrent.futures import ThreadPoolExecutor

from scipy.sparse import csr_matrix

from common import *
from settings import deepest_ring

numba = need("numba")
CAP = 16                                                            # the largest number of points in one group of a ring
EPS = 0.1                                                           # strength of a line to a category
BETA = 0.25                                                         # how much popular points are punished in the selection
USE_TRUST = False                                                   # True: lines with a trusted review are stronger
FOLDS, ROUNDS = 5, 2                                                # 5 x 2 = 10 training graphs
SEED = 42
DEPTH = deepest_ring()
CORES = os.cpu_count()
say(f"Dataset: {LABEL} | ring depth: {DEPTH} | processor cores: {CORES}")

for name in ("manifest_rings.json", "ring_layout.json"):            # the old rings are not valid any more
    (OUT_DIR / name).unlink(missing_ok=True)

# ---------------------------------------------------------------- One table with all reviews
texts = pd.read_parquet(find_input("review_text_map.parquet")).sort_values("embedding_row").reset_index(drop=True)
quality = pd.read_parquet(find_input("review_quality.parquet")).set_index("review_idx")
reputation = pd.read_parquet(find_input("user_reputation.parquet")).sort_values("user_idx").reset_index(drop=True)
split = pd.read_parquet(find_input("split.parquet")).set_index("review_idx")
products = pd.read_parquet(find_input("products.parquet")).sort_values("item_idx").reset_index(drop=True)
categories = pd.read_parquet(find_input("categories.parquet")).sort_values("category_idx").reset_index(drop=True)

U, P, C = len(reputation), len(products), len(categories)
E = len(texts)
own = split.loc[texts.review_idx]
q = quality.loc[texts.review_idx]
edges = pd.DataFrame(dict(
    review_idx=texts.review_idx, user_idx=texts.user_idx.astype(np.int32), item_idx=texts.item_idx.astype(np.int32),
    rating=own.rating.to_numpy(np.float32), like=own.rating.to_numpy() >= 3, train=own.part.to_numpy() == "train",
    h=texts.helpfulness.astype(np.float32), q=q.quality.to_numpy(np.float32),
    reference=q.reference_score.to_numpy(np.float32), has_text=texts.has_text))
time_ms = own.timestamp.to_numpy(np.int64)
day, clock = np.divmod(time_ms - time_ms.min(), 86_400_000)         # milliseconds in one day
edges["day"] = ((time_ms - time_ms.min()) / 86_400_000).astype(np.float32)                         # the date as a number, for the freshness

same_rows = (np.array_equal(texts.embedding_row, np.arange(E)) and len(quality) == E and "test" not in set(own.part)
             and np.array_equal(own.user_idx, edges.user_idx) and np.array_equal(own.item_idx, edges.item_idx)
             and np.array_equal(q.user_idx, edges.user_idx) and np.array_equal(q.item_idx, edges.item_idx)
             and np.array_equal(reputation.user_idx, np.arange(U)) and np.array_equal(products.item_idx, np.arange(P))
             and np.load(find_input("review_embeddings_fp16.npy"), mmap_mode="r").shape[0] == E
             and len(np.load(find_input("product_image_features.npy"), mmap_mode="r")) == P
             and len(np.load(find_input("product_text_features.npy"), mmap_mode="r")) == P)
if not same_rows:
    raise RuntimeError("The files of the steps 1 to 6 do not belong together. Delete the output folder of this dataset and start again.")

test_pairs = split[split.part == "test"].reset_index()[["review_idx", "user_idx", "item_idx", "rating"]]
category_of = products.category_idx.to_numpy(np.int32)
LOG["graph"] = dict(users=U, products=P, categories=C, lines=int(edges.train.sum()), validation_reviews=int((~edges.train).sum()),
                    test_reviews=len(test_pairs), products_without_category=int((category_of < 0).sum()))
say(f"{U:,} users, {P:,} products, {C:,} categories; {edges.train.sum():,} training reviews = lines of the graph. {(~edges.train).sum():,} validation reviews and {len(test_pairs):,} test reviews are not in the graph")
show(edges[edges.train][["h", "q"]].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).round(3))

# ---------------------------------------------------------------- Which review is hidden in training?
rng = np.random.default_rng(SEED)
user, item = edges.user_idx.to_numpy(np.int64), edges.item_idx.to_numpy(np.int64)
is_train = edges.train.to_numpy()
by_time = np.lexsort((edges.review_idx.to_numpy(np.int64), time_ms, user))                           # all rows: by user, then by time
n_train = np.bincount(user[is_train], minlength=U)

GRAPHS, own, target_rows = {}, {}, {}

def make_sets(pool):
    """Ten sets from the reviews of the pool. In every set, one review of every user is hidden. Result: how many reviews of every user can be hidden?"""
    order = by_time[pool[by_time]]
    size = np.bincount(user[pool], minlength=U)
    place = np.empty(E, dtype=np.int64)                             # the how-manieth review of the user? 0 = the first one
    place[order] = np.arange(len(order)) - np.repeat(np.r_[0, np.cumsum(size)[:-1]], size)
    can_hide = order[place[order] >= 1]
    mixed = can_hide[np.lexsort((rng.random(len(can_hide)), user[can_hide]))]
    number = np.bincount(user[can_hide], minlength=U)
    turn = np.arange(len(mixed)) - np.repeat(np.r_[0, np.cumsum(number)[:-1]], number)
    for t in range(ROUNDS * FOLDS):
        rows = mixed[turn == t % np.maximum(number, 1)[user[mixed]]]                                  # one hidden review per user
        visible, history = pool.copy(), np.zeros(U, dtype=np.int64)
        visible[rows] = False
        history[user[rows]] = place[rows]
        GRAPHS[f"train_{t}"], own[f"train_{t}"], target_rows[f"train_{t}"] = visible, history, np.sort(rows)
    return number

number = make_sets(is_train)
GRAPHS["val"], own["val"] = is_train, n_train                       # all training reviews are visible

def in_history(name):
    """Which reviews belong to the own history of their user in this graph?"""
    order = by_time[GRAPHS[name][by_time]]
    count = np.bincount(user[order], minlength=U)
    mask = np.zeros(E, dtype=bool)
    mask[order] = np.arange(len(order)) - np.repeat(np.r_[0, np.cumsum(count)[:-1]], count) < own[name][user[order]]
    return mask

HISTORY = {name: in_history(name) for name in GRAPHS}
fewest = min(own[name][n_train >= 2].min() for name in GRAPHS)
LOG["hidden"], LOG["fewest_visible_reviews"] = {name: len(rows) for name, rows in target_rows.items()}, int(fewest)
say(f"{len(GRAPHS)} graphs are planned: {ROUNDS * FOLDS} for the training, 1 for the validation and the test")
say(f"Hidden reviews per training set: {min(LOG['hidden'].values()):,} (one per user). Own history: middle value "
    f"{np.median(own['train_0'][number > 0]):.0f} in training, {np.median(own['val']):.0f} in the validation and the test; never less than {fewest}")

# ---------------------------------------------------------------- The reputation of all writers, for every graph
ALPHA, STOP = 0.85, 1e-9
TO_LATER = report_of("reputation").get("direction", "later to earlier") == "earlier to later"

@numba.njit(parallel=True, fastmath=True)
def flow_loop(start, products, user, day, clock, value, weight, to_later, n_users, workers):
    received = np.zeros((workers, n_users))
    for w in numba.prange(workers):                                 # every worker takes a part of the products
        mine = received[w]
        for k in range(w, len(products), workers):
            a, b = start[products[k]], start[products[k] + 1]
            for j in range(a + 1, b):                               # j = later review
                total, day_j, clock_j, value_j = 0.0, day[j], clock[j], value[user[j]]
                for i in range(a, j):                               # i = earlier review
                    wij = weight[day_j - day[i] - (clock_j < clock[i])]
                    if to_later:
                        total += value[user[i]] * wij
                    else:
                        mine[user[i]] += value_j * wij
                mine[user[j]] += total
    return received

review_number = edges.review_idx.to_numpy(np.int64)

def reputation_of(rows, item=item, day=day, clock=clock):
    """The reputation of step 5 (PageRank, scaled to 0-1) of all users, from these rows of the table only."""
    rows = rows[np.lexsort((review_number[rows], clock[rows], day[rows], item[rows]))]                # by product, then by time
    writer, item, day, clock = user[rows], item[rows], day[rows].astype(np.int32), clock[rows].astype(np.int32)
    start = np.r_[0, np.flatnonzero(np.diff(item)) + 1, len(item)].astype(np.int64)
    size = np.diff(start)
    products_ = np.argsort(-size, kind="stable")                    # large products first, so that the work is shared well
    products_ = products_[size[products_] > 1].astype(np.int64)
    weight = 1.0 / (1.0 + np.arange(day.max() - day.min() + 2))
    flow = lambda value, to_later: flow_loop(start, products_, writer, day, clock, value, weight, to_later, U, numba.get_num_threads()).sum(axis=0)
    ones = np.ones(U)
    outgoing = flow(ones, not TO_LATER)
    in_graph = (outgoing + flow(ones, TO_LATER)) > 0
    even = in_graph / max(in_graph.sum(), 1)
    score = even.copy()
    for _ in range(1000):
        share = np.divide(score, outgoing, out=np.zeros(U), where=outgoing > 0)
        new = ALPHA * (flow(share, TO_LATER) + score[in_graph & (outgoing == 0)].sum() * even) + (1 - ALPHA) * even
        change, score = np.abs(new - score).sum(), new
        if change < STOP:
            break
    low, high = score[in_graph].min(), score[in_graph].max()
    return np.where(in_graph, (score - low) / max(high - low, 1e-300), 0).astype(np.float32), in_graph

rho, has_rho = {}, {}
for i, (name, visible) in enumerate(GRAPHS.items(), 1):
    rho[name], has_rho[name] = reputation_of(np.flatnonzero(HISTORY[name]))
    say(f"   {name:<8} reputation {i:2d} of {len(GRAPHS)}; {(~has_rho[name]).sum():,} users without a score")
same_as_step5 = float(np.abs(rho["val"] - reputation.reputation.to_numpy(np.float32)).max())
LOG["reputation_difference_to_step5"] = same_as_step5
say(f"Graph with all training reviews: largest difference to the scores of step 5: {same_as_step5:.1e}")

def cards_of(name):
    """The trust cards (h, q, reputation of the writer) of all reviews, as they are known in this graph."""
    return np.column_stack([edges.h, edges.q, rho[name][user]]).astype(np.float32)

def weight_of(name):
    """The strength of every line: the average of the trust card + EPS."""
    weight = EPS + cards_of(name).mean(1)
    return weight if USE_TRUST else np.full(E, weight[GRAPHS[name]].mean())                           # A11: all reviews are equal

trust, weight = cards_of("val"), weight_of("val")
edges["rho_test"] = trust[:, 2]                                     # only for examples; the training uses reputation_<graph>

# ---------------------------------------------------------------- The functions for the graph and the rings
GROUPS = {   # number of the group: (ring, kind of point, opinion)
    "users": [(1, "product", "like"), (1, "product", "dislike"), (2, "user", "like"), (2, "user", "dislike"), (2, "category", "like"),
              (2, "category", "dislike"), (3, "product", "like"), (3, "product", "dislike"), (3, "product", "none")],
    "items": [(1, "user", "like"), (1, "user", "dislike"), (1, "category", "none"), (2, "product", "like"), (2, "product", "dislike"),
              (2, "product", "none"), (3, "user", "like"), (3, "user", "dislike"), (3, "category", "none")]}
for ring in range(4, DEPTH + 1):                                    # around a user: odd rings = products, even rings = users and categories. Around a product: the other way
    for centre, products_now in (("users", ring % 2 == 1), ("items", ring % 2 == 0)):
        GROUPS[centre] += [(ring, "product", x) for x in ("like", "dislike", "none")] if products_now else [(ring, "user", "like"), (ring, "user", "dislike"), (ring, "category", "none")]
N_GROUPS = len(GROUPS["users"])
SIZES = {"users": ["ring 1: products", "ring 2: co-buyers", "ring 2: categories", "ring 3: products of co-buyers", "ring 3: products of the categories"],
         "items": ["ring 1: buyers", "ring 2: products of the buyers", "ring 2: products of the category", "ring 3: buyers", "ring 3: categories"]}
for ring in range(4, DEPTH + 1):
    for centre, products_now in (("users", ring % 2 == 1), ("items", ring % 2 == 0)):
        SIZES[centre] += [f"ring {ring}: products", f"ring {ring}: products of the categories"] if products_now else [f"ring {ring}: users", f"ring {ring}: categories"]
fast = numba.njit(nogil=True)

@fast
def next_state(x):
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    return x ^ (x >> np.uint64(27))

@fast
def uniform(x):                                                     # a random number between 0 and 1
    return ((x * np.uint64(2685821657736338717)) >> np.uint64(11)) * 1.1102230246251565e-16 + 1e-300

@fast
def first_state(seed, kind, a):
    z = np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(2 * a + kind + 1) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return (z ^ (z >> np.uint64(31))) | np.uint64(1)

@fast
def keep(strengths, count, nodes, reviews, a, group, strength, state, node, review):
    """Keep the CAP strongest points of a group, the strongest one first."""
    strength = strength * (1.0 + 1e-6 * uniform(state)) + 1e-30 * uniform(state)                      # a tiny random part for equal points
    n = count[group]
    j = group * CAP + min(n, CAP - 1)
    if n < CAP:
        count[group] = n + 1
    elif strength <= strengths[j]:
        return
    while j > group * CAP and strengths[j - 1] < strength:
        strengths[j], nodes[a, j], reviews[a, j] = strengths[j - 1], nodes[a, j - 1], reviews[a, j - 1]
        j -= 1
    strengths[j], nodes[a, j], reviews[a, j] = strength, node, review

@fast
def weakest(strengths, count, group):
    """A point that is not stronger than this value can not enter the group (faster than asking keep() for every point)."""
    return strengths[(group + 1) * CAP - 1] if count[group] >= CAP else -1.0

@fast
def highest(strength):                                              # the largest value that keep() can give to this strength
    return strength * (1.0 + 1e-6) + 1e-30

@fast
def walk(sources, n_sources, beta, S, ptr, nbr, edge, wide, mark, new, earlier, centre, S_next, best, best_edge, found):
    """The water flows from the sources to the next ring. Result: the number of points in the next ring."""
    n_found = 0
    for i in range(n_sources):
        x = sources[i]
        share = S[x] / max(ptr[x + 1] - ptr[x], 1) ** beta
        for j in range(ptr[x], ptr[x + 1]):
            v = nbr[j]
            if v == centre or mark[v] == earlier:
                continue
            if mark[v] != new:
                mark[v], S_next[v], best[v], found[n_found] = new, 0.0, -1.0, v
                n_found += 1
            water = share * wide[j]
            S_next[v] += water
            short = np.float32(water)                               # equal water: the review with the smaller number wins
            if short > best[v] or (short == best[v] and edge[j] < best_edge[v]):
                best[v], best_edge[v] = short, edge[j]
    return n_found

LANES = 16                                                          # the large rings are calculated for 16 centres at the same time

@fast
def spread(S, share, ptr, back_ptr, back_nbr, back_edge, back_wide, beta, seen, S_next, best_edge):
    """The same as walk(), for the rings 4, 5, 6, ... of 16 centres together. S = 0: not a point of the last ring. seen = points of an earlier ring."""
    for x in range(len(ptr) - 1):
        part = 1.0 / max(ptr[x + 1] - ptr[x], 1) ** beta
        for k in range(LANES):
            share[x, k] = S[x, k] * part
    total, top, top_edge = np.empty(LANES), np.empty(LANES, np.float32), np.empty(LANES, np.int32)
    for v in range(len(back_ptr) - 1):
        old = 0
        for k in range(LANES):
            S_next[v, k] = 0.0
            old += seen[v, k]
        if old == LANES:
            continue
        total[:], top[:], top_edge[:] = 0.0, 0.0, 0
        for j in range(back_ptr[v], back_ptr[v + 1]):
            part_of, wide, edge = share[np.uint32(back_nbr[j])], back_wide[j], back_edge[j]
            for k in range(LANES):
                water = part_of[k] * wide
                short = np.float32(water)
                better = (short > top[k]) | ((short == top[k]) & (edge < top_edge[k]))
                total[k] += water
                top[k] = short if better else top[k]
                top_edge[k] = edge if better else top_edge[k]
        for k in range(LANES):
            S_next[v, k] = 0.0 if seen[v, k] else total[k]
            best_edge[v, k] = top_edge[k]

@fast
def keep_all(first, n, g, S, edge, like, seen, s, strengths, count, nodes, reviews, sizes, column):
    """The points that spread() has found: mark them as seen and keep the strongest ones."""
    weak = np.full((LANES, 2), -1.0)
    for v in range(len(S)):
        for k in range(n):
            strength = S[v, k]
            if strength > 0:
                e = edge[v, k]
                opinion = 0 if like[e] else 1
                seen[v, k], s[k] = 1, next_state(s[k])
                sizes[first + k, column] += 1
                if highest(strength) > weak[k, opinion]:
                    keep(strengths[k], count[k], nodes, reviews, first + k, g + opinion, strength, s[k], v, e)
                    weak[k, opinion] = weakest(strengths[k], count[k], g + opinion)

@fast
def deeper_rings(first, n, depth, products_now, s, beta, S_p, S_u, S_c, seen_p, seen_u, state_c, share_p, share_u, edge_p, edge_u,
                 up, un, ue, uw, pp, pn, pe, pw, cat, cp, cn, like, nodes, reviews, sizes):
    """Ring 4, 5, 6, ... of the centres first ... first + n - 1. products_now: is ring 4 a ring of products? state_c: 0 = new, 1 = earlier ring, 2 = last ring"""
    P, C = len(pp) - 1, len(cp) - 1
    strengths, count = np.empty((LANES, (9 + 3 * (depth - 3)) * CAP)), np.zeros((LANES, 9 + 3 * (depth - 3)), np.int64)
    sizes[first:first + n, 5:] = 0
    for ring in range(4, depth + 1):
        g, column = 9 + 3 * (ring - 4), 5 + 2 * (ring - 4)
        if products_now:
            spread(S_u, share_u, up, pp, pn, pe, pw, beta, seen_p, S_p, edge_p)
            keep_all(first, n, g, S_p, edge_p, like, seen_p, s, strengths, count, nodes, reviews, sizes, column)
            for c in range(C):                                      # other products of the categories
                total = 0
                for j in range(cp[c], cp[c + 1]):
                    total += pp[cn[j] + 1] - pp[cn[j]]
                for k in range(n):
                    if state_c[c, k] != 2:
                        continue
                    state_c[c, k] = 1
                    for j in range(cp[c], cp[c + 1]):
                        x = cn[j]
                        if not seen_p[x, k]:
                            seen_p[x, k], s[k], S_p[x, k] = 1, next_state(s[k]), S_c[c, k] * (pp[x + 1] - pp[x]) / max(total, 1)
                            sizes[first + k, column + 1] += 1
                            keep(strengths[k], count[k], nodes, reviews, first + k, g + 2, S_p[x, k], s[k], x, -1)
        else:
            spread(S_p, share_p, pp, up, un, ue, uw, beta, seen_u, S_u, edge_u)
            keep_all(first, n, g, S_u, edge_u, like, seen_u, s, strengths, count, nodes, reviews, sizes, column)
            for x in range(P):                                      # the categories of the products
                c = cat[x]
                for k in range(n if c >= 0 else 0):
                    if S_p[x, k] > 0 and state_c[c, k] != 1:
                        S_c[c, k] = (S_c[c, k] if state_c[c, k] == 2 else 0.0) + EPS * S_p[x, k]
                        state_c[c, k] = 2
            for c in range(C):
                for k in range(n):
                    if state_c[c, k] == 2:
                        s[k] = next_state(s[k])
                        sizes[first + k, column + 1] += 1
                        keep(strengths[k], count[k], nodes, reviews, first + k, g + 2, S_c[c, k], s[k], c, -1)
        products_now = not products_now
        if sizes[first:first + n, column:column + 2].sum() == 0:    # all points are reached
            break

@fast
def user_rings(first, last, beta, own_end, up, un, ue, uw, pp, pn, pe, pw, cat, cp, cn, rating, like, depth, nodes, reviews, sizes):
    U, P, C = len(up) - 1, len(pp) - 1, len(cp) - 1
    mark_u, S_u, best_u, edge_u, found_u = np.full(U, -1), np.empty(U), np.empty(U), np.empty(U, np.int32), np.empty(U, np.int32)
    mark_p, S_p, best_p, edge_p, found_p = np.full(P, -1), np.empty(P), np.empty(P), np.empty(P, np.int32), np.empty(P, np.int32)
    mark_c, S_c, stars, number, mine_c, mine = np.full(C, -1), np.empty(C), np.empty(C), np.empty(C), np.empty(C, np.int32), np.empty(P, np.int32)
    strengths, count = np.empty(9 * CAP), np.empty(9, np.int64)
    Ud, Pd, Cd, states = U * (depth > 3), P * (depth > 3), C * (depth > 3), np.empty(LANES, np.uint64)                    # tables for the rings 4, 5, 6, ...
    D_u, D_p, D_c, share_u, share_p = np.zeros((Ud, LANES)), np.zeros((Pd, LANES)), np.zeros((Cd, LANES)), np.zeros((Ud, LANES)), np.zeros((Pd, LANES))
    seen_u, seen_p, state_c, last_u, last_p = np.zeros((Ud, LANES), np.uint8), np.zeros((Pd, LANES), np.uint8), np.zeros((Cd, LANES), np.uint8), np.zeros((Ud, LANES), np.int32), np.zeros((Pd, LANES), np.int32)
    for a in range(first, last):
        s, one, three = first_state(SEED, 0, a), 2 * a, 2 * a + 1
        n1 = nc = n0 = 0
        count[:] = 0
        for j in range(up[a], own_end[a]):                          # ring 1: the own history of the user
            x, e = un[j], ue[j]
            mark_p[x], S_p[x], mine[n1] = one, uw[j], x
            n1 += 1
            s = next_state(s)
            keep(strengths, count, nodes, reviews, a, 0 if like[e] else 1, uw[j], s, x, e)
            c = cat[x]
            if c >= 0:
                if mark_c[c] != a:
                    mark_c[c], S_c[c], stars[c], number[c], mine_c[nc] = a, 0.0, 0.0, 0.0, c
                    nc += 1
                S_c[c] += EPS * uw[j]
                stars[c] += rating[e]
                number[c] += 1
        n2 = walk(mine, n1, beta, S_p, pp, pn, pe, pw, mark_u, a, -2, a, S_u, best_u, edge_u, found_u)     # ring 2: co-buyers
        for i in range(n2):
            v, s = found_u[i], next_state(s)
            g = 2 if like[edge_u[v]] else 3
            if highest(S_u[v]) > weakest(strengths, count, g):
                keep(strengths, count, nodes, reviews, a, g, S_u[v], s, v, edge_u[v])
        n3 = walk(found_u, n2, beta, S_u, up, un, ue, uw, mark_p, three, one, -1, S_p, best_p, edge_p, found_p)  # ring 3: their other products
        for i in range(n3):
            x, s = found_p[i], next_state(s)
            g = 6 if like[edge_p[x]] else 7
            if highest(S_p[x]) > weakest(strengths, count, g):
                keep(strengths, count, nodes, reviews, a, g, S_p[x], s, x, edge_p[x])
        for i in range(nc):
            c, s = mine_c[i], next_state(s)                         # ring 2: liked and disliked categories
            keep(strengths, count, nodes, reviews, a, 4 if stars[c] / number[c] >= 3 else 5, S_c[c], s, c, -1)
            total = 0
            for j in range(cp[c], cp[c + 1]):
                total += pp[cn[j] + 1] - pp[cn[j]]
            for j in range(cp[c], cp[c + 1]):                       # ring 3: other products of these categories
                x = cn[j]
                if mark_p[x] != one and mark_p[x] != three:
                    s, strength = next_state(s), S_c[c] * (pp[x + 1] - pp[x]) / max(total, 1)
                    if depth > 3:                                   # needed for ring 4
                        S_p[x], found_p[n3 + n0] = strength, x
                    n0 += 1
                    keep(strengths, count, nodes, reviews, a, 8, strength, s, x, -1)
        sizes[a, 0], sizes[a, 1], sizes[a, 2], sizes[a, 3], sizes[a, 4] = n1, n2, nc, n3, n0
        if depth > 3:
            k = (a - first) % LANES                                 # this centre is number k of 16
            if k == 0:
                seen_u[:], seen_p[:], state_c[:], D_u[:], D_p[:] = 0, 0, 0, 0.0, 0.0
            seen_u[a, k], states[k] = 1, s
            for i in range(n2):
                seen_u[found_u[i], k] = 1
            for i in range(n1):
                seen_p[mine[i], k] = 1
            for i in range(n3 + n0):
                seen_p[found_p[i], k], D_p[found_p[i], k] = 1, S_p[found_p[i]]
            for i in range(nc):
                state_c[mine_c[i], k] = 1
            if k == LANES - 1 or a == last - 1:
                deeper_rings(a - k, k + 1, depth, False, states, beta, D_p, D_u, D_c, seen_p, seen_u, state_c, share_p, share_u, last_p, last_u,
                             up, un, ue, uw, pp, pn, pe, pw, cat, cp, cn, like, nodes, reviews, sizes)

@fast
def item_rings(first, last, beta, own_end, up, un, ue, uw, pp, pn, pe, pw, cat, cp, cn, rating, like, depth, nodes, reviews, sizes):
    U, P, C = len(up) - 1, len(pp) - 1, len(cp) - 1
    mark_u, S_u, best_u, edge_u, found_u = np.full(U, -1), np.empty(U), np.empty(U), np.empty(U, np.int32), np.empty(U, np.int32)
    mark_p, S_p, best_p, edge_p, found_p = np.full(P, -1), np.empty(P), np.empty(P), np.empty(P, np.int32), np.empty(P, np.int32)
    mark_c, S_c, mine_c, mine = np.full(C, -1), np.empty(C), np.empty(C, np.int32), np.empty(U, np.int32)
    strengths, count = np.empty(9 * CAP), np.empty(9, np.int64)
    Ud, Pd, Cd, states = U * (depth > 3), P * (depth > 3), C * (depth > 3), np.empty(LANES, np.uint64)                    # tables for the rings 4, 5, 6, ...
    D_u, D_p, D_c, share_u, share_p = np.zeros((Ud, LANES)), np.zeros((Pd, LANES)), np.zeros((Cd, LANES)), np.zeros((Ud, LANES)), np.zeros((Pd, LANES))
    seen_u, seen_p, state_c, last_u, last_p = np.zeros((Ud, LANES), np.uint8), np.zeros((Pd, LANES), np.uint8), np.zeros((Cd, LANES), np.uint8), np.zeros((Ud, LANES), np.int32), np.zeros((Pd, LANES), np.int32)
    for a in range(first, last):
        s, one, three, own = first_state(SEED, 1, a), 2 * a, 2 * a + 1, cat[a]
        n1 = nc = n0 = 0
        count[:] = 0
        for j in range(pp[a], pp[a + 1]):                           # ring 1: buyers
            v, e = pn[j], pe[j]
            mark_u[v], S_u[v], mine[n1] = one, pw[j], v
            n1 += 1
            s = next_state(s)
            keep(strengths, count, nodes, reviews, a, 0 if like[e] else 1, pw[j], s, v, e)
        n2 = walk(mine, n1, beta, S_u, up, un, ue, uw, mark_p, a, -2, a, S_p, best_p, edge_p, found_p)      # ring 2: their other products
        for i in range(n2):
            x, s = found_p[i], next_state(s)
            keep(strengths, count, nodes, reviews, a, 3 if like[edge_p[x]] else 4, S_p[x], s, x, edge_p[x])
        if own >= 0:
            mark_c[own] = a
            keep(strengths, count, nodes, reviews, a, 2, EPS, s, own, -1)                             # ring 1: the category
            total = 0
            for j in range(cp[own], cp[own + 1]):
                total += pp[cn[j] + 1] - pp[cn[j]]
            for j in range(cp[own], cp[own + 1]):                   # ring 2: other products of the category
                x = cn[j]
                if mark_p[x] != a and x != a:
                    mark_p[x], S_p[x], found_p[n2 + n0] = a, EPS * (pp[x + 1] - pp[x]) / max(total, 1), x
                    n0 += 1
                    s = next_state(s)
                    keep(strengths, count, nodes, reviews, a, 5, S_p[x], s, x, -1)
        for i in range(n2 + n0):                                    # ring 3: categories of the ring 2 products
            c = cat[found_p[i]]
            if c >= 0 and c != own:
                if mark_c[c] != a:
                    mark_c[c], S_c[c], mine_c[nc] = a, 0.0, c
                    nc += 1
                S_c[c] += EPS * S_p[found_p[i]]
        for i in range(nc):
            s = next_state(s)
            keep(strengths, count, nodes, reviews, a, 8, S_c[mine_c[i]], s, mine_c[i], -1)
        n3 = walk(found_p, n2 + n0, beta, S_p, pp, pn, pe, pw, mark_u, three, one, -1, S_u, best_u, edge_u, found_u)  # ring 3: buyers
        for i in range(n3):
            v, s = found_u[i], next_state(s)
            g = 6 if like[edge_u[v]] else 7
            if highest(S_u[v]) > weakest(strengths, count, g):
                keep(strengths, count, nodes, reviews, a, g, S_u[v], s, v, edge_u[v])
        sizes[a, 0], sizes[a, 1], sizes[a, 2], sizes[a, 3], sizes[a, 4] = n1, n2, n0, n3, nc
        if depth > 3:
            k = (a - first) % LANES                                 # this centre is number k of 16
            if k == 0:
                seen_u[:], seen_p[:], state_c[:], D_u[:], D_p[:] = 0, 0, 0, 0.0, 0.0
            seen_p[a, k], states[k] = 1, s
            for i in range(n1):
                seen_u[mine[i], k] = 1
            for i in range(n3):
                seen_u[found_u[i], k], D_u[found_u[i], k] = 1, S_u[found_u[i]]
            for i in range(n2 + n0):
                seen_p[found_p[i], k] = 1
            for i in range(nc):
                state_c[mine_c[i], k], D_c[mine_c[i], k] = 2, S_c[mine_c[i]]
            if own >= 0:
                state_c[own, k] = 1
            if k == LANES - 1 or a == last - 1:
                deeper_rings(a - k, k + 1, depth, True, states, beta, D_p, D_u, D_c, seen_p, seen_u, state_c, share_p, share_u, last_p, last_u,
                             up, un, ue, uw, pp, pn, pe, pw, cat, cp, cn, like, nodes, reviews, sizes)

def neighbours(key, value, rows, n):
    """For every key: where its lines begin, the other end of every line, and the row number of the review."""
    order = np.argsort(key, kind="stable")
    return np.r_[0, np.bincount(key, minlength=n).cumsum()].astype(np.int64), value[order].astype(np.int32), rows[order].astype(np.int32)

in_category = np.flatnonzero(category_of >= 0)
cat_begin, cat_items, _ = neighbours(category_of[in_category], in_category, in_category, C)
rating, like = edges.rating.to_numpy(), edges.like.to_numpy()

def make_graph(name, weight, item=item, rating=rating, like=like, beta=BETA):
    rows, wide = by_time[GRAPHS[name][by_time]], weight.astype(np.float64)                            # sorted by time
    up, un, ue = neighbours(user[rows], item[rows], rows, U)
    pp, pn, pe = neighbours(item[rows], user[rows], rows, P)
    return float(beta), up[:-1] + own[name], up, un, ue, wide[ue], pp, pn, pe, wide[pe], category_of, cat_begin, cat_items, rating, like

def make_rings(graph, kind, parts=200):
    function, n = (user_rings, U) if kind == "users" else (item_rings, P)
    nodes, reviews = np.full((n, N_GROUPS * CAP), -1, np.int32), np.full((n, N_GROUPS * CAP), -1, np.int32)
    sizes = np.zeros((n, 5 + 2 * (DEPTH - 3)), np.int32)
    step = n // parts + 1
    with ThreadPoolExecutor(CORES) as pool:
        list(pool.map(lambda s: function(s, min(s + step, n), *graph, DEPTH, nodes, reviews, sizes), range(0, n, step)))
    return nodes, reviews, sizes

# ---------------------------------------------------------------- Find all rings
clean, CONTROL = {}, {}
for i, (name, visible) in enumerate(GRAPHS.items(), 1):
    graph, saved = make_graph(name, weight_of(name)), {}
    for kind in ("users", "items"):
        nodes, reviews, sizes = make_rings(graph, kind)
        clean[name, kind] = bool(visible[np.unique(reviews[reviews >= 0])].all())
        saved |= {f"{kind}_nodes": nodes, f"{kind}_reviews": reviews, f"{kind}_sizes": sizes}
    np.savez(OUT_DIR / f"rings_{name}.npz", **saved)
    say(f"   {name:<8} set {i:2d} of {len(GRAPHS)}; {'no hidden review inside' if clean[name, 'users'] and clean[name, 'items'] else 'PROBLEM: hidden reviews inside'}")
    if name in ("train_0", "val"):
        CONTROL[name] = saved, graph                                # kept for the next check
full_rings, full_graph = CONTROL["val"]                             # the graph with all training reviews
say("All rings are saved")

# ---------------------------------------------------------------- Compare with a second method
def use_graph(name):
    """The graph that is tested at the moment."""
    global up, un, ue, uw, pp, pn, pe, pw, own_end, n_reviews, tested_rings
    tested_rings, (_, own_end, up, un, ue, uw, pp, pn, pe, pw, *_) = CONTROL[name]
    n_reviews = np.diff(pp)

def flow(points, S, ptr, nbr, edge, wide, n, leave_out):
    """All lines from these points. Result: strength and reaching review of every point behind them (-1 = not reached)."""
    number = ptr[points + 1] - ptr[points]
    lines = np.repeat(ptr[points] - np.r_[0, np.cumsum(number)[:-1]], number) + np.arange(number.sum())
    water, target = np.repeat(S[points] / np.maximum(number, 1) ** BETA, number) * wide[lines], nbr[lines]
    fine = ~np.isin(target, leave_out)
    water, target, lines = water[fine], target[fine], lines[fine]
    strength, reach = np.bincount(target, weights=water, minlength=n).astype(float), np.full(n, -1)
    order = np.lexsort((-edge[lines], water.astype(np.float32)))
    reach[target[order]] = edge[lines[order]]                       # the last writer is the largest one
    return strength, reach

def second_method(kind, a):
    """For every group: {point: strength}, and for every ring the reaching reviews."""
    def go_deeper(groups, reach, products_now, points, S, categories, S_cat, users_before, products_before, categories_before):
        """Ring 4, 5, 6, ... points: the products or the users of ring 3."""
        for ring in range(4, DEPTH + 1):
            if products_now:
                strength, r = flow(points, S, up, un, ue, uw, P, products_before)
                found = np.flatnonzero(r >= 0)
                groups += [{x: strength[x] for x in found if like[r[x]]}, {x: strength[x] for x in found if not like[r[x]]}, {}]
                for c in categories:
                    inside = np.flatnonzero(category_of == c)
                    for x in np.setdiff1d(inside, np.r_[products_before, found]):
                        strength[x] = groups[-1][x] = S_cat[c] * n_reviews[x] / max(n_reviews[inside].sum(), 1)
                points, S = np.r_[found, np.array(list(groups[-1]), dtype=int)], strength
                products_before = np.r_[products_before, points]
            else:
                strength, r = flow(points, S, pp, pn, pe, pw, U, users_before)
                found, has = np.flatnonzero(r >= 0), category_of[points] >= 0
                S_cat = np.bincount(category_of[points][has], weights=EPS * S[points][has], minlength=C)
                categories = np.setdiff1d(category_of[points][has], categories_before)
                groups += [{v: strength[v] for v in found if like[r[v]]}, {v: strength[v] for v in found if not like[r[v]]}, {c: S_cat[c] for c in categories}]
                points, S, users_before, categories_before = found, strength, np.r_[users_before, found], np.r_[categories_before, categories]
            reach[ring], products_now = r, not products_now
        return groups, reach

    begin, near, far = (up, (un, ue, uw), P) if kind == "users" else (pp, (pn, pe, pw), U)
    place = slice(begin[a], own_end[a] if kind == "users" else begin[a + 1])
    ring1, rows, wide = (x[place] for x in near)
    S1 = np.zeros(far)
    S1[ring1] = wide
    if kind == "users":
        S2, r2 = flow(ring1, S1, pp, pn, pe, pw, U, [a])
        ring2 = np.flatnonzero(r2 >= 0)
        S3, r3 = flow(ring2, S2, up, un, ue, uw, P, ring1)
        ring3 = np.flatnonzero(r3 >= 0)
        cats = np.unique(category_of[ring1][category_of[ring1] >= 0])
        S_cat = {c: EPS * S1[ring1][category_of[ring1] == c].sum() for c in cats}
        good = {c: rating[rows][category_of[ring1] == c].mean() >= 3 for c in cats}
        rest = {}
        for c in cats:
            inside = np.flatnonzero(category_of == c)
            for x in np.setdiff1d(inside, np.r_[ring1, ring3]):
                rest[x] = S_cat[c] * n_reviews[x] / max(n_reviews[inside].sum(), 1)
        groups = [{x: S1[x] for x, e in zip(ring1, rows) if like[e]}, {x: S1[x] for x, e in zip(ring1, rows) if not like[e]},
                  {v: S2[v] for v in ring2 if like[r2[v]]}, {v: S2[v] for v in ring2 if not like[r2[v]]},
                  {c: S_cat[c] for c in cats if good[c]}, {c: S_cat[c] for c in cats if not good[c]},
                  {x: S3[x] for x in ring3 if like[r3[x]]}, {x: S3[x] for x in ring3 if not like[r3[x]]}, rest]
        for x, strength in rest.items():
            S3[x] = strength
        products3 = np.r_[ring3, np.array(list(rest), dtype=int)]
        return go_deeper(groups, {1: dict(zip(ring1, rows)), 2: r2, 3: r3}, False, products3, S3, None, None, np.r_[a, ring2], np.r_[ring1, products3], cats)
    S2, r2 = flow(ring1, S1, up, un, ue, uw, P, [a])
    ring2, own = np.flatnonzero(r2 >= 0), category_of[a]
    inside = np.flatnonzero(category_of == own) if own >= 0 else np.zeros(0, int)
    others = np.setdiff1d(inside, np.r_[ring2, a])
    S2[others] = EPS * n_reviews[others] / max(n_reviews[inside].sum(), 1)
    both = np.r_[ring2, others]
    S3, r3 = flow(both, S2, pp, pn, pe, pw, U, ring1)
    ring3, S_cat = np.flatnonzero(r3 >= 0), np.bincount(category_of[both][category_of[both] >= 0], weights=EPS * S2[both][category_of[both] >= 0], minlength=C)
    groups = [{v: S1[v] for v, e in zip(ring1, rows) if like[e]}, {v: S1[v] for v, e in zip(ring1, rows) if not like[e]}, {own: EPS} if own >= 0 else {},
              {x: S2[x] for x in ring2 if like[r2[x]]}, {x: S2[x] for x in ring2 if not like[r2[x]]}, {x: S2[x] for x in others},
              {v: S3[v] for v in ring3 if like[r3[v]]}, {v: S3[v] for v in ring3 if not like[r3[v]]},
              {c: S_cat[c] for c in np.unique(category_of[both]) if c >= 0 and c != own}]
    return go_deeper(groups, {1: dict(zip(ring1, rows)), 2: r2, 3: r3}, True, ring3, S3, list(groups[-1]), S_cat, np.r_[ring1, ring3], np.r_[a, both], np.array([own, *groups[-1]], dtype=int))

mistakes = tested = 0
for name in ("val", "train_0"):
    use_graph(name)
    for kind, n in (("users", U), ("items", P)):
        nodes, reviews, sizes = (tested_rings[f"{kind}_{x}"] for x in ("nodes", "reviews", "sizes"))
        for a in rng.choice(n, size=min(100 if DEPTH == 3 else 30, n), replace=False):
            groups, reach = second_method(kind, a)
            for g, (ring, what, opinion) in enumerate(GROUPS[kind]):
                place = slice(g * CAP, (g + 1) * CAP)
                chosen, reached = nodes[a, place], reviews[a, place]
                chosen, reached = chosen[chosen >= 0], reached[chosen >= 0]
                tested += len(chosen)
                mistakes += len(chosen) != min(CAP, len(groups[g])) or len(set(chosen)) != len(chosen)
                strength = np.array([groups[g].get(v, -1.0) for v in chosen])
                mistakes += (strength < 0).sum()                        # wrong ring or wrong group
                left_out = [x for v, x in groups[g].items() if v not in set(chosen)]
                if left_out and len(chosen):
                    mistakes += max(left_out) > strength.min() * (1 + 1e-5)                               # a stronger point was forgotten
                if opinion != "none" and what != "category":
                    mistakes += sum(reach[ring][v] != e for v, e in zip(chosen, reached))
                else:
                    mistakes += (reached != -1).sum()
            mistakes += sizes[a].sum() != sum(len(x) for x in groups) - (kind == "items" and category_of[a] >= 0)
use_graph("val")
LOG["second_method"] = dict(points=int(tested), mistakes=int(mistakes))
say(f"{tested:,} selected points in two graphs were tested with a second, slow program: {int(mistakes)} mistakes")

# ---------------------------------------------------------------- Product information from the visible reviews
vectors = np.load(find_input("review_embeddings_fp16.npy"), mmap_mode="r")
has_text = edges.has_text.to_numpy()
signals = edges[["rating", "reference", "q"]].to_numpy(np.float64)
sums = {name: np.zeros((P, vectors.shape[1]), np.float32) for name in GRAPHS}
for s in range(0, E, 100_000):
    part = np.asarray(vectors[s:s + 100_000], dtype=np.float32)
    rows = np.arange(s, s + len(part))
    for name, visible in GRAPHS.items():
        use = visible[rows] & has_text[rows]
        connect = csr_matrix((np.ones(use.sum(), np.float32), (item[rows[use]], np.flatnonzero(use))), shape=(P, len(part)))
        sums[name] += connect @ part

without = {}
for name, visible in GRAPHS.items():
    n_reviews = np.bincount(item[visible], minlength=P)
    n_texts = np.bincount(item[visible & has_text], minlength=P)
    averages = np.column_stack([np.bincount(item[visible], weights=signals[visible, k], minlength=P) for k in range(3)])
    averages = np.where(n_reviews[:, None] > 0, averages / np.maximum(n_reviews, 1)[:, None], signals[visible].mean(0))
    without[name] = int((n_reviews == 0).sum())
    np.savez(OUT_DIR / f"product_reviews_{name}.npz", review_vector=(sums[name] / np.maximum(n_texts, 1)[:, None]).astype(np.float16),
             averages=averages.astype(np.float32), n_reviews=n_reviews.astype(np.int32))
del sums
LOG["products_without_visible_review"] = without
say(f"Products without a visible review: {without['val']:,} in the graph with all training reviews, "
    f"up to {max(v for k, v in without.items() if k != 'val'):,} in a graph with hidden reviews")

# ---------------------------------------------------------------- Leak alarm: does an input know something about the hidden product?
def ranks_of(x):
    return pd.Series(x).rank().to_numpy() / len(x) - 0.5

def connections(name, value, who, what):
    """How strongly is this value of the user connected with (1) the popularity and (2) the other buyers of his hidden product?"""
    visible, history = GRAPHS[name], HISTORY[name]
    number, buyers = np.bincount(user[history], minlength=U), np.bincount(item[visible], minlength=P)
    popularity = np.log1p(buyers)
    of_buyers = np.where(buyers > 0, np.bincount(item[visible], weights=value[user[visible]], minlength=P) / np.maximum(buyers, 1), value.mean())
    own_average = lambda x: np.bincount(user[history], weights=x[item[history]], minlength=U) / np.maximum(number, 1)
    known = buyers[what] > 0
    who, what, result = who[known], what[known], []
    for target in (popularity, of_buyers):
        harmless = [ranks_of(number[who]), ranks_of(own_average(popularity)[who])]
        if target is of_buyers:
            harmless += [ranks_of(popularity[what]), ranks_of(own_average(of_buyers)[who])]
        table = np.column_stack([np.ones(len(who)), *harmless, *(x * x for x in harmless)])
        left = [y - table @ np.linalg.lstsq(table, y, rcond=None)[0] for y in (ranks_of(value[who]), ranks_of(target[what]))]
        result.append(float(np.corrcoef(*left)[0, 1]) if min(x.std() for x in left) > 1e-9 else 0.0)
    return result

def exchange(what, when, seed):
    """Always 30 users who bought at the same time exchange their hidden products."""
    order = np.argsort(when, kind="stable")
    new = what.copy()
    new[order] = what[order][np.lexsort((np.random.default_rng(seed).random(len(order)), np.arange(len(order)) // 30))]
    return new

def user_average(name, column):
    visible = HISTORY[name]
    return np.bincount(user[visible], weights=column[visible], minlength=U) / np.maximum(np.bincount(user[visible], minlength=U), 1)

hidden_0 = np.isin(np.arange(E), target_rows["train_0"])
test_time = split.timestamp.loc[test_pairs.review_idx].to_numpy(np.int64)
situations = {"training": ("train_0", user[hidden_0], item[hidden_0], time_ms[hidden_0]), "validation": ("val", user[~is_train], item[~is_train], time_ms[~is_train]),
              "test": ("val", test_pairs.user_idx.to_numpy(np.int64), test_pairs.item_idx.to_numpy(np.int64), test_time)}
inputs = {"For comparison: reputation from all reviews (not used)": lambda name: reputation.reputation.to_numpy(np.float64),
          "Reputation of the user": lambda name: rho[name].astype(np.float64),
          "Average helpfulness of his visible reviews": lambda name: user_average(name, edges.h.to_numpy(np.float64)),
          "Average quality of his visible reviews": lambda name: user_average(name, edges.q.to_numpy(np.float64)),
          "Average stars of his visible reviews": lambda name: user_average(name, rating.astype(np.float64))}
rows = []
for text, value in inputs.items():
    found = np.array([connections(name, value(name), who, what) for name, who, what, _ in situations.values()])            # situation x (popularity, other buyers)
    only_time = np.array([np.mean([connections(name, value(name), who, exchange(what, when, seed)) for seed in range(3)], axis=0)
                          for name, who, what, when in situations.values()])
    hint = found - only_time
    rows.append((text, *found[:, 0], *found[:, 1], np.abs(found[:2] - found[2]).max(), np.abs(hint[:2] - hint[2]).max()))
leaks = pd.DataFrame(rows, columns=["Input of the model", *(f"{what}: {name}" for what in ("Popularity", "Other buyers") for name in situations), "Largest difference", "Largest difference without time"])
noise = 4 * np.sqrt(2 / min(len(who) for _, who, _, _ in situations.values()))                             # small data: larger differences by chance
alarm = [row[0] for row in rows[1:] if row[-1] > max(0.08, noise)]
watch = [row[0] for row in rows[1:] if 0.05 < row[-1] <= max(0.08, noise)]
LOG["leak_table"], LOG["leak_alarm"], LOG["leak_watch"], LOG["leak_test"] = leaks.to_dict("records"), alarm, watch, "time removed"
say(f"LEAK ALARM: {alarm}. The training starts, but please check this table before you use the results" if alarm else "No leak alarm")
if watch:
    say(f"NOTE: {watch} is a little high (between 0.05 and 0.08), but this is not an alarm")
show(leaks.round(3))

# ---------------------------------------------------------------- All checks
visible = GRAPHS["train_0"]
wrong = {name: x.copy() for name, x in dict(item=item, day=day, clock=clock, rating=rating).items()}
wrong["item"][~visible] = rng.integers(0, P, (~visible).sum())
wrong["day"][~visible] = rng.integers(0, day.max() + 1, (~visible).sum())
wrong["clock"][~visible], wrong["rating"][~visible] = 0, 6 - rating[~visible]
rho_again, _ = reputation_of(np.flatnonzero(HISTORY["train_0"]), wrong["item"], wrong["day"], wrong["clock"])
weight_again = EPS + np.column_stack([edges.h, edges.q, rho_again[user]]).astype(np.float32).mean(1) if USE_TRUST else weight_of("train_0")
rings_again = make_rings(make_graph("train_0", weight_again, wrong["item"], wrong["rating"], wrong["rating"] >= 3), "users")
with np.load(OUT_DIR / "rings_train_0.npz") as file:
    hidden_change_nothing = np.array_equal(rho_again, rho["train_0"]) and np.array_equal(rings_again[0], file["users_nodes"]) and np.array_equal(rings_again[1], file["users_reviews"])

pair = user * P + item
test_pair = test_pairs.user_idx.to_numpy(np.int64) * P + test_pairs.item_idx.to_numpy(np.int64)
one_each = all(np.array_equal(np.bincount(user[rows], minlength=U), (n_train >= 2).astype(int)) and is_train[rows].all() and not GRAPHS[name][rows].any()
               for name, rows in target_rows.items())
newest, oldest_hidden = np.full(U, -1), np.full(U, np.iinfo(np.int64).max)
np.maximum.at(newest, user[HISTORY["train_0"]], time_ms[HISTORY["train_0"]])
oldest_hidden[user[target_rows["train_0"]]] = time_ms[target_rows["train_0"]]
again = make_rings(full_graph, "items")
nodes = full_rings["users_nodes"]
filled = np.stack([(nodes[:, g * CAP:(g + 1) * CAP] >= 0).sum(1) for g in range(N_GROUPS)], axis=1)     # points per group
checks = {
    "the files of the earlier steps belong together": bool(same_rows),
    "no validation or test review is a line of a graph": all(is_train[visible].all() for visible in GRAPHS.values()) and not np.isin(test_pair, pair).any() and not np.isin(test_pairs.review_idx, edges.review_idx).any(),
    "every user-product pair is there once": len(np.unique(pair)) == E,
    "no hidden review is in the rings": all(clean.values()),
    "every user has one hidden review per training set": one_each,
    "the own history is older than the hidden review": bool((newest <= oldest_hidden).all()),
    "every user keeps a visible review": fewest >= 1,
    "the rings agree with the second method": mistakes == 0,
    "the same settings give the same rings": np.array_equal(again[0], full_rings["items_nodes"]) and np.array_equal(again[1], full_rings["items_reviews"]),
    "hidden reviews change nothing in a training graph": hidden_change_nothing,
    "the reputation of the graph with all training reviews is equal to step 5": same_as_step5 < 1e-4,
    "the trust cards are between 0 and 1": bool(trust.min() >= 0 and trust.max() <= 1 and np.isfinite(trust).all()),
    "every user with a visible review has points in ring 1": np.array_equal(filled[:, :2].sum(1) > 0, n_train > 0),
}
print_checks(checks)

# ---------------------------------------------------------------- Statistics and figure
def middle_sizes(kind):
    sizes = full_rings[f"{kind}_sizes"]
    return [(f"{'User' if kind == 'users' else 'Product'}, {name} (middle value / largest)", f"{np.median(sizes[:, k]):,.0f} / {sizes[:, k].max():,}")
            for k, name in enumerate(SIZES[kind])]

stats = pd.DataFrame([
    ("Users / products / categories", f"{U:,} / {P:,} / {C:,}"),
    ("Lines user-product (training reviews)", f"{is_train.sum():,}"),
    ("Lines product-category", f"{len(in_category):,}"),
    ("Hidden reviews per training set", f"{np.mean(list(LOG['hidden'].values())):,.0f}"),
    *middle_sizes("users"), *middle_sizes("items"),
    ("Users with at least one co-buyer", f"{(full_rings['users_sizes'][:, 1] > 0).mean():.1%}"),
    ("Users with a disliked product", f"{(filled[:, 1] > 0).mean():.1%}"),
    ("Users with a disliked category", f"{(filled[:, 5] > 0).mean():.1%}"),
    (f"Filled places per user (of {N_GROUPS * CAP})", f"{filled.sum(1).mean():.0f}"),
], columns=["Statistic", LABEL])

LOG["statistics"] = dict(zip(stats.Statistic, stats[LABEL]))
show(stats)

# ---------------------------------------------------------------- Save the files
edges.to_parquet(OUT_DIR / "edges.parquet", index=False)
test_pairs.to_parquet(OUT_DIR / "test_pairs.parquet", index=False)
np.savez(OUT_DIR / "reputation.npz", **{f"rho_{name}": x for name, x in rho.items()}, **{f"has_{name}": x for name, x in has_rho.items()})
centres = {}
for name, visible in GRAPHS.items():
    for kind, key, mask, n in (("user", user, HISTORY[name], U), ("item", item, visible, P)):
        newest = np.full(n, -1.0, dtype=np.float32)                 # -1 = no visible review
        np.maximum.at(newest, key[mask], edges.day.to_numpy()[mask])
        centres[f"last_{kind}_{name}"] = newest
    centres[f"own_{name}"] = own[name].astype(np.int32)
    if name in target_rows:
        centres[f"hidden_{name}"] = target_rows[name].astype(np.int64)
np.savez(OUT_DIR / "centres.npz", **centres)
np.savez(OUT_DIR / "nodes.npz", category_of=category_of, image=np.load(find_input("product_image_features.npy")).astype(np.float32),
         text=np.load(find_input("product_text_features.npy")).astype(np.float32))
layout = dict(version=6, depth=DEPTH, visible="training reviews", reputation="per graph", hidden="next review", beta=BETA, last_day=float(edges.day.max()), cap=CAP, eps=EPS, use_trust=USE_TRUST, selection="strength", folds=FOLDS, rounds=ROUNDS, groups=GROUPS, sizes=SIZES,
              graphs=list(GRAPHS), users=U, products=P, categories=C, lines=E)
(OUT_DIR / "ring_layout.json").write_text(json.dumps(layout, indent=2))

stats.to_csv(REPORT / "table_rings.csv", index=False)
leaks.to_csv(REPORT / "table_leak_alarm.csv", index=False)
finish("rings", version=6, depth=DEPTH, seed=SEED, cap=CAP, eps=EPS, beta=BETA, use_trust=USE_TRUST, cores=CORES)
