"""STEP 5: the reputation of the users.

Two users who reviewed the same product are connected. The weight is 1 / (1 + days between the two reviews). PageRank (0.85) gives every
user a score, and the scores are scaled to 0-1. The direction of the arrows is chosen with the helpful votes of the training reviews.

Result: user_reputation.parquet"""
import time

from scipy.stats import spearmanr

from common import *

numba, nx = need("numba"), need("networkx")
ALPHA = 0.85
STOP = 1e-9
CHECK_USERS = 4000
SEED = 42
say(f"Dataset: {LABEL} | processor cores: {numba.config.NUMBA_NUM_THREADS}")

# ---------------------------------------------------------------- Read the reviews. Only the training reviews are used
columns = ["review_idx", "user_idx", "item_idx", "timestamp", "helpful_vote", "part"]
everything = pd.read_parquet(find_input("reviews_clean.parquet"), columns=columns)
users = pd.read_parquet(find_input("users.parquet"), columns=["user_idx", "user_id"]).sort_values("user_idx").reset_index(drop=True)
assert (users.user_idx == np.arange(len(users))).all(), "user numbers must be 0, 1, 2, ..."

reviews = everything[everything.part == "train"].reset_index(drop=True)
left_out = set(everything.review_idx[everything.part != "train"])
del everything

per_product = reviews.groupby("item_idx").size()
pairs = int((per_product * (per_product - 1) // 2).sum())
LOG["reviews"] = dict(used=len(reviews), left_out_validation_and_test_reviews=len(left_out), users=len(users),
                      largest_product=int(per_product.max()), pairs=pairs)
say(f"{len(reviews):,} training reviews of {len(users):,} users are used, {len(left_out):,} validation and test reviews are left out")
say(f"The most reviewed product has {per_product.max():,} reviews. All products together have {pairs:,} pairs of reviewers")

# ---------------------------------------------------------------- The slow and simple method, on a small example
def simple_graph(table):
    """The graph, built pair by pair with networkx. Easy to read, but too slow for all reviews."""
    table = table.assign(date=pd.to_datetime(table.timestamp, unit="ms"))
    G = nx.DiGraph()
    for product, group in table.groupby("item_idx"):
        group = group.sort_values(["date", "review_idx"])
        users_, timestamps = group.user_idx.tolist(), group.date.tolist()
        n = len(users_)
        for i in range(n):
            for j in range(i + 1, n):
                u1, u2 = users_[i], users_[j]
                if u1 == u2:
                    continue
                time_diff = max((timestamps[j] - timestamps[i]).days, 0)
                influence = 1 / (1 + time_diff)
                if G.has_edge(u1, u2):
                    G[u1][u2]["weight"] += influence
                else:
                    G.add_edge(u1, u2, weight=influence)
    return G

DAY = 86_400_000                                                  # milliseconds in one day
names = ["Riya", "Arjun", "Meera"]
example = pd.DataFrame([(0, 0, 0, 0), (1, 1, 0, 1), (2, 2, 0, 9),  # bibs
                        (3, 0, 1, 3), (4, 2, 1, 5)],              # cup
                       columns=["review_idx", "user_idx", "item_idx", "day"])
example["timestamp"] = example.day * DAY
show(pd.DataFrame([(names[a], names[b], round(d["weight"], 2)) for a, b, d in simple_graph(example).edges(data=True)],
                  columns=["From (earlier reviewer)", "To (later reviewer)", "Weight"]))

# ---------------------------------------------------------------- The fast version
@numba.njit(parallel=True, fastmath=True)
def flow_loop(start, products, user, day, clock, value, weight, to_later, n_users, workers):
    received = np.zeros((workers, n_users))
    for w in numba.prange(workers):                               # every worker takes a part of the products
        mine = received[w]
        for k in range(w, len(products), workers):
            a, b = start[products[k]], start[products[k] + 1]
            for j in range(a + 1, b):                             # j = later review
                total, day_j, clock_j, value_j = 0.0, day[j], clock[j], value[user[j]]
                for i in range(a, j):                             # i = earlier review
                    wij = weight[day_j - day[i] - (clock_j < clock[i])]
                    if to_later:
                        total += value[user[i]] * wij
                    else:
                        mine[user[i]] += value_j * wij
                mine[user[j]] += total
    return received


def prepare(table, n_users):
    t = table.sort_values(["item_idx", "timestamp", "review_idx"], kind="stable")
    item, time_ms = t.item_idx.to_numpy(), t.timestamp.to_numpy().astype(np.int64)
    start = np.r_[0, np.flatnonzero(np.diff(item)) + 1, len(item)].astype(np.int64)
    size = np.diff(start)
    products = np.argsort(-size, kind="stable")                   # large products first, so that the work is shared well
    products = products[size[products] > 1].astype(np.int64)
    day, clock = np.divmod(time_ms - time_ms.min(), DAY)
    return dict(start=start, products=products, user=t.user_idx.to_numpy().astype(np.int64), day=day.astype(np.int32),
                clock=clock.astype(np.int32), weight=1.0 / (1.0 + np.arange(day.max() + 2)), n_users=n_users)


def flow(data, value, to_later):
    d = data
    return flow_loop(d["start"], d["products"], d["user"], d["day"], d["clock"], value, d["weight"], to_later,
                     d["n_users"], numba.config.NUMBA_NUM_THREADS).sum(axis=0)


def pagerank(data, to_later, stop=STOP, most_rounds=1000):
    ones = np.ones(data["n_users"])
    outgoing = flow(data, ones, not to_later)                     # total weight of the arrows that leave a user
    in_graph = (outgoing + flow(data, ones, to_later)) > 0
    N = in_graph.sum()
    even = in_graph / N
    score = even.copy()
    for rounds in range(1, most_rounds + 1):
        share = np.divide(score, outgoing, out=np.zeros_like(score), where=outgoing > 0)
        without_arrows = score[in_graph & (outgoing == 0)].sum()
        new = ALPHA * (flow(data, share, to_later) + without_arrows * even) + (1 - ALPHA) * even
        change = np.abs(new - score).sum()
        score = new
        if change < stop:
            return score, in_graph, rounds
    raise RuntimeError("PageRank did not settle.")


def scale(score, in_graph):
    low, high = score[in_graph].min(), score[in_graph].max()
    return np.where(in_graph, (score - low) / (high - low) if high > low else 0.0, 0.0)


data = prepare(example, n_users=3)
show(pd.DataFrame({"User": names, "Earlier to later": scale(*pagerank(data, True)[:2]).round(2),
                   "Later to earlier": scale(*pagerank(data, False)[:2]).round(2)}))

# ---------------------------------------------------------------- Is the fast version equal to the simple version?
rng = np.random.default_rng(SEED)
some_users = rng.choice(len(users), size=min(CHECK_USERS, len(users)), replace=False)
sample = reviews[reviews.user_idx.isin(some_users)]
G = simple_graph(sample)
data = prepare(sample, len(users))

rows = []
for direction, graph, to_later in [("earlier to later", G, True), ("later to earlier", G.reverse(), False)]:
    N = graph.number_of_nodes()
    for rule, tol, stop in [("networkx stop rule", 1e-6, N * 1e-6), ("our stop rule", STOP / N, STOP)]:
        theirs = nx.pagerank(graph, weight="weight", alpha=ALPHA, tol=tol, max_iter=1000)
        ours, in_graph, rounds = pagerank(data, to_later, stop)
        assert set(np.flatnonzero(in_graph)) == set(theirs), "the users in the graph are different"
        low, high = min(theirs.values()), max(theirs.values())
        ours = scale(ours, in_graph)
        difference = max(abs(ours[u] - (s - low) / (high - low)) for u, s in theirs.items())
        rows.append((direction, rule, N, rounds, difference))
comparison = pd.DataFrame(rows, columns=["Direction", "Stop rule", "Users", "Rounds", "Largest difference"])
LOG["comparison_with_simple_version"] = dict(users=N, reviews=len(sample), arrows=G.number_of_edges(),
                                           largest_difference=float(comparison["Largest difference"].max()))
say(f"Compared {len(sample):,} reviews with {G.number_of_edges():,} arrows")
del G
show(comparison)

# ---------------------------------------------------------------- Which direction of the arrows is better?
by_user = reviews.groupby("user_idx")
votes = by_user.helpful_vote.mean().reindex(range(len(users)), fill_value=0).to_numpy()
voted = (reviews.helpful_vote > 0).groupby(reviews.user_idx).mean().reindex(range(len(users)), fill_value=0).to_numpy()
year = pd.to_datetime(by_user.timestamp.median().reindex(range(len(users)), fill_value=0), unit="ms").dt.year.to_numpy()

def correlation(a, b):
    return float(spearmanr(a, b).statistic) if len(a) > 2 and np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan

def agreement(reputation, in_graph):
    u = np.flatnonzero(in_graph)
    all_years = correlation(reputation[u], votes[u])
    parts = [(len(g), correlation(reputation[g], votes[g])) for g in (u[year[u] == y] for y in np.unique(year[u])) if len(g) >= 100]
    parts = [(n, c) for n, c in parts if not np.isnan(c)]
    same_year = sum(n * c for n, c in parts) / sum(n for n, _ in parts) if parts else np.nan
    order = u[np.argsort(reputation[u], kind="stable")]
    five_groups = [float(voted[g].mean() * 100) for g in np.array_split(order, 5)]
    return all_years, same_year, five_groups

data = prepare(reviews, len(users))
begin = time.time()
flow(data, np.ones(len(users)), True)
say(f"One round over all pairs takes {time.time() - begin:.1f} seconds. PageRank needs about 30 rounds per direction, at most about 130")

tests = {}
for name, to_later in [("earlier to later", True), ("later to earlier", False)]:
    score, in_graph, rounds = pagerank(data, to_later)
    all_years, same_year, five_groups = agreement(scale(score, in_graph), in_graph)
    tests[name] = dict(to_later=to_later, rounds=rounds, correlation=all_years, same_year=same_year, five_groups=five_groups)
    say(f"{name}: rank correlation with helpful votes {all_years:.3f} (same year only: {same_year:.3f}), {rounds} rounds")

DIRECTION = max(tests, key=lambda name: tests[name]["correlation"])
TO_LATER = tests[DIRECTION]["to_later"]
other = next(name for name in tests if name != DIRECTION)
LOG["direction_test"] = tests
LOG["direction"] = DIRECTION
say(f"DIRECTION KEPT: {DIRECTION}")
if tests[DIRECTION]["correlation"] <= 0:
    say("NOTE: no direction agrees with the helpful votes. Please look at the table below")
elif not tests[DIRECTION]["same_year"] > tests[other]["same_year"]:
    say("NOTE: inside the same year, the other direction is better. Please look at the table below")

direction_table = pd.DataFrame([(name, "later reviewer" if t["to_later"] else "earlier reviewer", round(t["correlation"], 3),
                                 round(t["same_year"], 3), round(t["five_groups"][0], 1), round(t["five_groups"][-1], 1),
                                 "yes" if name == DIRECTION else "no") for name, t in tests.items()],
    columns=["Direction of the arrows", "Who gains reputation", "Correlation with helpful votes", "Correlation inside the same year",
             "Reviews with a vote, lowest fifth (%)", "Reviews with a vote, highest fifth (%)", "Kept"])
show(direction_table)

# ---------------------------------------------------------------- The final reputation of all users
score, in_graph, rounds = pagerank(data, TO_LATER)
result = users.assign(reputation=scale(score, in_graph).astype(np.float32), has_reputation=in_graph, pagerank=score)
result["reputation_rank"] = result.pagerank.where(in_graph).rank(pct=True).fillna(0).astype(np.float32)
by_user = reviews.groupby("user_idx")
result["reviews"] = by_user.size().reindex(range(len(users)), fill_value=0).to_numpy()
result["mean_votes"] = by_user.helpful_vote.mean().reindex(range(len(users)), fill_value=0).to_numpy()
result["first_review"] = pd.to_datetime(by_user.timestamp.min().reindex(range(len(users))), unit="ms").dt.date.to_numpy()
LOG["final"] = dict(rounds=rounds, sum_of_scores=float(score.sum()), users_without_reputation=int((~in_graph).sum()))
say(f"Reputation of {in_graph.sum():,} users is ready after {rounds} rounds; {(~in_graph).sum():,} users have no reputation")
top_users = result.sort_values("reputation", ascending=False).head(5)[["reputation", "reviews", "mean_votes", "first_review"]].round(2)
show(top_users.reset_index(drop=True))

# ---------------------------------------------------------------- Automatic checks
rep = result.reputation.to_numpy()
checks = {
    "no validation or test review is used": left_out.isdisjoint(reviews.review_idx),
    "one row per user": len(result) == len(users) and result.user_idx.is_unique,
    "every user reviewed a product only once": not reviews.duplicated(["user_idx", "item_idx"]).any(),
    "same scores as the simple version": LOG["comparison_with_simple_version"]["largest_difference"] < 1e-6,
    "all PageRank scores together are 1": bool(abs(score.sum() - 1) < 1e-6),
    "reputation is between 0 and 1": bool(np.isfinite(rep).all() and rep.min() == 0 and rep.max() == 1),
    "users without reputation have 0": bool((rep[~in_graph] == 0).all()),
    "a higher PageRank never gives a lower reputation": bool((np.diff(rep[in_graph][np.argsort(score[in_graph])]) >= 0).all()),
}
failed = print_checks(checks)

# ---------------------------------------------------------------- Statistics and figure
inside = result[result.has_reputation]
stats = pd.DataFrame([
    ("Reviews used (training)", f"{len(reviews):,}"),
    ("Users", f"{len(users):,}"),
    ("Users without a reputation", f"{int((~in_graph).sum()):,}"),
    ("Pairs of reviewers", f"{pairs:,}"),
    ("Direction of the arrows", DIRECTION),
    ("Correlation with helpful votes", f"{tests[DIRECTION]['correlation']:.3f}"),
    ("Same, only users of the same year", f"{tests[DIRECTION]['same_year']:.3f}"),
    ("Correlation with the number of reviews", f"{correlation(inside.reputation, inside.reviews):.3f}"),
    ("Median reputation", f"{inside.reputation.median():.4f}"),
    ("Users with a reputation above 0.1 (%)", f"{100 * (inside.reputation > 0.1).mean():.2f}"),
    ("Largest difference to the simple version", f"{LOG['comparison_with_simple_version']['largest_difference']:.0e}"),
], columns=["Statistic", LABEL])
LOG["statistics"] = dict(zip(stats.Statistic, stats[LABEL]))
show(stats)

# ---------------------------------------------------------------- Figure
fig, ax = plt.subplots(1, 2, figsize=(12, 4))

x = np.arange(5)
for shift, colour, (name, t) in zip((-0.2, 0.2), (BLUE, ORANGE), tests.items()):
    bars = ax[0].bar(x + shift, t["five_groups"], width=0.38, color=colour, label=name + (" (kept)" if name == DIRECTION else ""))
    ax[0].bar_label(bars, fmt="%.0f", padding=2, fontsize=9)
ax[0].set_xticks(x, ["lowest\n20%", "2nd", "3rd", "4th", "highest\n20%"])
ax[0].set_ylim(0, 1.45 * max(max(t["five_groups"]) for t in tests.values()) + 0.1)      # room for the legend
ax[0].set(title="Do users with a high reputation write helpful reviews?", xlabel="Users, grouped by reputation",
          ylabel="Reviews with a helpful vote (%)")
ax[0].legend(title="Direction of the arrows", frameon=False, ncols=2, loc="upper left", fontsize=9)

edges = np.geomspace(1e-4, 1, 25)
counts = np.histogram(inside.reputation.clip(1e-4, 1), edges)[0] / len(inside) * 100
ax[1].bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=BLUE, edgecolor="white", linewidth=0.8)
ax[1].set_xscale("log")
ax[1].set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1], ["0.0001", "0.001", "0.01", "0.1", "1"])
ax[1].set(title="Final reputation of the users", xlabel="Reputation (0 to 1, logarithmic scale)", ylabel="Share of users (%)")
for a in ax:
    a.grid(axis="y", color=GREY, linewidth=0.6)
    a.set_axisbelow(True)
fig.suptitle(f"{LABEL}: user reputation", fontsize=12, color=INK)
fig.tight_layout()
save_figure(fig, "fig_reputation")

# ---------------------------------------------------------------- Save the files
result[["user_idx", "user_id", "reputation", "has_reputation", "reputation_rank", "pagerank", "reviews"]].to_parquet(
    OUT_DIR / "user_reputation.parquet", index=False)

stats.to_csv(REPORT / "table_reputation.csv", index=False)
direction_table.to_csv(REPORT / "table_reputation_direction.csv", index=False)
finish("reputation", only_training=True, seed=SEED, alpha=ALPHA, stop=STOP)
