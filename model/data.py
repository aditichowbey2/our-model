"""Loads the rings, the reviews and the product information for the training."""
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore", message=".*[Ss]parse.*")          # only a note of PyTorch about sparse tables
NAMES = {"product": 0, "user": 1, "category": 2}
OPINIONS = {"like": 0, "dislike": 1, "none": 2}
HALF_YEAR = 182.6


def needs_32_bit(device):
    """16-bit numbers are fast and need little memory. But some small NVIDIA cards (GTX 16.., T400, T600, T1000) are known for wrong results with them."""
    return device.type == "cuda" and bool(re.search(r"GTX 16\d\d|\bT(400|500|550|600|1000|1200)\b|\bMX ?4\d\d\b", torch.cuda.get_device_name(device)))


class Data:
    """Everything that the step "rings" has saved. folder = the folder of the rings, vectors = the file with the vectors of all reviews.

    The model learns only from the training reviews, and only training reviews are visible in the rings. This is also true for the test.
    Validation and test reviews are only used to measure the results."""

    def __init__(self, folder, vectors, device, cfg, exact=False):
        self.folder, self.device, self.cfg = Path(folder), device, cfg
        self.low = torch.float16 if device.type == "cuda" else torch.float32                          # for the large tables in the memory
        self.work = torch.float32 if exact or needs_32_bit(device) else self.low                      # for the calculation. exact = always 32-bit numbers
        layout = json.loads((self.folder / "ring_layout.json").read_text())
        self.U, self.P, self.C, self.full_cap = layout["users"], layout["products"], layout["categories"], layout["cap"]
        self.shape = {kind: self.make_shape(layout["groups"][kind]) for kind in ("users", "items")}

        edges = pd.read_parquet(self.folder / "edges.parquet")
        self.user = torch.tensor(edges.user_idx.to_numpy(np.int64), device=device)
        self.item = torch.tensor(edges.item_idx.to_numpy(np.int64), device=device)
        self.rating = torch.tensor(edges.rating.to_numpy(np.float32), device=device)
        self.train = torch.tensor(edges.train.to_numpy(bool), device=device)
        self.folds, self.rounds = layout["folds"], layout["rounds"]
        self.day = torch.tensor(edges.day.to_numpy(np.float32), device=device)
        self.centres = np.load(self.folder / "centres.npz")         # for every graph: hidden reviews, length of the own history, newest visible dates
        self.hidden = {f"{name}_{t}": torch.tensor(self.centres[f"hidden_{name}_{t}"], device=device) for name in ("train",) for t in range(self.folds * self.rounds)}
        self.steps_per_epoch = sum(len(rows) for rows in self.hidden.values()) / self.rounds / cfg["batch"]
        self.n_periods = int(layout["last_day"] / HALF_YEAR) + 2
        self.mean_rating = float(edges.rating[edges.train].mean())
        test = pd.read_parquet(self.folder / "test_pairs.parquet")
        self.test_user = torch.tensor(test.user_idx.to_numpy(np.int64), device=device)
        self.test_item = torch.tensor(test.item_idx.to_numpy(np.int64), device=device)
        self.test_rating = torch.tensor(test.rating.to_numpy(np.float32), device=device)
        self.val_user, self.val_item, self.val_rating = (x[~self.train] for x in (self.user, self.item, self.rating))      # only for the measurement
        self.bought = torch.sort(self.user[self.train] * self.P + self.item[self.train]).values       # all training pairs

        # helpfulness and quality: average 0 and spread 1 in the training reviews, limited to -5 ... 5
        cards = edges[["h", "q"]].to_numpy(np.float64)
        mean, spread = cards[edges.train].mean(0), cards[edges.train].std(0) + 1e-9
        self.h_and_q = torch.tensor(np.clip((cards - mean) / spread, -5, 5), dtype=torch.float32, device=device)
        self.reputation_file = np.load(self.folder / "reputation.npz")

        nodes = np.load(self.folder / "nodes.npz")
        self.category_of = torch.tensor(nodes["category_of"].astype(np.int64), device=device)
        self.image, self.text = (self.scaled(nodes[name]) for name in ("image", "text"))
        vectors = np.load(vectors, mmap_mode="r")
        size = float(np.sqrt((np.asarray(vectors[:: max(1, len(vectors) // 20000)], np.float32) ** 2).mean()))
        self.vector_scale = 1 / size
        self.vectors = torch.empty(vectors.shape, dtype=self.low, device=device)
        for s in range(0, len(vectors), 100_000):
            self.vectors[s:s + 100_000] = torch.from_numpy(np.array(vectors[s:s + 100_000])).to(device, self.low) * self.vector_scale
        self.saved = {}                                             # small results that are needed again

    def scaled(self, table):
        """One number per table brings its values to a typical size of 1."""
        size = 1 / float(np.sqrt((table.astype(np.float32) ** 2).mean()) + 1e-9)
        return torch.tensor(table * size, dtype=self.low, device=self.device)

    def make_shape(self, groups):
        """Which places of a ring file belong to which ring and to which type token?"""
        places, ring_of, token_of, tokens = [], [], [], []
        for g, (ring, what, opinion) in enumerate(groups):
            if ring > self.cfg["rings"]:
                continue
            token = (ring - 1, NAMES[what], OPINIONS[opinion])
            if token not in tokens:
                tokens.append(token)
            n = min(self.cfg["cap"], self.full_cap)
            places += range(g * self.full_cap, g * self.full_cap + n)
            ring_of += [ring - 1] * n
            token_of += [tokens.index(token)] * n
        width = max(sum(t[0] == k for t in tokens) for k in range(self.cfg["rings"]))
        grid = np.full((self.cfg["rings"], width), -1)              # the tokens of every ring, filled up with -1
        for i, (k, _, _) in enumerate(tokens):
            grid[k, (grid[k] >= 0).sum()] = i
        offset = {"user": 0, "product": self.U, "category": self.U + self.P}
        full = np.concatenate([np.full(self.full_cap, offset[what]) for _, what, _ in groups])
        ends = np.cumsum(np.bincount(ring_of, minlength=self.cfg["rings"]))
        return dict(places=torch.tensor(places), token_of=torch.tensor(token_of, device=self.device), offset=torch.tensor(full)[places],
                    kind_of_token=torch.tensor([t[1] * 3 + t[2] for t in tokens], device=self.device), n_tokens=len(tokens),
                    grid=torch.tensor(grid, device=self.device), slices=[slice(int(a), int(b)) for a, b in zip(np.r_[0, ends[:-1]], ends)])

    def rings(self, graph):
        """The rings of one graph. A point is saved as its row in the table of all users, products and categories."""
        file, result = np.load(self.folder / f"rings_{graph}.npz"), {}
        for kind, shape in self.shape.items():
            nodes, reviews = (torch.from_numpy(file[f"{kind}_{x}"])[:, shape["places"]] for x in ("nodes", "reviews"))
            result[kind] = torch.where(nodes >= 0, nodes + shape["offset"], -1).int().to(self.device), reviews.to(self.device)
        _, reputation = self.reputation(graph)
        result["cards"] = torch.cat([self.h_and_q, reputation[self.user][:, None]], 1)                # three trust scores of every review, as they are known in this graph
        result["last"] = {kind: self.newest(name, graph) for kind, name in (("users", "user"), ("items", "item"))}                    # the fourth one, the freshness, depends on the centre
        return result

    def newest(self, kind, graph):
        """The newest visible date of every user or product (in days). -1 = no visible review."""
        return torch.tensor(self.centres[f"last_{kind}_{graph}"], device=self.device)

    def periods(self, day):
        """The date as a position between two half years, for example 30% first half of 2015 and 70% second half of 2015."""
        place = day.clamp(min=0) / HALF_YEAR
        first = place.long().clamp(max=self.n_periods - 2)
        return first, place - first

    def reputation(self, graph):
        """The reputation of all users, calculated from the visible reviews of this graph. Average 0 and spread 1 over these reviews."""
        if ("reputation", graph) not in self.saved:
            values, known = self.reputation_file[f"rho_{graph}"].astype(np.float64), self.reputation_file[f"has_{graph}"]
            of_reviews = values[self.user[self.visible(graph)].cpu().numpy()]
            values = np.clip((values - of_reviews.mean()) / (of_reviews.std() + 1e-9), -5, 5)
            self.saved["reputation", graph] = torch.tensor(~known, dtype=torch.float32, device=self.device), torch.tensor(values, dtype=torch.float32, device=self.device)
        return self.saved["reputation", graph]

    def visible(self, graph):
        """Which reviews are lines of this graph?"""
        seen = self.train.clone()                                   # only training reviews, in every graph
        if graph in self.hidden:
            seen[self.hidden[graph]] = False
        return seen

    def features(self, graph):
        """What we know about the users, products and categories. Only the visible reviews of the graph are used."""
        file = np.load(self.folder / f"product_reviews_{graph}.npz")
        vector, averages = (torch.from_numpy(file[name]).to(self.device) for name in ("review_vector", "averages"))
        seen = self.visible(graph)
        n_user = torch.tensor(self.centres[f"own_{graph}"], device=self.device).float().log1p()[:, None]                              # number of reviews in the own history
        n_product = torch.bincount(self.item[seen], minlength=self.P).float().log1p()[:, None]
        normal = lambda x: ((x - x.mean(0)) / (x.std(0) + 1e-6)).clamp(-5, 5)
        unknown, reputation = self.reputation(graph)
        # the period: when was the user active, and when was the product bought? Only visible reviews are counted
        when, bought = torch.zeros(self.U, self.n_periods, device=self.device), torch.zeros(self.P, self.n_periods, device=self.device)
        last = self.newest("user", graph)
        first, part = self.periods(last)
        known, everyone = (last >= 0).float(), torch.arange(self.U, device=self.device)
        when[everyone, first], when[everyone, first + 1] = (1 - part) * known, part * known
        first, part = self.periods(self.day[seen])
        bought = bought.index_put_((self.item[seen], first), 1 - part, accumulate=True).index_put_((self.item[seen], first + 1), part, accumulate=True).log1p()
        users = torch.cat([reputation[:, None], unknown[:, None], normal(n_user), when], 1)
        products = torch.cat([self.image, self.text, vector.to(self.low) * self.vector_scale, normal(torch.cat([averages, n_product], 1)).to(self.low), bought.to(self.low)], 1)
        known = self.category_of >= 0
        total = torch.zeros(self.C, products.shape[1], device=self.device).index_add_(0, self.category_of[known], products[known].float())
        number = torch.bincount(self.category_of[known], minlength=self.C).clamp(min=1)
        return users, products, (total / number[:, None]).to(self.low)

    def star_values(self, graph, weight=5.0):
        """A simple and strong guess of the stars: how many stars does a user give more than others, and how many does a product get more than others?

        Only the visible reviews of the graph are used. With few reviews, the value stays close to 0."""
        if ("stars", graph) not in self.saved:
            seen = self.visible(graph)
            user, item, extra = self.user[seen], self.item[seen], self.rating[seen] - self.mean_rating
            own = (self.day[seen] <= self.newest("user", graph)[user]).float()                        # of a user, only his own history counts
            n_user, n_item = torch.zeros(self.U, device=self.device).index_add_(0, user, own) + weight, torch.bincount(item, minlength=self.P) + weight
            of_user, of_item = torch.zeros(self.U, device=self.device), torch.zeros(self.P, device=self.device)
            for _ in range(15):
                of_item = torch.zeros_like(of_item).index_add_(0, item, extra - of_user[user]) / n_item
                of_user = torch.zeros_like(of_user).index_add_(0, user, (extra - of_item[item]) * own) / n_user
            self.saved["stars", graph] = of_user, of_item
        return self.saved["stars", graph]

    def was_bought(self, users, items):
        """Is the pair a training review of the user?"""
        key = users * self.P + items
        place = torch.searchsorted(self.bought, key).clamp(max=len(self.bought) - 1)
        return self.bought[place] == key
