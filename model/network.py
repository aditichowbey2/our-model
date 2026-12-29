"""The complete model: from the reviews and rings to the scores of the products and the predicted stars.

The model can learn with three methods. Every method has its own training and its own top 20 list:

rating     loss = squared error of the predicted rating.                         Top 20 = the highest predicted ratings
ranking    loss = ranking loss of the match + 0.5 x squared error.               Top 20 = the highest matches
combined   loss = ranking loss of match and predicted rating + 0.5 x squared error.   Top 20 = the highest suitability x predicted rating

match = how well the vector of the user fits to the vector of the product. suitability = softmax of the match over all products.
log(suitability x rating) = match + log(rating) + a constant of the user. So the third list is sorted by match + log(rating)."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model.levels import CategoryAwareTransformer, HopAwareTransformer, QualityAwareTransformer


def autocast(data):
    """Numbers with 16 bits: faster, and they need half of the memory. Not used on the processor and on cards that can not do it correctly."""
    return torch.autocast(data.device.type, dtype=torch.float16, enabled=data.work == torch.float16)


def ranking_loss(good, bad, allowed):
    """good: the scores of the hidden products. bad: the scores of the random products. The good score should be higher."""
    return torch.logsumexp(F.pad((bad - good).masked_fill(~allowed, -1e9), (1, 0)), 1).mean()        # softmax: strong wrong products count more


AGES = (30.0, 180.0, 720.0)                                         # days: a month, half a year, two years
PAIRS = 500_000                                                     # so many predicted ratings are calculated at the same time


class OurModel(nn.Module):
    def __init__(self, data, cfg):
        super().__init__()
        self.parts = 1                                              # more parts = less memory, but slower (see train.py)
        self.data, self.cfg, self.method, d, x = data, cfg, cfg["method"], cfg["d"], 1024 + 768 + 768 + 4 + data.n_periods
        self.id_product = nn.Embedding(data.P, d)
        self.id_category = nn.Embedding(data.C, d)
        self.w_user, self.w_product, self.w_category = nn.Linear(3 + data.n_periods, d), nn.Linear(x, d), nn.Linear(x, d)
        self.norm_user, self.norm_product, self.norm_category = (nn.LayerNorm(d) for _ in range(3))
        self.w_text, self.w_stars = nn.Linear(768, d, bias=False), nn.Embedding(5, d)                 # text and stars of a review
        self.trust_a, self.trust_w, self.trust_b = nn.Linear(3 + len(AGES), 16, bias=False), nn.Linear(16, 1, bias=False), nn.Linear(3 + len(AGES), d, bias=False)
        self.centre = nn.Embedding(2, d)
        for table in (self.id_product, self.id_category, self.w_stars, self.centre):
            nn.init.normal_(table.weight, std=0.1)
        self.category_aware, self.quality_aware, self.hop_aware = CategoryAwareTransformer(cfg), QualityAwareTransformer(cfg), HopAwareTransformer(cfg)
        self.star_scale = nn.Parameter(torch.ones(2))               # how much do the simple star values count? Two learned numbers for the whole model
        sizes, layers = [3 * d, *cfg["layers"]], []                 # the fully connected layers, normally 128, 64, 16, 8
        for a, b in zip(sizes, sizes[1:]):
            layers += [nn.Linear(a, b), nn.GELU(), nn.Dropout(cfg["dropout"])]
        self.rating_mlp = nn.Sequential(*layers, nn.Linear(sizes[-1], 1))

    def table(self, x_users, x_products, x_categories):
        """h_v: one vector for every user, product and category."""
        work = self.data.work
        return torch.cat([self.norm_user(self.w_user(x_users)),
                          self.norm_product(self.w_product(x_products.to(work)) + self.id_product.weight),
                          self.norm_category(self.id_category.weight + self.w_category(x_categories.to(work)))]).to(work)

    def trust(self, cards):
        """One trust value for every trust card."""
        return self.trust_w(F.gelu(self.trust_a(cards))).squeeze(-1).float()

    def freshness(self, days):
        """Three numbers between -1 and 1: is the review younger than about a month, half a year, two years?"""
        return 2 * torch.exp(-days.abs()[:, None] / days.new_tensor(AGES)) - 1

    def encode(self, kind, ids, table, rings, keep=None):
        """z: the final vector of some users or some products (ids)."""
        data, shape = self.data, self.data.shape[kind]
        nodes, reviews = rings[kind][0][ids], rings[kind][1][ids]   # ids x places
        there = nodes >= 0
        h = table[ids + (0 if kind == "users" else data.U)]

        # points: n_v = h_v + (text and stars of the reaching review) + (its trust card)
        n, pi = table[nodes.clamp(min=0).long()] * there[..., None], torch.zeros(nodes.shape, device=ids.device)
        row, place = torch.nonzero(reviews >= 0, as_tuple=True)
        review, copy = torch.unique(reviews[row, place].long(), return_inverse=True)                  # every review is calculated once
        extra = self.w_text(data.vectors[review].to(data.work)) + self.w_stars(data.rating[review].long() - 1)
        days = rings["last"][kind][ids[row]] - data.day[review][copy]                                 # how much older is the review than the newest visible one of the centre?
        card = torch.cat([rings["cards"][review][copy], self.freshness(days)], 1)
        n = n + torch.zeros_like(n).index_put((row, place), (extra[copy] + self.trust_b(card)).to(n.dtype))
        pi = pi.index_put((row, place), self.trust(card))

        # the three levels
        q, ring_there, beta = self.category_aware(n, there, h, shape)
        r, gamma = self.quality_aware(q, n, pi, there, shape["slices"])
        evidence = torch.stack([torch.log1p((torch.sigmoid(pi[:, part]) * there[:, part]).sum(1)) for part in shape["slices"]], 1)
        z, alpha = self.hop_aware(h + self.centre.weight[0 if kind == "users" else 1], r, ring_there, evidence)
        if keep is not None:
            cards = torch.zeros(*nodes.shape, 4, device=ids.device).index_put((row, place), torch.cat([card[:, :3], torch.exp(-days.abs() / 180)[:, None]], 1).float())
            keep.update(alpha=alpha, beta=beta, gamma=gamma, reviews=reviews, there=there, cards=cards)
        return z.float()

    def encode_all(self, kind, ids, table, rings):
        """encode() for many points. With more parts, only one part is in the memory at a time. It is calculated again when the model learns from it."""
        if self.parts == 1:
            return self.encode(kind, ids, table, rings)
        return torch.cat([checkpoint(self.encode, kind, x, table, rings, use_reentrant=False) for x in ids.chunk(self.parts)])

    def match(self, zu, zp):
        """How well does every user fit to every product? 1 / sqrt(d) keeps the numbers small at the start."""
        return zu @ zp.T * zu.shape[1] ** -0.5

    def stars_of(self, x, users, items, graph):
        """The predicted rating: average of all + value of the user + value of the product + the correction of the network. x: after the first fully connected layer."""
        of_user, of_item = self.data.star_values(graph)             # from the visible reviews of the graph
        x, last = self.rating_mlp[1:-1](x).float(), self.rating_mlp[-1]
        with torch.autocast(self.data.device.type, enabled=False):  # the last step with 32-bit numbers, so that two products never get the same rating by rounding
            x = last(x).squeeze(-1)
        return self.data.mean_rating + self.star_scale[0] * of_user[users] + self.star_scale[1] * of_item[items] + x

    def rate(self, users, items, zu, zp, graph):
        """The predicted ratings of single pairs (users[k], items[k])."""
        return self.stars_of(self.rating_mlp[0](torch.cat([zu, zp, zu * zp], -1)), users, items, graph)

    def rate_table(self, users, items, zu, zp, graph):
        """The predicted ratings of every user (row) with every product (column). The same numbers as rate(), but much faster for a whole table."""
        first = self.rating_mlp[0]
        for_user, for_item, for_pair = first.weight.split(zu.shape[1], 1)                             # the first layer = user part + product part + pair part
        x = ((zu[:, None] * for_pair) @ zp.T).transpose(1, 2) + (zu @ for_user.T)[:, None] + zp @ for_item.T
        return self.stars_of(x + first.bias.to(x.dtype), users[:, None], items, graph)

    def log_stars(self, users, items, zu, zp, graph, learn=False):
        """log(predicted rating) for every user and product. The rating is limited to 1 ... 5. Calculated in small parts, because the table is large."""
        part = lambda rows: torch.log(self.rate_table(users[rows], items, zu[rows], zp, graph).clamp(1, 5))
        rows = torch.arange(len(users), device=users.device).split(max(1, PAIRS // self.parts // len(items)))
        return torch.cat([checkpoint(part, x, use_reentrant=False) if learn else part(x) for x in rows])

    def scorer(self, graph, users, zu, zp):
        """The numbers that sort the top 20 list of this method, for all products and some users."""
        items = torch.arange(self.data.P, device=self.data.device)

        def stars(rows):
            with autocast(self.data):
                return torch.cat([self.rate_table(users[x], items, zu[x], zp, graph) for x in rows.split(max(1, PAIRS // self.parts // self.data.P))])
        if self.method == "rating":
            return stars
        if self.method == "ranking":
            return lambda rows: self.match(zu[rows], zp)
        return lambda rows: self.match(zu[rows], zp) + torch.log(stars(rows).clamp(1, 5))

    def losses(self, batch, graph, rings, features, share):
        """The ranking loss and the rating loss (squared error) of some hidden reviews. The method "rating" has no ranking loss (0).

        share: how often every product is bought in the hidden reviews."""
        data, method = self.data, self.method
        users, items, stars = data.user[batch], data.item[batch], data.rating[batch]
        others = torch.randint(0, data.P, (0 if method == "rating" else self.cfg["negatives"],), device=data.device)          # random products
        with autocast(data):
            table = self.table(*features)
            some_users, u = torch.unique(users, return_inverse=True)
            some_items, i = torch.unique(torch.cat([items, others]), return_inverse=True)
            zu, z = self.encode_all("users", some_users, table, rings)[u], self.encode_all("items", some_items, table, rings)[i]
            zp = z[:len(items)]
            guess = self.rate(users, items, zu, zp, graph)
        rating_loss = F.mse_loss(guess, stars)
        if method == "rating":
            return torch.zeros_like(rating_loss), rating_loss
        # every hidden review against all random products and against the hidden products of the other users
        good, others, z = (zu * zp).sum(1, keepdim=True) * zu.shape[1] ** -0.5, torch.cat([others, items]), torch.cat([z[len(items):], zp])
        bad = self.match(zu, z)
        if method == "combined":
            with autocast(data):
                good, bad = good + torch.log(guess.clamp(1, 5))[:, None], bad + self.log_stars(users, others, zu, z, graph, learn=True)
        drawn, bought = self.cfg["negatives"] / data.P, share[others] * len(items)
        bad = bad + torch.log(drawn / (drawn + bought))             # popular products are taken more often, so each time counts less
        allowed = ~data.was_bought(users[:, None].expand_as(bad), others[None].expand_as(bad))
        return ranking_loss(good, bad, allowed), rating_loss

    def total(self, loss):
        """What the training makes small."""
        return loss[1] if self.method == "rating" else loss[0] + self.cfg["rating_weight"] * loss[1]

    def train_epoch(self, epoch, optimizer, scaler, after_step=lambda: None):
        """One epoch: five ring sets. In every set, one training review of every user is hidden, and the model must guess it."""
        data, cfg = self.data, self.cfg
        self.train()
        total, steps, first = torch.zeros(2, device=data.device), 0, ((epoch - 1) % data.rounds) * data.folds
        for part in torch.randperm(data.folds).tolist():
            graph = f"train_{first + part}"
            rings, features, rows = data.rings(graph), data.features(graph), data.hidden[graph]
            share = torch.bincount(data.item[rows], minlength=data.P) / len(rows)
            for batch in rows[torch.randperm(len(rows), device=data.device)].split(cfg["batch"]):
                loss = self.losses(batch, graph, rings, features, share)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(self.total(loss)).backward()
                scaler.step(optimizer)
                scaler.update()
                after_step()
                total, steps = total + torch.stack(loss).detach(), steps + 1
            rings = features = loss = None                          # make room for the next ring set
            if self.parts > 1 and data.device.type == "cuda":
                torch.cuda.empty_cache()
        return (total / steps).tolist()

    @torch.no_grad()
    def vectors_for(self, graph, users, size=4096):
        """The vectors of some users and of all products. The graph "val" shows all training reviews."""
        data = self.data
        self.eval()
        with autocast(data):
            table, rings = self.table(*data.features(graph)), data.rings(graph)
            return tuple(torch.cat([self.encode(kind, x, table, rings) for x in ids.split(max(64, size // self.parts))])
                         for kind, ids in (("users", users), ("items", torch.arange(data.P, device=data.device))))
