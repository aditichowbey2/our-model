"""The three Transformers of the model: Category-aware, Quality-aware and Hop-aware."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Layer(nn.Module):
    """One standard Transformer layer: every token of a row looks at all other tokens of this row."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads, self.p = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, there):
        B, N, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, N, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=there[:, None, None, :], dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(B, N, d)))
        return x + self.drop(self.ffn(self.norm2(x)))


def shares(scores, there):
    """Softmax: positive shares that add up to 1. Empty places get the share 0."""
    return scores.float().masked_fill(~there, -1e9).softmax(-1) * there


class CategoryAwareTransformer(nn.Module):
    """Level 1. Which kinds of points matter in a ring?"""

    def __init__(self, cfg):
        super().__init__()
        d, self.on = cfg["d"], cfg["type_level"]
        self.name = nn.Embedding(9, d)                              # e_tau: one vector per type, for example "disliked product"
        nn.init.normal_(self.name.weight, std=0.1)
        self.layers = nn.ModuleList(Layer(d, cfg["heads"], cfg["dropout"]) for _ in range(cfg["transformer_layers"]))
        self.query, self.key = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)

    def forward(self, n, there, h, shape):
        B, _, d = n.shape
        T, grid = shape["n_tokens"], shape["grid"]                  # grid: ring x type
        total = torch.zeros(B, T, d, device=n.device).index_add(1, shape["token_of"], n.float() * there[..., None])
        number = torch.zeros(B, T, device=n.device).index_add(1, shape["token_of"], there.float())
        t = total / number.clamp(min=1e-6)[..., None] + self.name(shape["kind_of_token"])             # average of the points + type name
        H = t[:, grid.clamp(min=0)]                                 # B x ring x type x d
        some = (number > 0)[:, grid.clamp(min=0)] & (grid >= 0)     # is there a point of this type in this ring?
        ring_there = some.any(-1)
        if not self.on:                                             # without this Transformer: the plain average of the types
            beta = some / some.sum(-1, keepdim=True).clamp(min=1)
        else:
            x, mask = H.flatten(0, 1), some.flatten(0, 1)
            mask = mask | ~mask.any(-1, keepdim=True)               # an empty ring looks at itself; level 3 leaves it out
            for layer in self.layers:
                x = layer(x, mask)
            H = x.view(H.shape)
            beta = shares((self.query(h)[:, None, None] * self.key(H)).sum(-1) / math.sqrt(d), some)
        return (beta[..., None] * H).sum(2), ring_there, beta       # q_k for every ring


class QualityAwareTransformer(nn.Module):
    """Level 2. Every ring looks at its single points again. Points that were reached by a trusted review count more."""

    def __init__(self, cfg):
        super().__init__()
        d, self.heads, self.on = cfg["d"], cfg["heads"], cfg["quality_level"]
        self.query, self.key, self.value, self.out = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.lam = nn.Parameter(torch.zeros(cfg["heads"]))
        self.norm = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(cfg["dropout"]), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(cfg["dropout"])

    def forward(self, q, n, pi, there, slices):
        if not self.on:                                             # without this Transformer: the ring vector stays as it is
            return q, None
        (B, N, d), m = n.shape, self.heads
        Q, K, V = self.query(q).view(B, -1, m, d // m), self.key(n).view(B, N, m, d // m), self.value(n).view(B, N, m, d // m)
        lam = F.softplus(self.lam)                                  # never negative
        found, gammas = [], []
        for k, part in enumerate(slices):                           # part = the places of ring k
            scores = torch.einsum("bmd,bnmd->bmn", Q[:, k], K[:, part]).float() / math.sqrt(d // m)
            gamma = shares(scores + lam[None, :, None] * pi[:, None, part], there[:, None, part])
            found.append(torch.einsum("bmn,bnmd->bmd", gamma.to(V.dtype), V[:, part]).flatten(1))
            gammas.append(gamma)
        r = q + self.drop(self.out(torch.stack(found, 1)))
        return r + self.drop(self.ffn(self.norm(r))), torch.cat(gammas, 2).mean(1)


class HopAwareTransformer(nn.Module):
    """Level 3. Which distances matter? Rings with much trusted evidence get a higher start weight."""

    def __init__(self, cfg):
        super().__init__()
        d, self.on = cfg["d"], cfg["ring_level"]
        self.distance = nn.Embedding(cfg["rings"] + 1, d)
        nn.init.normal_(self.distance.weight, std=0.1)
        self.layers = nn.ModuleList(Layer(d, cfg["heads"], cfg["dropout"]) for _ in range(cfg["transformer_layers"]))
        self.score, self.mu = nn.Linear(2 * d, 1, bias=False), nn.Parameter(torch.zeros(()))

    def forward(self, t0, r, ring_there, c):
        if not self.on:                                             # without this Transformer: the plain average of ring 0 and the other rings
            alpha = ring_there / (ring_there.sum(1, keepdim=True) + 1)
            return t0 * (1 - alpha.sum(1, keepdim=True)) + (alpha[..., None] * r).sum(1), alpha
        x = torch.cat([t0[:, None], r], 1) + self.distance.weight
        for layer in self.layers:
            x = layer(x, F.pad(ring_there, (1, 0), value=True))
        z0, zk = x[:, 0], x[:, 1:]
        scores = self.score(torch.cat([z0[:, None].expand_as(zk), zk], -1)).squeeze(-1).float() + F.softplus(self.mu) * c
        alpha = shares(scores, ring_there)
        return z0 + (alpha[..., None] * zk).sum(1), alpha
