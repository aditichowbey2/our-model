"""Checks before the training. Start: python -m model.check <folder of the rings> <file with the vectors> <settings.json> <result.json>

Most important question: can the model see a hidden review? It must not."""
import json
import sys
from pathlib import Path

import torch

from model.data import Data
from model.measure import Judge, star_references
from model.network import OurModel, autocast


def check(rings_folder, vectors, cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    data = Data(rings_folder, vectors, device, cfg)
    model, judge = OurModel(data, cfg | dict(method="combined")).to(device), Judge(data)
    rings, features, hidden = data.rings("train_0"), data.features("train_0"), data.hidden["train_0"]
    visible = torch.nonzero(data.train).squeeze(1)
    visible = visible[~torch.isin(visible, hidden)]
    visible = visible[torch.randperm(len(visible), device=device)[:len(hidden)]]                      # a part of them is enough

    def some_vectors():
        model.eval()
        with torch.no_grad(), autocast(data):
            table = model.table(*data.features("train_0"))          # calculated again, so a wrong use of the stars would be found
            return torch.cat([model.encode(kind, ids[hidden[:500]].unique(), table, rings) for kind, ids in (("users", data.user), ("items", data.item))])

    def with_nonsense(rows):
        """The vectors z if the text, the stars, the scores and the dates of these reviews are nonsense."""
        old = data.vectors[rows].clone(), data.rating[rows].clone(), rings["cards"][rows].clone(), data.day[rows].clone()
        data.vectors[rows], data.rating[rows], rings["cards"][rows] = torch.randn_like(old[0]), 6 - old[1], torch.randn_like(old[2])
        data.day[rows] = old[3].flip(0)
        z = some_vectors()
        data.vectors[rows], data.rating[rows], rings["cards"][rows], data.day[rows] = old
        return z

    normal = some_vectors()
    change = {name: float((with_nonsense(rows) - normal).abs().max()) for name, rows in (("hidden", hidden), ("visible", visible))}
    checks = {"the hidden reviews can not be seen": change["hidden"] < 0.02 * change["visible"], "the visible reviews are used": change["visible"] > 0.01}

    model.train()
    silent = []
    for model.method in cfg["methods"]:                             # the loss of every method must reach every part of the model
        model.zero_grad()
        loss = model.losses(hidden[:512], "train_0", rings, features, torch.bincount(data.item[hidden], minlength=data.P) / len(hidden))
        model.total(loss).backward()
        silent += [f"{model.method}: {name}" for name, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    checks["every part of the model learns"] = not silent

    model.eval()
    with torch.no_grad():                                           # the fast table and the normal calculation must give the same predicted ratings
        some = data.user[visible[:50]].unique()
        zu, zp = model.vectors_for("val", some)
        zp, items = zp[:200], torch.arange(min(200, data.P), device=device)
        with autocast(data):
            fast, slow = model.rate_table(some, items, zu, zp, "val"), torch.stack([model.rate(u.expand(len(items)), items, z.expand(len(items), -1), zp, "val") for u, z in zip(some, zu)])
        checks["the predicted ratings are correct"] = torch.allclose(fast, slow, atol=0.01)

    popular = torch.bincount(data.item[data.train], minlength=data.P).float() + torch.rand(data.P, device=device) * 0.01  # tiny random part: no equal places
    popularity = {}
    for part in ("val", "test"):
        popularity[part], rows, rank, _ = judge.look(lambda r: popular.expand(len(r), -1).clone(), judge.all_users, part)
    slow, some = [], torch.unique(data.test_user)[:200].tolist()
    for u in some:                                                  # the same measurement as a slow loop
        own = set(data.item[data.user == u].tolist())
        wanted = int(data.test_item[data.test_user == u][0])
        slow.append(1 + sum(1 for p in torch.nonzero(popular > popular[wanted]).squeeze(1).tolist() if p not in own))
    place = dict(zip(rows.tolist(), rank.tolist()))
    checks["the measurement is correct"] = slow == [place[u] for u in some]
    return dict(checks={name: bool(ok) for name, ok in checks.items()}, change=change, silent=silent, popularity=popularity, stars=star_references(data))


if __name__ == "__main__":
    result = check(sys.argv[1], sys.argv[2], json.loads(Path(sys.argv[3]).read_text()))
    Path(sys.argv[4]).write_text(json.dumps(result, indent=1))
