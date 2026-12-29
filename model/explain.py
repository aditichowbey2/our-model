"""What does the finished model look at? The answer is saved in metrics.json (part "look"). It changes nothing in the model."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from model.network import autocast


@torch.no_grad()
def look_inside(model, data, judge, out):
    """The weights of the three Transformers for 20,000 users."""
    d = data
    some = judge.all_users[torch.randperm(d.U, generator=torch.Generator().manual_seed(0))[:20_000 if d.device.type == "cuda" else 200].sort().values.to(d.device)]
    model.eval()
    with autocast(d):
        table, rings, parts = model.table(*d.features("val")), d.rings("val"), []
        for ids in some.split(max(64, 2048 // model.parts)):
            keep = {}
            model.encode("users", ids, table, rings, keep)
            parts.append({k: v.float().cpu() if v.is_floating_point() else v.cpu() for k, v in keep.items() if v is not None})
    keep = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    n_train = torch.bincount(d.user[d.train], minlength=d.U)[some].cpu()
    look = dict(ring_weights={name: keep["alpha"][m].mean(0).tolist() for name, m in (
                    ("all users", n_train > 0), ("1-3 training reviews", n_train <= 3), ("4-6 training reviews", (n_train > 3) & (n_train <= 6)),
                    ("7-12 training reviews", (n_train > 6) & (n_train <= 12)), ("more than 12 training reviews", n_train > 12)) if m.any()},
                lambda_per_head=F.softplus(model.quality_aware.lam).tolist(), mu=float(F.softplus(model.hop_aware.mu)))

    def age(days):                                                  # a review with average scores
        return torch.cat([torch.zeros(1, 3, device=d.device), model.freshness(torch.tensor([float(days)], device=d.device))], 1)
    grid = torch.cat([age(180), age(180) + 2 * torch.eye(3, 6, device=d.device), age(7), age(30), age(365), age(1460)])
    names = ("average scores, half a year old", "very helpful", "very good quality", "very high reputation", "one week old", "one month old", "one year old", "four years old")
    look["trust_of_a_review"] = dict(zip(names, model.trust(grid).tolist()))
    tokens = data.shape["users"]
    look["type_weights"] = [[float(x) for x in keep["beta"][keep["there"].any(1)].mean(0)[k]] for k in range(model.cfg["rings"])]
    look["type_names"] = [[int(tokens["kind_of_token"][i]) if i >= 0 else -1 for i in row] for row in tokens["grid"].tolist()]
    if "gamma" not in keep:
        return look

    # does the Quality-aware Transformer look more at trusted reviews? Compared inside one type of one ring
    names, rows = ("helpfulness", "quality", "reputation", "freshness"), []
    opinion, kind = ("liked", "disliked", "all"), ("products", "co-buyers", "categories")
    look["trust"] = {}
    for ring, part in enumerate(tokens["slices"], 1):
        for t in tokens["token_of"][part].unique().tolist():
            mine = tokens["token_of"].cpu() == t
            mine[:part.start], mine[part.stop:] = False, False
            there = keep["there"][:, mine] & (keep["reviews"][:, mine] >= 0)
            enough = there.sum(1) >= 2                              # one point alone can not be compared
            if not enough.any():
                continue
            card, equal = keep["cards"][enough][:, mine], there[enough] / there[enough].sum(1, keepdim=True)
            gamma = keep["gamma"][enough][:, mine] * there[enough]
            gamma = gamma / gamma.sum(1, keepdim=True).clamp(min=1e-12)
            k = int(tokens["kind_of_token"][t])
            name = f"ring {ring}: {opinion[k % 3]} {kind[k // 3]}"
            look["trust"][name] = dict(users=int(enough.sum()), **{x: [float((w[..., None] * card).sum(1).mean(0)[i]) for w in (equal, gamma)] for i, x in enumerate(names)})
            row, place = torch.nonzero(there[enough], as_tuple=True)
            rows.append(pd.DataFrame(np.column_stack([(gamma / equal.clamp(min=1e-12))[row, place], card[row, place]]), columns=["weight", *names]).assign(group=name))
    if rows:
        table = pd.concat(rows)
        table.sample(min(30_000, len(table)), random_state=0).to_parquet(out / "attention_sample.parquet", index=False)
    return look
