"""Trains one model. Used by the step "training", one process per run:

python -m model.train <folder of the run> <folder of the rings> <file with the vectors of the reviews> <stop time>

The folder of the run contains config.json (all settings). The result is metrics.json. If the time is over, the run stops and can be continued."""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model.data import Data
from model.explain import look_inside
from model.measure import Judge, errors, recall_of_users, top_metrics
from model.network import OurModel, autocast

MOST_PARTS = 32                                                     # the smallest use of memory that is tried
# The own measure of every method on the validation reviews. It finds the best epoch and the best values. (name, is a smaller number better?)
OWN_MEASURE = {"rating": ("RMSE", True), "ranking": ("R@20", False), "combined": ("R@20", False)}


def write_json(path, content):
    path.write_text(json.dumps(content, indent=1))


class Average:
    """The average of the model over about the last epoch. It is calmer than the model of the last step."""

    def __init__(self, model, steps_per_epoch):
        self.model, self.steps, self.window = model, 0, max(1.0, steps_per_epoch)
        self.weights = {name: p.detach().clone() for name, p in model.state_dict().items()}

    @torch.no_grad()
    def after_step(self):
        self.steps += 1
        new = max(1 / self.window, 9 / (self.steps + 9))            # the share of the newest model; large at the beginning
        torch._foreach_lerp_(list(self.weights.values()), list(self.model.state_dict().values()), new)

    @torch.no_grad()
    def swap(self):
        """Exchange the average and the last model. Called before and after every measurement."""
        for name, p in self.model.state_dict().items():
            keep = p.clone()
            p.copy_(self.weights[name]), self.weights[name].copy_(keep)


def train(cfg, rings, vectors, out, stop_at, say=print):
    """Trains one model. If the GPU memory is too small, the users and products of a batch are calculated in more and smaller parts.
    If the calculation with 16-bit numbers does not work on this card, it is repeated with 32-bit numbers."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        return say("This run is already finished")
    (out / "stopped.json").unlink(missing_ok=True)
    write_json(out / "config.json", cfg)
    if os.name == "nt" and torch.cuda.is_available():               # Windows would use the slow main memory instead of saying "out of memory"
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(0.95 * free / total)
    memory = out / "parts.json"
    parts, exact = json.loads(memory.read_text()) if memory.exists() else (1, False)
    while True:
        try:
            return train_once(cfg, rings, vectors, out, stop_at, say, parts, exact)
        except FloatingPointError:
            exact = True
            write_json(memory, [parts, exact])
            say("NOTE: the calculation with 16-bit numbers does not work here. New try with 32-bit numbers (slower, but more exact)")
            continue
        except RuntimeError as problem:
            if "out of memory" not in str(problem).lower() and "alloc_failed" not in str(problem).lower():
                raise
        parts *= 2                                                  # here the memory of the failed try is free again
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if parts > MOST_PARTS:
            write_json(out / "stopped.json", dict(reason="not enough memory", memory_gb=gpu_memory()))
            memory.unlink()
            return say("STOPPED: the memory of the GPU is not enough for these settings")
        write_json(memory, [parts, exact])
        say(f"NOTE: the GPU memory was not enough. New try in {parts} parts (slower, but the same calculation)")


def gpu_memory():
    return torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0


def train_once(cfg, rings, vectors, out, stop_at, say, parts, exact):
    """The model learns only from the training reviews. The validation reviews find the best epoch. Then this model is tested.

    patience: stop after so many epochs without a better validation result. None = no early stopping, all epochs are trained.
    record: the epochs of the table "Epochs". The training goes on to the largest of them, but this does not change the best epoch."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Data(rings, vectors, device, cfg, exact)
    small_numbers, judge = data.work == torch.float16, Judge(data)
    patience, record, (own, smaller) = cfg["patience"], cfg["record"], OWN_MEASURE[cfg["method"]]
    state = dict(epoch=0, best=None, best_epoch=0, closed=False, seconds=0.0, log=[], table={})      # closed = the best epoch is found
    torch.manual_seed(cfg["seed"])
    model = OurModel(data, cfg).to(device)
    model.parts = parts
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(enabled=small_numbers)
    average = Average(model, data.steps_per_epoch)
    if (out / "last.pt").exists():
        saved = torch.load(out / "last.pt", map_location=device, weights_only=False)
        state = saved["state"]
        model.load_state_dict(saved["model"]), optimizer.load_state_dict(saved["optimizer"])
        if small_numbers and saved["scaler"]:
            scaler.load_state_dict(saved["scaler"])
        average.steps = saved["average_steps"]
        for name, x in saved["average"].items():
            average.weights[name].copy_(x)
        del saved
        say(f"Continue after epoch {state['epoch']}")
    else:
        say(f"{sum(p.numel() for p in model.parameters()):,} parameters | {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'processor'} | {16 if small_numbers else 32}-bit numbers")

    while state["epoch"] < cfg["epochs"] and not (state["closed"] and state["epoch"] >= max(record, default=0)):
        longest = max([line["seconds"] for line in state["log"]], default=0)
        if time.time() + 1.5 * longest + 600 > stop_at:             # 10 minutes are kept free for the test
            return say(f"PAUSED after epoch {state['epoch']}: the time of this session is over")
        begin, epoch = time.time(), state["epoch"] + 1
        torch.manual_seed(cfg["seed"] * 1000 + epoch)               # so a continued run is the same as a run without a break
        losses = model.train_epoch(epoch, optimizer, scaler, average.after_step)
        if not np.isfinite(losses).all() and small_numbers:
            raise FloatingPointError
        if not np.isfinite(losses).all():
            write_json(out / "stopped.json", dict(reason="the loss is not a number"))
            return say(f"STOPPED: the loss is not a number in epoch {epoch}. These settings do not work")
        line = dict(epoch=epoch, ranking_loss=losses[0], rating_loss=losses[1], train_seconds=time.time() - begin)
        average.swap()                                              # now the model is the average
        line.update(validate(model, data, judge))
        allowed = patience is not None or epoch in record or (not record and epoch == cfg["epochs"])                 # may this epoch be the best one?
        better = state["best"] is None or (line[own] < state["best"] if smaller else line[own] > state["best"])
        if allowed and better and not state["closed"]:
            state["best"], state["best_epoch"] = line[own], epoch
            torch.save(model.state_dict(), out / "new_best.pt")
            (out / "new_best.pt").replace(out / "best.pt")
        state["closed"] = state["closed"] or (patience is not None and epoch - state["best_epoch"] >= patience)
        if epoch in record:
            state["table"][epoch] = everything(model, data, judge)
        average.swap()                                              # back to the last model for the next epoch
        line["seconds"] = time.time() - begin
        state["log"].append(line)
        state["epoch"], state["seconds"] = epoch, state["seconds"] + line["seconds"]
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), state=state, average=average.weights, average_steps=average.steps), out / "new.pt")
        (out / "new.pt").replace(out / "last.pt")
        pd.DataFrame(state["log"]).to_csv(out / "log.csv", index=False)
        say(f"epoch {epoch:3d} | " + (f"ranking loss {losses[0]:.4f} | " if cfg["method"] != "rating" else "") + f"rating loss {losses[1]:.4f} | validation "
            + (f"RMSE {line['RMSE']:.4f} " if own == "RMSE" else "") + f"R@20 {line['R@20']:.4f} N@20 {line['N@20']:.4f} {'*' if state['best_epoch'] == epoch else ' '} | {line['seconds']:.0f} s")

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    final_test(model, data, judge, state, out, say)
    (out / "best.pt").replace(out / "final.pt")                     # final.pt is the finished model
    (out / "last.pt").unlink(missing_ok=True)


def predict(model, users, items, zu, zp):
    """The predicted ratings, between 1 and 5 stars. They are limited only here and in the list of the method "combined"."""
    with autocast(model.data):
        return torch.cat([model.rate(u, i, zu[u], zp[i], "val") for u, i in zip(users.split(65536), items.split(65536))]).float().clamp(1, 5)


@torch.no_grad()
def validate(model, data, judge):
    """The validation after every epoch: the top 20 lists of 20,000 users. The method "rating" also needs its own measure, the RMSE of all validation reviews."""
    everyone = OWN_MEASURE[model.method][0] == "RMSE"
    zu, zp = model.vectors_for("val", judge.all_users if everyone else judge.sample)
    line = errors(predict(model, data.val_user, data.val_item, zu, zp), data.val_rating) if everyone else {}
    return line | judge.look(model.scorer("val", judge.sample, zu[judge.sample] if everyone else zu, zp), judge.sample, "val")[0]


@torch.no_grad()
def everything(model, data, judge, keep=None):
    """All measures, all users. Only the training reviews are visible, also in the test.

    keep: a dictionary that gets the details (the lists and the results of the single users)."""
    d, users = data, judge.all_users
    zu, zp = model.vectors_for("val", users)
    result, looks = {}, judge.look(model.scorer("val", users, zu, zp), users, "val", "test")
    for (lists, rows, rank, best), name, user, item, truth in zip(looks, ("validation", "test"), (d.val_user, d.test_user), (d.val_item, d.test_item), (d.val_rating, d.test_rating)):
        stars = predict(model, user, item, zu, zp)
        result[name] = lists | errors(stars, truth)
        if keep is not None:
            keep[name] = dict(rows=rows, rank=rank, best=best, stars=stars)
    if keep is not None:                                            # the predicted ratings of the recommended products
        best = keep["test"]["best"]
        keep["stars"] = predict(model, users.repeat_interleave(best.shape[1]), best.flatten(), zu, zp).view(best.shape)
    return result


@torch.no_grad()
def final_test(model, data, judge, state, out, say):
    """The test of the best epoch. Everything is saved for the tables and figures."""
    begin, d, keep = time.time(), data, {}
    result = everything(model, d, judge, keep)
    rank = torch.zeros(d.U, dtype=torch.int32, device=d.device)
    rank[keep["test"]["rows"]] = keep["test"]["rank"].int()         # one test product per user; 0 = the user has no test product
    np.save(out / "test_rank.npy", rank.cpu().numpy())
    np.save(out / "test_stars.npy", torch.stack([keep["test"]["stars"], d.test_rating], 1).cpu().numpy())    # predicted and true stars
    np.save(out / "validation_recall.npy", recall_of_users(keep["validation"]["rows"], keep["validation"]["rank"], d.U))
    np.savez_compressed(out / "top20.npz", products=keep["test"]["best"].int().cpu().numpy(), stars=keep["stars"].half().cpu().numpy())

    # groups of users: how many training reviews do they have? And how many stars did the test product get?
    n_train, stars = torch.bincount(d.user[d.train], minlength=d.U), torch.zeros(d.U, device=d.device)
    stars[d.test_user] = d.test_rating
    of_user = torch.zeros(d.U, device=d.device)
    of_user[d.test_user] = (keep["test"]["stars"] - d.test_rating) ** 2
    groups = {"Users with 1 to 3 training reviews": n_train <= 3, "Users with 4 to 6 training reviews": (n_train >= 4) & (n_train <= 6),
              "Users with 7 to 12 training reviews": (n_train >= 7) & (n_train <= 12), "Users with more than 12 training reviews": n_train > 12,
              "Test product got 4 or 5 stars": stars >= 4, "Test product got 3 stars": stars == 3, "Test product got 1 or 2 stars": stars <= 2}
    result["groups"] = {}
    for name, member in groups.items():
        member = member & (rank > 0)
        if member.any():
            result["groups"][name] = dict(users=int(member.sum()), **top_metrics(torch.arange(int(member.sum())), rank[member], int(member.sum())), RMSE=float(of_user[member].mean().sqrt()))
    result["epochs"] = {str(epoch): row for epoch, row in state["table"].items()}
    result["look"] = look_inside(model, d, judge, out)
    result["run"] = dict(method=model.method, best_epoch=state["best_epoch"], epochs=state["epoch"], parameters=sum(p.numel() for p in model.parameters()), memory_parts=model.parts,
                         training_minutes=state["seconds"] / 60, seconds_per_epoch=float(np.median([x["seconds"] for x in state["log"]])),
                         test_seconds=time.time() - begin, memory_gb=torch.cuda.max_memory_allocated() / 1e9 if d.device.type == "cuda" else None)
    write_json(out / "metrics.json", result)
    say(f"FINISHED | best epoch {state['best_epoch']} | " + " | ".join(f"{part} " + " ".join(f"{k} {result[part][k]:.4f}" for k in ("R@20", "P@20", "N@20", "RMSE", "MAE")) for part in ("validation", "test")))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    train(json.loads((folder / "config.json").read_text()), sys.argv[2], sys.argv[3], folder, float(sys.argv[4]), lambda text: print(text, flush=True))
