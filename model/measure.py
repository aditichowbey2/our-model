"""Measures the top 20 lists (R@20, P@20, NDCG@20) and the predicted ratings (RMSE, MAE)."""
import math

import numpy as np
import torch


@torch.no_grad()
def ranks(score, users, jobs, P, size=1024):
    """The place of every wanted product in the list of its user (1 = first).

    score(rows) gives the scores of all products for users[rows].
    jobs: a list of (target_user, target_item, seen_user, seen_item). target = the pairs to find. seen = the products that are left out of the lists.
    The result for every job: the row of the user and the place for every target pair, and the best 20 products of every user."""
    device = users.device
    row_of = torch.full((int(max(max(users.max(), u.max(), s.max()) for u, _, s, _ in jobs)) + 1,), -1, device=device)
    row_of[users] = torch.arange(len(users), device=device)
    edges = torch.arange(0, len(users) + size, size, device=device)

    def sorted_pairs(user, item):
        row = row_of[user]
        row, item = row[row >= 0], item[row >= 0]
        order = torch.argsort(row, stable=True)
        return row[order], item[order], torch.searchsorted(row[order].contiguous(), edges)
    jobs = [(sorted_pairs(*job[:2]), sorted_pairs(*job[2:]), [], []) for job in jobs]
    for b in range(0, math.ceil(len(users) / size)):
        S = score(torch.arange(b * size, min((b + 1) * size, len(users)), device=device)).float()
        for (row, item, place), (seen_row, seen_item, seen_place), result, best in jobs:
            r, i, seen = row[place[b]:place[b + 1]] - b * size, item[place[b]:place[b + 1]], slice(seen_place[b], seen_place[b + 1])
            T = S.clone()
            T[seen_row[seen] - b * size, seen_item[seen]] = -torch.inf
            found = T[r, i]
            result.append(torch.cat([(T[x] > f[:, None]).sum(1) + 1 for x, f in zip(r.split(1024), found.split(1024))]) if len(r) else r)
            best.append(T.topk(min(20, P), dim=1).indices)
    return [(row, torch.cat(result), torch.cat(best)) for (row, _, _), _, result, best in jobs]


def top_metrics(rows, rank, n_users):
    """R@10, R@20, P@20, NDCG@10 and NDCG@20: the average over the users that have something to find."""
    rows, rank = rows.cpu().numpy(), rank.cpu().numpy()
    number = np.bincount(rows, minlength=n_users)
    has, result = number > 0, {}
    ideal = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, 22)))]
    for k in (10, 20):
        hits = np.bincount(rows, weights=rank <= k, minlength=n_users)
        gain = np.bincount(rows, weights=(rank <= k) / np.log2(rank + 1), minlength=n_users)
        result[f"R@{k}"] = float((hits[has] / number[has]).mean())
        result[f"N@{k}"] = float((gain[has] / ideal[np.minimum(number[has], k)]).mean())
        if k == 20:
            result["P@20"] = float(hits[has].mean() / 20)
    return result


class Judge:
    """Measures a model on the validation or test reviews. It is the same for every method.

    Products that the user already has are never in his list: for the validation his training products, for the test his training and validation products."""

    def __init__(self, data):
        self.data = data
        rng = np.random.default_rng(0)
        with_val = torch.unique(data.user[~data.train]).cpu().numpy()
        self.sample = torch.tensor(np.sort(rng.choice(with_val, min(20_000, len(with_val)), replace=False)), device=data.device)
        self.all_users = torch.arange(data.U, device=data.device)

    def look(self, score, users, *parts):
        """parts: "val", "test" or both. Both together are faster than one after another. For every part: the metrics, and the results of the single users."""
        d, jobs = self.data, []
        for part in parts:
            jobs.append((d.val_user, d.val_item, d.user[d.train], d.item[d.train]) if part == "val" else (d.test_user, d.test_item, d.user, d.item))
        result = [(top_metrics(rows, rank, len(users)), rows, rank, best) for rows, rank, best in ranks(score, users, jobs, d.P)]
        return result if len(parts) > 1 else result[0]


def recall_of_users(rows, rank, n_users):
    """R@20 of every single user. -1 = the user has nothing to find."""
    rows, rank = rows.cpu().numpy(), rank.cpu().numpy()
    number = np.bincount(rows, minlength=n_users)
    return np.where(number > 0, np.bincount(rows, weights=rank <= 20, minlength=n_users) / np.maximum(number, 1), -1).astype(np.float32)


def errors(guess, truth):
    """The errors of the predicted ratings. The guess is limited to 1 ... 5 stars."""
    guess = guess.clamp(1, 5)
    return {"RMSE": float(((guess - truth) ** 2).mean().sqrt()), "MAE": float((guess - truth).abs().mean())}


@torch.no_grad()
def star_references(d):
    """Two simple ways to guess the stars, from the training reviews. (1) The average of the product. (2) Average of all + user value + product value.

    The second one is strong and well known. How careful it is with few reviews (weight) is chosen on the validation reviews."""
    def values(user, item, stars, weight):
        mean = stars.mean()
        b_user, b_item = torch.zeros(d.U, device=d.device), torch.zeros(d.P, device=d.device)
        n_user, n_item = torch.bincount(user, minlength=d.U), torch.bincount(item, minlength=d.P)
        for _ in range(15):
            b_item = torch.zeros_like(b_item).index_add_(0, item, stars - mean - b_user[user]) / (n_item + weight)
            b_user = torch.zeros_like(b_user).index_add_(0, user, stars - mean - b_item[item]) / (n_user + weight)
        return mean, b_user, b_item

    user, item, stars = d.user[d.train], d.item[d.train], d.rating[d.train]
    result, best = {}, None
    for weight in (1, 2, 3, 5, 8, 12, 20):
        mean, b_user, b_item = values(user, item, stars, weight)
        validation, test = (errors(mean + b_user[u] + b_item[i], truth) for u, i, truth in ((d.val_user, d.val_item, d.val_rating), (d.test_user, d.test_item, d.test_rating)))
        if best is None or validation["RMSE"] < best["validation"]["RMSE"]:
            best = dict(validation=validation, test=test, weight=weight)
    result["User value + product value"] = best

    number = torch.bincount(item, minlength=d.P)
    average = torch.zeros(d.P, device=d.device).index_add_(0, item, stars) / number.clamp(min=1)
    average = torch.where(number > 0, average, stars.mean())
    result["Average of the product"] = dict(validation=errors(average[d.val_item], d.val_rating), test=errors(average[d.test_item], d.test_rating))
    return result
