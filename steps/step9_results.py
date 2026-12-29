"""STEP 9: tables and figures for all datasets that are trained.

Result: output/results/ with results.html (everything on one page), tables as CSV and LaTeX, figures as PNG and PDF, all_results.csv, results.zip.
It also works while some trainings are not finished. Then the table shows "not finished"."""
import base64
import html
import math
import zipfile

import matplotlib.ticker

from common import *
from settings import METHODS, MODEL_SETTINGS, PARTS, TITLES

RESULTS = OUTPUT / "results"
for folder in (RESULTS / "tables", RESULTS / "figures"):
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.iterdir():
        old.unlink()
METRICS = {"R@20": "R@20", "P@20": "P@20", "NDCG@20": "N@20"}       # name in the tables: name in metrics.json
ERRORS = {"RMSE": "RMSE", "MAE": "MAE"}                             # smaller is better
COLORS = {"rating": GREEN, "ranking": ORANGE, "combined": BLUE}     # a method always keeps its colour and its marker
MARKERS = {"rating": "s", "ranking": "^", "combined": "o"}
FULL = "Full model"


# ---------------------------------------------------------------- Find the datasets that are trained
def find_studies():
    found, places = {}, [f for f in sorted(OUTPUT.iterdir()) if f.is_dir()]
    for start in INPUTS:
        places += [Path(folder) for folder, _, files in os.walk(start, followlinks=True) if "study.json" in files]
    for place in places:
        if (place / "study.json").is_file():
            study = json.loads((place / "study.json").read_text())
            if "methods" in study:                                  # not a result of an older version
                found.setdefault(study["dataset"], study | dict(folder=place))
    order = [name for name in DATASETS if name in found] + sorted(name for name in found if name not in DATASETS)
    return {name: found[name] for name in order}


studies = find_studies()
if not studies:
    say("There are no trained models yet. Run the step training first: python main.py")
    raise SystemExit
say(f"Trained datasets: {', '.join(study['label'] for study in studies.values())}")
_results = {}


def result(study, run):
    """The numbers of a run. {} = no result yet."""
    file = study["folder"] / "runs" / (run or "-") / "metrics.json"
    if file not in _results:
        _results[file] = json.loads(file.read_text()) if file.is_file() else {}
    return _results[file]


def reason(study, run):
    """Why is there no number?"""
    file = study["folder"] / "runs" / (run or "-") / "stopped.json"
    return json.loads(file.read_text())["reason"] if file.is_file() else "not finished"


words = lambda value: "-".join(map(str, value)) if isinstance(value, list) else str(value)
final_of = lambda mine: mine["final"] or mine["start"]              # before the end, the training with the start values is shown
EVERY = [(study, method, mine) for study in studies.values() for method, mine in study["methods"].items()]
OPEN = "" if all(mine["final"] for *_, mine in EVERY) else "Not all trainings are finished. Until then, the training with the start values is shown. "


# ---------------------------------------------------------------- Save a table as CSV, LaTeX and HTML
BLOCKS, PAGE, LATEX = [], [], ["% These tables need: \\usepackage{booktabs,multirow,graphicx}", ""]


def tex(text):
    text = str(text)
    for a, b in (("\\", r"\textbackslash "), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("±", r"$\pm$"), ("–", "--"), ("×", r"$\times$")):
        text = text.replace(a, b)
    return text


def number(x, digits=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{digits}f}" if isinstance(x, float) else f"{x:,}" if isinstance(x, (int, np.integer)) else str(x)


def save_table(name, title, table, note="", best=None, digits=4):
    """best = "row": the best number of every row is bold. "column": the best number of every column inside one dataset is bold.

    The best number is the largest one. For errors (RMSE, MAE) it is the smallest one."""
    table = table.reset_index(drop=True)
    table.to_csv(RESULTS / "tables" / f"{name}.csv", index=False)
    columns, count = list(table.columns), len(table)
    numbers = {(i, j) for i in range(count) for j in range(len(columns)) if isinstance(table.iat[i, j], float) and not math.isnan(table.iat[i, j])}
    error = lambda i, j: any(word in str(columns[j] if best == "column" else table.at[i, "Metric"]) for word in ERRORS)
    if best == "row":
        groups = [[(i, j) for j in range(len(columns))] for i in range(count)]
    elif best:
        groups = [[(i, j) for i in block] for block in (table.groupby("Dataset", sort=False).indices.values() if "Dataset" in table else [range(count)]) for j in range(len(columns))]
    bold = set()
    for group in groups if best else ():
        group = [cell for cell in group if cell in numbers]
        if len(group) > 1:
            top = (min if error(*group[0]) else max)(round(table.iat[cell], digits) for cell in group)
            bold |= {cell for cell in group if round(table.iat[cell], digits) == top}

    # equal names of datasets and methods below each other are written once
    merged = [c for c in ("Dataset", "Method") if c in table]
    key = lambda i, c: tuple(table.at[i, x] for x in merged[:merged.index(c) + 1])
    same = lambda i, c: i > 0 and key(i, c) == key(i - 1, c)
    def size(i, c):
        n = 1
        while i + n < count and same(i + n, c):
            n += 1
        return n
    is_text = [not any((i, j) in numbers or isinstance(table.iat[i, j], (int, np.integer)) for i in range(count)) for j in range(len(columns))]
    rows_html, rows_tex = [], []
    for i in range(count):
        cells_html, cells_tex = [], []
        for j, column in enumerate(columns):
            text = number(table.iat[i, j], digits)
            if column in merged:
                if not same(i, column):
                    cells_html.append(f'<th rowspan="{size(i, column)}">{html.escape(text)}</th>')
                cells_tex.append("" if same(i, column) else rf"\multirow{{{size(i, column)}}}{{*}}{{{tex(text)}}}" if size(i, column) > 1 else tex(text))
                continue
            left = ' class="t"' if is_text[j] else ""
            cells_html.append(f"<td{left}>{'<b>' if (i, j) in bold else ''}{html.escape(text)}{'</b>' if (i, j) in bold else ''}</td>")
            cells_tex.append(rf"\textbf{{{tex(text)}}}" if (i, j) in bold else tex(text))
        new_dataset, new_method = "Dataset" in table and i > 0 and not same(i, "Dataset"), len(merged) == 2 and i > 0 and not same(i, "Method") and count > table[merged].drop_duplicates().shape[0]
        rows_html.append(f"<tr{' class=next' if new_dataset else ' class=part' if new_method else ''}>{''.join(cells_html)}</tr>")
        rows_tex.append(("\\midrule\n" if new_dataset else f"\\cmidrule(lr){{2-{len(columns)}}}\n" if new_method else "") + " & ".join(cells_tex) + r" \\")
    head = "".join(f"<th{' class=t' if t else ''}>{html.escape(str(c))}</th>" for c, t in zip(table.columns, is_text))
    BLOCKS.append(f"<h2>{html.escape(title)}</h2>" + (f"<p>{html.escape(note)}</p>" if note else "")
                  + f'<div class="wide"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>')
    PAGE.append(dict(html=BLOCKS[-1]))
    latex = "\n".join([r"\begin{table}[t]", r"\centering", rf"\caption{{{tex(title)}}}", rf"\label{{tab:{name.replace('_', '-')}}}", r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
                       rf"\begin{{tabular}}{{{''.join('l' if t else 'c' for t in is_text)}}}", r"\toprule", " & ".join(tex(c) for c in table.columns) + r" \\", r"\midrule", *rows_tex, r"\bottomrule", r"\end{tabular}}",
                       r"\end{table}"])
    (RESULTS / "tables" / f"{name}.tex").write_text(latex + "\n")
    LATEX.extend([latex, ""])
    print(f"\n{title}", flush=True)
    show(table.map(lambda x: number(x, digits)), width=70)


def save_chart(fig, name, title):
    save_figure(fig, name, RESULTS / "figures")
    picture = base64.b64encode((RESULTS / "figures" / f"{name}.png").read_bytes()).decode()
    BLOCKS.append(f'<img src="data:image/png;base64,{picture}" alt="{html.escape(title)}">')
    PAGE.append(dict(figure=f"figures/{name}.png"))


def clean_axes(a):
    a.grid(axis="y", color=GREY, linewidth=0.6)
    a.set_axisbelow(True)
    a.tick_params(length=0)


# ---------------------------------------------------------------- 1. The three methods
OF_VALIDATION = "Validation R@20"
rows = []
for study, method, mine in EVERY:
    found = result(study, final_of(mine))
    if found:
        rows.append((study["label"], METHODS[method][0], METHODS[method][1], found["validation"]["R@20"], *(found["test"][key] for key in [*METRICS.values(), *ERRORS])))
if rows:
    ends = [f"{study['label']}: the final method is {METHODS[study['final_method']][0]}. {study['reason']}" for study in studies.values() if study["final_method"]]
    save_table("methods", "The three methods", pd.DataFrame(rows, columns=["Dataset", "Method", "Top 20 list", OF_VALIDATION, *METRICS, *ERRORS]),
               OPEN + "Every method has its own training and its own best values. The first number is from the validation reviews, all others are from the test reviews. " + " ".join(ends), best="column")
rows = []
for study, method, mine in EVERY:
    found, used = result(study, final_of(mine)), mine["final_values"] or study["start_values"]
    if found:
        rows.append((study["label"], METHODS[method][0], *(words(used[name]) for name in MODEL_SETTINGS), str(found["run"]["best_epoch"])))
if rows:
    save_table("best_values", "The best values of every method", pd.DataFrame(rows, columns=["Dataset", "Method", *(TITLES[name] for name in MODEL_SETTINGS), "Best epoch"]),
               OPEN + "Found with the validation reviews: smallest RMSE for the method Rating, highest R@20 for Ranking and Combined.")


# ---------------------------------------------------------------- 2. One table and one figure per setting
def setting_table(name, title, columns, value_of, note):
    """Rows: dataset, method and metric. Columns: the tested values. value_of(study, mine, column) = (validation, test) or a text."""
    rows = []
    for study, method, mine in EVERY:
        found = [value_of(study, mine, column) for column in columns]
        if all(x is None for x in found):
            continue
        cell = lambda x, part, key: "–" if x is None else x if isinstance(x, str) else float(x[part][key])
        own = "RMSE" if method == "rating" else "R@20"
        rows.append((study["label"], METHODS[method][0], f"Validation {own}", *(cell(x, 0, own) for x in found)))
        rows += [(study["label"], METHODS[method][0], text, *(cell(x, 1, key) for x in found)) for text, key in [*METRICS.items(), ("RMSE", "RMSE")]]
    if rows:
        save_table(name, title, pd.DataFrame(rows, columns=["Dataset", "Method", "Metric", *columns]), note, best="row")


def setting_figure(name, title, xlabel, columns, value_of, numeric=False):
    """One row of pictures per dataset: R@20, NDCG@20 and RMSE of the test reviews. One line per method."""
    points = {}
    for study, method, mine in EVERY:
        found = [(column, x[1]) for column in columns for x in [value_of(study, mine, column)] if isinstance(x, tuple)]
        if len(found) > 1:
            points.setdefault(study["label"], {})[method] = found
    if not points:
        return
    fig, axes = plt.subplots(len(points), 3, figsize=(12.6, 3.4 * len(points) + 0.4), squeeze=False)
    for line, (label, lines) in zip(axes, points.items()):
        for a, (text, key) in zip(line, (("R@20", "R@20"), ("NDCG@20", "N@20"), ("RMSE", "RMSE"))):
            for method, found in lines.items():
                x, y = [int(value) if numeric else columns.index(value) for value, _ in found], [metrics[key] for _, metrics in found]
                a.plot(x, y, color=COLORS[method], linewidth=2, marker=MARKERS[method], markersize=7, markeredgecolor="white", markeredgewidth=1.2, label=METHODS[method][0])
            if numeric:
                a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            else:
                a.set_xticks(range(len(columns)), columns)
                a.margins(x=0.08)
            if key != "RMSE":
                a.set_ylim(0, 1.12 * max(m[key] for found in lines.values() for _, m in found) + 1e-6)
            a.set(title=f"{label + ': ' if len(points) > 1 else ''}{text} (test reviews{', smaller is better' if key == 'RMSE' else ''})", xlabel=xlabel)
            a.title.set_fontsize(10)
            clean_axes(a)
    names = dict(zip(*reversed(axes[0][0].get_legend_handles_labels())))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    fig.legend(names.values(), names, loc="upper center", ncols=len(names), frameon=False, fontsize=10)
    save_chart(fig, name, title)


NOTE = "One setting is changed at a time, all other settings have their start values. The best number of every row is bold. The value of the best model is chosen with the row Validation, never with the test reviews."
for name in MODEL_SETTINGS:
    columns = list(dict.fromkeys(words(row["value"]) for *_, mine in EVERY for row in mine["parameters"].get(name, [])))
    if name != "LAYERS":
        columns.sort(key=float)
    if not columns:
        continue

    def value_of(study, mine, column):
        run = next((row["run"] for row in mine["parameters"].get(name, []) if words(row["value"]) == column), None)
        if run is None:
            return None
        found = result(study, run)
        return (found["validation"], found["test"]) if found else reason(study, run)
    setting_table(name.lower(), TITLES[name], columns, value_of, NOTE)
    setting_figure(name.lower(), TITLES[name], TITLES[name], columns, value_of)

columns = sorted({int(epoch) for study, _, mine in EVERY for epoch in result(study, mine["start"]).get("epochs", {})})
if columns:
    columns = [str(epoch) for epoch in columns]

    def value_of(study, mine, column):
        row = result(study, mine["start"]).get("epochs", {}).get(column)
        return row and (row["validation"], row["test"])
    setting_table("epochs", "Epochs", columns, value_of, "One long training of every method with the start values. The table shows the results after each of these epochs. " + NOTE.split(". ")[1] + ".")
    setting_figure("epochs", "Epochs", "Epoch", columns, value_of, numeric=True)

# ---------------------------------------------------------------- 3. The best model of every method without one Transformer
parts = [part for part in PARTS if any(part in mine["without"] for *_, mine in EVERY)]
if parts:
    rows, details, bars = [], [], []
    for study, method, mine in EVERY:
        full, found = result(study, mine["final"]), {part: result(study, mine["without"].get(part)) for part in parts}
        if not full or not mine["without"]:
            continue
        name = METHODS[method][0]
        cell = lambda part, key: float(found[part]["test"][key]) if found[part] else reason(study, mine["without"][part]) if part in mine["without"] else "–"
        rows += [(study["label"], name, text, full["test"][key], *(cell(part, key) for part in parts)) for text, key in [*METRICS.items(), ("RMSE", "RMSE")]]
        details.append((study["label"], name, FULL, *(full["test"][key] for key in ("R@20", "N@20", "RMSE")), "–", "–", "–", "–"))
        bars.append((study["label"], method, [(FULL, full["test"]["R@20"], "")]))
        load = lambda run, file: np.load(study["folder"] / "runs" / run / file)
        for part in parts:
            if not found[part]:
                continue
            a, b = found[part]["test"], full["test"]
            here, there = ((x > 0) & (x <= 20) for x in (load(mine["without"][part], "test_rank.npy"), load(mine["final"], "test_rank.npy")))
            only_here, only_full = int((here & ~there).sum()), int((there & ~here).sum())
            p_list = math.erfc(abs(only_here - only_full) / math.sqrt(2 * max(only_here + only_full, 1)))                  # McNemar test
            one, two = (np.square(x[:, 0] - x[:, 1]) for x in (load(mine["without"][part], "test_stars.npy").astype(np.float64), load(mine["final"], "test_stars.npy").astype(np.float64)))
            spread = (one - two).std() / math.sqrt(len(one))
            p_stars = math.erfc(abs((one - two).mean()) / spread / math.sqrt(2)) if spread > 0 else 1.0                    # paired test of the squared errors
            changes = {key: f"{100 * (a[key] / max(b[key], 1e-9) - 1):+.1f}%".replace("-0.0%", "+0.0%") for key in ("R@20", "RMSE")}
            show_p = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"
            details.append((study["label"], name, PARTS[part][0], a["R@20"], a["N@20"], a["RMSE"], changes["R@20"], show_p(p_list), changes["RMSE"], show_p(p_stars)))
            bars[-1][2].append((PARTS[part][0], a["R@20"], changes["R@20"]))
    if rows:
        save_table("without_transformer", "The model without one Transformer", pd.DataFrame(rows, columns=["Dataset", "Method", "Metric", FULL, *(PARTS[part][0] for part in parts)]),
                   "Test reviews. w/o = without. Every version is trained from the beginning with the best values of its method.", best="row")
        save_table("without_transformer_details", "The model without one Transformer: how large is the change?",
                   pd.DataFrame(details, columns=["Dataset", "Method", "Model", "R@20", "NDCG@20", "RMSE", "Change of R@20", "p-value (R@20)", "Change of RMSE", "p-value (RMSE)"]),
                   "A p-value below 0.05 means: the difference is not only chance (same test users, McNemar test for R@20 and paired test of the squared errors for RMSE).")
        labels, used = list(dict.fromkeys(label for label, *_ in bars)), [method for method in METHODS if any(method == m for _, m, _ in bars)]
        fig, axes = plt.subplots(len(labels), len(used), figsize=(4.1 * len(used) + 2, 0.42 * (len(parts) + 1) * len(labels) + 0.9 * len(labels)), squeeze=False)
        for line, label in zip(axes, labels):
            for a, method in zip(line, used):
                some = next((x[::-1] for l, m, x in bars if (l, m) == (label, method)), [])
                drawn = a.barh([x[0] for x in some], [x[1] for x in some], color=[COLORS[method] if x[0] == FULL else "#aeb6c2" for x in some], height=0.66)
                a.bar_label(drawn, labels=[f"{x[1]:.4f}" + (f" ({x[2]})" if x[2] else "") for x in some], padding=3, fontsize=9)
                a.set(title=f"{label + ': ' if len(labels) > 1 else ''}{METHODS[method][0]}, R@20", xlim=(0, 1.6 * max([x[1] for x in some], default=0) + 1e-6))
                a.tick_params(length=0)
                a.spines["left"].set_visible(False)
            for a in line[1:]:
                a.set_yticklabels([])
        fig.tight_layout()
        save_chart(fig, "without_transformer", "The model without one Transformer")

# ---------------------------------------------------------------- 4. Groups of users, errors of the predicted rating, other random numbers
rows = []
for study in studies.values():
    found = {method: result(study, final_of(mine)).get("groups", {}) for method, mine in study["methods"].items()}
    for group in dict.fromkeys(name for x in found.values() for name in x):
        users = next(x[group]["users"] for x in found.values() if group in x)
        rows.append((study["label"], group, users, *(found.get(method, {}).get(group, {}).get(key) for key in ("R@20", "RMSE") for method in METHODS)))
if rows:
    save_table("groups", "Results for groups of users and test products", pd.DataFrame(rows, columns=["Dataset", "Group", "Users", *(f"{METHODS[method][0]}: {key}" for key in ("R@20", "RMSE") for method in METHODS)]),
               OPEN + "Best model of every method, test reviews.")
rows = []
for study in studies.values():
    file = study["folder"] / "checks_training.json"
    if file.is_file():
        rows += [(study["label"], name, x["test"]["RMSE"], x["test"]["MAE"]) for name, x in json.loads(file.read_text())["stars"].items()]
    rows += [(study["label"], f"Our proposed model, {METHODS[method][0]}", *(found["test"][key] for key in ERRORS)) for method, mine in study["methods"].items() for found in [result(study, final_of(mine))] if found]
if rows:
    save_table("rating_errors", "Errors of the predicted rating", pd.DataFrame(rows, columns=["Dataset", "Model", *ERRORS]), OPEN + "Test reviews. A smaller error is better. The first two rows are simple guesses from the training reviews.", best="column")
rows = []
for study, method, mine in EVERY:
    found = [x for x in (result(study, run) for run in mine["seeds"].values()) if x]
    if len(found) > 1:
        rows.append((study["label"], METHODS[method][0], ", ".join(mine["seeds"]), *(f"{np.mean(x):.4f} ± {np.std(x, ddof=1):.4f}" for key in [*METRICS.values(), *ERRORS] for x in [[y["test"][key] for y in found]])))
if rows:
    save_table("seeds", "Average and spread with different random numbers (seeds)", pd.DataFrame(rows, columns=["Dataset", "Method", "Seeds", *METRICS, *ERRORS]), "Best model of every method, test reviews.")

# ---------------------------------------------------------------- 5. The top 20 lists
for study, method, mine in EVERY:
    file = study["folder"] / "runs" / final_of(mine) / "top20.npz"
    if not file.is_file():
        continue
    dataset, lists = study["dataset"], np.load(file)
    U, K = lists["products"].shape
    table = pd.DataFrame(dict(user=np.repeat(np.arange(U), K), place=np.tile(np.arange(1, K + 1), U), product=lists["products"].ravel(), predicted_rating=lists["stars"].ravel().astype(np.float32).round(2)))
    names = next((f for f in [study["folder"] / "products.parquet", *(p / dataset / "products.parquet" for p in INPUTS)] if f.is_file()), look_for("products.parquet") if dataset == DATASET else None)
    if names:
        products = pd.read_parquet(names, columns=["item_idx", "parent_asin", "title"]).set_index("item_idx")
        table["product_id"], table["title"] = products.parent_asin.reindex(table["product"]).to_numpy(), products.title.reindex(table["product"]).to_numpy()
    if mine["final"] and (OUTPUT / dataset).is_dir():
        table.to_parquet(OUTPUT / dataset / f"top20_{method}.parquet", index=False)
    table[table.user < 100].to_csv(RESULTS / f"top20_first_100_users_{dataset}_{method}.csv", index=False)

# ---------------------------------------------------------------- 6. The dataset, and a list of all trainings
rows = []
for study in studies.values():
    file = next((f for f in [study["folder"] / "ring_layout.json", *[place / study["dataset"] / "ring_layout.json" for place in INPUTS]] if f.is_file()), None)
    if file is None and study["dataset"] == DATASET:
        file = look_for("ring_layout.json")
    if file is not None:
        size = json.loads(file.read_text())
        ratings = size["lines"] + size["users"]                     # training and validation reviews + one test review per user
        rows.append((study["label"], size["users"], size["products"], size["categories"], ratings, f"{100 * (1 - ratings / size['users'] / size['products']):.2f}%"))
if rows:
    save_table("datasets", "The datasets", pd.DataFrame(rows, columns=["Dataset", "Users", "Products", "Categories", "Ratings", "Empty part of the user-product table"]),
               "Every user has one test review, the newest one. Two thirds of the other reviews are for training, one third is for validation.")

rows = []
for study in studies.values():
    for folder in sorted((study["folder"] / "runs").iterdir(), key=lambda f: (list(METHODS).index(f.name.split("_")[0]) if f.name.split("_")[0] in METHODS else 9, f.name)):
        cfg = json.loads((folder / "config.json").read_text()) if (folder / "config.json").is_file() and "_old_" not in folder.name else {}
        if cfg.get("method") not in METHODS:
            continue
        found, mine = result(study, folder.name), study["methods"].get(cfg["method"], {})
        role = [text for text, runs in (("start values", [mine["start"]]), ("epochs", [mine["start"]] if study["table"] else []), ("best values together", [mine["together"]] if mine["best"] else []), ("best model", [mine["final"]]),
                                        *((TITLES[name], [row["run"] for row in tested if row["run"] != mine["start"]]) for name, tested in mine["parameters"].items()),
                                        *((PARTS[part][0], [run]) for part, run in mine["without"].items()), ("seed", [run for run in mine["seeds"].values() if run != mine["final"]])) if folder.name in runs] if mine else []
        line = {"Dataset": study["label"], "Method": METHODS[cfg["method"]][0], "Training": ", ".join(role) or "earlier training", **{TITLES[name]: words(cfg[key]) for name, (key, *_) in MODEL_SETTINGS.items()}, "Seed": str(cfg["seed"])}
        if found:
            run = found["run"]
            line |= {"Status": "finished", "Best epoch": run["best_epoch"], OF_VALIDATION: found["validation"]["R@20"], "Validation RMSE": found["validation"]["RMSE"], **{text: found["test"][key] for text, key in [*METRICS.items(), *ERRORS.items()]},
                     "Minutes": f"{run['training_minutes']:.0f}", "GPU memory (GB)": f"{run['memory_gb']:.1f}" if run["memory_gb"] else None, "Numbers in the model": run["parameters"]}
        else:
            line |= {"Status": reason(study, folder.name)}
        rows.append(line | {"Folder": folder.name})
table = pd.DataFrame(rows)
table.to_csv(RESULTS / "all_results.csv", index=False)
wanted = [c for c in table.columns if c not in ("Folder", "Numbers in the model", "P@20", "MAE", TITLES["LAYERS"], "Seed")]
short = table[wanted].astype(object).where(table[wanted].notna(), None)
if "Best epoch" in short:
    short["Best epoch"] = pd.Series([None if x is None else str(int(x)) for x in short["Best epoch"]], dtype=object)
save_table("all_trainings", "All trainings", short, "The complete list is in all_results.csv.")

# ---------------------------------------------------------------- One page with everything, and one zip file
(RESULTS / "results_tables.tex").write_text("\n".join(LATEX))
STYLE = """body{font:15px/1.5 system-ui,Arial,sans-serif;color:#1f2937;background:#fff;max-width:1100px;margin:24px auto;padding:0 16px}h1{font-size:24px}h2{font-size:18px;margin:34px 0 6px}
p{color:#4b5563;margin:4px 0 10px}table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:5px 12px;text-align:right;border-bottom:1px solid #e5e7eb;color:#1f2937;background:#fff}
thead th{border-bottom:2px solid #6b7280}tbody th{text-align:left;vertical-align:top}.t{text-align:left}td{white-space:nowrap}tbody th{font-weight:600}tr.next td,tr.next th{border-top:2px solid #9ca3af}tr.part td,tr.part th{border-top:1px solid #9ca3af}img{max-width:100%;margin:14px 0;background:#fff}.wide{overflow-x:auto}"""
page = f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Results</title><style>{STYLE}</style></head><body><h1>Results: {", ".join(s["label"] for s in studies.values())}</h1>{"".join(BLOCKS)}</body></html>'
(RESULTS / "results.html").write_text(page)
(RESULTS / "page.json").write_text(json.dumps(PAGE))                # the notebook shows these parts one after another
with zipfile.ZipFile(RESULTS / "results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for file in [RESULTS / "results.html", RESULTS / "all_results.csv", RESULTS / "results_tables.tex", *sorted((RESULTS / "tables").iterdir()), *sorted((RESULTS / "figures").iterdir()), *sorted(RESULTS.glob("top20_*.csv"))]:
        z.write(file, file.relative_to(RESULTS))
    z.write(ROOT / "config.py", "config.py")
    for dataset, study in studies.items():
        for file in [*study["folder"].glob("*.json"), *(study["folder"] / "report").glob("*"), *(study["folder"] / "runs").glob("*/*")]:
            if file.name in ("config.json", "metrics.json", "log.csv", "log.txt", "stopped.json") or (file.is_file() and "runs" not in file.relative_to(study["folder"]).parts):
                z.write(file, Path("details") / dataset / file.relative_to(study["folder"]))
say(f"Everything is saved in {RESULTS}: results.html, {len(list((RESULTS / 'tables').glob('*.csv')))} tables (CSV and LaTeX), {len(list((RESULTS / 'figures').glob('*.png')))} figures (PNG and PDF), results.zip")
