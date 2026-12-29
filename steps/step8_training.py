"""STEP 8: all trainings. Every method (rating, ranking, combined) is trained, adjusted and tested on its own.

A. Find the best values of the method: the start values, and every other value of config.py. Only one setting is changed at a time.
B. The full model with all best values together. The better one stays: this combination or the best single run. = BEST MODEL of the method
C. The best model without one Transformer (WITHOUT), and with other random numbers (SEED).
D. Compare the methods. The one with the highest R@20 is the FINAL METHOD. If the difference is not larger than chance, "combined" is taken.

Every decision uses only the validation reviews. The test reviews are only measured and shown.
Every run has its own folder in output/<dataset>/runs. The name of the folder contains the settings, so a finished run is never trained again.
Several graphics cards: one run per card at the same time."""
import math
import shutil

import torch

from common import *
from model.train import OWN_MEASURE
from settings import METHODS, MODEL_SETTINGS, PARTS, epochs, methods, seeds, values, without

RUN_DIR = OUT_DIR / "runs"
RUN_DIR.mkdir(exist_ok=True)
STOP_AT = float(os.environ.get("MODEL_STOP_AT") or "inf")
FIXED = dict(heads=4, transformer_layers=2, cap=16, weight_decay=1e-6, rating_weight=0.5, negatives=2048, type_level=True, quality_level=True, ring_level=True)       # these settings do not change
FOR_TESTS = json.loads(os.environ.get("MODEL_TEST_SETTINGS", "{}"))
PATIENCE = 5                                                        # early stopping: stop after 5 epochs without a better validation result
EARLY = bool(getattr(config, "EARLY_STOPPING", True))
LIMIT, TABLE = max(epochs()), epochs() if len(epochs()) > 1 else []                                   # the largest number of epochs, and the epochs of the table
(OUT_DIR / "manifest_training.json").unlink(missing_ok=True)

visible = os.environ.get("CUDA_VISIBLE_DEVICES")
GPUS = visible.split(",")[:torch.cuda.device_count()] if visible else [str(i) for i in range(torch.cuda.device_count())]
if not GPUS and not ALLOW_CPU:
    stop_without_gpu()
rings_folder = look_for("ring_layout.json").parent
vectors = find_input("review_embeddings_fp16.npy")
layout = json.loads((rings_folder / "ring_layout.json").read_text())
depth, days = layout.get("depth", 3), pd.read_parquet(rings_folder / "edges.parquet", columns=["day", "rating"])
DATA_ID = f"{layout['version']}-{layout['users']}-{layout['products']}-{layout['lines']}-{int(days.day.astype(np.int64).sum())}-{int(days.rating.sum())}"      # other data = other trainings
if depth < max(values("RING_DEPTH")):
    raise SystemExit(f"STOP: the rings are calculated for depth {depth}, but config.py asks for {max(values('RING_DEPTH'))}. Start the step rings again: python main.py --step rings")
say(f"Dataset: {LABEL} | {len(GPUS)} graphics card(s): {[torch.cuda.get_device_name(i) for i in range(len(GPUS))]}")
if layout["version"] < 6:
    say("NOTE: the files of the rings are from an older version. They are good enough for a test. For the final results, let this program calculate all steps")


# ---------------------------------------------------------------- Settings and names of the runs
def words(value):
    return "-".join(map(str, value)) if isinstance(value, list) else str(value)


def new_run(method, chosen, seed, part=None, table=()):
    """The name and all settings of one run. chosen: {EMBEDDING_SIZE: 64, ...}. table: the epochs whose results are wanted."""
    if not EARLY:                                                   # without early stopping, the best epoch is one of the epochs of the table
        table = TABLE
    cfg = FIXED | dict(method=method, data=DATA_ID) | {MODEL_SETTINGS[name][0]: value for name, value in chosen.items()} | dict(epochs=LIMIT, seed=seed, record=list(table), patience=PATIENCE if EARLY else None)
    cfg = cfg | (PARTS[part][1] if part else {}) | FOR_TESTS
    name = "_".join([method, f"size{chosen['EMBEDDING_SIZE']}", f"batch{chosen['BATCH_SIZE']}", f"depth{chosen['RING_DEPTH']}", f"lr{chosen['LEARNING_RATE']}", f"dropout{chosen['DROPOUT']}",
                     f"layers{words(chosen['LAYERS'])}", f"epochs{LIMIT}{'' if EARLY else 'all'}", f"seed{seed}"] + ([f"without-{part}"] if part else []) + (["table"] if table else []))
    if name not in PLAN:
        PLAN[name] = cfg
        prepare(name)
    return name


def status(name):
    folder = RUN_DIR / name
    if (folder / "metrics.json").exists():
        return "finished"
    if (folder / "stopped.json").exists():
        reason = json.loads((folder / "stopped.json").read_text())
        if reason.get("again") and name not in problems:            # an error of an earlier session: try again
            return "started" if (folder / "last.pt").exists() else "waiting"
        more_memory = max([torch.cuda.get_device_properties(i).total_memory / 1e9 for i in range(len(GPUS))], default=0) > 1.2 * reason.get("memory_gb", 1e9)
        return "waiting" if more_memory else "stopped"              # with a larger graphics card, the run is tried again
    return "started" if (folder / "last.pt").exists() else "waiting"


def prepare(name):
    """Make the folder of the run. A finished (or started) run of an earlier session is used again."""
    folder = RUN_DIR / name
    same = lambda f: (f / "config.json").exists() and json.loads((f / "config.json").read_text()) == PLAN[name]
    if folder.exists() and not same(folder):                        # an older program with other fixed settings
        folder.rename(RUN_DIR / f"{name}_old_{int(time.time())}")
    if status(name) in ("waiting", "stopped"):
        found = [place / "runs" / name for place in all_places()[1:] if same(place / "runs" / name)]
        found = [f for ending in ("metrics.json", "last.pt") for f in found if (f / ending).exists()]
        if found:
            shutil.rmtree(folder, ignore_errors=True)
            shutil.copytree(found[0], folder)
            say(f"Taken over from an earlier session: {name}")
    folder.mkdir(exist_ok=True)
    (folder / "config.json").write_text(json.dumps(PLAN[name], indent=1))


def result(name):
    return json.loads((RUN_DIR / name / "metrics.json").read_text())


def quality(name):
    """The number that decides, from the validation reviews: smallest RMSE for the method "rating", highest R@20 for the others. The test reviews are never used for a decision."""
    if status(name) != "finished":
        return -math.inf
    own, smaller = OWN_MEASURE[PLAN[name]["method"]]
    value = result(name)["validation"][own]
    return -value if smaller else value


# ---------------------------------------------------------------- Checks before the training
PLAN, running, position, problems = {}, {}, {}, {}
start_values, checked = {name: values(name)[0] for name in MODEL_SETTINGS}, OUT_DIR / "checks_training.json"
if not checked.exists() or json.loads(checked.read_text()).get("data") != DATA_ID:
    say("Checks before the training")
    (TMP_DIR / f"check_{DATASET}.json").write_text(json.dumps(FIXED | {MODEL_SETTINGS[name][0]: value for name, value in start_values.items()} | FOR_TESTS | dict(d=16, batch=512, methods=list(METHODS))))
    subprocess.run([sys.executable, "-m", "model.check", str(rings_folder), str(vectors), str(TMP_DIR / f"check_{DATASET}.json"), str(OUT_DIR / "new_checks.json")],
                   check=True, cwd=ROOT, env=dict(os.environ, **({"CUDA_VISIBLE_DEVICES": GPUS[0]} if GPUS else {})))
    found = json.loads((OUT_DIR / "new_checks.json").read_text())
    if print_checks(found["checks"]):
        raise SystemExit(f"STOP: a check failed {found['silent']}. The training does not start.")
    checked.write_text(json.dumps(found | dict(data=DATA_ID), indent=1))
    (OUT_DIR / "new_checks.json").unlink()
    say(f"The most popular products for everybody: test R@20 = {found['popularity']['test']['R@20']:.4f}")


# ---------------------------------------------------------------- One run per graphics card
def start(name, gpu):
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, **({} if os.name == "nt" else {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}))
    with open(RUN_DIR / name / "log.txt", "a") as log:
        return subprocess.Popen([sys.executable, "-u", "-m", "model.train", str(RUN_DIR / name), str(rings_folder), str(vectors), str(STOP_AT)],
                                stdout=log, stderr=subprocess.STDOUT, env=environment, cwd=ROOT)


def train_all(names):
    """Train these runs. The answer is False if the time was not enough."""
    names = list(dict.fromkeys(names))
    waiting = [name for name in names if status(name) in ("waiting", "started")]
    if waiting:
        say(f"{len(waiting)} training(s) in this part, {len(names) - len(waiting)} already done")
    number = {name: f"training {i} of {len(waiting)}" for i, name in enumerate(waiting, 1)}
    for name in waiting:
        print(f"         {number[name]}: {name}", flush=True)
    while waiting or running:
        for gpu in GPUS or [""]:
            if gpu not in running and waiting and time.time() < STOP_AT - 1200:
                name = waiting.pop(0)
                file = RUN_DIR / name / "log.txt"
                position[name] = file.stat().st_size if file.exists() else 0
                running[gpu] = name, start(name, gpu)
                say(f"{number[name]} | starts{f' on graphics card {gpu}' if gpu else ''}")
        if not running:
            break                                                   # no time for a new run
        time.sleep(3)
        for gpu, (name, process) in list(running.items()):
            code = process.poll()
            with open(RUN_DIR / name / "log.txt", "rb") as log:
                log.seek(position[name])
                lines = log.read()
            lines = lines if code is not None else lines[:lines.rfind(b"\n") + 1]
            position[name] += len(lines)
            for line in lines.decode(errors="replace").splitlines():
                if line.startswith(("epoch", "FINISHED", "PAUSED", "STOPPED", "NOTE", "Continue")) or "parameters" in line:
                    say(f"{number[name]} | {line}")
            if code is not None:
                del running[gpu]
                if code != 0:
                    problems[name] = "\n".join((RUN_DIR / name / "log.txt").read_text().splitlines()[-12:])
                    (RUN_DIR / name / "stopped.json").write_text(json.dumps(dict(reason="error, see log.txt", again=True)))
                    say(f"{number[name]} | PROBLEM. The last lines of its log:\n{problems[name]}")
    return all(status(name) in ("finished", "stopped") or name in problems for name in names)


def stage(title, names):
    """Train these runs, then make all tables and figures again. So the finished results can be seen at any time in output/results/results.html."""
    say(title)
    (OUT_DIR / "study.json").write_text(json.dumps(STUDY, indent=1))                                  # which run belongs to which row of the tables?
    finished = train_all(names)
    if subprocess.run([sys.executable, str(ROOT / "steps" / "step9_results.py")], cwd=ROOT, stdout=subprocess.DEVNULL).returncode:
        say("NOTE: the tables could not be made. This changes nothing in the trainings. Please try later: python main.py --step results")
    if not finished:
        say("THE TIME OF THIS SESSION IS OVER. Nothing is lost: start the same program again, and it continues here")
        raise SystemExit(PAUSED)


def compare(a, b):
    """R@20 of run a minus R@20 of run b, for the same users of the validation. p: how probable is such a difference by chance?"""
    x, y = (np.load(RUN_DIR / name / "validation_recall.npy") for name in (a, b))
    difference = (x - y)[(x >= 0) & (y >= 0)].astype(np.float64)
    error = difference.std(ddof=1) / math.sqrt(len(difference)) if len(difference) > 1 else 0.0
    return dict(difference=float(difference.mean()), p=math.erfc(abs(difference.mean()) / error / math.sqrt(2)) if error > 0 else 1.0)


STUDY = dict(dataset=DATASET, label=LABEL, start_values=start_values, early_stopping=EARLY, epochs=LIMIT, table=TABLE, methods={}, comparison={}, final_method=None, reason="")
for method in methods():
    start_run = new_run(method, start_values, seeds()[0], table=TABLE)
    STUDY["methods"][method] = dict(start=start_run, best={}, together=None, final=None, final_values=None, without={}, seeds={}, parameters={
        name: [dict(value=value, run=new_run(method, start_values | {name: value}, seeds()[0]) if value != start_values[name] else start_run) for value in values(name)]
        for name in MODEL_SETTINGS if len(values(name)) > 1})
studies = STUDY["methods"]
try:
    # ------------------------------------------------------------ A. Find the best values of every method
    stage("PART A: find the best values. First every method with the start values", [study["start"] for study in studies.values()])
    for method, study in studies.items():
        if status(study["start"]) != "finished":
            raise SystemExit(f"STOP: the training with the start values did not work ({study['start']}). Please look at its log.txt, or use smaller start values in config.py")
    stage("PART A: find the best values. One setting is changed at a time", [row["run"] for study in studies.values() for rows in study["parameters"].values() for row in rows])

    # ------------------------------------------------------------ B. The full model with the best values
    for method, study in studies.items():
        study["best"] = {name: max(rows, key=lambda row: quality(row["run"]))["value"] for name, rows in study["parameters"].items()}
        study["together"] = study["start"] if start_values | study["best"] == start_values else new_run(method, start_values | study["best"], seeds()[0])
    stage("PART B: the full model with the best values of every method", [study["together"] for study in studies.values()])
    for method, study in studies.items():
        candidates = {study["together"]: start_values | study["best"], study["start"]: start_values}
        for name, rows in study["parameters"].items():
            for row in rows:
                candidates.setdefault(row["run"], start_values | {name: row["value"]})
        study["final"] = max(candidates, key=quality)
        study["final_values"] = candidates[study["final"]]
        say(f"{METHODS[method][0]}: best values (validation reviews) " + ", ".join(f"{name} = {words(value)}" for name, value in study["final_values"].items()) + f", best epoch = {result(study['final'])['run']['best_epoch']}")
        if study["final"] != study["together"]:
            say(f"NOTE: {METHODS[method][0]}: the best values together are not better than the best single training. So the values of this single training are used")

    # ------------------------------------------------------------ C. Without one Transformer, and with other random numbers
    for method, study in studies.items():
        study["without"] = {part: new_run(method, study["final_values"], seeds()[0], part=part) for part in without()}
        study["seeds"] = {seed: new_run(method, study["final_values"], seed) if seed != seeds()[0] else study["final"] for seed in seeds()}
    stage("PART C: the best model of every method without one Transformer", [run for study in studies.values() for run in (*study["without"].values(), *study["seeds"].values())])

    # ------------------------------------------------------------ D. Which method is the best one?
    recall = {method: result(study["final"])["validation"]["R@20"] for method, study in studies.items()}
    best = max(recall, key=recall.get)
    STUDY["comparison"] = {method: compare(studies[best]["final"], study["final"]) for method, study in studies.items() if method != best}
    STUDY["final_method"], STUDY["reason"] = best, "It has the highest R@20 of the validation reviews." if len(studies) > 1 else "Only this method was trained."
    if best != "combined" and STUDY["comparison"].get("combined", dict(p=0.0))["p"] >= 0.05:
        STUDY["final_method"] = "combined"
        STUDY["reason"] = f"{METHODS[best][0]} and Combined are almost equal on the validation reviews (the difference is not larger than chance). In this case, Combined is taken, because it uses both the suitability and the predicted rating."
    stage("PART D: compare the methods", [])
finally:
    for name, process in running.values():                          # only if you stop the program by hand
        process.kill()

final_method, final = STUDY["final_method"], studies[STUDY["final_method"]]["final"]
(OUT_DIR / "best_settings.json").write_text(json.dumps(dict(final_method=final_method, reason=STUDY["reason"], methods={
    method: study["final_values"] | dict(best_epoch=result(study["final"])["run"]["best_epoch"], **{part: result(study["final"])[part] for part in ("validation", "test")}) for method, study in studies.items()}), indent=1))
LOG.update(runs={name: status(name) for name in PLAN}, problems=problems, graphics_cards=[torch.cuda.get_device_name(i) for i in range(len(GPUS))])
for method, study in studies.items():
    found = result(study["final"])
    say(f"{METHODS[method][0]:<8} | " + " | ".join(f"{part}: " + ", ".join(f"{text} {found[part][key]:.4f}" for text, key in (("R@20", "R@20"), ("P@20", "P@20"), ("NDCG@20", "N@20"), ("RMSE", "RMSE"), ("MAE", "MAE"))) for part in ("validation", "test")))
say(f"FINAL METHOD: {METHODS[final_method][0]}. {STUDY['reason']}")
if problems:
    say(f"NOTE: these trainings had a problem: {list(problems)}. All other trainings are finished. Start the program again to repeat them")
finish("training")
