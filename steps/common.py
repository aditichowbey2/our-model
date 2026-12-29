"""Things that all steps need: folders, messages, and the search for finished files."""
import importlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                                               # figures are only saved, no window is opened
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from settings import DATASETS, ROOT, config, datasets

ON_KAGGLE = Path("/kaggle/working").exists()
DATASET = os.environ.get("MODEL_DATASET") or datasets()[0]
CATEGORY, LABEL = DATASETS.get(DATASET, (DATASET, DATASET.replace("_", " ")))


def folder_of(setting, default):
    path = Path(getattr(config, setting, default) or default)
    return path if path.is_absolute() else ROOT / path


OUTPUT = folder_of("OUTPUT_FOLDER", "output")
INPUTS = [folder_of("INPUT_FOLDER", "input")] + ([Path("/kaggle/input")] if ON_KAGGLE else [])        # finished files of earlier runs
OUT_DIR = OUTPUT / DATASET                                          # everything of this dataset
REPORT = OUT_DIR / "report"                                         # small tables and figures of the data steps
TMP_DIR = Path("/kaggle/tmp") if ON_KAGGLE else OUTPUT / "tmp"      # big downloads, deleted after use
for folder in (OUT_DIR, REPORT, TMP_DIR):
    folder.mkdir(parents=True, exist_ok=True)

START = time.time()
LOG = {}
BLUE, ORANGE, GREEN, INK, GREY, MIDDLE = "#2a5db0", "#d97706", "#0f8a6d", "#1f2937", "#d1d5db", "#6b7280"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": INK, "ytick.color": INK})


def say(text):
    print(f"[{(time.time() - START) / 60:6.1f} min] {text}", flush=True)


def show(table, width=80):
    """Print a table."""
    if isinstance(table, pd.Series):
        table = table.to_frame()
    print(table.to_string(index=not isinstance(table.index, pd.RangeIndex), max_colwidth=width), flush=True)


def need(module, package=None):
    """Import a library. Install it first if it is missing."""
    try:
        return importlib.import_module(module)
    except ImportError:
        say(f"Installing {package or module}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package or module], check=True)
        importlib.invalidate_caches()
        return importlib.import_module(module)


# ---------------------------------------------------------------- finished files of this run or of an earlier run
MANIFESTS = {"reviews": "NB01", "images": "NB02", "texts": "NB03", "zip": "NB08a", "reputation": "NB04", "quality": "NB05", "rings": "NB06"}      # names in an older version
NEEDS = {"images": ["reviews"], "texts": ["reviews"], "zip": ["reviews", "images", "texts"], "reputation": ["reviews"], "quality": ["reviews"],
         "rings": ["reviews", "images", "texts", "reputation", "quality"], "training": ["rings"]}    # which steps must be finished before
_places = None


def all_places():
    """Every folder of this dataset: first the output of this run, then the files of earlier runs."""
    global _places
    if _places is None:
        _places = [OUT_DIR]
        for start in INPUTS:
            for folder, inside, _ in os.walk(start, followlinks=True):
                inside.sort()
                if Path(folder).name == DATASET and Path(folder) != OUT_DIR:
                    _places.append(Path(folder))
    return _places


def look_for(name):
    """The path of a finished file, or None."""
    return next((folder / name for folder in all_places() if (folder / name).is_file()), None)


def find_input(name):
    path = look_for(name)
    if path is None:
        raise FileNotFoundError(f"{name} of the dataset '{DATASET}' was not found. Run the steps in their order: python main.py")
    return path


def report_of(step):
    """What a finished step has written about itself. {} = the step is not finished."""
    for folder in all_places():
        for name in (f"manifest_{step}.json", f"manifest_{MANIFESTS.get(step, step)}.json"):
            if (folder / name).is_file():
                report = json.loads((folder / name).read_text())
                if not report.get("checks_failed"):
                    return report | dict(folder=str(folder))
    return {}


def is_ready(step):
    """Is this step finished, and does it belong to the files of the steps before it?"""
    report = report_of(step)
    if step in ("texts", "reputation", "quality") and not report.get("only_training"):               # files of an older version also used validation reviews
        return False
    fits = all(report_of(before).get("id") == report.get("made_from", {}).get(before) for before in NEEDS.get(step, []))
    return bool(report) and fits


def print_checks(checks):
    """Print every check and return the list of the failed ones."""
    for question, ok in checks.items():
        print("OK  " if ok else "FAIL", question, flush=True)
    failed = [question for question, ok in checks.items() if not ok]
    LOG["checks_passed"], LOG["checks_failed"] = len(checks) - len(failed), failed
    return failed


def finish(step, **more):
    """The last line of every step: save the report. Only a step with a report counts as finished."""
    LOG.update(step=step, dataset=DATASET, id=f"{step}-{time.time():.0f}", made_from={before: report_of(before).get("id") for before in NEEDS.get(step, [])}, minutes=round((time.time() - START) / 60, 1), python=platform.python_version(), **more)
    (OUT_DIR / f"manifest_{step}.json").write_text(json.dumps(LOG, indent=2, default=str))
    if LOG.get("checks_failed"):
        raise SystemExit(f"STOP: these checks failed: {LOG['checks_failed']}. Please look at the messages above.")
    say(f"STEP FINISHED: {step}")


def save_figure(fig, name, folder=None, close=True):
    for ending in ("png", "pdf"):
        fig.savefig((folder or REPORT) / f"{name}.{ending}", dpi=200, bbox_inches="tight")
    if close:
        plt.close(fig)


# ---------------------------------------------------------------- graphics cards
PAUSED, WANTS_GPU = 75, 76                                          # special answers of a step: "the time is over" and "switch on the GPU"
ALLOW_CPU = bool(os.environ.get("MODEL_ALLOW_CPU"))                 # only for small tests
NO_GPU = ("NO GPU WAS FOUND. In an online notebook, switch on the GPU in its settings. "
          "On a server: the command nvidia-smi must show a graphics card, and PyTorch must be installed with CUDA (see README).")


def stop_without_gpu():
    """This is not a mistake: main.py says what to do, and all finished steps are kept."""
    print(NO_GPU, flush=True)
    raise SystemExit(WANTS_GPU)
