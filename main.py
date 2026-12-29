"""Runs everything with the settings of config.py:   python main.py

python main.py                    all steps, for all datasets of config.py
python main.py --check            only looks at config.py and the computer, and shows the plan
python main.py --test             a short test of the whole program with a very small dataset, in own folders
python main.py --step rings       only this step: reviews, images, texts, zip, reputation, quality, rings, training, results
python main.py --step rings --again      the same, also if the step is already finished

Finished steps and finished trainings are never done twice. If something stops, start the same command again."""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["PYTHONUTF8"] = "1"                                      # Windows: all files and messages in the same alphabet as on Linux
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "steps"))
if "--test" in sys.argv:                                            # must be known before the settings are read
    os.environ["MODEL_TEST"] = "1"
try:
    import settings
except (SyntaxError, NameError) as mistake:                         # a missing comma or missing quotation marks
    raise SystemExit(f"\nSTOP: config.py can not be read. Words need quotation marks, for example \"baby\".\n{mistake}")
try:
    settings.check_all()
except settings.SettingsError as mistake:
    raise SystemExit(f"\nSTOP: there is a mistake in the settings.\n{mistake}")
from common import NEEDS, ON_KAGGLE, OUTPUT, PAUSED, WANTS_GPU
from settings import config

STEPS = {"reviews": ("step1_reviews.py", "download and clean the reviews, split them into training, validation and test"),
         "images": ("step2_images.py", "download the product images and calculate the image features"),
         "texts": ("step3_texts.py", "text features of products and reviews (GPU)"),
         "zip": ("step4_dataset_zip.py", "make the dataset package: the same data for every model"),
         "reputation": ("step5_reputation.py", "reputation of the users"),
         "quality": ("step6_quality.py", "quality of the reviews (GPU)"),
         "rings": ("step7_rings.py", "the graph and the rings"),
         "training": ("step8_training.py", "all trainings (GPU)"),
         "results": ("step9_results.py", "tables and figures")}
DATA_STEPS = ["reviews", "images", "texts", "zip"]
START = time.time()


def line(text):
    print(f"\n{'=' * 100}\n{text}\n{'=' * 100}", flush=True)


def plan():
    """What will happen? Printed at the beginning."""
    parameters = {name: settings.values(name) for name in settings.MODEL_SETTINGS}
    print("Datasets:", ", ".join(settings.datasets()))
    if getattr(config, "ONLY_DATA", False):
        return print("ONLY_DATA = True: the program stops after the dataset package. No training.")
    print("Methods:", ", ".join(settings.METHODS[name][0] for name in settings.methods()), "(every method has its own training, its own best values and its own top 20 list)")
    print("\nPart A: find the best values of every method. One setting is changed at a time:")
    for name, found in parameters.items():
        print(f"  {settings.TITLES[name]:<16} start value: {found[0]}" + (f"   also tested: {', '.join(map(str, found[1:]))}" if len(found) > 1 else ""))
    epochs, early = settings.epochs(), bool(getattr(config, "EARLY_STOPPING", True))
    print(f"  {'Epochs':<16} at most {max(epochs)}" + (f"   table for: {', '.join(map(str, epochs))}" if len(epochs) > 1 else "") + ("   the best epoch is found with the validation reviews" if early else "   no early stopping"))
    print("Part B: the full model with the best values together")
    print("Part C: the best model without one Transformer:", ", ".join(settings.without()) or "nothing is switched off", f"| random numbers (seeds): {', '.join(map(str, settings.seeds()))}")
    print("Part D: compare the methods, make all tables and figures\n")


def machine():
    """Shows the computer. A missing GPU is said here, not after three hours."""
    try:
        import torch
        cards = [f"{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 1e9:.0f} GB)" for i in range(torch.cuda.device_count())]
    except ImportError:
        raise SystemExit("PyTorch is missing. Please start the program with run.bat (Windows) or run.sh (Linux). It installs all libraries.")
    memory = f"{os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9:.0f} GB main memory, " if hasattr(os, "sysconf") else ""
    free = shutil.disk_usage(ROOT).free / 1e9
    print(f"Computer: {os.cpu_count()} processor cores, {memory}{free:.0f} GB free disk | graphics cards: {', '.join(cards) or 'NONE'}", flush=True)
    if not cards:
        print("NOTE: no graphics card was found. The steps texts, quality and training need one. The other steps work without it.", flush=True)


def run_step(step, dataset):
    """One step of one dataset as its own process, so that its memory is free afterwards. Everything is also written to a log file."""
    logs = OUTPUT / (dataset if step != "results" else "results") / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, MODEL_DATASET=dataset, PYTHONUNBUFFERED="1", TQDM_DISABLE="1")
    with open(logs / f"{step}.txt", "w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, str(ROOT / "steps" / STEPS[step][0])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=environment, cwd=ROOT)
        try:
            for text in process.stdout:
                print(text, end="", flush=True)
                log.write(text)
                log.flush()
            return process.wait()
        except BaseException:                                       # the program was stopped by hand
            process.terminate()
            process.wait()
            raise


def is_ready(step, dataset):
    """Asked in a new process, because every dataset has its own folders."""
    code = f"import sys; sys.path.insert(0, 'steps'); from common import is_ready, look_for, json; from settings import deepest_ring\n" \
           f"ok = is_ready('{step}')\n" \
           f"if ok and '{step}' == 'rings':\n    layout = json.loads(look_for('ring_layout.json').read_text()); ok = layout['version'] >= 5 and layout.get('depth', 3) >= deepest_ring()\n" \
           f"print('READY' if ok else 'NO')"
    answer = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", errors="replace", env=dict(os.environ, MODEL_DATASET=dataset), cwd=ROOT)
    if answer.returncode:
        raise SystemExit(answer.stderr)
    return "READY" in answer.stdout


def main():
    words = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    words.add_argument("--step", choices=STEPS)
    words.add_argument("--again", action="store_true")
    words.add_argument("--check", action="store_true")
    words.add_argument("--test", action="store_true")
    wanted = words.parse_args()
    if not wanted.step or wanted.check:
        line("PLAN")
        plan()
        machine()
    if wanted.check:
        return
    hours = config.MAX_HOURS or (11 if ON_KAGGLE else None)         # an online notebook of Kaggle stops after 12 hours
    if hours and "MODEL_STOP_AT" not in os.environ:
        os.environ["MODEL_STOP_AT"] = str(float(os.environ.get("MODEL_START_AT", START)) + hours * 3600)

    only_data, names, trained, paused = bool(getattr(config, "ONLY_DATA", False)), settings.datasets(), False, False
    if wanted.step and wanted.step not in DATA_STEPS and only_data:
        return print(f"ONLY_DATA = True in config.py: the step {wanted.step} is not needed.", flush=True)
    steps = [wanted.step] if wanted.step else DATA_STEPS if only_data else list(STEPS)
    for dataset in names:
        for step in steps:
            if step == "results":
                continue
            title = f"{dataset} | {step}: {STEPS[step][1]}"
            if step != "training" and not wanted.again and is_ready(step, dataset):
                print(f"\n{title} -> already finished", flush=True)
                continue
            missing = [before for before in NEEDS.get(step, []) if not is_ready(before, dataset)]
            if missing:
                print(f"\n{title} -> has to wait. These steps are not finished: {', '.join(missing)}", flush=True)
                break
            line(title)
            code = run_step(step, dataset)
            trained = trained or step == "training"
            if code == PAUSED:                                      # the time is over
                paused = True
                break
            if code == WANTS_GPU:
                return print("\nNEXT: switch on the GPU and start the program again. All finished steps are kept.", flush=True)
            if code != 0:
                if step == "training":                              # the finished trainings are shown before the program stops
                    run_step("results", dataset)
                raise SystemExit(f"\nSTOP in the step '{step}' of the dataset '{dataset}'. Please read the last lines above. After the correction, start the same command again.")
    if "results" in steps and not only_data and (trained or wanted.step == "results"):
        line("results: tables and figures")
        if run_step("results", names[0]) != 0:
            raise SystemExit("\nSTOP in the step 'results'. Please read the last lines above.")
    if not wanted.step:
        line(f"{'NOT FINISHED YET. Start the same command again to continue.' if paused else 'FINISHED'} | {(time.time() - START) / 3600:.1f} hours")
        print("The dataset packages:", *[f"  {f}" for f in sorted(OUTPUT.glob("*/data_package_*.zip"))], sep="\n") if only_data else print(f"Results: {OUTPUT / 'results' / 'results.html'}")
        if wanted.test and not paused:
            print(f"\nTHE TEST IS FINISHED. Every step of the program works on this computer.\nThe numbers of this test have no meaning, because the dataset is very small. You can delete the folder {OUTPUT.name}.")


if __name__ == "__main__":
    main()
