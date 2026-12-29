"""Reads config.py and checks it. A setting can have one value or many values."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config

# python main.py --test: a very small category, very short trainings and own folders. The settings of config.py are not used
TEST = bool(os.environ.get("MODEL_TEST"))
if TEST:
    for name, value in dict(DATASET="All_Beauty", METHODS=("rating", "ranking", "combined"), ONLY_DATA=False, EMBEDDING_SIZE=(16, 32), BATCH_SIZE=128, RING_DEPTH=(3, 4),
                            EPOCHS=(1, 2, 3), LEARNING_RATE=0.001, DROPOUT=0.2, LAYERS=[32, 16, 8], EARLY_STOPPING=True, SEED=42, WITHOUT=("category", "quality", "hop"),
                            MAX_HOURS=None, OUTPUT_FOLDER="output_test", INPUT_FOLDER="input_test").items():
        setattr(config, name, value)

# name in config.py: (name inside the model, kind of number, smallest value, largest value)
MODEL_SETTINGS = {
    "EMBEDDING_SIZE": ("d", int, 4, 4096),
    "BATCH_SIZE": ("batch", int, 2, 1_000_000),
    "RING_DEPTH": ("rings", int, 1, 12),
    "LEARNING_RATE": ("lr", float, 1e-9, 1.0),
    "DROPOUT": ("dropout", float, 0.0, 0.95),
    "LAYERS": ("layers", list, 1, 100_000)}
TITLES = {"EMBEDDING_SIZE": "Embedding size", "BATCH_SIZE": "Batch size", "RING_DEPTH": "Ring depth", "LEARNING_RATE": "Learning rate",
          "DROPOUT": "Dropout", "LAYERS": "Layers", "EPOCHS": "Epochs", "SEED": "Seed"}
DATASETS = {"baby": ("Baby_Products", "Baby Products"), "home": ("Home_and_Kitchen", "Home and Kitchen"), "electronics": ("Electronics", "Electronics")}

# the three methods: (name in the tables, how the top 20 is sorted)
METHODS = {
    "rating": ("Rating", "sorted by predicted rating"),
    "ranking": ("Ranking", "sorted by suitability"),
    "combined": ("Combined", "sorted by suitability x predicted rating")}
# the Transformers that can be switched off: (words for the tables, change inside the model)
PARTS = {
    "category": ("w/o Category-aware Transformer", dict(type_level=False)),
    "quality": ("w/o Quality-aware Transformer", dict(quality_level=False)),
    "hop": ("w/o Hop-aware Transformer", dict(ring_level=False))}


class SettingsError(Exception):
    pass


def as_list(name, default=None):
    """The values of a setting as a list. 64 -> [64]. (64, 128) -> [64, 128]."""
    value = getattr(config, name, default)
    if value is None:
        return []
    if name == "LAYERS":                                            # one value is a list of numbers
        many = isinstance(value, (list, tuple)) and len(value) > 0 and all(isinstance(x, (list, tuple)) for x in value)
        value = [list(x) for x in value] if many else [list(value) if isinstance(value, (list, tuple)) else [value]]
    else:
        value = list(value) if isinstance(value, (list, tuple, set)) else [value]
    result = []
    for x in value:                                                 # the same value twice is used once
        if x not in result:
            result.append(x)
    return result


def number(name, x, kind, low, high):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or (kind is int and x != int(x)) or not low <= x <= high:
        raise SettingsError(f"config.py: {name} = {x!r} is not possible. It must be {'a whole number' if kind is int else 'a number'} from {low} to {high}")
    return kind(x)


def values(name):
    """The checked values of one model setting. The first one is the start value."""
    _, kind, low, high = MODEL_SETTINGS[name]
    found = as_list(name)
    if not found:
        raise SettingsError(f"config.py: {name} has no value")
    if kind is list:
        for layers in found:
            if not layers:
                raise SettingsError(f"config.py: {name} needs at least one number, for example [128, 64, 16, 8]")
        return [[number(name, x, int, low, high) for x in layers] for layers in found]
    found = [number(name, x, kind, low, high) for x in found]
    if name == "EMBEDDING_SIZE" and any(x % 4 for x in found):
        raise SettingsError(f"config.py: every EMBEDDING_SIZE must be a multiple of 4, because the Transformers have 4 heads. Found: {found}")
    return found


def epochs():
    """The epochs of the table, from small to large. The largest one is the limit of the training."""
    return sorted(number("EPOCHS", x, int, 1, 100_000) for x in as_list("EPOCHS"))


def seeds():
    return [number("SEED", x, int, 0, 2**31 - 1) for x in as_list("SEED")]


def words_of(name, possible, default=()):
    """A setting with words, for example WITHOUT = "category", "hop"."""
    found = [str(x).strip().lower() for x in as_list(name, default)]
    wrong = [x for x in found if x not in possible]
    if wrong:
        raise SettingsError(f"config.py: {name} = {wrong} is not possible. Possible words: {', '.join(possible)}")
    return found


def without():
    return words_of("WITHOUT", PARTS)


def methods():
    """The methods in a fixed order: rating, ranking, combined."""
    found = words_of("METHODS", METHODS, tuple(METHODS))
    if not found:
        raise SettingsError(f"config.py: METHODS needs at least one word. Possible words: {', '.join(METHODS)}")
    return [name for name in METHODS if name in found]


def datasets():
    names = [str(x).strip() for x in as_list("DATASET")]
    known = [name.lower() if name.lower() in DATASETS else name for name in names]
    wrong = [name for name in known if name not in DATASETS and not (name[:1].isupper() and " " not in name)]
    if wrong or not known:
        raise SettingsError(f"config.py: DATASET = {wrong or known} is not possible. Use \"baby\", \"home\" or \"electronics\", "
                            "or the exact name of another category of the website, for example \"Toys_and_Games\"")
    return known


def deepest_ring():
    """The rings are calculated once, for the largest depth. Smaller depths use the first rings of the same files."""
    return max(3, *values("RING_DEPTH"))


def check_all():
    """Finds mistakes in config.py before anything starts."""
    datasets(), epochs(), seeds(), without(), methods(), [values(name) for name in MODEL_SETTINGS]
    if not epochs() or not seeds():
        raise SettingsError("config.py: EPOCHS and SEED need at least one value")
    hours = getattr(config, "MAX_HOURS", None)
    if hours is not None and not (isinstance(hours, (int, float)) and hours > 0):
        raise SettingsError(f"config.py: MAX_HOURS = {hours!r} is not possible. Use None or a number of hours")
