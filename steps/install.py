"""Installs the needed libraries. run.bat and run.sh start it. If everything is already there, it does nothing.

PyTorch needs a version that fits the driver of the graphics card. This program reads the driver version with nvidia-smi and tries the
fitting versions, the newest one first."""
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CUDA = [(13, 2), (13, 0), (12, 8), (12, 6), (11, 8)]                # the CUDA versions of the PyTorch website, newest first
NEEDED = ["pandas", "pyarrow", "scipy", "sklearn", "matplotlib", "numba", "networkx", "requests", "PIL", "sentence_transformers", "spacy", "keybert", "vaderSentiment", "textstat", "torch_geometric"]


def pip(*words):
    print("\npip install " + " ".join(words), flush=True)
    return subprocess.run([sys.executable, "-m", "pip", "install", *words], cwd=ROOT).returncode == 0


def pytorch_works():
    """Is PyTorch installed, and can it calculate on the graphics card? Asked in a new process, so that a new installation is found."""
    small_test = "import torch, torchvision; x = torch.ones(8, 8, device='cuda'); assert (x @ x).sum().item() == 512"
    return subprocess.run([sys.executable, "-c", small_test], capture_output=True).returncode == 0


def driver():
    """The CUDA version of the driver, for example (13, 0). None = no NVIDIA graphics card."""
    if not shutil.which("nvidia-smi"):
        return None
    found = re.search(r"CUDA[^:|]*Version:\s*(\d+)\.(\d+)", subprocess.run(["nvidia-smi"], capture_output=True, text=True, errors="replace").stdout)
    return tuple(map(int, found.groups())) if found else None


def fitting(version):
    """The PyTorch versions that can work with this driver. A driver also runs newer versions with the same first number."""
    return [v for v in CUDA if v <= version] + [v for v in CUDA if v > version and v[0] == version[0]]


def main():
    if sys.version_info < (3, 11):
        raise SystemExit(f"STOP: this program needs Python 3.11 or newer. Found: {sys.version.split()[0]}")
    if not pytorch_works():
        version = driver()
        if version is None:
            print("NOTE: no NVIDIA graphics card was found (nvidia-smi does not work). The steps texts, quality and training need one.", flush=True)
            if importlib.util.find_spec("torch") is None:
                pip("torch", "torchvision")
        else:
            print(f"The driver of the graphics card supports CUDA {version[0]}.{version[1]}. PyTorch is about 3 GB, so this can take some minutes.", flush=True)
            for a, b in fitting(version):
                subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torch", "torchvision"], capture_output=True)                # a version without graphics card support would block the new one
                if pip("torch", "torchvision", "--index-url", f"https://download.pytorch.org/whl/cu{a}{b}") and pytorch_works():
                    break
            else:
                raise SystemExit("STOP: no PyTorch version works with this graphics card. Please update the driver of the graphics card (nvidia.com/drivers), or see https://pytorch.org/get-started/locally/")
    if any(importlib.util.find_spec(name) is None for name in NEEDED) and not pip("-r", "requirements.txt"):
        raise SystemExit("STOP: the libraries could not be installed. Please read the lines above.")
    print("All libraries are installed." + (" The graphics card works." if pytorch_works() else ""), flush=True)


if __name__ == "__main__":
    main()
