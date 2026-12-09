import os
import random
import sys
from importlib import import_module, metadata
from pathlib import Path

from config import RANDOM_SEED, WORK_DIR, configure_nnunet

configure_nnunet()
os.environ.setdefault("MPLCONFIGDIR", str(WORK_DIR / ".mplconfig"))
print(f"Python {sys.version.split()[0]}")
if sys.prefix == sys.base_prefix:
    raise RuntimeError("Run this script with .venv/Scripts/python.exe")
print("PASS: virtual environment active")
for name in ("nnUNet_results", "nnUNet_raw", "nnUNet_preprocessed"):
    path = Path(os.environ[name])
    if not path.is_dir() or (name != "nnUNet_results" and any(path.iterdir())):
        raise RuntimeError(f"Unexpected directory contents or missing directory: {path}")
    print(f"PASS: {name}={path}")

packages = ("nnunetv2", "torch", "nibabel", "scipy", "numpy", "pandas", "matplotlib", "psutil")
for package in packages:
    import_module(package)
    print(f"PASS: import {package}, version={metadata.version(package)}")

import numpy as np
import torch

cuda_available = torch.cuda.is_available()
print(f"torch.cuda.is_available()={cuda_available}, torch.version.cuda={torch.version.cuda}")
if cuda_available or torch.version.cuda is not None:
    raise RuntimeError("Expected a CPU-only PyTorch build")
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
print(f"PASS: CPU-only PyTorch, random seed={RANDOM_SEED}")

requirements = (WORK_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines()
for package in packages:
    expected = f"{package}=={metadata.version(package)}"
    if expected.casefold() not in {line.casefold() for line in requirements}:
        raise RuntimeError(f"Missing pinned version: {expected}")
print(f"PASS: requirements.txt pins all requested libraries ({sum('==' in line for line in requirements)} packages)")
