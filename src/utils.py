"""Reproducibility helpers shared by every script and notebook.

- set_seed(): seeds Python, NumPy and PyTorch.
- load_config(): reads one experiment YAML from configs/.
- run_info(): package versions and hardware, logged with every run.
- log_run(): appends one row (config + seed + metrics + run info) to results/runs.csv.
"""
from __future__ import annotations

import csv
import json
import os
import platform
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CONFIG_DIR = ROOT / "configs"


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed every random number generator the project uses."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device():
    """CUDA if available, else CPU."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config(path: str | Path) -> dict:
    """Load a YAML config. A bare name like 'mlp' resolves to configs/mlp.yaml."""
    path = Path(path)
    if not path.suffix:
        path = CONFIG_DIR / f"{path}.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def run_info() -> dict:
    """Package versions and hardware, for the run log."""
    import importlib.metadata as md

    info = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ["numpy", "pandas", "torch", "scikit-learn", "statsbombpy"]:
        try:
            info[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            info[pkg] = None
    try:
        import torch
        if torch.cuda.is_available():
            info["hardware"] = f"GPU: {torch.cuda.get_device_name(0)}"
        else:
            info["hardware"] = f"CPU: {platform.processor() or platform.machine()}"
    except ImportError:
        info["hardware"] = f"CPU: {platform.processor() or platform.machine()}"
    return info


def log_run(config: dict, seed: int, metrics: dict, train_time_s: float | None = None,
            path: Path = RESULTS_DIR / "runs.csv") -> None:
    """Append one run to results/runs.csv.

    Config and run info are stored as JSON strings so the columns stay fixed
    even when configs differ between experiments.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "experiment": config.get("name", ""),
        "model": config.get("model", ""),
        "seed": seed,
        "train_time_s": None if train_time_s is None else round(train_time_s, 2),
        **{f"metric_{k}": v for k, v in metrics.items()},
        "config": json.dumps(config, sort_keys=True),
        "run_info": json.dumps(run_info(), sort_keys=True),
    }
    write_header = not path.exists()
    if not write_header:
        # Keep the existing header; add any new columns at the end.
        with open(path, newline="") as f:
            existing = next(csv.reader(f), [])
        fieldnames = existing + [k for k in row if k not in existing]
        if fieldnames != existing:
            _rewrite_with_columns(path, fieldnames)
    else:
        fieldnames = list(row)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _rewrite_with_columns(path: Path, fieldnames: list[str]) -> None:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
