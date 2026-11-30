"""Step 4: train one model, or the whole experiment grid.

    python -m src.train --config mlp --seed 0                    # one run
    python -m src.train --config set --seed 0 --set training.pos_weight=9 name=set_posweight
    python -m src.train --references                             # logistic regression + StatsBomb xG
    python -m src.train --all --workers 6                        # every experiment in the plan

Protocol (identical for all models): BCE loss, Adam, early stopping on validation
log loss (patience 10, max 100 epochs), keep the best checkpoint. Validation is used
for stopping and for the hyperparameter study; the test splits are only scored once,
with the final checkpoint, and never used for any choice.

Each run writes
    results/runs/<run_id>.json        config, seed, metrics, run info
    results/history/<run_id>.csv      train / val loss per epoch (learning curves)
    results/preds/<run_id>.parquet    test predictions (men's and women's test splits)
    results/checkpoints/<run_id>.pt   best weights (load with load_model(run_id))
and one row in results/runs.csv (via utils.log_run).
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.data import load_shots
from src.evaluate import metrics
from src.features import build_tensors, random_mirror, subset, tabular
from src.models import build_model, count_params
from src.utils import RESULTS_DIR, load_config, log_run, run_info, set_seed

EVAL_SETS = [("men", "test"), ("women", "test")]
_CACHE: dict = {}


# ------------------------------------------------------------------ config

def deep_update(d: dict, u: dict) -> dict:
    d = copy.deepcopy(d)
    for k, v in u.items():
        d[k] = deep_update(d.get(k, {}), v) if isinstance(v, dict) and isinstance(d.get(k), dict) else v
    return d


def get_config(name: str, overrides: dict | None = None) -> dict:
    """configs/<name>.yaml merged on top of what it `extends` (default: base)."""
    cfg = load_config(name)
    parent = cfg.pop("extends", "base" if name != "base" else None)
    if parent:
        cfg = deep_update(get_config(parent), cfg)
    return deep_update(cfg, overrides or {})


def parse_overrides(items: list[str]) -> dict:
    """['training.lr=0.01', 'name=x'] -> nested dict (values parsed as YAML)."""
    import yaml
    out: dict = {}
    for item in items:
        key, val = item.split("=", 1)
        d = out
        *parents, last = key.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(val)
    return out


# ------------------------------------------------------------------ data

def get_data():
    """Shots + tensors, built once per process."""
    if not _CACHE:
        shots = load_shots()
        _CACHE["shots"] = shots
        _CACHE["tensors"] = build_tensors(shots)
    return _CACHE["shots"], _CACHE["tensors"]


def split_index(shots, group, split, fraction=1.0, seed=0) -> np.ndarray:
    m = (shots.group == group) & (shots.split == split)
    if fraction < 1.0:
        matches = np.sort(shots.loc[m, "match_id"].unique())
        rng = np.random.default_rng(10_000 + seed)
        keep = rng.choice(matches, size=round(fraction * len(matches)), replace=False)
        m &= shots.match_id.isin(keep)
    return np.flatnonzero(m.to_numpy())


@torch.no_grad()
def predict(model, t, batch_size=4096) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(subset(t, slice(i, i + batch_size))))
           for i in range(0, len(t["y"]), batch_size)]
    return torch.cat(out).numpy()


# ------------------------------------------------------------------ one run

def train_one(cfg: dict, seed: int, threads: int | None = None, verbose: bool = True) -> dict:
    if threads:
        torch.set_num_threads(threads)
    set_seed(seed)
    tc = cfg["training"]
    group = cfg.get("train_group", "men")
    run_id = f"{cfg['name']}_s{seed}"
    shots, T = get_data()

    tr = subset(T, split_index(shots, group, "train", cfg.get("train_fraction", 1.0), seed))
    va = subset(T, split_index(shots, group, "val"))

    model = build_model(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.0))
    pw = tc.get("pos_weight")
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=None if pw is None else torch.tensor(float(pw)))
    plain_bce = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)

    n, bs = len(tr["y"]), tc["batch_size"]
    best, best_state, best_epoch, bad, history = float("inf"), None, 0, 0, []
    t0 = time.time()
    for epoch in range(1, tc["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        total, seen = 0.0, 0
        for i in range(0, n, bs):
            b = subset(tr, perm[i:i + bs])
            if tc.get("mirror_augment"):
                b = random_mirror(b, gen)
            logits = model(b)
            loss = loss_fn(logits, b["y"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += plain_bce(logits.detach(), b["y"]).item() * len(b["y"])
            seen += len(b["y"])
        val_loss = metrics(va["y"].numpy(), predict(model, va))["logloss"]
        history.append({"epoch": epoch, "train_loss": total / seen, "val_loss": val_loss,
                        "time_s": time.time() - t0})
        if val_loss < best - 1e-5:
            best, best_epoch, bad = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= tc["patience"]:
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state)

    # ---- score: validation (for choices) and the test splits (reported only)
    result = {"run_id": run_id, "experiment": cfg["name"], "model": cfg["model"], "seed": seed,
              "train_group": group, "train_fraction": cfg.get("train_fraction", 1.0),
              "n_train": n, "n_params": count_params(model), "best_epoch": best_epoch,
              "epochs_run": len(history), "train_time_s": round(train_time, 1)}
    result.update({f"val_{k}": v for k, v in metrics(va["y"].numpy(), predict(model, va)).items()})
    preds = []
    for g, s in EVAL_SETS:
        idx = split_index(shots, g, s)
        p = predict(model, subset(T, idx))
        result.update({f"{g}_{s}_{k}": v for k, v in metrics(T["y"][idx].numpy(), p).items()})
        preds.append(pd.DataFrame({"shot_id": shots.shot_id.to_numpy()[idx], "eval_set": f"{g}_{s}",
                                   "goal": T["y"][idx].numpy().astype(int), "pred": p}))

    save_run(run_id, cfg, result, pd.concat(preds), pd.DataFrame(history), model)
    if verbose:
        print(f"[{run_id}] best epoch {best_epoch}/{len(history)}  val {result['val_logloss']:.4f}  "
              f"men test {result['men_test_logloss']:.4f} (auc {result['men_test_auc']:.3f})  "
              f"{train_time:.0f}s", flush=True)
    return {"cfg": cfg, "result": result}


def save_run(run_id, cfg, result, preds, history=None, model=None):
    for d in ["runs", "preds", "history", "checkpoints"]:
        (RESULTS_DIR / d).mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "runs" / f"{run_id}.json").write_text(
        json.dumps({**result, "config": cfg, "run_info": run_info()}, indent=1, default=float))
    preds.to_parquet(RESULTS_DIR / "preds" / f"{run_id}.parquet", index=False)
    if history is not None:
        history.to_csv(RESULTS_DIR / "history" / f"{run_id}.csv", index=False)
    if model is not None:
        torch.save(model.state_dict(), RESULTS_DIR / "checkpoints" / f"{run_id}.pt")


def load_model(run_id: str) -> nn.Module:
    """Rebuild a trained model from results/runs/<run_id>.json and load its checkpoint."""
    record = json.loads((RESULTS_DIR / "runs" / f"{run_id}.json").read_text())
    model = build_model(record["config"])
    state = torch.load(RESULTS_DIR / "checkpoints" / f"{run_id}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def log(cfg, result):
    keep = {k: v for k, v in result.items() if k not in ("run_id", "experiment", "model", "seed", "train_time_s")}
    log_run(cfg, result["seed"], keep, train_time_s=result["train_time_s"])


# ------------------------------------------------------------------ references

def run_references():
    """Logistic regression on the baseline features (men- and women-trained) and StatsBomb's own xG."""
    from sklearn.linear_model import LogisticRegression

    shots, _ = get_data()
    X = tabular(shots)
    y = shots.goal.to_numpy()
    for group in ["men", "women"]:
        name = "logreg" if group == "men" else "logreg_women"
        cfg = {"name": name, "model": "logreg", "train_group": group, "C": 1.0, "max_iter": 2000}
        tr, va = split_index(shots, group, "train"), split_index(shots, group, "val")
        t0 = time.time()
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr])
        result = {"run_id": f"{name}_s0", "experiment": name, "model": "logreg", "seed": 0, "train_group": group,
                  "train_fraction": 1.0, "n_train": len(tr), "n_params": X.shape[1] + 1,
                  "train_time_s": round(time.time() - t0, 2)}
        result.update({f"val_{k}": v for k, v in metrics(y[va], clf.predict_proba(X[va])[:, 1]).items()})
        preds = []
        for g, s in EVAL_SETS:
            idx = split_index(shots, g, s)
            p = clf.predict_proba(X[idx])[:, 1]
            result.update({f"{g}_{s}_{k}": v for k, v in metrics(y[idx], p).items()})
            preds.append(pd.DataFrame({"shot_id": shots.shot_id.to_numpy()[idx], "eval_set": f"{g}_{s}",
                                       "goal": y[idx], "pred": p}))
        save_run(result["run_id"], cfg, result, pd.concat(preds))
        log(cfg, result)
        print(f"[{name}] men test {result['men_test_logloss']:.4f}  women test {result['women_test_logloss']:.4f}")

    cfg = {"name": "statsbomb", "model": "statsbomb"}
    result = {"run_id": "statsbomb_s0", "experiment": "statsbomb", "model": "statsbomb", "seed": 0,
              "n_params": None, "train_time_s": 0.0}
    va = split_index(shots, "men", "val")
    sb = shots.statsbomb_xg.to_numpy()
    result.update({f"val_{k}": v for k, v in metrics(y[va], sb[va]).items()})
    preds = []
    for g, s in EVAL_SETS:
        idx = split_index(shots, g, s)
        result.update({f"{g}_{s}_{k}": v for k, v in metrics(y[idx], sb[idx]).items()})
        preds.append(pd.DataFrame({"shot_id": shots.shot_id.to_numpy()[idx], "eval_set": f"{g}_{s}",
                                   "goal": y[idx], "pred": sb[idx]}))
    save_run("statsbomb_s0", cfg, result, pd.concat(preds))
    log(cfg, result)
    print(f"[statsbomb] men test {result['men_test_logloss']:.4f}  women test {result['women_test_logloss']:.4f}")


# ------------------------------------------------------------------ the experiment grid

def experiment_grid() -> list[tuple[dict, int]]:
    """Every (config, seed) in the build plan."""
    jobs = []

    def add(config, name, overrides=None):
        cfg = get_config(config, {"name": name, **(overrides or {})})
        jobs.extend((cfg, s) for s in cfg["seeds"])

    for m in ["mlp", "cnn", "set"]:
        add(m, m)                                                    # 1. main comparison (+ learning curves)
        add(m, f"{m}_women", {"train_group": "women"})               # 3. transfer: trained on women
        add(m, f"{m}_frac25", {"train_fraction": 0.25})              # 4. robustness
        add(m, f"{m}_frac50", {"train_fraction": 0.5})
    add("set_posweight", "set_posweight")                            # 2. hyperparameter study
    add("set_mirror", "set_mirror")
    add("set_deepsets", "set_deepsets")
    return jobs


def _worker(cfg, seed, threads):
    return train_one(cfg, seed, threads=threads)


def run_all(workers: int, only: str | None = None):
    jobs = experiment_grid()
    if only:
        jobs = [j for j in jobs if j[0]["name"] in only.split(",")]
    todo = [(c, s) for c, s in jobs if not (RESULTS_DIR / "runs" / f"{c['name']}_s{s}.json").exists()]
    # slow models first so the pool finishes together
    todo.sort(key=lambda j: {"cnn": 0, "set": 1, "mlp": 2}[j[0]["model"]])
    print(f"{len(jobs)} runs in the grid, {len(todo)} still to do, {workers} workers")
    threads = max(1, (torch.get_num_threads() or 8) // workers)
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_worker, c, s, threads) for c, s in todo]
        for i, f in enumerate(as_completed(futures), 1):
            out = f.result()
            log(out["cfg"], out["result"])          # only the parent writes runs.csv
            print(f"  done {i}/{len(todo)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], help="overrides like training.lr=0.01 name=x")
    ap.add_argument("--references", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", help="with --all: comma-separated experiment names")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.references:
        run_references()
    elif args.all:
        run_all(args.workers, args.only)
    else:
        cfg = get_config(args.config, parse_overrides(args.set))
        out = train_one(cfg, args.seed)
        log(out["cfg"], out["result"])


if __name__ == "__main__":
    main()
