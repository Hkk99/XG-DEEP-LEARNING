"""Step 5: metrics, result tables and plots.

    python -m src.evaluate     # tables -> results/*.csv / *.md, plots -> results/plots/

Log loss is the primary metric (accuracy is useless: always "no goal" scores ~90%).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.utils import RESULTS_DIR

PLOTS_DIR = RESULTS_DIR / "plots"
PREDS_DIR = RESULTS_DIR / "preds"
HISTORY_DIR = RESULTS_DIR / "history"

MODEL_ORDER = ["logreg", "mlp", "cnn", "set", "statsbomb"]
MODEL_LABEL = {"logreg": "Logistic regression", "mlp": "MLP (no positions)", "cnn": "CNN",
               "set": "Set model (Transformer)", "statsbomb": "StatsBomb xG"}
MODEL_COLOR = {"logreg": "#9a9a9a", "mlp": "#3b6fb6", "cnn": "#d9822b", "set": "#2a9d6f",
               "statsbomb": "#444444"}


# ------------------------------------------------------------------ metrics

def ece(y, p, n_bins=10) -> float:
    """Expected calibration error with equal-count bins."""
    order = np.argsort(p)
    err = 0.0
    for idx in np.array_split(order, n_bins):
        err += len(idx) * abs(p[idx].mean() - y[idx].mean())
    return err / len(y)


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {
        "logloss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "auc": roc_auc_score(y, p),
        "ece": ece(y, p),
        "mean_pred": p.mean(),
        "goal_rate": y.mean(),
        "n": len(y),
    }


def calibration_bins(y, p, n_bins=10):
    """(mean predicted, observed goal rate, count) per equal-count bin."""
    order = np.argsort(p)
    rows = [(p[i].mean(), y[i].mean(), len(i)) for i in np.array_split(order, n_bins)]
    return np.array(rows)


# ------------------------------------------------------------------ tables

def load_runs() -> pd.DataFrame:
    """One row per run from results/runs/*.json (written by src.train)."""
    rows = [json.loads(f.read_text()) for f in sorted((RESULTS_DIR / "runs").glob("*.json"))]
    return pd.DataFrame(rows)


def mean_std(df: pd.DataFrame, by, cols) -> pd.DataFrame:
    g = df.groupby(by)[cols]
    out = g.mean().round(4).astype(str) + " ± " + g.std(ddof=1).fillna(0).round(4).astype(str)
    out["seeds"] = g.size()
    return out


def fmt(mean, std, d=4):
    return f"{mean:.{d}f} ± {std:.{d}f}" if std == std and std > 0 else f"{mean:.{d}f}"


def summary_table(runs: pd.DataFrame, experiment_of: dict, eval_set: str) -> pd.DataFrame:
    """Mean ± std over seeds of the eval-set metrics, one row per model."""
    rows = []
    for model, exp in experiment_of.items():
        r = runs[runs.experiment == exp]
        if r.empty:
            continue
        row = {"model": MODEL_LABEL.get(model, model), "params": f"{int(r.n_params.iloc[0]):,}" if r.n_params.notna().any() else "–",
               "seeds": len(r)}
        for m in ["logloss", "brier", "auc", "ece"]:
            col = f"{eval_set}_{m}"
            row[m] = fmt(r[col].mean(), r[col].std(ddof=1), 3 if m == "auc" else 4)
            row[f"_{m}_mean"] = r[col].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame) -> str:
    df = df[[c for c in df.columns if not c.startswith("_")]].fillna("–")
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def all_tables(runs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    t = {}
    main = {"logreg": "logreg", "mlp": "mlp", "cnn": "cnn", "set": "set", "statsbomb": "statsbomb"}
    t["main_men_test"] = summary_table(runs, main, "men_test")

    # transfer: men-trained vs women-trained, both scored on the women's test split
    rows = []
    for model in ["logreg", "mlp", "cnn", "set"]:
        for trained, exp in [("men", model), ("women", f"{model}_women")]:
            r = runs[runs.experiment == exp]
            if r.empty:
                continue
            rows.append({"model": MODEL_LABEL[model], "trained on": trained, "seeds": len(r),
                         "logloss": fmt(r.women_test_logloss.mean(), r.women_test_logloss.std(ddof=1)),
                         "auc": fmt(r.women_test_auc.mean(), r.women_test_auc.std(ddof=1), 3),
                         "ece": fmt(r.women_test_ece.mean(), r.women_test_ece.std(ddof=1))})
    r = runs[runs.experiment == "statsbomb"]
    if not r.empty:
        rows.append({"model": MODEL_LABEL["statsbomb"], "trained on": "StatsBomb (proprietary)", "seeds": 1,
                     "logloss": fmt(r.women_test_logloss.mean(), 0), "auc": fmt(r.women_test_auc.mean(), 0, 3),
                     "ece": fmt(r.women_test_ece.mean(), 0)})
    t["transfer_women_test"] = pd.DataFrame(rows)

    # robustness: fraction of training data
    rows = []
    for model in ["mlp", "cnn", "set"]:
        for frac, exp in [(0.25, f"{model}_frac25"), (0.5, f"{model}_frac50"), (1.0, model)]:
            r = runs[runs.experiment == exp]
            if r.empty:
                continue
            rows.append({"model": MODEL_LABEL[model], "train fraction": frac, "seeds": len(r),
                         "logloss": fmt(r.men_test_logloss.mean(), r.men_test_logloss.std(ddof=1)),
                         "auc": fmt(r.men_test_auc.mean(), r.men_test_auc.std(ddof=1), 3),
                         "_logloss_mean": r.men_test_logloss.mean(), "_logloss_std": r.men_test_logloss.std(ddof=1)})
    t["robustness_men_test"] = pd.DataFrame(rows)

    # hyperparameter study on the set model: decided on VALIDATION
    rows = []
    for label, exp in [("baseline (no weighting, no mirror)", "set"), ("pos_weight = 9", "set_posweight"),
                       ("mirror augmentation", "set_mirror"), ("DeepSets encoder", "set_deepsets")]:
        r = runs[runs.experiment == exp]
        if r.empty:
            continue
        rows.append({"setting": label, "seeds": len(r),
                     "val logloss": fmt(r.val_logloss.mean(), r.val_logloss.std(ddof=1)),
                     "val auc": fmt(r.val_auc.mean(), r.val_auc.std(ddof=1), 3),
                     "val ece": fmt(r.val_ece.mean(), r.val_ece.std(ddof=1)),
                     "epochs to best": fmt(r.best_epoch.mean(), r.best_epoch.std(ddof=1), 1),
                     "train time (s)": fmt(r.train_time_s.mean(), r.train_time_s.std(ddof=1), 0)})
    t["study_set_val"] = pd.DataFrame(rows)
    t["significance"] = significance(runs)
    return t


def significance(runs: pd.DataFrame) -> pd.DataFrame:
    """Welch's t-test on test log loss across the 5 seeds of two models.

    Welch (unequal variances, independent samples), not a paired test: seed k of
    one model and seed k of another share nothing, so pairing by seed is not justified.
    Men's test: men-trained models. Women's test: men-trained (transfer) and women-trained.
    """
    from scipy import stats
    rows = []
    for test, trained, suffix in [("men", "men", ""), ("women", "men", ""), ("women", "women", "_women")]:
        metric = f"{test}_test_logloss"
        for a, b in [("set", "mlp"), ("cnn", "mlp"), ("set", "cnn")]:
            x = runs[runs.experiment == a + suffix][metric]
            y = runs[runs.experiment == b + suffix][metric]
            if x.empty or y.empty:
                continue
            res = stats.ttest_ind(x, y, equal_var=False)
            rows.append({"test set": test, "trained on": trained,
                         "comparison": f"{MODEL_LABEL[a]} vs {MODEL_LABEL[b]}", "seeds": f"{len(x)} vs {len(y)}",
                         "mean difference": f"{x.mean() - y.mean():+.4f}", "t": f"{res.statistic:.2f}",
                         "Welch p": f"{res.pvalue:.1e}"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ plots

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 200, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10})
    return plt


def load_preds(experiment: str, eval_set: str) -> pd.DataFrame:
    """Predictions of every seed of one experiment on one eval set, long format."""
    frames = []
    for f in sorted(PREDS_DIR.glob(f"{experiment}_s*.parquet")):
        d = pd.read_parquet(f)
        frames.append(d[d.eval_set == eval_set].assign(seed=int(f.stem.rsplit("_s", 1)[1])))
    return pd.concat(frames) if frames else pd.DataFrame()


def plot_calibration(eval_set="men_test", path=None):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 0.7], [0, 0.7], color="#bbbbbb", lw=1, ls="--", label="perfect calibration")
    for model in MODEL_ORDER:
        d = load_preds(model, eval_set)
        if d.empty:
            continue
        p = d.groupby("shot_id").pred.mean()            # seed-averaged prediction
        y = d.groupby("shot_id").goal.first().loc[p.index]
        b = calibration_bins(y.to_numpy(), p.to_numpy(), n_bins=12)
        ax.plot(b[:, 0], b[:, 1], marker="o", ms=4, lw=1.5, color=MODEL_COLOR[model], label=MODEL_LABEL[model])
    ax.set(xlabel="predicted xG (bin mean)", ylabel="observed goal rate", xlim=(0, 0.7), ylim=(0, 0.7),
           title=f"Calibration ({eval_set.replace('_', ' ')})")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path or PLOTS_DIR / f"calibration_{eval_set}.png")
    plt.close(fig)


def plot_learning_curves(seed=0):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, model in zip(axes, ["mlp", "cnn", "set"]):
        f = HISTORY_DIR / f"{model}_s{seed}.csv"
        if not f.exists():
            continue
        h = pd.read_csv(f)
        ax.plot(h.epoch, h.train_loss, color=MODEL_COLOR[model], lw=1.5, ls="--", label="train")
        ax.plot(h.epoch, h.val_loss, color=MODEL_COLOR[model], lw=2, label="validation")
        best = h.val_loss.idxmin()
        ax.axvline(h.epoch[best], color="#999999", lw=1, ls=":")
        ax.set(title=MODEL_LABEL[model], xlabel="epoch")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("log loss")
    axes[0].set_ylim(0.24, 0.32)
    fig.suptitle(f"Learning curves (seed {seed}); dotted line = best epoch kept", fontsize=10)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "learning_curves.png")
    plt.close(fig)


def plot_main_bars(runs):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, metric, label in [(axes[0], "men_test_logloss", "test log loss (lower is better)"),
                              (axes[1], "men_test_auc", "test ROC-AUC (higher is better)")]:
        names, means, stds, cols = [], [], [], []
        for model in MODEL_ORDER:
            r = runs[runs.experiment == model]
            if r.empty:
                continue
            names.append(MODEL_LABEL[model].replace(" (", "\n("))
            means.append(r[metric].mean())
            stds.append(r[metric].std(ddof=1) if len(r) > 1 else 0)
            cols.append(MODEL_COLOR[model])
        ax.bar(range(len(names)), means, yerr=stds, color=cols, capsize=3)
        ax.set_xticks(range(len(names)), names, fontsize=8)
        lo, hi = min(means), max(means)
        ax.set_ylim(lo - (hi - lo) * 1.5 - 1e-3, hi + (hi - lo) * 0.6 + 1e-3)
        ax.set_title(label)
        for i, m in enumerate(means):
            ax.text(i, m + stds[i] + (hi - lo) * 0.04, f"{m:.4f}" if "logloss" in metric else f"{m:.3f}",
                    ha="center", va="bottom", fontsize=7)
    fig.suptitle("Men's test set, mean ± std over 5 seeds", fontsize=10)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "main_results.png")
    plt.close(fig)


def plot_robustness(table):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for model in ["mlp", "cnn", "set"]:
        d = table[table.model == MODEL_LABEL[model]]
        if d.empty:
            continue
        ax.errorbar(d["train fraction"], d._logloss_mean, yerr=d._logloss_std, marker="o", capsize=3,
                    color=MODEL_COLOR[model], label=MODEL_LABEL[model])
    ax.set(xlabel="fraction of men's training matches", ylabel="test log loss", xticks=[0.25, 0.5, 1.0],
           title="Robustness to less training data")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "robustness.png")
    plt.close(fig)


def draw_shot(ax, shot, title):
    """Half pitch with the shooter, teammates, defenders, keeper and shooting lanes."""
    from mplsoccer import VerticalPitch
    pitch = VerticalPitch(pitch_type="statsbomb", half=True, line_color="#888888", linewidth=1)
    pitch.draw(ax=ax)
    for post in (36, 44):
        pitch.lines(shot.x, shot.y, 120, post, ax=ax, color="#e8c547", lw=1, alpha=0.8, zorder=1)
    for p in shot.freeze_frame:
        if p["teammate"]:
            pitch.scatter(p["x"], p["y"], ax=ax, s=40, c="#3b6fb6", edgecolors="white", zorder=3)
        elif p["keeper"]:
            pitch.scatter(p["x"], p["y"], ax=ax, s=50, c="#111111", marker="s", edgecolors="white", zorder=3)
        else:
            pitch.scatter(p["x"], p["y"], ax=ax, s=40, c="#d1495b", edgecolors="white", zorder=3)
    pitch.scatter(shot.x, shot.y, ax=ax, s=110, c="#e8c547", marker="*", edgecolors="black", zorder=4)
    ax.set_title(title, fontsize=7.5)


def plot_error_analysis(model="set", eval_set="men_test", k=4):
    """Highest-xG misses, lowest-xG goals, and biggest disagreements with StatsBomb."""
    from src.data import load_shots
    plt = _plt()
    shots = load_shots().set_index("shot_id")
    d = load_preds(model, eval_set)
    p = d.groupby("shot_id").pred.mean().rename("pred")
    df = shots.loc[p.index].join(p)
    df["diff"] = df.pred - df.statsbomb_xg

    picks = [("Highest-xG misses", df[df.goal == 0].nlargest(k, "pred")),
             ("Lowest-xG goals", df[df.goal == 1].nsmallest(k, "pred")),
             ("Model >> StatsBomb", df.nlargest(k, "diff")),
             ("Model << StatsBomb", df.nsmallest(k, "diff"))]
    fig, axes = plt.subplots(len(picks), k, figsize=(2.6 * k, 2.9 * len(picks)))
    for row, (name, sel) in enumerate(picks):
        for col, (sid, s) in enumerate(sel.iterrows()):
            draw_shot(axes[row, col], s,
                      f"{'GOAL' if s.goal else s.outcome} · {s.body_part}\n"
                      f"ours {s.pred:.2f} · SB {s.statsbomb_xg:.2f}")
        axes[row, 0].text(-0.08, 0.5, name, transform=axes[row, 0].transAxes, rotation=90,
                          ha="right", va="center", fontsize=10, weight="bold")
    fig.suptitle(f"{MODEL_LABEL[model]}, {eval_set.replace('_', ' ')}.  Yellow star = shooter, blue = teammate, "
                 f"red = defender, black square = goalkeeper; yellow lines = goal mouth", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"error_analysis_{model}.png")
    plt.close(fig)
    cols = ["match_id", "competition", "season", "team", "player", "minute", "body_part", "outcome",
            "goal", "pred", "statsbomb_xg"]
    pd.concat([s.assign(case=n) for n, s in picks])[["case"] + cols].to_csv(
        RESULTS_DIR / f"error_analysis_{model}.csv")


def plot_example_pairs(eval_set="men_test"):
    """Same-location shots where the set model and the MLP disagree most: what the positions add."""
    from src.data import load_shots
    plt = _plt()
    shots = load_shots().set_index("shot_id")
    ps = load_preds("set", eval_set).groupby("shot_id").pred.mean()
    pm = load_preds("mlp", eval_set).groupby("shot_id").pred.mean()
    df = shots.loc[ps.index].assign(set=ps, mlp=pm.loc[ps.index])
    df["diff"] = df["set"] - df["mlp"]
    picks = list(df.nlargest(3, "diff").iterrows()) + list(df.nsmallest(3, "diff").iterrows())
    fig, axes = plt.subplots(2, 3, figsize=(8, 6.2))
    for ax, (sid, s) in zip(axes.ravel(), picks):
        draw_shot(ax, s, f"{'GOAL' if s.goal else s.outcome}\nMLP {s.mlp:.2f} → set model {s['set']:.2f}")
    axes[0, 0].text(-0.08, 0.5, "positions raise xG", transform=axes[0, 0].transAxes, rotation=90,
                    ha="right", va="center", weight="bold")
    axes[1, 0].text(-0.08, 0.5, "positions lower xG", transform=axes[1, 0].transAxes, rotation=90,
                    ha="right", va="center", weight="bold")
    fig.suptitle("Where the freeze frame changes the prediction most (men's test)\n"
                 "yellow star = shooter, blue = teammate, red = defender, black square = goalkeeper", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "positions_effect.png")
    plt.close(fig)


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    tables = all_tables(runs)
    md = []
    for name, t in tables.items():
        t.to_csv(RESULTS_DIR / f"table_{name}.csv", index=False)
        md += [f"### {name}", "", to_markdown(t), ""]
        print(f"\n{name}\n{t[[c for c in t.columns if not c.startswith('_')]].to_string(index=False)}")
    (RESULTS_DIR / "tables.md").write_text("\n".join(md), encoding="utf-8")

    plot_main_bars(runs)
    plot_calibration("men_test")
    plot_calibration("women_test")
    plot_learning_curves()
    plot_robustness(tables["robustness_men_test"])
    plot_error_analysis("set")
    plot_example_pairs()
    print(f"\nTables -> {RESULTS_DIR / 'tables.md'};  plots -> {PLOTS_DIR}")


if __name__ == "__main__":
    main()
