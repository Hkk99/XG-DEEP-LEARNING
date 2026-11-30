"""Step 2: turn shots.parquet into the inputs the three models need.

Every model gets the same batch (a dict of tensors); each model uses the parts it needs.

    tab      (N, T)     hand-made shot features: the MLP's whole input, and the
                        "shot context" that the CNN and set model also see in their head
    shooter  (N, 2)     shooter x, y in StatsBomb units (pitch 120 x 80)
    players  (N, P, 2)  freeze-frame player x, y, padded to P = MAX_PLAYERS
    ptype    (N, P)     0 = teammate, 1 = opponent outfield, 2 = opponent goalkeeper
    mask     (N, P)     True where a real player sits, False for padding
    y        (N,)       1 = goal

Raw coordinates are kept (not pre-computed images or offsets) so that
mirror augmentation is one line: y -> 80 - y. The CNN rasterizes the grid
and the set model builds its per-player features inside forward().

Run `python -m src.features` to build and print the shapes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

PITCH_X, PITCH_Y = 120.0, 80.0
GOAL_X, POST_LO, POST_HI = 120.0, 36.0, 44.0
MAX_PLAYERS = 22

BODY_PARTS = ["Right Foot", "Left Foot", "Head", "Other"]
SHOT_TYPES = ["Open Play", "Free Kick"]          # Corner (15) and Kick Off (1) -> all zeros

TAB_FEATURES = (
    ["distance", "angle"]
    + [f"body_{b.lower().replace(' ', '_')}" for b in BODY_PARTS]
    + [f"type_{t.lower().replace(' ', '_')}" for t in SHOT_TYPES]
    + ["under_pressure", "first_time"]
)


def distance_to_goal(x, y):
    """Distance from (x, y) to the centre of the goal mouth."""
    return np.hypot(GOAL_X - x, 40.0 - y)


def goal_angle(x, y):
    """Angle (radians) the goal mouth subtends from (x, y): wide in front, narrow at the byline."""
    dx = np.maximum(GOAL_X - x, 1e-6)
    a = np.arctan2(POST_HI - y, dx) - np.arctan2(POST_LO - y, dx)
    return np.abs(a)


def tabular(df: pd.DataFrame) -> np.ndarray:
    """The classical xG features: distance, angle, body part, shot type, pressure, first-time.

    Fixed scaling (not train-set statistics) keeps every split and both groups
    on the same scale with nothing to fit.
    """
    x, y = df.x.to_numpy(), df.y.to_numpy()
    cols = [
        distance_to_goal(x, y) / 20.0,
        goal_angle(x, y),
        *[(df.body_part == b).to_numpy() for b in BODY_PARTS],
        *[(df.shot_type == t).to_numpy() for t in SHOT_TYPES],
        df.under_pressure.to_numpy(),
        df.first_time.to_numpy(),
    ]
    return np.stack(cols, axis=1).astype(np.float32)


def player_arrays(df: pd.DataFrame):
    """Pad the freeze frames into fixed-size arrays."""
    n = len(df)
    xy = np.zeros((n, MAX_PLAYERS, 2), np.float32)
    ptype = np.zeros((n, MAX_PLAYERS), np.int64)
    mask = np.zeros((n, MAX_PLAYERS), bool)
    for i, frame in enumerate(df.freeze_frame):
        for j, p in enumerate(frame[:MAX_PLAYERS]):
            xy[i, j] = (p["x"], p["y"])
            ptype[i, j] = 0 if p["teammate"] else (2 if p["keeper"] else 1)
            mask[i, j] = True
    return xy, ptype, mask


def build_tensors(df: pd.DataFrame) -> dict[str, torch.Tensor]:
    """All model inputs for the rows of df, as tensors."""
    xy, ptype, mask = player_arrays(df)
    return {
        "tab": torch.from_numpy(tabular(df)),
        "shooter": torch.from_numpy(df[["x", "y"]].to_numpy(np.float32).copy()),
        "players": torch.from_numpy(xy),
        "ptype": torch.from_numpy(ptype),
        "mask": torch.from_numpy(mask),
        "y": torch.from_numpy(df.goal.to_numpy(np.float32).copy()),
    }


def subset(t: dict[str, torch.Tensor], idx) -> dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in t.items()}


def mirror(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Flip every shot across the pitch's long axis (y -> 80 - y).

    Distance, angle and the categorical features are unchanged by the flip,
    so `tab` stays as it is. Padding rows are flipped too, but they are masked.
    """
    out = dict(batch)
    out["shooter"] = batch["shooter"] * torch.tensor([1.0, -1.0]) + torch.tensor([0.0, PITCH_Y])
    out["players"] = batch["players"] * torch.tensor([1.0, -1.0]) + torch.tensor([0.0, PITCH_Y])
    return out


def random_mirror(batch: dict[str, torch.Tensor], generator: torch.Generator | None = None):
    """Mirror a random half of the batch (used as training augmentation)."""
    flip = torch.rand(len(batch["y"]), generator=generator) < 0.5
    m = mirror(batch)
    out = dict(batch)
    for k in ("shooter", "players"):
        out[k] = torch.where(flip.view(-1, *[1] * (batch[k].dim() - 1)), m[k], batch[k])
    return out


if __name__ == "__main__":
    from src.data import load_shots

    shots = load_shots()
    t = build_tensors(shots)
    for k, v in t.items():
        print(f"{k:8s} {tuple(v.shape)}  {v.dtype}")
    print("tab features:", TAB_FEATURES)
    print(pd.DataFrame(t["tab"].numpy(), columns=TAB_FEATURES).describe().T.round(3))
