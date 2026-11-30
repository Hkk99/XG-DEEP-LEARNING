"""Step 3: the three architectures. Each one maps a batch dict to logits (B,).

    MLP       hand-made features only (no player positions)          -> the baseline
    CNN       attacking half rasterized to 40 x 80, 4 channels       -> spatial patterns
    SetModel  freeze-frame players as a set (Transformer or DeepSets) -> order-invariant

The CNN and set model also receive the same hand-made features (`tab`) in their
dense head. So they know everything the MLP knows, plus where the players
stand, and any gap to the MLP measures the value of the freeze frame.
"""
from __future__ import annotations

import torch
from torch import nn

from src.features import MAX_PLAYERS, PITCH_X, PITCH_Y, TAB_FEATURES

N_TAB = len(TAB_FEATURES)


def mlp_head(n_in: int, hidden: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
    )


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------------------------------------------------ MLP

class MLP(nn.Module):
    def __init__(self, hidden=(128, 128), dropout=0.2):
        super().__init__()
        layers, n = [], N_TAB
        for h in hidden:
            layers += [nn.Linear(n, h), nn.ReLU(), nn.Dropout(dropout)]
            n = h
        layers.append(nn.Linear(n, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, b):
        return self.net(b["tab"]).squeeze(-1)


# ------------------------------------------------------------------ CNN

GRID_X0 = 60.0             # only the attacking half x in [60, 120)
GRID_H, GRID_W = 40, 80    # 40 rows along x (1.5 units each), 80 columns along y (1 unit)


def rasterize(b) -> torch.Tensor:
    """(B, 4, 40, 80) image: channel 0 shooter, 1 teammates, 2 defenders, 3 goalkeeper."""
    B = b["shooter"].shape[0]
    img = torch.zeros(B * 4 * GRID_H * GRID_W, device=b["shooter"].device)

    def cells(xy):
        r = ((xy[..., 0] - GRID_X0) / ((PITCH_X - GRID_X0) / GRID_H)).floor().long()
        c = (xy[..., 1] / (PITCH_Y / GRID_W)).floor().long()
        return r, c

    bidx = torch.arange(B, device=img.device)
    # shooter: clamp into the grid (54 shots are taken from inside their own half)
    r, c = cells(b["shooter"])
    r, c = r.clamp(0, GRID_H - 1), c.clamp(0, GRID_W - 1)
    img.index_put_((((bidx * 4 + 0) * GRID_H + r) * GRID_W + c,), torch.ones(B, device=img.device),
                   accumulate=True)
    # players: drop those outside the attacking half
    r, c = cells(b["players"])
    ch = 1 + b["ptype"]
    keep = b["mask"] & (r >= 0) & (r < GRID_H) & (c >= 0) & (c < GRID_W)
    bb = bidx.view(-1, 1).expand_as(r)
    flat = ((bb * 4 + ch) * GRID_H + r.clamp(0, GRID_H - 1)) * GRID_W + c.clamp(0, GRID_W - 1)
    img.index_put_((flat[keep],), torch.ones(int(keep.sum()), device=img.device), accumulate=True)
    return img.view(B, 4, GRID_H, GRID_W)


class CNN(nn.Module):
    def __init__(self, channels=(8, 16, 8), hidden=32, dropout=0.2):
        super().__init__()
        blocks, c_in = [], 4
        for c in channels:   # each block halves the grid: 40x80 -> 20x40 -> 10x20 -> 5x10
            blocks += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c
        self.conv = nn.Sequential(*blocks)
        n_flat = c_in * (GRID_H // 8) * (GRID_W // 8)
        self.reduce = nn.Sequential(nn.Flatten(), nn.Linear(n_flat, hidden), nn.ReLU())
        self.head = mlp_head(hidden + N_TAB, hidden, dropout)

    def forward(self, b):
        z = self.reduce(self.conv(rasterize(b)))
        return self.head(torch.cat([z, b["tab"]], dim=1)).squeeze(-1)


# ------------------------------------------------------------------ set model

def player_features(b) -> torch.Tensor:
    """Per player: [x, y, dx and dy to the shooter, teammate flag, keeper flag]."""
    p, s = b["players"], b["shooter"].unsqueeze(1)
    return torch.cat([
        p[..., :1] / PITCH_X,
        p[..., 1:] / PITCH_Y,
        (p - s) / 20.0,
        (b["ptype"] == 0).float().unsqueeze(-1),
        (b["ptype"] == 2).float().unsqueeze(-1),
    ], dim=-1)


class SetModel(nn.Module):
    """Embed each player, mix them (Transformer) or not (DeepSets), then pool with masked mean + max."""

    def __init__(self, encoder="transformer", d_model=32, n_layers=2, n_heads=4, ff=64,
                 hidden=32, dropout=0.2):
        super().__init__()
        self.encoder_type = encoder
        self.embed = nn.Linear(6, d_model)
        if encoder == "transformer":
            layer = nn.TransformerEncoderLayer(d_model, n_heads, ff, dropout=0.1, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        elif encoder == "deepsets":
            self.encoder = nn.Sequential(nn.ReLU(), nn.Linear(d_model, ff), nn.ReLU(), nn.Linear(ff, d_model))
        else:
            raise ValueError(encoder)
        self.head = mlp_head(2 * d_model + N_TAB, hidden, dropout)

    def forward(self, b):
        mask = b["mask"]
        h = self.embed(player_features(b))
        if self.encoder_type == "transformer":
            h = self.encoder(h, src_key_padding_mask=~mask)
        else:
            h = self.encoder(h)
        m = mask.unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mx = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
        return self.head(torch.cat([mean, mx, b["tab"]], dim=1)).squeeze(-1)


# ------------------------------------------------------------------ factory

def build_model(cfg: dict) -> nn.Module:
    kind, kw = cfg["model"], dict(cfg.get("model_args") or {})
    if kind == "mlp":
        return MLP(**kw)
    if kind == "cnn":
        return CNN(**kw)
    if kind == "set":
        return SetModel(**kw)
    raise ValueError(f"unknown model {kind}")


if __name__ == "__main__":
    for name, m in [("mlp", MLP()), ("cnn", CNN()), ("set", SetModel()), ("deepsets", SetModel("deepsets"))]:
        print(f"{name:9s} {count_params(m):>7,d} trainable parameters")
