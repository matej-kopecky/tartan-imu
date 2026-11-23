"""Neural models.

WindowEncoder: one 1-second IMU window (B, 6, 200) -> feature vector (B, 2*C). Designed to be reused as
the per-window token encoder of a later trajectory-context model.
WindowModel: WindowEncoder + MLP head -> body-frame velocity (B, 3), plus optional platform logits.
"""

import itertools

import torch
from torch import nn


class ResBlock1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 2, k: int = 5):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False),
            nn.BatchNorm1d(c_out),
            nn.SiLU(),
            nn.Conv1d(c_out, c_out, k, padding=k // 2, bias=False),
            nn.BatchNorm1d(c_out),
        )
        self.skip = nn.Sequential(
            nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False),
            nn.BatchNorm1d(c_out),
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class WindowEncoder(nn.Module):
    def __init__(self, channels=(32, 48, 64, 96), in_ch: int = 6):
        super().__init__()
        c0 = channels[0]
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, c0, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(c0),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[ResBlock1d(a, b) for a, b in itertools.pairwise(channels)])
        self.out_dim = 2 * channels[-1]

    def forward(self, x):  # x: (B, 6, T)
        h = self.blocks(self.stem(x))
        return torch.cat([h.mean(-1), h.amax(-1)], dim=1)


class WindowModel(nn.Module):
    def __init__(self, channels=(32, 48, 64, 96), hidden: int = 64, n_platforms: int = 4):
        super().__init__()
        self.encoder = WindowEncoder(channels)
        d = self.encoder.out_dim
        self.head = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, 3))
        self.platform_head = nn.Linear(d, n_platforms)

    def forward(self, x):
        f = self.encoder(x)
        return self.head(f), self.platform_head(f)
