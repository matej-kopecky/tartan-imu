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

    def feature_map(self, x):  # x: (B, 6, T) -> (B, C, T/16)
        return self.blocks(self.stem(x))

    @staticmethod
    def pool(h):
        return torch.cat([h.mean(-1), h.amax(-1)], dim=1)

    def forward(self, x):  # x: (B, 6, T) -> (B, 2C)
        return self.pool(self.feature_map(x))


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


class ContextModel(nn.Module):
    """Window encoder per second + bidirectional GRU over a chunk of consecutive seconds.

    forward(x, lengths, phys): x (B, L, C_in, 200) windows of one trajectory chunk each, lengths (B,) valid
    windows per chunk (padding at the end), phys (B, L, n_phys) optional strap-down features. Returns velocity
    (B, L, 3), platform logits (B, L, 4) and, if n_sub > 0, dense velocity (B, L, n_sub, 3).
    The head sees the GRU state and the window's own features (skip connection).

    Options (defaults reproduce the original model exactly, so old checkpoints load):
      tokens K > 1: each second enters the GRU as K sub-second tokens (adaptive-pooled encoder feature map +
        a learned phase embedding); the GRU output is pooled back per second with learned softmax weights.
      film: a chunk embedding (masked mean of the window features -> MLP -> 32-d) FiLM-modulates the GRU
        output (zero-initialised, so it starts as identity); its platform logits are kept in
        self.last_chunk_logits for an auxiliary loss. Internal conditioning: one network, no routing.
    """

    def __init__(
        self,
        channels=(32, 48, 64, 96),
        hidden: int = 128,
        layers: int = 2,
        n_platforms: int = 4,
        dropout: float = 0.1,
        n_phys: int = 0,
        n_sub: int = 0,
        in_ch: int = 6,
        tokens: int = 1,
        film: bool = False,
    ):
        super().__init__()
        self.n_phys, self.n_sub, self.in_ch, self.tokens, self.film = n_phys, n_sub, in_ch, tokens, film
        self.encoder = WindowEncoder(channels, in_ch)
        d, c = self.encoder.out_dim, channels[-1]
        if tokens > 1:
            self.phase = nn.Parameter(torch.zeros(tokens, c))
            self.proj_tok = nn.Sequential(nn.Linear(c + n_phys, hidden), nn.LayerNorm(hidden), nn.SiLU())
            self.tok_pool = nn.Linear(2 * hidden, 1)
        else:
            self.proj = nn.Sequential(nn.Linear(d + n_phys, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.gru = nn.GRU(
            hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=dropout
        )
        self.head = nn.Sequential(nn.Linear(2 * hidden + d + n_phys, hidden), nn.SiLU(), nn.Linear(hidden, 3))
        self.platform_head = nn.Linear(2 * hidden, n_platforms)
        if n_sub:
            self.dense_head = nn.Sequential(nn.Linear(2 * hidden + c, 64), nn.SiLU(), nn.Linear(64, 3))
        if film:
            self.emb = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 32))
            self.chunk_platform = nn.Linear(32, n_platforms)
            self.film_layer = nn.Linear(32, 4 * hidden)
            nn.init.zeros_(self.film_layer.weight)
            nn.init.zeros_(self.film_layer.bias)
        self.last_chunk_logits = None

    def encode(self, x, with_sub: bool = False):
        """(B, L, C_in, T) -> window features (B, L, d), sub-step features (B, L, n_sub, C) if with_sub and
        n_sub, and sub-second tokens (B, L, K, C) if tokens > 1 (else None)."""
        B, L = x.shape[:2]
        h = self.encoder.feature_map(x.flatten(0, 1))
        f = self.encoder.pool(h).view(B, L, -1)
        sub = tok = None
        if with_sub and self.n_sub:
            sub = (
                nn.functional.adaptive_avg_pool1d(h, self.n_sub).transpose(1, 2).reshape(B, L, self.n_sub, -1)
            )
        if self.tokens > 1:
            tok = (
                nn.functional.adaptive_avg_pool1d(h, self.tokens)
                .transpose(1, 2)
                .reshape(B, L, self.tokens, -1)
            )
        return f, sub, tok

    def _gru(self, h, lengths):
        if lengths is not None and int(lengths.min()) < h.shape[1]:
            packed = nn.utils.rnn.pack_padded_sequence(
                h, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            out, _ = self.gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=h.shape[1])
            return out
        return self.gru(h)[0]

    def forward_features(self, f, lengths=None, phys=None, sub=None, tok=None):  # f (B, L, d)
        B, L = f.shape[:2]
        fin = torch.cat([f, phys], -1) if self.n_phys else f
        if self.tokens > 1:
            K = self.tokens
            t = tok + self.phase
            if self.n_phys:
                t = torch.cat([t, phys[:, :, None, :].expand(-1, -1, K, -1)], -1)
            ht = self._gru(self.proj_tok(t).reshape(B, L * K, -1), None if lengths is None else lengths * K)
            ht = ht.view(B, L, K, -1)
            h = (torch.softmax(self.tok_pool(ht), dim=2) * ht).sum(2)
        else:
            h = self._gru(self.proj(fin), lengths)
        if self.film:
            if lengths is None:
                m = torch.ones(B, L, device=f.device)
            else:
                m = (torch.arange(L, device=f.device)[None, :] < lengths.to(f.device)[:, None]).float()
            e = self.emb((f * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1))
            self.last_chunk_logits = self.chunk_platform(e)
            gamma, beta = self.film_layer(e).chunk(2, dim=-1)
            h = h * (1 + gamma[:, None, :]) + beta[:, None, :]
        v = self.head(torch.cat([h, fin], -1))
        dense = None
        if sub is not None:
            hs = h[:, :, None, :].expand(-1, -1, sub.shape[2], -1)
            dense = self.dense_head(torch.cat([hs, sub], -1))
        return v, self.platform_head(h), dense

    def forward(self, x, lengths=None, phys=None):
        f, sub, tok = self.encode(x, with_sub=self.training)
        return self.forward_features(f, lengths, phys, sub, tok)
