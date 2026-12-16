"""Neural models.

WindowEncoder: one 1-second IMU window (B, 6, 200) -> feature vector (B, 2*C). Designed to be reused as
the per-window token encoder of a later trajectory-context model.
WindowModel: WindowEncoder + MLP head -> body-frame velocity (B, 3), plus optional platform logits.
"""

import functools
import itertools

import torch
from torch import nn


def adaptive_mean(h, k: int):
    """(N, C, T) -> (N, k, C): the same bins as adaptive_avg_pool1d, as one matmul.

    adaptive_avg_pool1d's backward pass is a slow scatter kernel (~9 % of the context model's GPU step at 64
    chunks); a fixed (T, k) averaging matrix gives the same values with a matmul forward and backward.
    """
    return torch.matmul(h, _mean_matrix(h.shape[-1], k, h.device, h.dtype)).transpose(1, 2)


@functools.cache
def _mean_matrix(t: int, k: int, device, dtype):
    w = torch.zeros(t, k, dtype=torch.float64)
    for i in range(k):
        a, b = (i * t) // k, -((-(i + 1) * t) // k)  # floor(i*t/k), ceil((i+1)*t/k)
        w[a:b, i] = 1.0 / (b - a)
    return w.to(device=device, dtype=dtype)


class ResBlock1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 2, k: int = 5, dilation: int = 1):
        super().__init__()
        pad = dilation * (k // 2)
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, stride=stride, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(c_out),
            nn.SiLU(),
            nn.Conv1d(c_out, c_out, k, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(c_out),
        )
        if stride == 1 and c_in == c_out:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm1d(c_out),
            )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


# Encoder layouts. "base": the original 158K-parameter encoder (stem stride 2, 200 -> 13 steps).
# "dilated": a wider trunk with dilated stride-1 blocks (stem stride 1, 200 -> 25 steps, ~1.2M parameters), the
# layout of a top-10 team's masked-IMU-pretrained trunk. Each block is (c_out, stride, dilation).
ENCODER_ARCHS = {
    "base": {"stem": (32, 2), "blocks": ((48, 2, 1), (64, 2, 1), (96, 2, 1))},
    "dilated": {
        "stem": (64, 1),
        "blocks": ((64, 1, 1), (96, 2, 1), (96, 1, 2), (128, 2, 2), (128, 1, 4), (192, 2, 4), (192, 1, 4)),
    },
}


class WindowEncoder(nn.Module):
    def __init__(self, channels=(32, 48, 64, 96), in_ch: int = 6, arch: str = "base"):
        super().__init__()
        if arch == "base":  # channels may be widened (--enc-width); the layout is the original one
            c0, stem_stride = channels[0], 2
            blocks = [ResBlock1d(a, b) for a, b in itertools.pairwise(channels)]
            c_last = channels[-1]
        else:
            spec = ENCODER_ARCHS[arch]
            c0, stem_stride = spec["stem"]
            blocks, c = [], c0
            for c_out, stride, dil in spec["blocks"]:
                blocks.append(ResBlock1d(c, c_out, stride=stride, dilation=dil))
                c = c_out
            c_last = c
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, c0, 7, stride=stem_stride, padding=3, bias=False),
            nn.BatchNorm1d(c0),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*blocks)
        self.c_last = c_last
        self.out_dim = 2 * c_last

    def feature_map(self, x):  # x: (B, in_ch, T) -> (B, C, T/16) for "base", (B, C, T/8) for "dilated"
        return self.blocks(self.stem(x))

    @staticmethod
    def pool(h):
        return torch.cat([h.mean(-1), h.amax(-1)], dim=1)

    def forward(self, x):  # x: (B, in_ch, T) -> (B, 2C)
        return self.pool(self.feature_map(x))


class WindowModel(nn.Module):
    def __init__(self, channels=(32, 48, 64, 96), hidden: int = 64, n_platforms: int = 4, arch: str = "base"):
        super().__init__()
        self.encoder = WindowEncoder(channels, arch=arch)
        d = self.encoder.out_dim
        self.head = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, 3))
        self.platform_head = nn.Linear(d, n_platforms)

    def forward(self, x):
        f = self.encoder(x)
        return self.head(f), self.platform_head(f)


class AlibiEncoder(nn.Module):
    """Bidirectional pre-norm transformer encoder with ALiBi position bias (no position table, so it works on
    sequences longer than seen in training) and key-padding masks instead of packing (fixed shapes)."""

    def __init__(self, d: int, layers: int, heads: int, ff_mult: int = 2, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        slopes = torch.tensor([2.0 ** (-8.0 * (i + 1) / heads) for i in range(heads)])
        self.register_buffer("slopes", slopes, persistent=False)
        self.layers = nn.ModuleList(
            nn.ModuleDict(
                {
                    "ln1": nn.LayerNorm(d),
                    "qkv": nn.Linear(d, 3 * d),
                    "out": nn.Linear(d, d),
                    "ln2": nn.LayerNorm(d),
                    "ff": nn.Sequential(nn.Linear(d, ff_mult * d), nn.GELU(), nn.Linear(ff_mult * d, d)),
                }
            )
            for _ in range(layers)
        )
        self.drop = nn.Dropout(dropout)
        self.p_drop = dropout
        self.ln_out = nn.LayerNorm(d)

    def forward(self, x, lengths=None):  # x (B, T, d); lengths (B,) valid tokens (padding at the end)
        B, T, d = x.shape
        H = self.heads
        pos = torch.arange(T, device=x.device)
        bias = -self.slopes[:, None, None] * (pos[None, :, None] - pos[None, None, :]).abs()  # (H, T, T)
        bias = bias.to(x.dtype)[None].expand(B, -1, -1, -1)
        if lengths is not None:
            pad = pos[None, :] >= lengths.to(x.device)[:, None]  # (B, T) padded keys
            bias = bias.masked_fill(pad[:, None, None, :], float("-inf"))
        for lyr in self.layers:
            q, k, v = lyr["qkv"](lyr["ln1"](x)).view(B, T, 3, H, d // H).permute(2, 0, 3, 1, 4)
            att = nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=bias, dropout_p=self.p_drop if self.training else 0.0
            )
            x = x + self.drop(lyr["out"](att.transpose(1, 2).reshape(B, T, d)))
            x = x + self.drop(lyr["ff"](lyr["ln2"](x)))
        return self.ln_out(x)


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
        seq: str = "gru",
        heads: int = 8,
        token_mix: str = "seq",
        amp_scope: str = "all",
        enc_arch: str = "base",
    ):
        super().__init__()
        self.n_phys, self.n_sub, self.in_ch, self.tokens, self.film = n_phys, n_sub, in_ch, tokens, film
        self.seq = seq
        # Under autocast: "all" = mixed precision everywhere; "encoder" = only the CNN encoder, everything after
        # it in fp32; "no-gru" = everywhere but the GRU. (bf16 everywhere cost ~0.004 val at 128 chunks.)
        self.amp_scope = amp_scope
        self.token_mix = (
            token_mix  # "seq": tokens are sequence steps; "concat": mixed per second before the sequence
        )
        self.encoder = WindowEncoder(channels, in_ch, arch=enc_arch)
        d, c = self.encoder.out_dim, self.encoder.c_last
        d_in = hidden if seq == "gru" else 2 * hidden  # the transformer works at the GRU's output width
        if tokens > 1:
            self.phase = nn.Parameter(torch.zeros(tokens, c))
            self.proj_tok = nn.Sequential(nn.Linear(c + n_phys, d_in), nn.LayerNorm(d_in), nn.SiLU())
            if token_mix == "concat":
                self.mix = nn.Sequential(nn.Linear(tokens * d_in, d_in), nn.LayerNorm(d_in), nn.SiLU())
            else:
                self.tok_pool = nn.Linear(2 * hidden, 1)
        else:
            self.proj = nn.Sequential(nn.Linear(d + n_phys, d_in), nn.LayerNorm(d_in), nn.SiLU())
        if seq == "gru":
            self.gru = nn.GRU(
                hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=dropout
            )
        else:
            self.attn = AlibiEncoder(2 * hidden, layers, heads, dropout=dropout)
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
            sub = adaptive_mean(h, self.n_sub).reshape(B, L, self.n_sub, -1)
        if self.tokens > 1:
            tok = adaptive_mean(h, self.tokens).reshape(B, L, self.tokens, -1)
        return f, sub, tok

    def _gru(self, h, lengths):
        if self.amp_scope == "no-gru" and torch.is_autocast_enabled(h.device.type):
            with torch.autocast(h.device.type, enabled=False):
                return self._gru_inner(h.float(), lengths)
        return self._gru_inner(h, lengths)

    def _gru_inner(self, h, lengths):
        if self.seq != "gru":
            return self.attn(h, None if lengths is None or int(lengths.min()) >= h.shape[1] else lengths)
        if lengths is not None and int(lengths.min()) < h.shape[1]:
            # The training sampler sorts chunks longest-first, so enforce_sorted=True: the unsorted path
            # permutes the batch with index tensors copied host->device and back, and each of those
            # blocking copies stalls the CPU until the GPU has drained its queue (twice per step).
            srt = bool((lengths[:-1] >= lengths[1:]).all())
            packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=srt)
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
            if self.token_mix == "concat":  # one sequence step per second: K x fewer recurrent steps
                h = self._gru(self.mix(self.proj_tok(t).reshape(B, L, -1)), lengths)
            else:
                ht = self._gru(
                    self.proj_tok(t).reshape(B, L * K, -1), None if lengths is None else lengths * K
                )
                ht = ht.view(B, L, K, -1)
                h = (torch.softmax(self.tok_pool(ht), dim=2) * ht).sum(2)
        else:
            h = self._gru(self.proj(fin), lengths)
        if self.film:
            if lengths is None:
                m = torch.ones(B, L, device=f.device)
            else:
                m = (
                    torch.arange(L, device=f.device)[None, :]
                    < lengths.to(f.device, non_blocking=True)[:, None]
                ).float()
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
        if self.amp_scope == "encoder" and torch.is_autocast_enabled(x.device.type):
            with torch.autocast(x.device.type, enabled=False):
                f, phys, sub, tok = (None if t is None else t.float() for t in (f, phys, sub, tok))
                return self.forward_features(f, lengths, phys, sub, tok)
        return self.forward_features(f, lengths, phys, sub, tok)
