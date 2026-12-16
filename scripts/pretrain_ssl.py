"""Masked-IMU self-supervised pre-training of the window encoder (no labels).

Each 1-s window (raw 6 channels, normalised with the train-set per-channel mean/std, the same normalisation the
window and context trainers use) gets contiguous spans hidden across all six axes (about --mask-ratio of the
samples, spans of --span-min..--span-max samples). The encoder reads the masked window and a small decoder
(1x1 conv, linear upsample to 200 samples, two convs) reconstructs it; the loss is Huber on the hidden samples
only. The encoder then initialises a window or context model (--init experiments/<name>): best.pt holds the
weights under "encoder." / "decoder.", norm.npz the normalisation, config.json the layout ("arch").

Uses train IMU only, so validation stays held out; --with-val adds val IMU (for the final train+val model).

    uv run python scripts/pretrain_ssl.py --name ssl_dil --arch dilated --device cuda
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from timu.data import REPO, holdout_ids, load_windows
from timu.models import WindowEncoder


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--arch", choices=("base", "dilated"), default="dilated")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument(
        "--mask-ratio", type=float, default=0.35, help="target fraction of hidden samples per window"
    )
    p.add_argument("--span-min", type=int, default=10)
    p.add_argument("--span-max", type=int, default=30)
    p.add_argument(
        "--with-val", action="store_true", help="also pre-train on val IMU (final train+val model)"
    )
    p.add_argument(
        "--exclude", default=None, help="train recordings left out (timu.data.HOLDOUTS name or ids)"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--init", default=None, help="unused; accepted because the Modal launcher passes it")
    p.add_argument(
        "--workers", type=int, default=0, help="unused; accepted because the Modal launcher passes it"
    )
    return p.parse_args()


class Decoder(nn.Module):
    def __init__(self, c_in: int, t_out: int = 200, out_ch: int = 6, width: int = 64):
        super().__init__()
        self.t_out = t_out
        self.inp = nn.Sequential(nn.Conv1d(c_in, 2 * width, 1), nn.SiLU())
        self.out = nn.Sequential(
            nn.Conv1d(2 * width, width, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(width, out_ch, 5, padding=2),
        )

    def forward(self, h):  # (B, C, T') -> (B, out_ch, t_out)
        h = F.interpolate(self.inp(h), size=self.t_out, mode="linear", align_corners=False)
        return self.out(h)


def span_mask(n: int, t: int, ratio: float, lo: int, hi: int, gen: torch.Generator, device) -> torch.Tensor:
    """(n, t) bool, True = hidden: random spans of lo..hi samples until about `ratio` of the window is covered."""
    n_spans = max(1, int(np.ceil(ratio * t / ((lo + hi) / 2) * 1.15)))  # +15 % for overlapping spans
    length = torch.randint(lo, hi + 1, (n, n_spans, 1), generator=gen, device=device)
    start = (torch.rand((n, n_spans, 1), generator=gen, device=device) * (t - length + 1)).long()
    pos = torch.arange(t, device=device)[None, None, :]
    return ((pos >= start) & (pos < start + length)).any(1)


def masked_loss(enc, dec, x, mask):
    xm = x.masked_fill(mask[:, None, :], 0.0)  # hidden samples at the normalised mean
    rec = dec(enc.feature_map(xm))
    err = F.smooth_l1_loss(rec, x, reduction="none", beta=1.0).mean(1)  # (B, T), averaged over channels
    return (err * mask).sum() / mask.sum().clamp(min=1)


def main():
    a = parse()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    out = REPO / "experiments" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    Xtr, itr = load_windows("train")
    keep = ~itr["traj_id"].isin(holdout_ids(a.exclude)).to_numpy()
    Xtr = Xtr[keep]
    mean = Xtr.mean((0, 1), keepdims=True)  # train-only normalisation, as in train_window.py
    std = Xtr.std((0, 1), keepdims=True)
    np.savez(out / "norm.npz", mean=mean, std=std)
    Xva, _ = load_windows("val")
    X = np.concatenate([Xtr, Xva]) if a.with_val else Xtr

    def to_dev(arr):
        return torch.from_numpy(((arr - mean) / std).transpose(0, 2, 1).astype(np.float32).copy()).to(dev)

    X_t, Xva_t = to_dev(X), to_dev(Xva[:: max(1, len(Xva) // 8192)])  # monitor on a fixed val subset

    enc = WindowEncoder(in_ch=6, arch=a.arch).to(dev)
    dec = Decoder(enc.c_last).to(dev)
    params = [*enc.parameters(), *dec.parameters()]
    steps = len(X_t) // a.batch
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=a.epochs * steps, pct_start=0.05
    )
    n_enc = sum(p.numel() for p in enc.parameters())
    print(
        f"{a.name}: encoder {a.arch} {n_enc:,} params, {len(X_t)} windows, {steps} steps/epoch, "
        f"{a.epochs * steps} updates",
        flush=True,
    )

    gen = torch.Generator(device=dev).manual_seed(a.seed)
    val_gen = torch.Generator(device=dev).manual_seed(12345)
    val_mask = span_mask(len(Xva_t), 200, a.mask_ratio, a.span_min, a.span_max, val_gen, dev)
    print(f"hidden fraction {val_mask.float().mean().item():.3f}", flush=True)
    log = []
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        enc.train()
        dec.train()
        order = torch.randperm(len(X_t), generator=gen, device=dev)[: steps * a.batch].view(steps, a.batch)
        tot = torch.zeros((), device=dev)
        for b in order:
            x = X_t[b]
            loss = masked_loss(
                enc, dec, x, span_mask(len(x), 200, a.mask_ratio, a.span_min, a.span_max, gen, dev)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            tot += loss.detach()
        enc.eval()
        dec.eval()
        with torch.no_grad():
            num = den = 0.0  # mean over hidden samples, as in training, not over windows
            for i in range(0, len(Xva_t), 2048):
                m = val_mask[i : i + 2048]
                num += masked_loss(enc, dec, Xva_t[i : i + 2048], m).item() * m.sum().item()
                den += m.sum().item()
            vl = num / max(den, 1.0)
        row = {"epoch": ep, "train_loss": (tot / steps).item(), "val_loss": vl, "sec": time.time() - t0}
        log.append(row)
        pd.DataFrame(log).to_csv(out / "log.csv", index=False)
        print(
            " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
            flush=True,
        )

    sd = {f"encoder.{k}": v for k, v in enc.state_dict().items()}
    sd.update({f"decoder.{k}": v for k, v in dec.state_dict().items()})
    torch.save(sd, out / "best.pt")  # the last epoch: the checkpoint is chosen downstream, not by this loss
    report = (
        f"{a.name}: masked-IMU pre-training, encoder {a.arch} ({n_enc:,} params), {a.epochs} epochs, "
        f"{'train+val' if a.with_val else 'train'} IMU; final masked Huber train {log[-1]['train_loss']:.4f} "
        f"val {log[-1]['val_loss']:.4f} (hidden fraction {val_mask.float().mean().item():.3f})\n"
    )
    (out / "report.txt").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
