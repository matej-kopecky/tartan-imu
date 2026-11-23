"""Baseline 2: window encoder + bidirectional GRU over chunks of consecutive seconds.

Training: each step draws B chunks of up to L consecutive windows from single trajectories
(platform uniform, then trajectory proportional to length, then a uniform start). With --shift,
each chunk is cut at a random sample offset 0..199 instead of the official window grid; labels are
recomputed exactly as the mean of vel_body over the shifted windows (targets are exactly that mean).
Inference: per trajectory, encode every window once, run the GRU over overlapping chunks (stride
L/4), average overlaps with a Hann weight (+ floor) so no window relies on a chunk edge.

    uv run python scripts/train_context.py --name ctx_gru --init experiments/window_cnn_aux
    uv run python scripts/train_context.py --name ctx_gru_shift --init experiments/window_cnn_aux --shift
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from timu.data import PLATFORMS, REPO, WIN, iter_trajs, load_index, load_windows
from timu.metric import format_report, load_solution, score_detailed
from timu.models import ContextModel


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument(
        "--init", default=None, help="experiment dir of a WindowModel to take the encoder + norm from"
    )
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--L", type=int, default=64, help="chunk length in windows (seconds)")
    p.add_argument("--chunks", type=int, default=16, help="chunks per batch")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--aux", type=float, default=0.1)
    p.add_argument("--shift", action="store_true", help="random sub-window phase offset augmentation")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_train_trajs(mean, std):
    trajs = []
    for _, platform, rows, z in iter_trajs("train"):
        trajs.append(
            {
                "imu": ((z["imu"] - mean[0]) / std[0]).astype(np.float32),
                "vb": z["vel_body"].astype(np.float32),
                "p": PLATFORMS.index(platform),
                "n": len(rows),
            }
        )
    return trajs


def sample_batch(trajs, by_platform, rng, B, L, shift):
    xs, ys, ps, lens = [], [], [], []
    for _ in range(B):
        ids, prob = by_platform[rng.integers(4)]
        t = trajs[ids[rng.choice(len(ids), p=prob)]]
        off = int(rng.integers(WIN)) if shift else 0
        n = (len(t["imu"]) - off) // WIN
        m = min(L, n)
        s = int(rng.integers(n - m + 1))
        a = off + s * WIN
        xs.append(t["imu"][a : a + m * WIN].reshape(m, WIN, 6))
        ys.append(t["vb"][a : a + m * WIN].reshape(m, WIN, 3).mean(1))
        ps.append(t["p"])
        lens.append(m)
    x = np.zeros((B, L, WIN, 6), np.float32)
    y = np.zeros((B, L, 3), np.float32)
    for i, (xi, yi) in enumerate(zip(xs, ys, strict=True)):
        x[i, : len(xi)], y[i, : len(yi)] = xi, yi
    x = torch.from_numpy(x).transpose(2, 3)  # (B, L, 6, 200)
    return x, torch.from_numpy(y), torch.tensor(ps), torch.tensor(lens)


@torch.no_grad()
def predict_traj(model, xw, L):
    """xw: (n, 6, 200) normalised windows of one trajectory -> (n, 3) velocities."""
    model.eval()
    n = len(xw)
    f = torch.cat([model.encoder(xw[i : i + 2048]) for i in range(0, n, 2048)])  # (n, d)
    if n <= L:
        return model.forward_features(f[None])[0][0].numpy()
    stride = max(1, L // 4)
    starts = sorted(set(list(range(0, n - L + 1, stride)) + [n - L]))
    v, _ = model.forward_features(torch.stack([f[s : s + L] for s in starts]))
    w = (np.hanning(L + 2)[1:-1] + 0.1).astype(np.float32)
    acc, wsum = np.zeros((n, 3), np.float32), np.zeros((n, 1), np.float32)
    for s, vs in zip(starts, v.numpy(), strict=True):
        acc[s : s + L] += vs * w[:, None]
        wsum[s : s + L] += w[:, None]
    return acc / wsum


def predict_split(model, Xt, idx, L):
    out = np.zeros((len(idx), 3), np.float32)
    for pos in idx.groupby("traj_id", sort=False).indices.values():
        out[pos] = predict_traj(model, Xt[pos], L)  # idx is sorted by (traj_id, win_idx)
    return pd.DataFrame(
        {"window_id": idx["window_id"].to_numpy(), "vx": out[:, 0], "vy": out[:, 1], "vz": out[:, 2]}
    )


def main():
    a = parse()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(a.threads)
    out = REPO / "experiments" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    model = ContextModel()
    if a.init:
        init = REPO / a.init
        norm = np.load(init / "norm.npz")
        mean, std = norm["mean"], norm["std"]
        sd = torch.load(init / "best.pt")
        model.encoder.load_state_dict(
            {k[len("encoder.") :]: v for k, v in sd.items() if k.startswith("encoder.")}
        )
    else:
        Xtr, _ = load_windows("train")
        mean, std = Xtr.mean((0, 1), keepdims=True), Xtr.std((0, 1), keepdims=True)
        del Xtr
    np.savez(out / "norm.npz", mean=mean, std=std)

    trajs = load_train_trajs(mean, std)
    by_platform = []
    for p in range(4):
        ids = [i for i, t in enumerate(trajs) if t["p"] == p]
        n = np.array([trajs[i]["n"] for i in ids], float)
        by_platform.append((ids, n / n.sum()))
    n_train_windows = sum(t["n"] for t in trajs)
    steps = n_train_windows // (a.chunks * a.L)

    def norm_windows(split):
        X, idx = load_windows(split)
        return torch.from_numpy(((X - mean) / std).astype(np.float32).transpose(0, 2, 1).copy()), idx

    Xva, iva = norm_windows("val")
    sol = load_solution("val")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps, pct_start=0.1)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"{a.name}: {n_params:,} params, {steps} steps/epoch of {a.chunks}x{a.L}, shift={a.shift}", flush=True
    )

    log, best = [], (np.inf, None)
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot = 0.0
        for _ in range(steps):
            x, y, p, lens = sample_batch(trajs, by_platform, rng, a.chunks, a.L, a.shift)
            v, logits = model(x, lens)
            mask = torch.arange(a.L)[None, :] < lens[:, None]
            err = torch.sqrt(((v - y) ** 2).sum(-1) + 1e-6)
            loss_v = err[mask].mean()
            loss = loss_v
            if a.aux:
                loss = loss + a.aux * F.cross_entropy(logits[mask], p[:, None].expand(-1, a.L)[mask])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss_v.item()
        d = score_detailed(predict_split(model, Xva, iva, a.L), sol)
        row = {
            "epoch": ep,
            "train_ave": tot / steps,
            "val_score": d["score"],
            "val_AVE": d["AVE"],
            "val_ATE20": d["ATE20"],
            "sec": time.time() - t0,
            **{f"AVE_{q}": d["per_platform"].loc[q, "AVE"] for q in PLATFORMS},
        }
        log.append(row)
        pd.DataFrame(log).to_csv(out / "log.csv", index=False)
        print(
            " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
            flush=True,
        )
        if d["score"] < best[0]:
            best = (d["score"], ep)
            torch.save(model.state_dict(), out / "best.pt")

    model.load_state_dict(torch.load(out / "best.pt"))
    vpred = predict_split(model, Xva, iva, a.L)
    vpred.to_csv(out / "val_pred.csv", index=False)
    d = score_detailed(vpred, sol)
    report = f"{a.name}: best epoch {best[1]} of {a.epochs}, {n_params:,} params\n{format_report(d)}\n"
    (out / "report.txt").write_text(report)
    print(report)

    Xte, ite = norm_windows("test")
    sample = pd.read_csv(REPO / "data" / "raw" / "sample_submission.csv")
    tsub = predict_split(model, Xte, ite, a.L).set_index("window_id").loc[sample["window_id"]].reset_index()
    assert len(tsub) == len(load_index("test")) and np.isfinite(tsub[["vx", "vy", "vz"]].to_numpy()).all()
    tsub.to_csv(out / "test_submission.csv", index=False, float_format="%.5f")
    print(f"wrote {out / 'test_submission.csv'}")


if __name__ == "__main__":
    main()
