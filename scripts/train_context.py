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

from timu.data import DATA_DIR, PLATFORMS, REPO, WIN, iter_trajs, load_index, load_windows
from timu.integration import N_PHYS, StrapdownTrack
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
    p.add_argument(
        "--drift",
        type=float,
        default=0.0,
        help="weight of the integrated-error loss mean_t |sum_{k<=t}(v_hat-v)|/sqrt(t) (targets ATE20)",
    )
    p.add_argument(
        "--phys", action="store_true", help="add strap-down features (timu.integration.chunk_features)"
    )
    p.add_argument(
        "--dense", type=float, default=0.0, help="weight of a 10-sub-step dense velocity loss (0 = off)"
    )
    p.add_argument(
        "--traj-uniform", action="store_true", help="sample trajectories uniformly within a platform"
    )
    p.add_argument("--hidden", type=int, default=128, help="GRU hidden size (per direction)")
    p.add_argument(
        "--train-on-val",
        action="store_true",
        help="also train on val (final-submission model): val is no longer held out, the last epoch is kept",
    )
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


N_SUB = 10  # dense sub-steps per window (20 samples = 0.1 s each)


def load_train_trajs(phys=False, splits=("train",)):
    trajs = []
    for _, platform, rows, z in (t for split in splits for t in iter_trajs(split)):
        trajs.append(
            {
                "imu": z["imu"].astype(np.float32),  # raw SI units; normalised per batch
                "vb": z["vel_body"].astype(np.float32),
                "p": PLATFORMS.index(platform),
                "n": len(rows),
                "track": StrapdownTrack(z["imu"]) if phys else None,  # gyro integrated once per trajectory
            }
        )
    return trajs


def sample_batch(trajs, by_platform, rng, B, L, shift, mean, std, phys=False):
    xs, ys, yds, fs, ps, lens = [], [], [], [], [], []
    for _ in range(B):
        ids, prob = by_platform[rng.integers(4)]
        t = trajs[ids[rng.choice(len(ids), p=prob)]]
        off = int(rng.integers(WIN)) if shift else 0
        n = (len(t["imu"]) - off) // WIN
        m = min(L, n)
        s = int(rng.integers(n - m + 1))
        a = off + s * WIN
        raw = t["imu"][a : a + m * WIN]
        xs.append(raw.reshape(m, WIN, 6))
        vb = t["vb"][a : a + m * WIN]
        ys.append(vb.reshape(m, WIN, 3).mean(1))
        yds.append(vb.reshape(m, N_SUB, WIN // N_SUB, 3).mean(2))
        if phys:
            fs.append(t["track"].features(a, m))
        ps.append(t["p"])
        lens.append(m)
    x = np.zeros((B, L, WIN, 6), np.float32)
    y = np.zeros((B, L, 3), np.float32)
    yd = np.zeros((B, L, N_SUB, 3), np.float32)
    f = np.zeros((B, L, N_PHYS), np.float32)
    for i, (xi, yi, ydi) in enumerate(zip(xs, ys, yds, strict=True)):
        k = len(xi)
        x[i, :k], y[i, :k], yd[i, :k] = (xi - mean) / std, yi, ydi
        if phys:
            f[i, :k] = fs[i]
    x = torch.from_numpy(x).transpose(2, 3)  # (B, L, 6, 200)
    return (
        x,
        torch.from_numpy(y),
        torch.from_numpy(yd),
        torch.from_numpy(f) if phys else None,
        torch.tensor(ps),
        torch.tensor(lens),
    )


@torch.no_grad()
def predict_traj(model, xw, L, raw=None, track=None):
    """xw: (n, 6, 200) normalised windows of one trajectory -> (n, 3) velocities.

    raw: (n, 200, 6) the same windows in SI units, needed when the model uses strap-down features.
    """
    model.eval()
    n = len(xw)
    dev = next(model.parameters()).device
    f = torch.cat([model.encoder(xw[i : i + 2048].to(dev)) for i in range(0, n, 2048)])  # (n, d)

    if model.n_phys and track is None:
        track = StrapdownTrack(raw.reshape(-1, 6))
    elif not model.n_phys:
        track = None

    def phys(s, m):
        if track is None:
            return None
        return torch.from_numpy(track.features(s * WIN, m)).to(dev)

    if n <= L:
        ph = phys(0, n)
        return model.forward_features(f[None], phys=None if ph is None else ph[None])[0][0].cpu().numpy()
    stride = max(1, L // 4)
    starts = sorted(set(list(range(0, n - L + 1, stride)) + [n - L]))
    ph = torch.stack([phys(s, L) for s in starts]) if model.n_phys else None
    v = model.forward_features(torch.stack([f[s : s + L] for s in starts]), phys=ph)[0]
    w = (np.hanning(L + 2)[1:-1] + 0.1).astype(np.float32)
    acc, wsum = np.zeros((n, 3), np.float32), np.zeros((n, 1), np.float32)
    for s, vs in zip(starts, v.cpu().numpy(), strict=True):
        acc[s : s + L] += vs * w[:, None]
        wsum[s : s + L] += w[:, None]
    return acc / wsum


def predict_split(model, Xt, idx, L, Xraw=None, tracks=None):
    """tracks: optional {traj_id: StrapdownTrack} cache (see build_tracks), reused across epochs."""
    out = np.zeros((len(idx), 3), np.float32)
    for tid, pos in idx.groupby("traj_id", sort=False).indices.items():  # idx is sorted by (traj_id, win_idx)
        raw = None if Xraw is None else Xraw[pos]
        out[pos] = predict_traj(model, Xt[pos], L, raw, None if tracks is None else tracks[tid])
    return pd.DataFrame(
        {"window_id": idx["window_id"].to_numpy(), "vx": out[:, 0], "vy": out[:, 1], "vz": out[:, 2]}
    )


def build_tracks(idx, Xraw):
    """{traj_id: StrapdownTrack} over each trajectory's full windows (raw, SI units)."""
    return {
        tid: StrapdownTrack(Xraw[pos].reshape(-1, 6))
        for tid, pos in idx.groupby("traj_id", sort=False).indices.items()
    }


def main():
    a = parse()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(a.threads)
    out = REPO / "experiments" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    model = ContextModel(hidden=a.hidden, n_phys=N_PHYS if a.phys else 0, n_sub=N_SUB if a.dense else 0)
    if a.init:
        init = REPO / a.init
        norm = np.load(init / "norm.npz")
        mean, std = norm["mean"], norm["std"]
        sd = torch.load(init / "best.pt", map_location="cpu")
        model.encoder.load_state_dict(
            {k[len("encoder.") :]: v for k, v in sd.items() if k.startswith("encoder.")}
        )
    else:
        Xtr, _ = load_windows("train")
        mean, std = Xtr.mean((0, 1), keepdims=True), Xtr.std((0, 1), keepdims=True)
        del Xtr
    np.savez(out / "norm.npz", mean=mean, std=std)

    trajs = load_train_trajs(phys=a.phys, splits=("train", "val") if a.train_on_val else ("train",))
    by_platform = []
    for p in range(4):
        ids = [i for i, t in enumerate(trajs) if t["p"] == p]
        n = np.ones(len(ids)) if a.traj_uniform else np.array([trajs[i]["n"] for i in ids], float)
        by_platform.append((ids, n / n.sum()))
    n_train_windows = sum(t["n"] for t in trajs)
    steps = n_train_windows // (a.chunks * a.L)

    def norm_windows(split):
        X, idx = load_windows(split)
        Xn = torch.from_numpy(((X - mean) / std).astype(np.float32).transpose(0, 2, 1).copy())
        return Xn, idx, X

    Xva, iva, Rva = norm_windows("val")
    tva = build_tracks(iva, Rva) if a.phys else None
    sol = load_solution("val")

    dev = torch.device(a.device)
    model.to(dev)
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
            x, y, yd, ph, p, lens = sample_batch(
                trajs, by_platform, rng, a.chunks, a.L, a.shift, mean[0], std[0], phys=a.phys
            )
            x, y, yd, p = x.to(dev), y.to(dev), yd.to(dev), p.to(dev)
            ph = None if ph is None else ph.to(dev)
            v, logits, dense = model(x, lens, ph)
            mask = torch.arange(a.L, device=dev)[None, :] < lens.to(dev)[:, None]
            err = torch.sqrt(((v - y) ** 2).sum(-1) + 1e-6)
            loss_v = err[mask].mean()
            loss = loss_v
            if a.aux:
                loss = loss + a.aux * F.cross_entropy(logits[mask], p[:, None].expand(-1, a.L)[mask])
            if a.dense:
                err_d = torch.sqrt(((dense - yd) ** 2).sum(-1) + 1e-6)  # (B, L, N_SUB)
                loss = loss + a.dense * err_d[mask].mean()
            if a.drift:
                # body-frame displacement error accumulated over the chunk; /sqrt(t) keeps late steps from dominating
                cum = torch.cumsum((v - y) * mask[..., None], dim=1)
                t = torch.arange(1, a.L + 1, dtype=v.dtype, device=dev)
                drift = torch.sqrt((cum**2).sum(-1) + 1e-6) / torch.sqrt(t)[None, :]
                loss = loss + a.drift * drift[mask].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss_v.item()
        d = score_detailed(predict_split(model, Xva, iva, a.L, Rva, tva), sol)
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
        if a.train_on_val or d["score"] < best[0]:  # trained on val: its score can't select, keep the last
            best = (d["score"], ep)
            torch.save(model.state_dict(), out / "best.pt")

    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    vpred = predict_split(model, Xva, iva, a.L, Rva, tva)
    vpred.to_csv(out / "val_pred.csv", index=False)
    d = score_detailed(vpred, sol)
    held = "VAL WAS TRAINED ON (not held out), last epoch kept" if a.train_on_val else f"best epoch {best[1]}"
    report = f"{a.name}: {held} of {a.epochs}, {n_params:,} params\n{format_report(d)}\n"
    (out / "report.txt").write_text(report)
    print(report)

    Xte, ite, Rte = norm_windows("test")
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    tsub = (
        predict_split(model, Xte, ite, a.L, Rte).set_index("window_id").loc[sample["window_id"]].reset_index()
    )
    assert len(tsub) == len(load_index("test")) and np.isfinite(tsub[["vx", "vy", "vz"]].to_numpy()).all()
    tsub.to_csv(out / "test_submission.csv", index=False, float_format="%.5f")
    print(f"wrote {out / 'test_submission.csv'}")


if __name__ == "__main__":
    main()
