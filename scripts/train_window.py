"""Baseline 1: per-window 1-D CNN (one 1-second window in, body-frame velocity out).

Trains on train, selects the epoch by the official scorer on val, writes to experiments/<name>/:
config.json, log.csv (per epoch), best.pt, val_pred.csv, test_submission.csv, report.txt.

    uv run python scripts/train_window.py --name window_cnn
    uv run python scripts/train_window.py --name window_cnn_aux --aux 0.1   # + platform head
    uv run python scripts/train_window.py --name dil_win_aux --aux 0.1 --arch dilated --device cuda
    uv run python scripts/train_window.py --name ssl_dil_win --aux 0.1 --arch dilated --init experiments/ssl_dil
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from timu.data import DATA_DIR, PLATFORMS, REPO, holdout_ids, load_index, load_windows
from timu.metric import format_report, load_solution, score_detailed
from timu.models import WindowModel


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--aux", type=float, default=0.0, help="weight of the platform-classification loss")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arch", choices=("base", "dilated"), default="base", help="encoder layout (timu.models)")
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--init",
        default=None,
        help="start the encoder from this run's weights (e.g. a pretrain_ssl.py run of the same --arch); 'none' = off",
    )
    p.add_argument(
        "--workers", type=int, default=0, help="unused; accepted because the Modal launcher passes it"
    )
    p.add_argument(
        "--exclude",
        default=None,
        help="train recordings kept out of training: a timu.data.HOLDOUTS name or ids",
    )
    return p.parse_args()


def to_tensor(X, mean, std):
    return torch.from_numpy(((X - mean) / std).transpose(0, 2, 1).copy())  # (N, 6, 200)


@torch.no_grad()
def predict(model, X, bs=4096):
    model.eval()
    dev = next(model.parameters()).device
    return torch.cat([model(X[i : i + bs].to(dev))[0].cpu() for i in range(0, len(X), bs)]).numpy()


def as_sub(idx, v):
    return pd.DataFrame(
        {"window_id": idx["window_id"].to_numpy(), "vx": v[:, 0], "vy": v[:, 1], "vz": v[:, 2]}
    )


def main():
    a = parse()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(a.threads)
    out = REPO / "experiments" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    Xtr, itr = load_windows("train")
    keep = ~itr["traj_id"].isin(holdout_ids(a.exclude)).to_numpy()
    Xtr, itr = (
        Xtr[keep],
        itr[keep].reset_index(drop=True),
    )  # held-out recordings: no training, no normalisation
    Xva, iva = load_windows("val")
    Xte, ite = load_windows("test")
    mean = Xtr.mean((0, 1), keepdims=True)  # one global per-channel normalisation, no platform info
    std = Xtr.std((0, 1), keepdims=True)
    np.savez(out / "norm.npz", mean=mean, std=std)
    Xtr_t, Xva_t, Xte_t = (to_tensor(X, mean, std) for X in (Xtr, Xva, Xte))
    ytr = torch.from_numpy(itr[["vx", "vy", "vz"]].to_numpy(np.float32))
    ptr = torch.from_numpy(itr["platform"].map({p: i for i, p in enumerate(PLATFORMS)}).to_numpy())

    # platform-balanced sampling: each platform 25 % of draws, windows uniform within a platform
    counts = itr["platform"].value_counts()
    w = torch.from_numpy((1.0 / itr["platform"].map(counts)).to_numpy())
    steps = len(itr) // a.batch

    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    model = WindowModel(arch=a.arch)
    if a.init and a.init != "none":
        init = REPO / a.init
        cfg = init / "config.json"  # older inits have none and use the base layout
        init_arch = json.loads(cfg.read_text()).get("arch", "base") if cfg.exists() else "base"
        if init_arch != a.arch:
            raise SystemExit(f"--init {a.init} has encoder layout {init_arch!r}, --arch is {a.arch!r}")
        sd = torch.load(init / "best.pt", map_location="cpu")
        model.encoder.load_state_dict(
            {k[len("encoder.") :]: v for k, v in sd.items() if k.startswith("encoder.")}
        )
        print(f"encoder initialised from {a.init}", flush=True)
    model.to(dev)
    Xtr_t, ytr, ptr = Xtr_t.to(dev), ytr.to(dev), ptr.to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps, pct_start=0.1)
    sol = load_solution("val")
    print(
        f"{a.name}: {n_params:,} params, {steps} steps/epoch, train {len(itr)} ({(~keep).sum()} held out) val {len(iva)}",
        flush=True,
    )

    log, best = [], (np.inf, None)
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        draw = torch.multinomial(w, steps * a.batch, replacement=True).view(steps, a.batch).to(dev)
        tot = tot_v = 0.0
        for b in draw:
            v, logits = model(Xtr_t[b])
            loss_v = torch.sqrt(((v - ytr[b]) ** 2).sum(1) + 1e-6).mean()  # = per-window AVE
            loss = loss_v + (a.aux * F.cross_entropy(logits, ptr[b]) if a.aux else 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            tot_v += loss_v.item()
        d = score_detailed(as_sub(iva, predict(model, Xva_t)), sol)
        row = {
            "epoch": ep,
            "train_loss": tot / steps,
            "train_ave": tot_v / steps,
            "val_score": d["score"],
            "val_AVE": d["AVE"],
            "val_ATE20": d["ATE20"],
            "sec": time.time() - t0,
            **{f"AVE_{p}": d["per_platform"].loc[p, "AVE"] for p in PLATFORMS},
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

    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    vpred = as_sub(iva, predict(model, Xva_t))
    vpred.to_csv(out / "val_pred.csv", index=False)
    d = score_detailed(vpred, sol)
    report = f"{a.name}: best epoch {best[1]} of {a.epochs}, {n_params:,} params\n{format_report(d)}\n"
    (out / "report.txt").write_text(report)
    print(report)

    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    tsub = as_sub(ite, predict(model, Xte_t)).set_index("window_id").loc[sample["window_id"]].reset_index()
    assert len(tsub) == len(load_index("test")) and np.isfinite(tsub[["vx", "vy", "vz"]].to_numpy()).all()
    tsub.to_csv(out / "test_submission.csv", index=False, float_format="%.5f")
    print(f"wrote {out / 'test_submission.csv'}")


if __name__ == "__main__":
    main()
