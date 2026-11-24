"""Profile one training configuration of train_context.py: where does an epoch's time go?

Takes the same arguments as train_context.py (plus --steps). Times, per training step, batch preparation
(CPU), host-to-device copy, forward, backward and optimizer step (with CUDA synchronisation so GPU time is
attributed correctly), then one val prediction pass. Prints the per-epoch projection and the top functions
by own time (cProfile) for the batch preparation and the val pass.

    uv run python scripts/profile_context.py --name prof --init experiments/window_cnn_aux --shift --dense 0.5 \\
        --phys-world --grav --L 32 --infer-L 64 --dropout 0.3 --wd 0.1 --warp-p 0.5 --steps 40
"""

import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_context as tc

from timu.data import REPO, load_windows
from timu.metric import load_solution, score_detailed


def top(prof, n=18):
    s = io.StringIO()
    pstats.Stats(prof, stream=s).sort_stats("tottime").print_stats(n)
    return "\n".join(line for line in s.getvalue().splitlines() if line.strip())[:4000]


def main():
    argv = sys.argv[1:]
    steps_n = 40
    if "--steps" in argv:
        i = argv.index("--steps")
        steps_n = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2 :]
    a = tc.parse(argv)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    feat = tc.Feat(a)
    rng = np.random.default_rng(0)

    t0 = time.perf_counter()
    model = tc.build_model(a, feat)
    norm = np.load(REPO / a.init / "norm.npz") if a.init else None
    mean, std = (norm["mean"][0], norm["std"][0]) if norm is not None else (np.zeros((1, 6)), np.ones((1, 6)))
    warp_platforms = tuple(a.warp_platforms.split(",")) if a.warp_p > 0 else ()
    trajs = tc.load_train_trajs(feat, ("train",), warp_platforms)
    warp = (a.warp_p, a.warp_min, a.warp_max) if a.warp_p > 0 else None
    by_platform = []
    for p in range(4):
        ids = [i for i, t in enumerate(trajs) if t["p"] == p]
        by_platform.append((ids, np.ones(len(ids)) / len(ids)))
    steps_epoch = sum(t["n"] for t in trajs) // (a.chunks * a.L)
    Xva, iva = load_windows("val")
    cva = tc.prep_split(iva, Xva, feat)
    sol = load_solution("val")
    t_setup = time.perf_counter() - t0
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)

    T = {k: 0.0 for k in ("batch", "h2d", "forward", "backward", "optim")}
    prof = cProfile.Profile()
    model.train()
    for step in range(steps_n + 3):  # 3 warm-up steps are not counted
        count = step >= 3
        t = time.perf_counter()
        if count:
            prof.enable()
        x, y, yd, ph, p, lens = tc.sample_batch(
            trajs, by_platform, rng, a.chunks, a.L, a.shift, mean, std, feat, warp
        )
        if count:
            prof.disable()
        t1 = time.perf_counter()
        x, y, yd, p = x.to(dev), y.to(dev), yd.to(dev), p.to(dev)
        ph = None if ph is None else ph.to(dev)
        sync()
        t2 = time.perf_counter()
        v, logits, dense = model(x, lens, ph)
        mask = torch.arange(a.L, device=dev)[None, :] < lens.to(dev)[:, None]
        loss = torch.sqrt(((v - y) ** 2).sum(-1) + 1e-6)[mask].mean()
        loss = loss + a.aux * F.cross_entropy(logits[mask], p[:, None].expand(-1, a.L)[mask])
        if a.dense:
            loss = loss + a.dense * torch.sqrt(((dense - yd) ** 2).sum(-1) + 1e-6)[mask].mean()
        sync()
        t3 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        sync()
        t4 = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sync()
        t5 = time.perf_counter()
        if count:
            for k, dt in zip(T, (t1 - t, t2 - t1, t3 - t2, t4 - t3, t5 - t4), strict=True):
                T[k] += dt

    vprof = cProfile.Profile()
    t = time.perf_counter()
    vprof.enable()
    vpred = tc.predict_split(model, iva, cva, a.infer_L or a.L, mean, std)
    vprof.disable()
    t_pred = time.perf_counter() - t
    t = time.perf_counter()
    score_detailed(vpred, sol)
    t_score = time.perf_counter() - t

    per_step = {k: v / steps_n for k, v in T.items()}
    step_total = sum(per_step.values())
    print(
        f"\n=== profile: {a.name} on {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}), "
        f"{steps_epoch} steps/epoch of {a.chunks}x{a.L}, warp={warp}"
    )
    print(f"setup (load + prep train/val, once per run): {t_setup:.1f} s")
    for k, v in per_step.items():
        print(
            f"  {k:9s} {1000 * v:7.1f} ms/step  {100 * v / step_total:5.1f} %  -> {v * steps_epoch:6.2f} s/epoch"
        )
    print(
        f"  {'step':9s} {1000 * step_total:7.1f} ms/step          -> {step_total * steps_epoch:6.2f} s/epoch"
    )
    print(f"val predict {t_pred:.2f} s + score {t_score:.2f} s per epoch")
    print(f"projected epoch: {step_total * steps_epoch + t_pred + t_score:.2f} s")
    print("\n--- batch preparation, top functions by own time ---\n" + top(prof))
    print("\n--- val prediction, top functions by own time ---\n" + top(vprof))


if __name__ == "__main__":
    main()
