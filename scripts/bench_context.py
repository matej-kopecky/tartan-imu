"""Benchmark one train_context.py configuration on the current GPU: where does the time go, and what helps?

Same arguments as train_context.py, plus --steps. Measures
  1. batch production by the DataLoader workers alone (no GPU),
  2. GPU time per training step on pre-loaded batches, for precision/autotune variants
     (fp32, + cuDNN autotune, + TF32, + bf16 autocast, + fp16 autocast with loss scaling),
  3. the real pipeline (workers + GPU) with the fastest variant,
  4. one val prediction pass (fp32 and with the fastest autocast), and
  5. the top CUDA kernels (torch.profiler) for the fastest variant.

    uv run python scripts/bench_context.py --name bench --init experiments/window_cnn_aux <recipe flags> --steps 60
    modal run modal_gpu/timu_modal.py --script bench_context.py --runs "bench:<recipe flags> --steps 60"
"""

import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_context as tc

from timu.data import PLATFORMS, load_windows


def gpu_ms_per_step(model, opt, batches, a, dev, amp, scaler, n):
    for b in batches[:3]:  # warm-up (and cuDNN autotuning)
        tc.train_step(model, opt, b, a, dev, amp, scaler)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(n):
        tc.train_step(model, opt, batches[i % len(batches)], a, dev, amp, scaler)
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / n


def main():
    argv = sys.argv[1:]
    n = 60
    if "--steps" in argv:
        i = argv.index("--steps")
        n = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2 :]
    a = tc.parse(argv)
    dev = torch.device(a.device)
    feat = tc.Feat(a)
    model0, mean, std = tc.init_model(a, feat)
    warp_platforms = tuple(a.warp_platforms.split(",")) if a.warp_p > 0 else ()
    trajs = tc.load_train_trajs(feat, ("train",), warp_platforms)
    warp = (a.warp_p, a.warp_min, a.warp_max) if a.warp_p > 0 else None
    mirror = (
        (a.mirror_p, tuple(PLATFORMS.index(q) for q in a.mirror_platforms.split(",")))
        if a.mirror_p > 0
        else None
    )
    by_platform = []
    for p in range(4):
        ids = [i for i, t in enumerate(trajs) if t["p"] == p]
        by_platform.append((ids, np.ones(len(ids)) / len(ids)))
    steps_epoch = sum(t["n"] for t in trajs) // (a.chunks * a.L)
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    print(
        f"\n=== bench {a.name} on {gpu}: {steps_epoch} steps/epoch of {a.chunks}x{a.L}, workers {a.workers}, "
        f"cpus {len(__import__('os').sched_getaffinity(0))}",
        flush=True,
    )

    # 1. batch production by the workers alone
    stream = tc.BatchStream(trajs, by_platform, a, mean, std, feat, warp, mirror)
    it = tc.batch_loader(stream, a.workers, pin=dev.type == "cuda")
    for _ in range(10):
        next(it)
    t0 = time.perf_counter()
    for _ in range(100):
        next(it)
    loader_ms = 10 * (time.perf_counter() - t0)
    print(f"[1] workers produce a batch every {loader_ms:.1f} ms", flush=True)

    # 2. GPU time per step on pre-loaded batches
    batches = [next(it) for _ in range(20)]
    variants = [
        ("fp32", "off", False, False),
        ("fp32 + cuDNN autotune", "off", False, True),
        ("TF32 + autotune", "off", True, True),
        ("bf16 + TF32 + autotune", "bf16", True, True),
        ("fp16 + TF32 + autotune", "fp16", True, True),
    ]
    res = {}
    for name, amp, tf32, bench in variants:
        a.amp, a.tf32, a.cudnn_benchmark = amp, tf32, bench
        amp_dtype, scaler = tc.setup_backends(a)
        model = copy.deepcopy(model0).to(dev).train()
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        try:
            res[name] = gpu_ms_per_step(model, opt, batches, a, dev, amp_dtype, scaler, n)
            print(
                f"[2] {name:24s} {res[name]:6.1f} ms/step -> {res[name] * steps_epoch / 1000:5.2f} s/epoch",
                flush=True,
            )
        except Exception as e:  # noqa: BLE001 - report and continue with the other variants
            print(f"[2] {name:24s} FAILED: {repr(e)[:200]}", flush=True)
    best = min(res, key=res.get)
    a.amp, a.tf32, a.cudnn_benchmark = next((amp, tf32, b) for nm, amp, tf32, b in variants if nm == best)
    amp_dtype, scaler = tc.setup_backends(a)

    # 3. real pipeline with the fastest variant
    model = copy.deepcopy(model0).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    for _ in range(5):
        tc.train_step(model, opt, next(it), a, dev, amp_dtype, scaler)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        tc.train_step(model, opt, next(it), a, dev, amp_dtype, scaler)
    torch.cuda.synchronize()
    e2e = 1000 * (time.perf_counter() - t0) / n
    print(
        f"[3] real pipeline with '{best}': {e2e:.1f} ms/step -> {e2e * steps_epoch / 1000:.2f} s/epoch "
        f"(GPU alone {res[best]:.1f}, workers {loader_ms:.1f})",
        flush=True,
    )

    # 4. val prediction pass
    Xva, iva = load_windows("val")
    cva = tc.prep_split(iva, Xva, feat)
    Li = a.infer_L or a.L
    for label, dtype in (("fp32", None), (best, amp_dtype)):
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            tc.predict_split(model, iva, cva, Li, mean, std)  # warm-up
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            tc.predict_split(model, iva, cva, Li, mean, std)
            torch.cuda.synchronize()
        print(f"[4] val prediction ({label}): {time.perf_counter() - t0:.2f} s", flush=True)

    # 4b. bigger batches: GPU time per window-second (TF32 + autotune), 16 vs 32 chunks
    for chunks in (16, 32):
        a.chunks = chunks
        bb = [
            tc.sample_batch(
                trajs, by_platform, np.random.default_rng(i), chunks, a.L, a.shift, mean, std, feat, warp
            )
            for i in range(8)
        ]
        m2 = copy.deepcopy(model0).to(dev).train()
        o2 = torch.optim.AdamW(m2.parameters(), lr=a.lr, weight_decay=a.wd)
        ms = gpu_ms_per_step(m2, o2, bb, a, dev, amp_dtype, scaler, n)
        print(
            f"[4b] {chunks} chunks x {a.L}: {ms:.1f} ms/step = {1000 * ms / (chunks * a.L):.1f} us per window",
            flush=True,
        )

    # 5. top CUDA kernels
    from torch.profiler import ProfilerActivity, profile

    model.train()  # the val pass above left it in eval mode

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i in range(10):
            tc.train_step(model, opt, batches[i], a, dev, amp_dtype, scaler)
        torch.cuda.synchronize()
    print(
        "[5] top kernels, fastest variant:\n"
        + prof.key_averages().table(sort_by="cuda_time_total", row_limit=15),
        flush=True,
    )


if __name__ == "__main__":
    main()
