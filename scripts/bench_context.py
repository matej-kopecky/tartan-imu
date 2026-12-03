"""Benchmark one train_context.py configuration on the current GPU: where does the time go, and what helps?

Same arguments as train_context.py, plus --steps. Measures
  1. batch production by the DataLoader workers alone (no GPU) and how many batches need GRU packing,
  2. GPU time per training step on pre-loaded batches (TF32; batches reversed = the old unsorted packing
     path; bf16 autocast), and 2b. the host<->device synchronisations left in a training step,
  2c. the launch floor (step time at a 2-chunk batch ~ the CPU cost of launching one step),
  3. the real pipeline (workers + GPU), TF32 and bf16 alternated,
  4. one periodic evaluation (val prediction + scoring), and
  5. the top CUDA kernels (torch.profiler).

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

    packed = [b for b in (next(it) for _ in range(200)) if int(b[5].min()) < a.L]
    print(
        f"[1] {len(packed) / 2:.0f} % of batches hold a chunk shorter than {a.L} s (packed GRU path)",
        flush=True,
    )

    # 2. GPU time per step on pre-loaded batches (sorted = as the sampler delivers them; reversed = the old
    #    unsorted packing path with its index permutations)
    batches = [next(it) for _ in range(20)]
    rev = [tuple(t if t is None else t.flip(0).pin_memory() for t in b) for b in batches]
    variants = [
        ("TF32 + autotune", "off", batches, "all"),
        ("TF32, batches reversed", "off", rev, "all"),
        ("bf16 everywhere", "bf16", batches, "all"),
        ("bf16 CNN encoder only", "bf16", batches, "encoder"),
        ("bf16 except the GRU", "bf16", batches, "no-gru"),
    ]
    res = {}
    for name, amp, bb, scope in variants:
        a.amp, a.tf32, a.cudnn_benchmark = amp, True, True
        amp_dtype, scaler = tc.setup_backends(a)
        model = copy.deepcopy(model0).to(dev).train()
        model.amp_scope = scope
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, fused=True)
        res[name] = gpu_ms_per_step(model, opt, bb, a, dev, amp_dtype, scaler, n)
        print(
            f"[2] {name:24s} {res[name]:6.1f} ms/step -> {res[name] * steps_epoch / 1000:5.2f} s/epoch",
            flush=True,
        )
    a.amp = "off"
    amp_dtype, scaler = tc.setup_backends(a)

    # 2b. host<->device synchronisations left in a training step (torch sync debug mode)
    import collections
    import warnings

    model = copy.deepcopy(model0).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, fused=True)
    tc.train_step(model, opt, batches[0], a, dev, amp_dtype, scaler)
    torch.cuda.synchronize()
    syncs = collections.Counter()
    for b in [batches[0], *(packed[:1] or [])]:
        torch.cuda.set_sync_debug_mode("warn")
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            tc.train_step(model, opt, b, a, dev, amp_dtype, scaler)
        torch.cuda.set_sync_debug_mode(0)
        torch.cuda.synchronize()
        syncs.update(f"{Path(w.filename).name}:{w.lineno}" for w in ws if "synchroniz" in str(w.message))
    print(f"[2b] syncs in one full + one packed training step: {dict(syncs) or 'none'}", flush=True)

    # 2c. launch floor: a 2-chunk batch leaves the GPU almost idle, so its step time ~ the CPU cost of
    #     launching one step (forward, backward, optimiser)
    tiny = [
        tc.sample_batch(trajs, by_platform, np.random.default_rng(i), 2, a.L, a.shift, mean, std, feat, warp)
        for i in range(8)
    ]
    for amp in ("off", "bf16"):
        a.amp = amp
        amp_dtype, scaler = tc.setup_backends(a)
        m2 = copy.deepcopy(model0).to(dev).train()
        o2 = torch.optim.AdamW(m2.parameters(), lr=a.lr, weight_decay=a.wd, fused=True)
        ms = gpu_ms_per_step(m2, o2, tiny, a, dev, amp_dtype, scaler, n)
        print(
            f"[2c] launch floor ({'TF32' if amp == 'off' else amp}, 2 chunks): {ms:.1f} ms/step", flush=True
        )

    # 3. real pipeline (workers + GPU), precision variants alternated so host drift cannot bias the comparison
    model.amp_scope = "all"
    for amp, scope in [("off", "all"), ("bf16", "encoder"), ("bf16", "no-gru"), ("bf16", "all")] * 2:
        a.amp = amp
        model.amp_scope = scope
        amp_dtype, scaler = tc.setup_backends(a)
        for _ in range(5):
            tc.train_step(model, opt, next(it), a, dev, amp_dtype, scaler)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            tc.train_step(model, opt, next(it), a, dev, amp_dtype, scaler)
        torch.cuda.synchronize()
        e2e = 1000 * (time.perf_counter() - t0) / n
        print(
            f"[3] real pipeline, {'TF32' if amp == 'off' else f'{amp} ({scope})'}: {e2e:.1f} ms/step -> "
            f"{e2e * steps_epoch / 1000:.2f} s/epoch (workers alone {loader_ms:.1f} ms/batch)",
            flush=True,
        )
    a.amp = "off"
    model.amp_scope = "all"
    amp_dtype, scaler = tc.setup_backends(a)

    # 4. one periodic evaluation: val prediction + scoring
    from timu.metric import load_solution, score_detailed

    sol = load_solution("val")
    Xva, iva = load_windows("val")
    cva = tc.prep_split(iva, Xva, feat)
    Li = a.infer_L or a.L
    tc.predict_split(model, iva, cva, Li, mean, std)  # warm-up (cuDNN autotune for the val shapes)
    for _ in range(2):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        vp = tc.predict_split(model, iva, cva, Li, mean, std)
        t1 = time.perf_counter()
        score_detailed(vp, sol, check=False)
        t2 = time.perf_counter()
        score_detailed(vp, sol)
        t3 = time.perf_counter()
        print(
            f"[4] val prediction {t1 - t0:.2f} s, scoring {t2 - t1:.2f} s (with the official cross-check {t3 - t2:.2f} s)",
            flush=True,
        )

    # 5. top CUDA kernels
    from torch.profiler import ProfilerActivity, profile

    model.train()  # the val pass above left it in eval mode

    torch.set_num_threads(4)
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
