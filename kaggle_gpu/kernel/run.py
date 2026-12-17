"""Kaggle GPU runner: unpack our code, run train_context.py configs one per GPU, keep only experiments/ as output.

Edit RUNS, then from the repo:  kaggle_gpu/build_code_dataset.sh version
                                kaggle kernels push -p kaggle_gpu/kernel --accelerator NvidiaTeslaT4
Fetch results:                  kaggle kernels output matjkopeck/tartan-imu-gpu-runs -p build/gpu-out

On "GPU T4 x2" the runs go in parallel, one per GPU (the second starts once the first has prepared its data, to
keep peak memory down); with one GPU they run one after another. Kaggle stops a session after 12 h.
"""

import glob
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

EPOCHS = "1200"  # a few epochs for a smoke test of a new setup
RECIPE = (
    "--shift --dense 0.5 --traj-uniform --phys-world --grav --L 32 --infer-L 64 --dropout 0.3 --wd 0.1 "
    "--warp-p 0.5 --warp-min 0.8 --warp-max 2.0 --film --tokens 4 --chunks 128 --lr 4e-3 "
    f"--enc-arch dilated --init experiments/dil_win_aux --epochs {EPOCHS} --seed 0"
).split()
RUNS = [  # 2026-12-17: the dilated model at 1200 epochs, train only (val check) and its train+val twin
    ["--name", f"dilA_e{EPOCHS}_s0", *RECIPE],
    ["--name", f"dilA_e{EPOCHS}_tv", *RECIPE, "--train-on-val"],
]

WS = Path("/kaggle/working/ws")


def find_code() -> Path:
    hits = glob.glob("/kaggle/input/**/src/timu/data.py", recursive=True)
    if not hits:
        arcs = glob.glob("/kaggle/input/**/code.tar", recursive=True)
        if not arcs:
            sys.exit(f"code not found under /kaggle/input: {glob.glob('/kaggle/input/*/*')}")
        tmp = Path("/kaggle/tmp_code")
        tmp.mkdir(exist_ok=True)
        with tarfile.open(arcs[0]) as t:
            t.extractall(tmp)
        hits = glob.glob(f"{tmp}/**/src/timu/data.py", recursive=True)
    return Path(hits[0]).parents[2]


def gpus() -> int:
    try:
        import torch

        n = torch.cuda.device_count()
        for i in range(n):
            m = torch.nn.Conv1d(6, 8, 5).to(f"cuda:{i}")
            m(torch.randn(2, 6, 50, device=f"cuda:{i}")).sum().item()
            print(f"GPU {i}:", torch.cuda.get_device_name(i), flush=True)
        print("torch", torch.__version__, "GPUs", n, "CPUs", os.cpu_count(), flush=True)
        return n
    except Exception as e:  # noqa: BLE001 - any CUDA failure (e.g. unsupported GPU) means no usable GPU
        print("CUDA unusable:", repr(e)[:300], flush=True)
        return 0


def start(
    r: list[str], env: dict, gpu: int | None, workers: int, threads: int
) -> tuple[subprocess.Popen, Path]:
    out = WS / "experiments" / r[1]
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if gpu is not None else "cpu"
    cmd = [sys.executable, "scripts/train_context.py", "--threads", str(threads), "--workers", str(workers)]
    cmd += ["--device", dev, *r]
    run_env = dict(env, CUDA_VISIBLE_DEVICES=str(gpu)) if gpu is not None else env
    fh = open(out / "stdout.txt", "w")  # noqa: SIM115 - closed when the process ends (kept by the Popen)
    print("start:", " ".join(cmd), "on GPU", gpu, flush=True)
    return subprocess.Popen(cmd, cwd=WS, env=run_env, stdout=fh, stderr=subprocess.STDOUT), out


def finish(p: subprocess.Popen, out: Path) -> None:
    rc = p.wait()
    print(f"== {out.name} exit {rc}", flush=True)
    print((out / "stdout.txt").read_text()[-1500:], flush=True)


def main():
    shutil.copytree(find_code(), WS, dirs_exist_ok=True)
    comp = next(
        d
        for d in glob.glob("/kaggle/input/*") + glob.glob("/kaggle/input/*/*")
        if os.path.isdir(f"{d}/index")
    )
    env = dict(os.environ, TIMU_DATA=comp, PYTHONPATH=str(WS / "src"))
    n = gpus()
    if n >= len(RUNS):
        procs = []
        for i, r in enumerate(RUNS):
            procs.append(start(r, env, gpu=i, workers=2, threads=1))
            if i < len(RUNS) - 1:  # let this run finish preparing its data before the next one starts
                log, t0 = procs[-1][1] / "stdout.txt", time.time()
                while " params, " not in log.read_text() and procs[-1][0].poll() is None:
                    if time.time() - t0 > 1800:
                        break
                    time.sleep(10)
        for p, out in procs:
            finish(p, out)
    else:
        for r in RUNS:
            finish(*start(r, env, gpu=0 if n else None, workers=3, threads=4))
    shutil.rmtree(WS / "data", ignore_errors=True)  # window caches: large and regenerable
    shutil.rmtree(WS / "src", ignore_errors=True)
    shutil.rmtree(WS / "scripts", ignore_errors=True)


if __name__ == "__main__":
    main()
