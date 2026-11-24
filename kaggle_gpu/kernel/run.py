"""Kaggle GPU runner: unpack our code, run a queue of train_context.py runs, keep only experiments/ as output.

Edit RUNS, then from the repo:  kaggle_gpu/build_code_dataset.sh version && kaggle kernels push -p kaggle_gpu/kernel
Fetch results:                  kaggle kernels output matjkopeck/tartan-imu-gpu-runs -p build/gpu-out
"""

import glob
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

RUNS = [  # 2026-11-24: dense + shift at 100 epochs, then + trajectory-uniform sampling, then + physics features
    ["--name", "gpu_dense_e100", "--shift", "--dense", "0.5", "--epochs", "100"],
    ["--name", "gpu_dense_tu_e100", "--shift", "--dense", "0.5", "--traj-uniform", "--epochs", "100"],
    ["--name", "gpu_dense_phys_e100", "--shift", "--dense", "0.5", "--phys", "--epochs", "100"],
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


def device() -> str:
    try:
        import torch

        m = torch.nn.Conv1d(6, 8, 5).cuda()
        m(torch.randn(2, 6, 50, device="cuda")).sum().item()
        print("GPU:", torch.cuda.get_device_name(0), "torch", torch.__version__, flush=True)
        return "cuda"
    except Exception as e:  # noqa: BLE001 - any CUDA failure (e.g. unsupported GPU) means CPU fallback
        print("CUDA unusable, falling back to CPU:", repr(e)[:300], flush=True)
        return "cpu"


def main():
    shutil.copytree(find_code(), WS, dirs_exist_ok=True)
    comp = next(
        d
        for d in glob.glob("/kaggle/input/*") + glob.glob("/kaggle/input/*/*")
        if os.path.isdir(f"{d}/index")
    )
    env = dict(os.environ, TIMU_DATA=comp, PYTHONPATH=str(WS / "src"))
    dev = device()
    for r in RUNS:
        name = r[1]
        out = WS / "experiments" / name
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "scripts/train_context.py",
            "--init",
            "experiments/window_cnn_aux",
            "--threads",
            "4",
            "--device",
            dev,
            *r,
        ]
        with open(out / "stdout.txt", "w") as fh:
            rc = subprocess.run(
                cmd, check=False, cwd=WS, env=env, stdout=fh, stderr=subprocess.STDOUT
            ).returncode
        print(f"== {name} exit {rc}", flush=True)
        print((out / "stdout.txt").read_text()[-1200:], flush=True)
    shutil.rmtree(WS / "data", ignore_errors=True)  # window caches: large and regenerable
    shutil.rmtree(WS / "src", ignore_errors=True)
    shutil.rmtree(WS / "scripts", ignore_errors=True)


if __name__ == "__main__":
    main()
