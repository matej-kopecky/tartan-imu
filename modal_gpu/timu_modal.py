"""TartanIMU training on Modal GPUs (personal workspace `silverhardliner`).

Paid only from Modal's $30 monthly credit: the workspace has a $0 spend limit, so a job that would exceed
the credit stops instead of charging the card. Free accounts run ~2 GPU containers at once (more queue).
Check spend with `modal billing summary`. Same setup as ~/Projects/aerorozvedka/projekt6/modal_gpu/.

Run everything from the repo root (local paths below are relative to it).

One-time, upload the competition data to the Volume:
    modal volume put timu-data data/raw raw

Run a batch (each run is `name:train_context.py args`, runs separated by `;`); --detach keeps it
running after the terminal closes:
    modal run --detach modal_gpu/timu_modal.py --runs "modal_dense_e100:--shift --dense 0.5 --epochs 100"
    modal app logs tartan-imu                          # progress
Fetch results into experiments/:
    modal volume get timu-data experiments/<run> experiments/
"""

import os

import modal

app = modal.App("tartan-imu")
vol = modal.Volume.from_name("timu-data", create_if_missing=True)
WS = "/root/ws"
IGNORE = ["**/__pycache__", "**/*.pyc"]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "numpy==2.5.5", "pandas==3.1.1", "scipy==1.18.1", "pyarrow==26.0.1")
    .add_local_dir("src", f"{WS}/src", ignore=IGNORE)
    .add_local_dir("scripts", f"{WS}/scripts", ignore=IGNORE)
    .add_local_file("experiments/window_cnn_aux/best.pt", f"{WS}/experiments/window_cnn_aux/best.pt")
    .add_local_file("experiments/window_cnn_aux/norm.npz", f"{WS}/experiments/window_cnn_aux/norm.npz")
)

DEFAULT_RUNS = [
    "modal_dense_e100:--shift --dense 0.5 --epochs 100",
    "modal_dense_tu_e100:--shift --dense 0.5 --traj-uniform --epochs 100",
    "modal_dense_phys_e100:--shift --dense 0.5 --phys --epochs 100",
]


@app.function(
    gpu=["A10G", "L4"],
    image=image,
    volumes={"/data": vol},
    timeout=4 * 3600,
    cpu=int(os.environ.get("TIMU_CPU", "4")),
    memory=16384,
)
def train(name: str, args: str, script: str = "train_context.py"):
    """Run scripts/<script> once (default train_context.py); copy experiments/<name>/ to the Volume."""
    import os
    import shutil
    import subprocess
    import sys

    env = dict(os.environ, TIMU_DATA="/data/raw", PYTHONPATH=f"{WS}/src")
    out = f"{WS}/experiments/{name}"
    os.makedirs(out, exist_ok=True)
    cmd = [
        sys.executable,
        f"scripts/{script}",
        "--name",
        name,
        "--init",
        "experiments/window_cnn_aux",
        "--threads",
        "4",
        "--device",
        "cuda",
        *args.split(),
    ]
    with open(f"{out}/stdout.txt", "w") as fh:
        p = subprocess.Popen(
            cmd, cwd=WS, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        for line in p.stdout:  # mirror into the Modal log so `modal app logs` shows progress
            fh.write(line)
            fh.flush()
            print(f"[{name}] {line}", end="", flush=True)
        rc = p.wait()
    dst = f"/data/experiments/{name}"
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(out, dst)
    vol.commit()
    report = f"{out}/report.txt"
    return name, rc, open(report).read() if os.path.exists(report) else "(no report)"


@app.local_entrypoint()
def main(runs: str = "", script: str = "train_context.py"):
    configs = [(*r.split(":", 1), script) for r in (runs.split(";") if runs else DEFAULT_RUNS) if r.strip()]
    for name, rc, report in train.starmap(configs):
        print(f"== {name} exit {rc}\n{report}", flush=True)
