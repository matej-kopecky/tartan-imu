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
from pathlib import Path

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
)
# encoder inits (--init): window_cnn_aux is the default; window_cnn_aux_ho / _dB<k> were trained with --exclude;
# the dil_* / ssl_* ones are the dilated-encoder and masked-pretraining inits (scripts/pretrain_ssl.py)
INITS = (
    "window_cnn_aux",
    "window_cnn_aux_ho",
    *(f"window_cnn_aux_dB{k}" for k in range(4)),
    *os.environ.get("TIMU_INITS", "").split(","),  # extra local init dirs to ship, comma-separated
)
for _init in filter(None, INITS):
    if Path(f"experiments/{_init}/best.pt").exists():
        for _f in ("best.pt", "norm.npz", "config.json"):
            if Path(f"experiments/{_init}/{_f}").exists():
                image = image.add_local_file(f"experiments/{_init}/{_f}", f"{WS}/experiments/{_init}/{_f}")

DEFAULT_RUNS = [
    "modal_dense_e100:--shift --dense 0.5 --epochs 100",
    "modal_dense_tu_e100:--shift --dense 0.5 --traj-uniform --epochs 100",
    "modal_dense_phys_e100:--shift --dense 0.5 --phys --epochs 100",
]


@app.function(
    gpu=os.environ.get("TIMU_GPU", "A10G,L4").split(","),  # TIMU_GPU=A10G: no L4 fallback (timing runs)
    image=image,
    volumes={"/data": vol},
    timeout=6 * 3600,
    cpu=int(os.environ.get("TIMU_CPU", "8")),  # 8 cores: 7 batch workers keep up with 64-chunk steps
    memory=int(os.environ.get("TIMU_MEM", "16384")),
)
def train(group: str, script: str = "train_context.py", cpus: int = 8):
    """Run one or more `name:args` configs (separated by |) concurrently on this container's GPU.

    Each run's experiments/<name>/ is copied to the Volume. The first run starts alone and the others start once it
    has finished preparing the data, so they reuse its prepared-data cache ($TIMU_CACHE on the Volume).
    Runs without --workers get (cpus / group size) - 1 batch workers.
    """
    import os
    import shutil
    import subprocess
    import sys
    import threading
    import time

    vol.reload()  # see caches/results committed by other containers since this one started
    members = [m.split(":", 1) for m in group.split("|") if m.strip()]
    env = dict(os.environ, TIMU_DATA="/data/raw", PYTHONPATH=f"{WS}/src", TIMU_CACHE="/data/cache")
    ready = threading.Event()

    def run(name, args):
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
            str(max(1, 4 // len(members))),
            "--device",
            "cuda",
            *args.split(),
        ]
        if "--workers" not in cmd:
            cmd += ["--workers", str(max(1, cpus // len(members) - 1))]
        with open(f"{out}/stdout.txt", "w") as fh:
            p = subprocess.Popen(
                cmd, cwd=WS, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            for line in p.stdout:  # mirror into the Modal log so `modal app logs` shows progress
                fh.write(line)
                fh.flush()
                print(f"[{name}] {line}", end="", flush=True)
                if " params, " in line:
                    ready.set()  # data prepared (and cached): the other members may start
            rc = p.wait()
        ready.set()
        dst = f"/data/experiments/{name}"
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(out, dst)
        report = f"{out}/report.txt"
        results.append((name, rc, Path(report).read_text() if os.path.exists(report) else "(no report)"))

    results = []
    threads = [threading.Thread(target=run, args=tuple(m)) for m in members]
    threads[0].start()
    if len(threads) > 1:
        ready.wait(timeout=1800)
        time.sleep(5)
        for t in threads[1:]:
            t.start()
    for t in threads:
        t.join()
    vol.commit()
    return results


@app.local_entrypoint()
def main(runs: str = "", script: str = "train_context.py", group_size: int = 1, wait: bool = False):
    """--runs "name:args;name:args;..."; --group-size k runs k configs at a time on one GPU (set TIMU_CPU accordingly).

    By default the runs are spawned and this client exits at once, so nothing depends on this machine staying up;
    results land on the Volume (`modal app list`, `modal volume get timu-data experiments/<run> experiments/`).
    That needs `modal run --detach`: a non-detached app stops, with its runs, as soon as this client exits.
    --wait keeps the client attached and prints each report, but then the runs die with it (a laptop shutdown
    lost two 1200-epoch runs on 2026-12-16; Modal keeps only the last-started call of a detached app whose
    client dies).
    """
    import sys

    configs = [r for r in (runs.split(";") if runs else DEFAULT_RUNS) if r.strip()]
    groups = ["|".join(configs[i : i + group_size]) for i in range(0, len(configs), group_size)]
    cpus = int(os.environ.get("TIMU_CPU", "8"))
    if not wait:
        if not {"-d", "--detach"} & set(sys.argv):
            raise SystemExit("launch with `modal run --detach ...` (or pass --wait to stay attached)")
        for g in groups:
            call = train.spawn(g, script, cpus)
            print(f"spawned {call.object_id}: {g}", flush=True)
        print("runs continue on Modal after this client exits; follow with `modal app list`", flush=True)
        return
    for results in train.starmap([(g, script, cpus) for g in groups]):
        for name, rc, report in results:
            print(f"== {name} exit {rc}\n{report}", flush=True)
