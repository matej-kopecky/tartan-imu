"""Check thisray's published rotor-drag solver on the seven body-frame val recordings."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "external/winners/06-thisray/vendor/scripts"))
from replay_frozen_body_v4b_20260912 import CFG_HYB, CFG_NF, Smoother

from timu.augment import classify_frame
from timu.data import iter_trajs


def run(job):
    tid, imu, ts, win_idx, prior, true = job
    smoother = Smoother(imu, ts, win_idx, prior)
    no_drag = smoother.solve(dict(CFG_HYB, drag=False))
    hybrid = smoother.solve(CFG_HYB)
    pure = smoother.solve(CFG_NF)
    speed = lambda v: np.linalg.norm(v, axis=1).mean()
    prior_speed = speed(prior)
    pure_speed = speed(pure)
    if pure_speed >= 2 and pure_speed >= 1.4 * prior_speed:
        hybrid_scaled = Smoother(imu, ts, win_idx, prior * pure_speed / prior_speed).solve(CFG_HYB)
    else:
        hybrid_scaled = hybrid
    errors = [speed(v - true) for v in (prior, no_drag, hybrid, hybrid_scaled, pure)]
    return tid, errors, (speed(true), prior_speed, pure_speed), hybrid, hybrid_scaled


if __name__ == "__main__":
    import pandas as pd

    preds = pd.read_csv(root / "experiments/c_ft_e400/val_pred.csv").set_index("window_id")
    jobs = []
    axes = ["vx", "vy", "vz"]
    for tid, platform, idx, data in iter_trajs("val"):
        if platform == "drone" and classify_frame(data["imu"], data["quat"]) == "body":
            jobs.append(
                (
                    tid,
                    data["imu"],
                    data["ts"],
                    idx["win_idx"].to_numpy(),
                    preds.loc[idx["window_id"], axes].to_numpy(),
                    idx[axes].to_numpy(),
                )
            )
    print(f"Evaluating {len(jobs)} known body-frame val trajectories", flush=True)
    print(
        "trajectory       AVE: network / no-drag fit / drag fit / full replay / network-free | mean speed: true / network / network-free",
        flush=True,
    )
    all_rows = []
    hybrid = {}
    scaled = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for tid, err, spd, prop, full_prop in pool.map(run, jobs):
            print(
                tid, " / ".join(f"{x:.3f}" for x in err), "|", " / ".join(f"{x:.3f}" for x in spd), flush=True
            )
            all_rows.append(err)
            hybrid[tid] = prop
            scaled[tid] = full_prop
    print("trajectory macro AVE:", " / ".join(f"{x:.3f}" for x in np.mean(all_rows, axis=0)), flush=True)
    np.savez(root / "build/rotor_drag_val_hybrid.npz", **hybrid)
    np.savez(root / "build/rotor_drag_val_full.npz", **scaled)
