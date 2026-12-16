"""World-frame drone fits on val predictions: 16-s chunks (current readout) vs whole recording, with gyro bias and a
changing accel bias (timu.physics.world_fit_full). World-frame recordings are picked from the raw IMU (gyro noise
floor below 0.003 rad/s, as 1st place).

    uv run python scripts/world_fit_eval.py --run c128_lr4
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from timu.data import PROCESSED_DIR, load_windows
from timu.metric import load_solution, score_detailed
from timu.physics import chunked, world_fit, world_fit_full

VARIANTS = {
    "chunk16": lambda raw, v: chunked(world_fit, raw, v, 16, 8)[0],
    "whole": lambda raw, v: world_fit_full(raw, v, gyro_bias=False, quad=False)[0],
    "whole_q": lambda raw, v: world_fit_full(raw, v, gyro_bias=False, quad=True)[0],
    "whole_gb": lambda raw, v: world_fit_full(raw, v, gyro_bias=True, quad=False)[0],
    "whole_gb_q": lambda raw, v: world_fit_full(raw, v, gyro_bias=True, quad=True)[0],
}


def _fit(job):
    tid, raw, vhat = job
    out = {"tid": tid}
    for name, fn in VARIANTS.items():
        out[name] = fn(raw, vhat)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="c128_lr4")
    a = ap.parse_args()
    X, idx = load_windows("val")
    z = np.load(PROCESSED_DIR / f"preds_{a.run}_val.npz")
    vhat = z["v"].astype(np.float64)
    G = idx[["vx", "vy", "vz"]].to_numpy()
    sol = load_solution("val")
    pos_of = idx.groupby("traj_id", sort=False).indices
    world = [
        t
        for t, p in pos_of.items()
        if np.median(np.abs(np.diff(X[p].reshape(-1, 6)[:, 3:], 2, axis=0))) < 0.003 and len(p) >= 3
    ]
    print(f"world-frame recordings: {len(world)}", flush=True)
    with Pool(min(12, os.cpu_count())) as pool:
        res = pool.map(
            _fit, [(t, X[pos_of[t]].reshape(-1, 6).astype(np.float64), vhat[pos_of[t]]) for t in world]
        )
    out = {k: vhat.copy() for k in VARIANTS}
    rows = []
    for r in res:
        p = pos_of[r["tid"]]
        row = {"tid": r["tid"], "net": np.linalg.norm(vhat[p] - G[p], axis=1).mean()}
        for k in VARIANTS:
            out[k][p] = r[k]
            row[k] = np.linalg.norm(r[k] - G[p], axis=1).mean()
            row[k + "_res"] = np.sqrt(np.mean(np.sum((r[k] - vhat[p]) ** 2, 1))) / np.sqrt(
                np.mean(np.sum(vhat[p] ** 2, 1))
            )
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(PROCESSED_DIR / f"world_fit_eval_{a.run}.csv", index=False)

    def score(v):
        sub = pd.DataFrame(
            {"window_id": idx["window_id"].to_numpy(), "vx": v[:, 0], "vy": v[:, 1], "vz": v[:, 2]}
        )
        dd = score_detailed(sub, sol, check=False)
        return dd["score"], dd["per_platform"].loc["drone", "score"]

    print(
        f"network: score {score(vhat)[0]:.4f} drone {score(vhat)[1]:.4f}; world-frame mean AVE {d.net.mean():.4f}"
    )
    for k in VARIANTS:
        s, sd = score(out[k])
        line = f"{k:12s} replace all: score {s:.4f} drone {sd:.4f}; mean AVE {d[k].mean():.4f}; better on {(d[k] < d.net).mean():.0%}"
        for thr in (0.3, 0.5):
            v = vhat.copy()
            for _, r in d.iterrows():
                if r[k + "_res"] < thr:
                    v[pos_of[r.tid]] = out[k][pos_of[r.tid]]
            line += f" | res<{thr}: {score(v)[0]:.4f}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
