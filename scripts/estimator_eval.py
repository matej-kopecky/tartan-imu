"""Evaluate the per-recording physics estimator (timu.estimator) on val predictions of a train-only run.

Body-frame recordings are picked from the raw IMU (gyro noise floor, as 1st place); the others keep the network.
Outputs per config: the estimator's window means (vbar), the de-distorted network (vcal), and the network plus only
the slow part (> --lp s) of either correction. In-sample sweep first; --folds k for out-of-fold config choice.

    uv run python scripts/estimator_eval.py --run c128_lr4 [--folds 3]
"""

import argparse
import itertools
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from timu.data import PROCESSED_DIR, WIN, load_windows
from timu.estimator import Sigmas, estimate, factors
from timu.integration import gravity_channels
from timu.metric import load_solution, score_detailed

GYRO_NOISE_BODY = 0.003  # median |2nd difference| of the gyro: world-frame drone IMUs sit below (1st place)

_STATE = {}


def _prep(args):
    pos, raw = args
    n = len(pos)
    up = gravity_channels(raw)[np.arange(n) * WIN + WIN // 2, :3].astype(np.float64)
    return pos, factors(raw, n), up


def _run(job):
    """job: (recording index, Sigmas) -> (pos, vbar, vcal, shared)."""
    i, s = job
    pos, F, up = _STATE["recs"][i]
    vhat = _STATE["vhat"][pos]
    if len(pos) < 3:
        return pos, vhat, vhat, None
    out = estimate(F, vhat, up, s)
    return pos, out["vbar"], out["vcal"], (out["b_a"], out["theta"], out["ds"], out["b_v"])


def body_frame(X, idx):
    pos_all = idx.groupby("traj_id", sort=False).indices
    out = {}
    for tid, pos in pos_all.items():
        g = X[pos].reshape(-1, 6)[:, 3:]
        out[tid] = bool(np.median(np.abs(np.diff(g, 2, axis=0))) > GYRO_NOISE_BODY)
    return out


def lowpass(x, pos_list, L):
    y = np.zeros_like(x)
    for pos in pos_list:
        y[pos] = (
            uniform_filter1d(x[pos], size=min(L, len(pos)), axis=0, mode="nearest") if L else x[pos].mean(0)
        )
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="c128_lr4")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--procs", type=int, default=min(12, os.cpu_count()))
    a = ap.parse_args()
    X, idx = load_windows("val")
    z = np.load(PROCESSED_DIR / f"preds_{a.run}_val.npz")
    assert (z["window_id"] == idx["window_id"].to_numpy()).all()
    vhat = z["v"].astype(np.float64)
    sol = load_solution("val")
    body = body_frame(X, idx)
    pos_of = idx.groupby("traj_id", sort=False).indices
    btids = [t for t in pos_of if body[t]]
    print(f"body-frame recordings: {len(btids)} of {len(pos_of)}", flush=True)
    with Pool(a.procs) as pool:
        recs = pool.map(_prep, [(pos_of[t], X[pos_of[t]].reshape(-1, 6)) for t in btids])
    _STATE.update(recs=recs, vhat=vhat)

    def score(v):
        sub = pd.DataFrame(
            {"window_id": idx["window_id"].to_numpy(), "vx": v[:, 0], "vy": v[:, 1], "vz": v[:, 2]}
        )
        d = score_detailed(sub, sol, check=False)
        return d["score"], d["per_platform"]["score"].to_dict()

    base, base_pp = score(vhat)
    print(f"network {base:.4f} " + " ".join(f"{k[:2]}{v:.4f}" for k, v in base_pp.items()), flush=True)

    grid = {
        "meas": (0.05, 0.15),
        "v": (0.01, 0.03, 0.1),
        "g": (0.005, 0.02, 0.05),
        "g0": (0.3, 1.0, 3.0),
        "ba": (0.02, 0.1, 0.5),
        "cal": (0.0, 0.03),  # shared prior sigma for theta (rad), ds and b_v (m/s); 0 = calibration off
    }
    rows = []
    pos_list = [r[0] for r in recs]
    with Pool(a.procs, initializer=_STATE.update, initargs=({"recs": recs, "vhat": vhat},)) as pool:
        for combo in itertools.product(*grid.values()):
            c = dict(zip(grid, combo, strict=True))
            cal = c.pop("cal") or 1e-9
            s = Sigmas(**c, th=cal, s=cal, bv=cal)
            res = pool.map(_run, [(i, s) for i in range(len(recs))])
            vb, vc = vhat.copy(), vhat.copy()
            for pos, vbar, vcal, _ in res:
                vb[pos], vc[pos] = vbar, vcal
            row = {**c, "cal": cal if cal > 1e-6 else 0.0}
            row["vbar"], pp = score(vb)
            row.update({f"vbar_{k[:2]}": x for k, x in pp.items()})
            for L in (16, 64):
                row[f"vbar_lp{L}"], _ = score(vhat + lowpass(vb - vhat, pos_list, L))
            if cal > 1e-6:
                row["vcal"], _ = score(vc)
            rows.append(row)
            print(" ".join(f"{k}={v:.4g}" for k, v in row.items()), flush=True)
    df = pd.DataFrame(rows)
    out = PROCESSED_DIR / f"estimator_sweep_{a.run}.csv"
    df.to_csv(out, index=False)
    cols = ["vbar", "vbar_lp16", "vbar_lp64"] + (["vcal"] if "vcal" in df else [])
    print("best per output:", {c: round(df[c].min(), 4) for c in cols}, f"(network {base:.4f})")
    print(df.sort_values(df[cols].min().idxmin()).head(8).round(4).to_string())


if __name__ == "__main__":
    main()
