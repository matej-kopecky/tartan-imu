"""Apply the per-recording physics estimator (timu.estimator, setting C) to a prediction CSV.

Only body-frame recordings are smoothed (raw-IMU rule: gyro 2nd-difference noise floor above 0.003 rad/s, as 1st
place); world-frame recordings and recordings shorter than 3 windows keep their predictions. With --keep-changed REF,
recordings where the input differs from REF are left alone too (e.g. the ones a later rotor-drag step replaced).

    uv run python scripts/apply_estimator.py --split test --pred in.csv --out out.csv [--keep-changed ref.csv]
    uv run python scripts/apply_estimator.py --split val --pred experiments/d_e600/val_pred.csv   # prints scores
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from timu.data import WIN, load_windows
from timu.estimator import Sigmas, estimate, factors
from timu.integration import gravity_channels
from timu.metric import load_solution, score_detailed

GYRO_NOISE_BODY = 0.003
# chosen on c128_lr4 val (in-sample grid, broad optimum); seed-1 network not used for the choice
SETTING_C = Sigmas(meas=0.05, v=0.1, g=0.02, g0=1.0, ba=0.02, th=1e-9, s=1e-9, bv=1e-9)
AXES = ["vx", "vy", "vz"]


def is_body(raw: np.ndarray) -> bool:
    return bool(np.median(np.abs(np.diff(raw[:, 3:], 2, axis=0))) > GYRO_NOISE_BODY)


def smooth(job):
    raw, vhat = job
    n = len(vhat)
    up = gravity_channels(raw)[np.arange(n) * WIN + WIN // 2, :3].astype(np.float64)
    return estimate(factors(raw, n), vhat, up, SETTING_C)["vbar"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--keep-changed", default=None, help="reference CSV: recordings differing from it are kept"
    )
    a = ap.parse_args()

    X, idx = load_windows(a.split)
    sub = pd.read_csv(a.pred)
    v = sub.set_index("window_id").loc[idx["window_id"], AXES].to_numpy(np.float64)
    keep = set()
    if a.keep_changed:
        ref = pd.read_csv(a.keep_changed).set_index("window_id").loc[idx["window_id"], AXES].to_numpy()
        changed = np.abs(ref - v).max(1) > 1e-4
        keep = set(idx.loc[changed, "traj_id"])
    pos_of = idx.groupby("traj_id", sort=False).indices
    todo = [
        t
        for t, p in pos_of.items()
        if len(p) >= 3 and t not in keep and is_body(X[p].reshape(-1, 6).astype(np.float64))
    ]
    with Pool(min(12, os.cpu_count())) as pool:
        res = pool.map(smooth, [(X[pos_of[t]].reshape(-1, 6).astype(np.float64), v[pos_of[t]]) for t in todo])
    out = v.copy()
    for t, r in zip(todo, res, strict=True):
        out[pos_of[t]] = r
    moved = np.linalg.norm(out - v, axis=1)
    print(
        f"{a.split}: {len(pos_of)} recordings, smoothed {len(todo)} body-frame, kept {len(keep)} changed by the "
        f"reference; mean move {moved[moved > 0].mean():.4f} m/s on {np.mean(moved > 0):.1%} of windows"
    )
    if a.split == "val":
        sol = load_solution("val")
        for name, p in (("input", v), ("estimator", out)):
            d = score_detailed(
                pd.DataFrame({"window_id": idx["window_id"], **dict(zip(AXES, p.T, strict=True))}), sol
            )
            print(f"  {name:9s} {d['score']:.4f}  {d['per_platform']['score'].round(4).to_dict()}")
    if a.out:
        o = pd.DataFrame({"window_id": idx["window_id"].to_numpy(), **dict(zip(AXES, out.T, strict=True))})
        o = o.set_index("window_id").loc[sub["window_id"]].reset_index()
        assert len(o) == len(sub) and np.isfinite(o[AXES].to_numpy()).all()
        o.to_csv(a.out, index=False, float_format="%.5f")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
