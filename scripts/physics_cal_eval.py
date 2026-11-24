"""Grid-evaluate the calibrated smoother (cal_smooth) on a run's val predictions (official val score).

Trajectories whose NIS exceeds the cut keep the network prediction; no platform labels are used.
    uv run python scripts/physics_cal_eval.py experiments/w_b
"""

import itertools
import sys
import time

import numpy as np
import pandas as pd

from timu.data import WIN, load_windows
from timu.integration import gravity_channels
from timu.metric import load_solution, score_detailed
from timu.physics import cal_smooth, cal_transitions


def main():
    run = sys.argv[1]
    X, idx = load_windows("val")
    vhat = (
        pd.read_csv(f"{run}/val_pred.csv")
        .set_index("window_id")
        .loc[idx["window_id"]][["vx", "vy", "vz"]]
        .to_numpy()
    )
    trajs = []
    for tid, pos in idx.groupby("traj_id", sort=False).indices.items():
        raw = X[pos].reshape(-1, 6)
        Phi, a, B, D = cal_transitions(raw, len(pos))
        up = gravity_channels(raw)[np.arange(len(pos)) * WIN + WIN // 2, :3]
        trajs.append((tid, pos, Phi, a, B, D, -9.81 * up))
    sol = load_solution("val")

    def score(v):
        sub = pd.DataFrame(
            {"window_id": idx["window_id"].to_numpy(), "vx": v[:, 0], "vy": v[:, 1], "vz": v[:, 2]}
        )
        return score_detailed(sub, sol)

    base = score(vhat)
    print(f"network {base['score']:.4f} {base['per_platform']['score'].round(4).to_dict()}", flush=True)
    rows = []
    grid = itertools.product(
        (0.1, 0.2), (0.05, 0.15, 0.3), (0.02, 0.1), (3.0,), (0.3,), (np.radians(5),), (0.05,)
    )
    for sm, sv, sg, sg0, sb, sth, ss in grid:
        p = {
            "sig_meas": sm,
            "sig_v": sv,
            "sig_g": sg,
            "sig_g0": sg0,
            "sig_b0": sb,
            "sig_th0": sth,
            "sig_s0": ss,
        }
        t0 = time.time()
        out, nis = vhat.copy(), {}
        for tid, pos, Phi, a, B, D, g0 in trajs:
            if len(pos) >= 3:
                out[pos], nis[tid] = cal_smooth(vhat[pos], Phi, a, B, D, g0, p)
        for cut in (1.0, 1.5, 3.0, np.inf):
            v = vhat.copy()
            for tid, pos, *_ in trajs:
                if tid in nis and nis[tid] <= cut:
                    v[pos] = out[pos]
            d = score(v)
            rows.append(
                {
                    **{k: round(val, 3) for k, val in p.items()},
                    "nis_cut": cut,
                    "score": d["score"],
                    **d["per_platform"]["score"].to_dict(),
                }
            )
        print(
            f"  {sm} {sv} {sg}: {time.time() - t0:.0f} s; best so far {min(r['score'] for r in rows):.4f}",
            flush=True,
        )
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).round(4).sort_values("score").head(12).to_string(index=False))


if __name__ == "__main__":
    main()
