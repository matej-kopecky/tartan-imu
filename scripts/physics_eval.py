"""Evaluate physics post-processing of a run's val predictions (official val score, per platform).

uv run python scripts/physics_eval.py experiments/w_b [--L 16] [--stride 4]
"""

import argparse
import sys

import numpy as np
import pandas as pd

from timu.data import load_windows
from timu.metric import load_solution, score_detailed
from timu.physics import body_fit, chunked


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--L", type=int, default=16)
    p.add_argument("--stride", type=int, default=4)
    a = p.parse_args()
    X, idx = load_windows("val")
    pred = pd.read_csv(f"{a.run}/val_pred.csv").set_index("window_id").loc[idx["window_id"]]
    vhat = pred[["vx", "vy", "vz"]].to_numpy()
    prop, res = np.zeros_like(vhat), np.zeros(len(vhat))
    for pos in idx.groupby("traj_id", sort=False).indices.values():
        prop[pos], res[pos] = chunked(body_fit, X[pos].reshape(-1, 6), vhat[pos], a.L, a.stride)
    sol = load_solution("val")

    def score(v):
        sub = pd.DataFrame(
            {"window_id": idx["window_id"].to_numpy(), "vx": v[:, 0], "vy": v[:, 1], "vz": v[:, 2]}
        )
        return score_detailed(sub, sol)

    base = score(vhat)
    rows = [
        {"variant": "network", "score": base["score"], **base["per_platform"]["score"].round(4).to_dict()}
    ]
    for lam in (0.25, 0.5, 0.75, 1.0):
        d = score(vhat + lam * (prop - vhat))
        rows.append(
            {
                "variant": f"body fit, blend {lam}",
                "score": d["score"],
                **d["per_platform"]["score"].round(4).to_dict(),
            }
        )
    print(f"{a.run}  L={a.L} stride={a.stride}")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    plat = idx["platform"].to_numpy()
    print(
        "median fit residual per platform:",
        {q: round(float(np.median(res[plat == q])), 3) for q in np.unique(plat)},
    )


if __name__ == "__main__":
    sys.exit(main())
