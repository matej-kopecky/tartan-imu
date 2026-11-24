"""Grid-evaluate the window-level RTS smoother on a run's val predictions (official val score, per platform).

Every trajectory is smoothed; trajectories whose normalised innovation (NIS) exceeds a cut keep the network
prediction (model mismatch, e.g. world-frame drone IMUs). No platform labels are used for the decision.

    uv run python scripts/physics_rts_eval.py experiments/w_b
"""

import itertools
import sys

import numpy as np
import pandas as pd

from timu.data import load_windows
from timu.integration import gravity_channels
from timu.metric import load_solution, score_detailed
from timu.physics import body_transitions, rts_smooth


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
        Phi, u = body_transitions(raw, len(pos), gravity_channels(raw)[:, :3])
        trajs.append((tid, pos, Phi, u))
    sol = load_solution("val")
    plat = idx.groupby("traj_id", sort=False)["platform"].first()

    def score(v):
        sub = pd.DataFrame(
            {"window_id": idx["window_id"].to_numpy(), "vx": v[:, 0], "vy": v[:, 1], "vz": v[:, 2]}
        )
        return score_detailed(sub, sol)

    base = score(vhat)
    rows = [
        {
            "sig_meas": "-",
            "sig_proc": "-",
            "nis_cut": "-",
            "score": base["score"],
            **base["per_platform"]["score"].to_dict(),
            "kept_raw": "all",
        }
    ]
    for sm, sp in itertools.product((0.1, 0.2, 0.4), (0.05, 0.1, 0.2, 0.4)):
        sm_out, nis = vhat.copy(), {}
        for tid, pos, Phi, u in trajs:
            if len(pos) < 3:
                continue
            xs, nis[tid] = rts_smooth(vhat[pos], Phi, u, sm, sp)
            sm_out[pos] = xs
        for cut in (2.0, 5.0, np.inf):
            v = vhat.copy()
            kept = 0
            for tid, pos, _, _ in trajs:
                if tid in nis and nis[tid] <= cut:
                    v[pos] = sm_out[pos]
                else:
                    kept += 1
            d = score(v)
            rows.append(
                {
                    "sig_meas": sm,
                    "sig_proc": sp,
                    "nis_cut": cut,
                    "score": d["score"],
                    **d["per_platform"]["score"].to_dict(),
                    "kept_raw": kept,
                }
            )
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.round(4).sort_values("score").head(15).to_string(index=False))
    print("\nnetwork:", round(base["score"], 4))
    nis_tab = pd.DataFrame({"nis": nis, "platform": plat}).dropna()
    print(
        "NIS at the last setting, median per platform:",
        nis_tab.groupby("platform")["nis"].median().round(2).to_dict(),
    )


if __name__ == "__main__":
    main()
