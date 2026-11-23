"""Pick the per-window solution convention and record reference scores on val.

The organizers did not publish how a trajectory's per-frame pose becomes one solution row per window
(which frame supplies the orientation and the path point). Scoring ground-truth velocities under each
convention shows which one reproduces the published floor (ATE20 0.151 m on test): with the right
convention integration of exact window-mean velocities should leave only the sub-second-curvature residual.

Also prints the all-zeros and per-platform-mean references on val (published test numbers in brackets).

    uv run python scripts/calibrate_solution.py
"""

import itertools

import numpy as np
import pandas as pd

from timu.data import load_index
from timu.metric import build_solution, format_report, score_detailed


def sub_from(idx: pd.DataFrame, v: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"window_id": idx["window_id"], "vx": v[:, 0], "vy": v[:, 1], "vz": v[:, 2]})


def main():
    val = load_index("val")
    gt = sub_from(val, val[["vx", "vy", "vz"]].to_numpy())

    print(
        "Ground-truth velocities on val, by convention (published test floor: ATE20 0.151, score 0.019-0.021)"
    )
    rows = []
    for q_at, p_at in itertools.product(("start", "mid", "end"), ("start", "end")):
        d = score_detailed(gt, build_solution("val", quat_at=q_at, pos_at=p_at))
        rows.append(
            {
                "quat_at": q_at,
                "pos_at": p_at,
                "ATE20": d["ATE20"],
                "score": d["score"],
                **{f"ATE20_{p}": a for p, a in d["per_platform"]["ATE20"].items()},
            }
        )
    print(pd.DataFrame(rows).sort_values("ATE20").round(4).to_string(index=False))

    sol = build_solution("val")  # default convention from timu.metric
    print("\nAll zeros on val (test: AVE 0.736, ATE20 3.116, score 1.000 full test)")
    print(format_report(score_detailed(sub_from(val, np.zeros((len(val), 3))), sol)))

    train = load_index("train")
    means = train.groupby("platform")[["vx", "vy", "vz"]].mean()
    print("\nPer-platform train-mean velocity on val (test: AVE 0.749, ATE20 3.496)")
    print(format_report(score_detailed(sub_from(val, means.loc[val["platform"]].to_numpy()), sol)))


if __name__ == "__main__":
    main()
