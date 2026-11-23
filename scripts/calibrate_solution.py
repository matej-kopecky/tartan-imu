"""Check the per-window solution convention and record reference scores on val.

The host stated midpoint orientation and dt = ts[a+199] - ts[a], and that ground-truth velocities
score macro ATE20 0.106556 m on val (docs/discussions/739576 section 4.1). The frame that supplies
the GT path point was not stated; this scores ground-truth velocities for several offsets and the
one matching 0.106556 is the convention to keep in timu.metric.DEFAULT_CONVENTION.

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
        "Ground-truth velocities on val by convention (host: macro ATE20 0.106556; human 0.1863, drone 0.1553)"
    )
    rows = []
    for q_off, p_off in itertools.product((99, 100), (0, 100, 199, 200)):
        d = score_detailed(gt, build_solution("val", quat_offset=q_off, pos_offset=p_off))
        rows.append(
            {
                "quat_offset": q_off,
                "pos_offset": p_off,
                "ATE20": d["ATE20"],
                "minus_0.106556": d["ATE20"] - 0.106556,
                **{f"ATE20_{p}": a for p, a in d["per_platform"]["ATE20"].items()},
            }
        )
    print(pd.DataFrame(rows).sort_values("ATE20").round(6).to_string(index=False))

    sol = build_solution("val")  # timu.metric.DEFAULT_CONVENTION
    print("\nAll zeros on val (test: AVE 0.736, ATE20 3.116, score 1.000 full test)")
    print(format_report(score_detailed(sub_from(val, np.zeros((len(val), 3))), sol)))

    train = load_index("train")
    means = train.groupby("platform")[["vx", "vy", "vz"]].mean()
    print("\nPer-platform train-mean velocity on val (test: AVE 0.749, ATE20 3.496)")
    print(format_report(score_detailed(sub_from(val, means.loc[val["platform"]].to_numpy()), sol)))


if __name__ == "__main__":
    main()
