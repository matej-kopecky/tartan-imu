"""Local TartanIMU Score on labelled splits (val/train), via the official leaderboard scorer.

official_metric.py is a byte-for-byte copy of the leaderboard scorer
(md5 8ed438823effaa14b69bbd8806e876bd, from the organizers' HF Space and starter kit). Only the
per-window *solution* table is ours. What the host stated (docs/discussions/739576, section 4):
orientation at the window midpoint, dt = ts[a+199] - ts[a] (= 0.995 s, windows sit 1.000 s apart),
and ground-truth velocities score macro ATE20 0.106556 m on val. Which frame supplies the path point
(gx, gy, gz) was not stated; scripts/calibrate_solution.py picks the offset that reproduces 0.106556.

Note: the normalization constants (AVE_REF, ATE_REF) are test-set properties, so on val the all-zero
submission does not score exactly 1.0 (7th place reported ~1.015). Compare runs against each other.
"""

import numpy as np
import pandas as pd

from timu import official_metric as official
from timu.data import PROCESSED_DIR, WIN, iter_trajs

# Frame offsets inside window k (frame a = k*200 + offset) for the orientation and the GT path point.
# Verified by scripts/calibrate_solution.py: reproduces the host val floor 0.106556 exactly (docs/NOTES.md).
DEFAULT_CONVENTION = {"quat_offset": 100, "pos_offset": 199}


def build_solution(
    split: str = "val", quat_offset: int | None = None, pos_offset: int | None = None
) -> pd.DataFrame:
    """Per-window solution table in the official format.

    Columns: window_id, traj_id, win_idx, platform, qx, qy, qz, qw, gx, gy, gz, dt, vx_gt, vy_gt, vz_gt.
    quat_offset / pos_offset: frame within the window (0..200, clipped to the trajectory end) that
    supplies the orientation / the ground-truth path point.
    """
    qo = DEFAULT_CONVENTION["quat_offset"] if quat_offset is None else quat_offset
    po = DEFAULT_CONVENTION["pos_offset"] if pos_offset is None else pos_offset
    parts = []
    for traj_id, platform, rows, z in iter_trajs(split):
        n, ts = len(z["ts"]), z["ts"]
        a = rows["win_idx"].to_numpy() * WIN
        df = pd.DataFrame(
            {
                "window_id": rows["window_id"].to_numpy(),
                "traj_id": traj_id,
                "win_idx": a // WIN,
                "platform": platform,
            }
        )
        df[["qx", "qy", "qz", "qw"]] = z["quat"][np.minimum(a + qo, n - 1)]
        df[["gx", "gy", "gz"]] = z["pos"][np.minimum(a + po, n - 1)]
        df["dt"] = ts[np.minimum(a + WIN - 1, n - 1)] - ts[a]
        df[["vx_gt", "vy_gt", "vz_gt"]] = rows[["vx", "vy", "vz"]].to_numpy()
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def load_solution(split: str = "val") -> pd.DataFrame:
    """Cached build_solution() with the default convention."""
    tag = f"q{DEFAULT_CONVENTION['quat_offset']}-p{DEFAULT_CONVENTION['pos_offset']}"
    path = PROCESSED_DIR / f"{split}_solution_{tag}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    sol = build_solution(split)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sol.to_parquet(path)
    return sol


def score(submission: pd.DataFrame, solution: pd.DataFrame) -> float:
    """Official TartanIMU Score of a window_id,vx,vy,vz frame against a solution table."""
    return official.score(solution, submission, "window_id")


def score_detailed(submission: pd.DataFrame, solution: pd.DataFrame, check: bool = True) -> dict:
    """Score plus per-platform AVE / ATE20 and per-trajectory rows, aggregated exactly as the scorer does.

    check: also run the official scorer and assert the totals match (doubles the cost; the training loop's
    periodic evaluations skip it, final reports keep it).
    """
    m = solution.merge(
        submission[["window_id", "vx", "vy", "vz"]].rename(
            columns={"vx": "vx_pred", "vy": "vy_pred", "vz": "vz_pred"}
        ),
        on="window_id",
        how="left",
    )
    if m[["vx_pred", "vy_pred", "vz_pred"]].isnull().any().any():
        raise ValueError("submission is missing window_ids present in the solution")
    trajs = []
    for traj_id, g in m.groupby("traj_id", sort=False):
        g = g.sort_values("win_idx")
        trajs.append(
            {
                "traj_id": traj_id,
                "platform": g["platform"].iloc[0],
                "n_win": len(g),
                "AVE": official._ave_traj(g),
                "ATE20": official._ate_traj(g),
            }
        )
    per_traj = pd.DataFrame(trajs)
    ok = per_traj.dropna(subset=["AVE", "ATE20"])
    per_platform = ok.groupby("platform")[["AVE", "ATE20"]].mean()
    per_platform["n_traj"] = ok.groupby("platform").size()
    per_platform["score"] = (
        official.W_AVE * per_platform["AVE"] / official.AVE_REF
        + official.W_ATE * per_platform["ATE20"] / official.ATE_REF
    )
    ave, ate = per_platform["AVE"].mean(), per_platform["ATE20"].mean()
    total = official.W_AVE * ave / official.AVE_REF + official.W_ATE * ate / official.ATE_REF
    if check:
        ref = score(submission, solution)
        assert abs(total - ref) < 1e-9, (total, ref)
    return {"score": total, "AVE": ave, "ATE20": ate, "per_platform": per_platform, "per_traj": per_traj}


def format_report(d: dict) -> str:
    pp = d["per_platform"].round(4).to_string()
    return f"score {d['score']:.5f}   AVE {d['AVE']:.4f} m/s   ATE20 {d['ATE20']:.4f} m\n{pp}"
