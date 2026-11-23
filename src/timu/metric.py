"""Local TartanIMU Score on labelled splits (val/train), via the official leaderboard scorer.

official_metric.py is a byte-for-byte copy of the leaderboard scorer
(md5 8ed438823effaa14b69bbd8806e876bd, from the organizers' HF Space and starter kit). Only the
per-window *solution* table is ours: the organizers never published how they reduce a trajectory's
per-frame pose to one row per window, so build_solution() exposes that as parameters and
`scripts/calibrate_solution.py` picks the convention whose ground-truth-velocity floor matches the
published test floor (ATE20 0.151 m).

Note: the normalization constants (AVE_REF, ATE_REF) are test-set properties, so on val the all-zero
submission does not score exactly 1.0. Compare models against each other, not against 1.0.
"""

from typing import Literal

import numpy as np
import pandas as pd

from timu import official_metric as official
from timu.data import FS, PROCESSED_DIR, WIN, iter_trajs

At = Literal["start", "mid", "end"]

# Chosen by scripts/calibrate_solution.py (see docs/NOTES.md); update both if re-calibrated.
DEFAULT_CONVENTION = {"quat_at": "mid", "pos_at": "end"}


def _frame(k: int, at: At, n: int) -> int:
    i = {"start": k * WIN, "mid": k * WIN + WIN // 2, "end": (k + 1) * WIN}[at]
    return min(i, n - 1)


def build_solution(split: str = "val", quat_at: At | None = None, pos_at: At | None = None) -> pd.DataFrame:
    """Per-window solution table in the official format.

    Columns: window_id, traj_id, win_idx, platform, qx, qy, qz, qw, gx, gy, gz, dt, vx_gt, vy_gt, vz_gt.
    quat_at / pos_at: which frame of window k supplies its orientation / ground-truth path point.
    """
    quat_at = quat_at or DEFAULT_CONVENTION["quat_at"]
    pos_at = pos_at or DEFAULT_CONVENTION["pos_at"]
    parts = []
    for traj_id, platform, rows, z in iter_trajs(split):
        n = len(z["ts"])
        ks = rows["win_idx"].to_numpy()
        qi = np.array([_frame(k, quat_at, n) for k in ks])
        pi = np.array([_frame(k, pos_at, n) for k in ks])
        df = pd.DataFrame(
            {
                "window_id": rows["window_id"].to_numpy(),
                "traj_id": traj_id,
                "win_idx": ks,
                "platform": platform,
            }
        )
        df[["qx", "qy", "qz", "qw"]] = z["quat"][qi]
        df[["gx", "gy", "gz"]] = z["pos"][pi]
        df["dt"] = WIN / FS
        df[["vx_gt", "vy_gt", "vz_gt"]] = rows[["vx", "vy", "vz"]].to_numpy()
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def load_solution(split: str = "val") -> pd.DataFrame:
    """Cached build_solution() with the default convention."""
    tag = f"{DEFAULT_CONVENTION['quat_at']}-{DEFAULT_CONVENTION['pos_at']}"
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


def score_detailed(submission: pd.DataFrame, solution: pd.DataFrame) -> dict:
    """Score plus per-platform AVE / ATE20 and per-trajectory rows, aggregated exactly as the scorer does."""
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
    ref = score(submission, solution)
    assert abs(total - ref) < 1e-9, (total, ref)
    return {"score": total, "AVE": ave, "ATE20": ate, "per_platform": per_platform, "per_traj": per_traj}


def format_report(d: dict) -> str:
    pp = d["per_platform"].round(4).to_string()
    return f"score {d['score']:.5f}   AVE {d['AVE']:.4f} m/s   ATE20 {d['ATE20']:.4f} m\n{pp}"
