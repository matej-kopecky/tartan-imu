# Diagnostic (2026-12-16, drone families; see docs/NOTES.md 'Drone generalisation'). Run from the repo root with uv run python.
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from timu.data import iter_trajs

z = np.load("data/processed/preds_c128_lr4_val.npz")
pv = dict(zip(z["window_id"], z["v"]))
fams = {
    "slowA": [f"drone_val_{i:04d}" for i in range(5)],
    "racing": [f"drone_val_{i:04d}" for i in range(5, 9)],
    "car": [f"car_val_{i:04d}" for i in range(12)],
    "human": [f"human_val_{i:04d}" for i in range(7)],
}
fam_of = {t: f for f, ts in fams.items() for t in ts}
res = {f: [] for f in fams}
for tid, plat, r, zz in iter_trajs("val"):
    if tid not in fam_of:
        continue
    n = len(r)
    R = (
        Rot.from_quat(zz["quat"][: n * 200]).as_matrix().reshape(n, 200, 3, 3).mean(1)
    )  # mean body->world per window
    G = r[["vx", "vy", "vz"]].to_numpy()
    P = np.array([pv[w] for w in r.window_id])
    ew = np.einsum("kij,kj->ki", R, P - G)  # error in world frame
    c = ew.mean(0)
    Pc = P - np.einsum("kji,j->ki", R, c)  # remove the constant world offset (R^T c)
    gw, pw = np.einsum("kij,kj->ki", R, G), np.einsum("kij,kj->ki", R, P)
    row = {
        "tid": tid,
        "AVE": np.linalg.norm(P - G, axis=1).mean(),
        "AVE_offset": np.linalg.norm(Pc - G, axis=1).mean(),
        "frac_const": (c @ c) / np.mean(np.sum(ew**2, 1)),
        "gt_speed": np.linalg.norm(G, axis=1).mean(),
    }
    for h in (1, 2, 4, 8):
        if n <= h + 2:
            continue
        dg, dp = gw[h:] - gw[:-h], pw[h:] - pw[:-h]
        row[f"gain{h}"] = np.sum(dp * dg) / np.sum(dg * dg)
        row[f"cos{h}"] = np.median(
            np.sum(dp * dg, 1) / (np.linalg.norm(dp, axis=1) * np.linalg.norm(dg, axis=1) + 1e-9)
        )
    res[fam_of[tid]].append(row)
for f, rows in res.items():
    print(f"== {f}")
    for row in rows[:6]:
        print("  " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
