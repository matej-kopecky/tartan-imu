# Diagnostic (2026-12-16, drone families; see docs/NOTES.md 'Drone generalisation'). Run from the repo root with uv run python.
import itertools

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from timu.data import WIN, iter_trajs
from timu.estimator import Sigmas, estimate, factors
from timu.integration import gravity_channels

z = np.load("data/processed/preds_c128_lr4_val.npz")
pv = dict(zip(z["window_id"], z["v"]))
recs = []
for tid, plat, r, zz in iter_trajs("val"):
    if tid not in [f"drone_val_{i:04d}" for i in range(9)]:
        continue
    n = len(r)
    raw = zz["imu"][: n * WIN].astype(float)
    mids = np.arange(n) * WIN + WIN // 2
    up_imu = gravity_channels(raw)[mids, :3].astype(float)
    up_gt = np.einsum("kji,j->ki", Rot.from_quat(zz["quat"][mids]).as_matrix(), [0, 0, 1.0])
    recs.append(
        (
            tid,
            factors(raw, n),
            np.array([pv[w] for w in r.window_id]),
            r[["vx", "vy", "vz"]].to_numpy(),
            up_imu,
            up_gt,
        )
    )
print(
    "network AVE:",
    " ".join(f"{t[-2:]}:{np.linalg.norm(v - G, axis=1).mean():.3f}" for t, F, v, G, a, b in recs),
)
best = []
for meas, sv, sg, g0, up in itertools.product(
    (0.05, 0.2, 0.5, 1.0), (0.01, 0.03, 0.1), (0.005, 0.02), (0.1, 1.0), ("imu", "gt")
):
    s = Sigmas(meas=meas, v=sv, g=sg, g0=g0, ba=0.02, th=1e-9, s=1e-9, bv=1e-9)
    a = []
    for t, F, v, G, ui, ug in recs:
        out = estimate(F, v, ug if up == "gt" else ui, s)
        a.append(np.linalg.norm(out["vbar"] - G, axis=1).mean())
    best.append((np.mean(a[:5]), np.mean(a[5:]), meas, sv, sg, g0, up, a))
for up in ("imu", "gt"):
    b = sorted([x for x in best if x[6] == up])[:4]
    print(f"gravity from {up}: best mean slowA AVE (racing AVE same config):")
    for x in b:
        print(
            f"   slowA {x[0]:.3f} racing {x[1]:.3f}  meas={x[2]} v={x[3]} g={x[4]} g0={x[5]}  per-rec "
            + " ".join(f"{y:.3f}" for y in x[7])
        )
