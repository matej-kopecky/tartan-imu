# Diagnostic (2026-12-16, drone families; see docs/NOTES.md 'Drone generalisation'). Run from the repo root with uv run python.
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot

from timu.data import WIN, iter_trajs
from timu.estimator import factors
from timu.integration import gravity_channels

H = (1, 2, 4, 8)
rows = []
for split in ("train", "val"):
    for tid, plat, r, zz in iter_trajs(split):
        if plat != "drone":
            continue
        k = int(tid[-4:])
        fam = (
            ("slowA" if k < (19 if split == "train" else 5) else "racing")
            if k < (43 if split == "train" else 9)
            else None
        )
        if fam is None or len(r) < 12:
            continue
        n = len(r)
        raw = zz["imu"][: n * WIN].astype(float)
        F = factors(raw, n)
        mids = np.arange(n) * WIN + WIN // 2
        g_gt = np.einsum("kji,j->ki", Rot.from_quat(zz["quat"][mids]).as_matrix(), [0, 0, -9.81])
        g_imu = -9.81 * gravity_channels(raw)[mids, :3].astype(float)
        tilt = np.degrees(np.arccos(np.clip(np.sum(g_gt * g_imu, 1) / 9.81**2, -1, 1)))
        vm = zz["vel_body"][mids].astype(float)
        G = r[["vx", "vy", "vz"]].to_numpy()
        acc = np.linalg.norm(np.diff(G, axis=0), axis=1).mean()  # typical |dv| per second (signal size)
        row = {"fam": f"{fam}_{split}", "tilt_err_deg": np.median(tilt), "dv_per_s": acc}
        for gname, g in (("gt", g_gt), ("imu", g_imu)):
            errs = {h: [] for h in H}
            for k0 in range(0, n - max(H) - 1, 2):
                v = vm[k0].copy()
                for h in range(1, max(H) + 1):
                    kk = k0 + h - 1
                    v = F.Phi[kk] @ (v + F.D * g[kk]) + F.a[kk]
                    if h in errs:
                        vb = F.Am[k0 + h] @ v + F.Tm[k0 + h] @ g[k0 + h] + F.cm[k0 + h]
                        errs[h].append(np.linalg.norm(vb - G[k0 + h]))
            row.update({f"{gname}_h{h}": np.median(errs[h]) for h in H})
        rows.append(row)
d = pd.DataFrame(rows)
print(d.groupby("fam").median().round(3).to_string())
