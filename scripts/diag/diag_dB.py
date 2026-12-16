# Diagnostic (2026-12-16, drone families; see docs/NOTES.md 'Drone generalisation'). Run from the repo root with uv run python.
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot

from timu.data import iter_trajs

rows = []
preds = {}
for k in range(4):
    z = np.load(f"data/processed/preds_dB{k}_s0_train_dB{k}.npz")
    preds.update(dict(zip(z["window_id"], z["v"])))
for split in ("train", "val"):
    vp = {}
    if split == "val":
        z = np.load("data/processed/preds_c128_lr4_val.npz")
        vp = dict(zip(z["window_id"], z["v"]))
    for tid, plat, r, zz in iter_trajs(split):
        if (
            plat != "drone"
            or (split == "train" and int(tid[-4:]) < 43)
            or (split == "val" and int(tid[-4:]) < 9)
        ):
            continue
        n = len(r)
        mids = np.arange(n) * 200 + 100
        R = Rot.from_quat(zz["quat"][mids]).as_matrix()
        vw = np.einsum("kij,kj->ki", R, zz["vel_body"][mids])
        G = r[["vx", "vy", "vz"]].to_numpy()
        sp = np.linalg.norm(G, axis=1)
        hx = R[:, :2, 0]
        vh = vw[:, :2]
        m = np.linalg.norm(vh, axis=1) > 0.5
        crab = np.degrees(np.abs(np.arctan2(hx[:, 0] * vh[:, 1] - hx[:, 1] * vh[:, 0], (hx * vh).sum(1))))[m]
        src = vp if split == "val" else preds
        P = np.array([src.get(w, [np.nan] * 3) for w in r.window_id])
        row = {
            "split": split,
            "block": (
                "val"
                if split == "val"
                else f"dB{next(i for i, (a, b) in enumerate(((43, 115), (115, 171), (171, 227), (227, 289))) if a <= int(tid[-4:]) < b)}"
            ),
            "tid": tid,
            "n": n,
            "speed": sp.mean(),
            "vmax": np.percentile(sp, 95),
            "yawrate": np.degrees(np.abs(zz["imu"][:, 5]).mean()),
            "crab_med": np.median(crab) if m.any() else np.nan,
            "frac_sideways": np.mean(crab > 45) if m.any() else np.nan,
            "vz_frac": np.abs(G[:, 2]).mean() / max(sp.mean(), 1e-6),
        }
        if np.isfinite(P).all():
            e = P - G
            ps = np.linalg.norm(P, axis=1)
            mm = sp > 0.5
            ang = np.degrees(
                np.abs(np.arctan2(P[:, 0] * G[:, 1] - P[:, 1] * G[:, 0], (P[:, :2] * G[:, :2]).sum(1)))
            )[mm]
            row.update(
                AVE=np.linalg.norm(e, axis=1).mean(),
                speed_ratio=ps[mm].mean() / sp[mm].mean() if mm.any() else np.nan,
                dir_err_deg=np.median(ang) if mm.any() else np.nan,
                mag_part=np.abs(ps - sp).mean(),
            )
        rows.append(row)
d = pd.DataFrame(rows)
print(
    d.groupby("block")[
        [
            "n",
            "speed",
            "vmax",
            "yawrate",
            "crab_med",
            "frac_sideways",
            "vz_frac",
            "AVE",
            "speed_ratio",
            "dir_err_deg",
            "mag_part",
        ]
    ]
    .median()
    .round(3)
    .to_string()
)
print("\nheld-out recordings, AVE vs features (Spearman):")
h = d[d.split == "train"].dropna(subset=["AVE"])
print(
    h[["AVE", "speed", "vmax", "yawrate", "crab_med", "frac_sideways", "vz_frac"]]
    .corr(method="spearman")["AVE"]
    .round(2)
    .to_string()
)
d.to_csv("/tmp/claude-1000/s/613730768323/scratchpad/est/diag_dB.csv", index=False)
