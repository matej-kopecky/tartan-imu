"""Slow-residual predictor for world-frame recordings (advice of gpt-6.3-astra + gpt-6.2-sol, 2026-12-16).

The network's error slower than 16 s is the largest removable error on drones (oracle: val 0.169 -> 0.132, mostly
drone), and 16-s rigid world-law fits already carry part of it (the readout gate: -0.004). Instead of gating between
the network and one fit, a regularised regression predicts the signed low-passed residual LP_T(v_true - v_net) per
window from: world-fit corrections at several horizons, their fit residuals and their disagreement across
overlapping chunks, the network's own TTA spread, motion statistics and recording-level pools. The correction is
applied to world-frame recordings only (raw-IMU rule: gyro 2nd-difference noise floor below 0.003 rad/s, as 1st
place); everything else keeps its prediction. Fitted on the val predictions of a TRAIN-ONLY model with folds
grouped by recording; with --apply-test the model fitted on all val corrects the test predictions of the matching
train+val model.

    uv run python scripts/slow_residual.py --run c128_lr4 [--base experiments/estC_c128_lr4/val_pred.csv]
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from timu.data import PROCESSED_DIR, WIN, load_windows
from timu.metric import load_solution, score_detailed
from timu.physics import world_fit

HORIZONS = (8, 16, 32)
NOISE_MAX = 0.003


def is_world(raw: np.ndarray) -> bool:
    return bool(np.median(np.abs(np.diff(raw[:, 3:], 2, axis=0))) < NOISE_MAX)


def chunk_stats(raw: np.ndarray, vhat: np.ndarray, L: int, stride: int):
    """Overlapping world fits: Hann-weighted mean proposal, mean rms residual, and the weighted spread of the
    per-chunk proposals at each window (how much overlapping fits disagree)."""
    n = len(vhat)
    Lc = min(L, n)
    starts = sorted(set(list(range(0, n - Lc + 1, stride)) + [n - Lc]))
    w = np.hanning(Lc + 2)[1:-1] + 0.05
    S1, S2 = np.zeros((n, 3)), np.zeros((n, 3))
    R, W = np.zeros(n), np.zeros(n)
    for s in starts:
        prop, res = world_fit(raw[s * WIN : (s + Lc) * WIN], vhat[s : s + Lc])
        sl = slice(s, s + Lc)
        S1[sl] += prop * w[:, None]
        S2[sl] += prop**2 * w[:, None]
        R[sl] += res * w
        W[sl] += w
    mean = S1 / W[:, None]
    spread = np.sqrt(np.maximum(S2 / W[:, None] - mean**2, 0).sum(1))
    return mean, R / W, spread


def rec_features(job):
    """Per-window features of one world-frame recording."""
    raw, vhat, voff = job
    n = len(vhat)
    sp = np.linalg.norm(vhat, axis=1)
    rms = np.sqrt(np.mean(sp**2)) + 0.3
    cols = {f"v{a}": vhat[:, i] for i, a in enumerate("xyz")}
    cols["speed"] = sp
    for L in HORIZONS:
        p, r, s = chunk_stats(raw, vhat, L, max(1, L // 4))
        d = p - vhat
        for i, a in enumerate("xyz"):
            cols[f"d{L}{a}"] = d[:, i]
        cols[f"r{L}"] = r / rms
        cols[f"s{L}"] = s
        cols[f"r{L}_rec"] = np.full(n, np.median(r) / rms)
    off = voff - vhat[:, None, :]
    cols["tta"] = np.sqrt(np.nanmean(np.sum(off**2, 2), 1))
    x = raw.reshape(n, WIN, 6)
    cols["gyro"] = np.linalg.norm(x[:, :, 3:], axis=2).mean(1)
    cols["acc_sd"] = np.linalg.norm(x[:, :, :3], axis=2).std(1)
    cols["speed_rec"] = np.full(n, np.mean(sp))
    cols["gyro_rec"] = np.full(n, cols["gyro"].mean())
    cols["log_n"] = np.full(n, np.log(n))
    cols["t_rel"] = np.arange(n) / max(n - 1, 1)
    return pd.DataFrame(cols)


def build(split: str, stem: str):
    """Features for every world-frame recording covered by data/processed/<stem>.npz (export_preds output: a whole
    split or a subset of its trajectories), cached per stem. Returns (idx of the split, features, predictions v
    aligned to idx: NaN outside the file)."""
    X, idx = load_windows(split)
    z = np.load(PROCESSED_DIR / f"{stem}.npz")
    at = pd.Series(np.arange(len(idx)), index=idx["window_id"]).loc[z["window_id"]].to_numpy()
    vhat = np.full((len(idx), 3), np.nan)
    voff = np.full((len(idx), z["voff"].shape[1], 3), np.nan)
    vhat[at], voff[at] = z["v"], z["voff"]
    cache = PROCESSED_DIR / f"slowres_{stem}.parquet"
    if cache.exists() and cache.stat().st_mtime > (PROCESSED_DIR / f"{stem}.npz").stat().st_mtime:
        return idx, pd.read_parquet(cache), vhat
    pos_of = idx.groupby("traj_id", sort=False).indices
    world = [
        t
        for t, p in pos_of.items()
        if len(p) >= 3 and np.isfinite(vhat[p]).all() and is_world(X[p].reshape(-1, 6))
    ]
    jobs = [(X[pos_of[t]].reshape(-1, 6).astype(np.float64), vhat[pos_of[t]], voff[pos_of[t]]) for t in world]
    with Pool(min(12, os.cpu_count())) as pool:
        parts = pool.map(rec_features, jobs)
    for t, f in zip(world, parts, strict=True):
        f["pos"] = pos_of[t]
        f["traj_id"] = t
    F = pd.concat(parts, ignore_index=True)
    F.to_parquet(cache)
    return idx, F, vhat


def lowpass_target(F: pd.DataFrame, err: np.ndarray, T: int) -> np.ndarray:
    out = np.zeros_like(err)
    for g in F.groupby("traj_id", sort=False).indices.values():
        out[g] = uniform_filter1d(err[g], min(T, len(g)), axis=0, mode="nearest") if T > 1 else err[g]
    return out


def trajectory_groups(idx: pd.DataFrame, tids, thr: float = 0.85, max_lag: int = 8) -> dict:
    """CV groups: recordings whose GT speed profiles match (lagged correlation > thr) are near-repeats of one
    trajectory (e.g. drone_val_0041/0042/0045/0046) and must share a fold. Connected components of that graph.
    Labels are used only to design the evaluation, never as a feature."""
    sp = {t: np.linalg.norm(idx.loc[idx.traj_id == t, ["vx", "vy", "vz"]].to_numpy(), axis=1) for t in tids}
    parent = {t: t for t in tids}

    def find(t):
        while parent[t] != t:
            t = parent[t]
        return t

    tids = list(tids)
    for i, a in enumerate(tids):
        for b in tids[i + 1 :]:
            x, y = sp[a], sp[b]
            n = min(len(x), len(y))
            for lag in range(-max_lag, max_lag + 1):
                xa, ya = (x[lag:], y) if lag >= 0 else (x, y[-lag:])
                m = min(len(xa), len(ya), n)
                if (
                    m >= 10
                    and np.std(xa[:m]) > 0
                    and np.std(ya[:m]) > 0
                    and np.corrcoef(xa[:m], ya[:m])[0, 1] > thr
                ):
                    parent[find(a)] = find(b)
                    break
    return {t: find(t) for t in tids}


def velocity_groups(
    idx: pd.DataFrame, tids, thr: float = 0.3, max_lag: int = 10, min_overlap: int = 15
) -> dict:
    """Stricter CV groups: recordings whose GT body-velocity vectors agree (mean |dv| / mean |v| < thr at the best
    window lag, >= min_overlap windows) share a fold. Unlike the speed correlation it does not chain short clips."""
    V = {t: idx.loc[idx.traj_id == t, ["vx", "vy", "vz"]].to_numpy() for t in tids}
    tids = list(tids)
    parent = {t: t for t in tids}

    def find(t):
        while parent[t] != t:
            t = parent[t]
        return t

    for i, a in enumerate(tids):
        for b in tids[i + 1 :]:
            for lag in range(-max_lag, max_lag + 1):
                xa, ya = (V[a][lag:], V[b]) if lag >= 0 else (V[a], V[b][-lag:])
                m = min(len(xa), len(ya))
                if m < min_overlap:
                    continue
                rel = np.linalg.norm(xa[:m] - ya[:m], axis=1).mean() / (
                    np.linalg.norm(xa[:m], axis=1).mean() + 1e-6
                )
                if rel < thr:
                    parent[find(a)] = find(b)
                    break
    return {t: find(t) for t in tids}


def window_weights(F: pd.DataFrame) -> np.ndarray:
    """Each recording weighs the same (the metric averages trajectories within a platform); mean weight 1, so the
    regularisation does not change with the number of recordings."""
    w = 1.0 / F.groupby("traj_id")["traj_id"].transform("size").to_numpy()
    return w / w.mean()


FEATURE_SETS = {
    "d16": ["d16x", "d16y", "d16z"],
    "d_all": [f"d{L}{a}" for L in HORIZONS for a in "xyz"],
}


def design(F: pd.DataFrame, kind: str, stats=None):
    """Linear designs: plain corrections, and corrections times confidence terms (so the move toward a fit can
    depend on its residual / spread / the network's TTA spread)."""
    base = F[FEATURE_SETS["d_all"]].to_numpy()
    if kind == "d16":
        return F[FEATURE_SETS["d16"]].to_numpy(), None
    if kind == "d_all":
        return base, None
    conf = (
        [f"r{L}" for L in HORIZONS] + [f"s{L}" for L in HORIZONS] + ["tta", "speed", "r16_rec", "speed_rec"]
    )
    C = F[conf].to_numpy()
    stats = stats or (C.mean(0), C.std(0) + 1e-9)
    C = (C - stats[0]) / stats[1]
    inter = (base[:, :, None] * C[:, None, :]).reshape(len(F), -1)
    V = F[["vx", "vy", "vz"]].to_numpy()
    return np.column_stack([base, inter, V, V * F[["speed"]].to_numpy()]), stats


PHYS = [f"{k}{L}{a}" for k in ("d",) for L in HORIZONS for a in "xyz"] + [
    f"{k}{L}{x}" for k in ("r", "s") for L in HORIZONS for x in ("", "_rec") if not (k == "s" and x)
]
HGB_SETS = {
    "hgb": lambda c: c,
    "hgb_nophys": lambda c: [x for x in c if x not in PHYS],
    "hgb_physonly": lambda c: [*PHYS, "speed"],
    "hgb_notime": lambda c: [x for x in c if x not in ("t_rel", "log_n")],
}


def fit_predict(kind, Ftr, ytr, wtr, Fte, alpha, seed=0):
    if kind in HGB_SETS:
        cols = HGB_SETS[kind]([c for c in Ftr.columns if c not in ("pos", "traj_id")])
        out = np.zeros((len(Fte), 3))
        for j in range(3):
            m = HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=8,
                min_samples_leaf=80,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=seed,
            )
            m.fit(Ftr[cols].to_numpy(), ytr[:, j], sample_weight=wtr)
            out[:, j] = m.predict(Fte[cols].to_numpy())
        return out
    Xtr, st = design(Ftr, kind)
    Xte, _ = design(Fte, kind, st)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    m = Ridge(alpha=alpha, fit_intercept=True)
    m.fit((Xtr - mu) / sd, ytr, sample_weight=wtr)
    return m.predict((Xte - mu) / sd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run", default="c128_lr4", help="train-only run whose exported val predictions are corrected"
    )
    ap.add_argument(
        "--base", default=None, help="val_pred.csv to correct (default: the run's network predictions)"
    )
    ap.add_argument(
        "--oof",
        default=None,
        help="comma list of export stems with out-of-fold TRAIN predictions (fold networks); the model is then "
        "trained on them (+ val folds with --with-val) and scored on val",
    )
    ap.add_argument(
        "--with-val", action="store_true", help="add the other val folds to the --oof training data"
    )
    ap.add_argument("--group", choices=["recording", "trajectory", "velocity"], default="velocity")
    ap.add_argument("--folds", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3, help="fold shuffles / model seeds")
    ap.add_argument("--exp", nargs="+", default=["hgb_notime:1:0"], help="kind:T:alpha")
    a = ap.parse_args()

    idx, F, vhat = build("val", f"preds_{a.run}_val")
    G = idx[["vx", "vy", "vz"]].to_numpy()
    sol = load_solution("val")
    base = vhat.copy()
    if a.base:
        base = pd.read_csv(a.base).set_index("window_id").loc[idx["window_id"]][["vx", "vy", "vz"]].to_numpy()
    pos = F["pos"].to_numpy()
    assert np.allclose(base[pos], vhat[pos], atol=1e-4), (
        "--base must equal the network on world-frame windows"
    )

    def score(v):
        sub = pd.DataFrame({"window_id": idx["window_id"], "vx": v[:, 0], "vy": v[:, 1], "vz": v[:, 2]})
        d = score_detailed(sub, sol, check=False)
        return f"{d['score']:.4f} drone {d['per_platform'].loc['drone', 'score']:.4f}"

    err = G[pos] - vhat[pos]
    groups = F["traj_id"].to_numpy()
    if a.group != "recording":
        fn = trajectory_groups if a.group == "trajectory" else velocity_groups
        gmap = fn(idx, F["traj_id"].unique())
        groups = F["traj_id"].map(gmap).to_numpy()
        sizes = pd.Series(gmap).value_counts()
        print(f"val CV groups ({a.group}): {len(sizes)} (sizes > 1: {sizes[sizes > 1].tolist()})")
    print(f"world-frame val recordings {F.traj_id.nunique()}, windows {len(F)}; base {score(base)}")
    o = base.copy()
    o[pos] = base[pos] + lowpass_target(F, err, 16)
    print(f"oracle: + LP16 residual on world recordings: {score(o)}")

    if a.oof:
        parts = []
        for stem in a.oof.split(","):
            tidx, tF, tv = build("train", stem)
            tF = tF.assign(y=list(tidx[["vx", "vy", "vz"]].to_numpy()[tF["pos"]] - tv[tF["pos"]]))
            parts.append(tF)
        T = pd.concat(parts, ignore_index=True)
        yT = np.stack(T.pop("y").to_numpy())
        print(f"out-of-fold train data: {T.traj_id.nunique()} recordings, {len(T)} windows")

    for exp in a.exp:
        kind, Tlp, alpha = exp.split(":")
        Tlp, alpha = int(Tlp), float(alpha)
        y = lowpass_target(F, err, Tlp)
        res = []
        for rep in range(a.reps):
            if a.oof and not a.with_val:
                yt = lowpass_target(T, yT, Tlp)
                c = fit_predict(kind, T, yt, window_weights(T), F, alpha, seed=rep)
            else:
                c = np.zeros_like(y)
                gkf = GroupKFold(n_splits=a.folds, shuffle=True, random_state=rep)
                for tr, te in gkf.split(F, groups=groups):
                    Ftr, ytr = F.iloc[tr], y[tr]
                    if a.oof:
                        Ftr = pd.concat([T, Ftr], ignore_index=True)
                        ytr = np.concatenate([lowpass_target(T, yT, Tlp), ytr])
                    c[te] = fit_predict(kind, Ftr, ytr, window_weights(Ftr), F.iloc[te], alpha, seed=rep)
            o = base.copy()
            o[pos] = base[pos] + c
            res.append(score(o))
        print(f"{kind:12s} T={Tlp:2d} alpha={alpha:<6g} " + " | ".join(res), flush=True)


if __name__ == "__main__":
    main()
