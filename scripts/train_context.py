"""Context model: window encoder + bidirectional GRU over chunks of consecutive seconds.

Training: each step draws B chunks of up to L consecutive windows from single trajectories
(platform uniform, then trajectory uniform or length-proportional, then a uniform start). With --shift,
each chunk is cut at a random sample offset 0..199 instead of the official window grid; labels are
recomputed exactly as the mean of vel_body over the shifted windows (targets are exactly that mean).
Inference: per trajectory, encode every window once, run the GRU over overlapping chunks (stride
L/4), average overlaps with a Hann weight (+ floor) so no window relies on a chunk edge.

Inputs per trajectory are prepared once (prep_traj): raw IMU, optional strap-down track (--phys body law,
--phys-world body + world law), optional gravity channels (--grav). The same path serves training,
prediction, shifted-read TTA and the warped-speed check, so they cannot drift apart.

At the end (final_eval): val score, dense-head blend sweep, offset TTA, and the fast-drone check
(val drones replayed at 1.3/1.6/2x speed: AVE and predicted/true speed ratio). Results in report.txt and
extra.json. `scripts/eval_context.py <run dir>` re-runs final_eval on a saved run.

    uv run python scripts/train_context.py --name x --init experiments/window_cnn_aux --shift --dense 0.5 --phys
"""

import argparse
import copy
import hashlib
import inspect
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from timu.augment import classify_frame, frame_from_motion, time_warp
from timu.data import (
    DATA_DIR,
    PLATFORMS,
    REPO,
    WIN,
    holdout_ids,
    iter_trajs,
    load_index,
    load_traj,
    load_windows,
)
from timu.integration import N_PHYS, N_PHYS_WORLD, StrapdownTrack, gravity_channels
from timu.metric import format_report, load_solution, score_detailed
from timu.models import ContextModel, adaptive_mean

N_SUB = 10  # dense sub-steps per window (20 samples = 0.1 s each)
N_GRAV = 6  # gravity channels (timu.integration.gravity_channels)
TTA_OFFSETS = (0, 20, -20, 40, -40, 60, -60)
WARP_SPEEDS = (1.0, 1.3, 1.6, 2.0)


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument(
        "--init", default=None, help="experiment dir of a WindowModel to take the encoder + norm from"
    )
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--L", type=int, default=64, help="training chunk length in windows (seconds)")
    p.add_argument("--infer-L", type=int, default=None, help="inference chunk length (default: --L)")
    p.add_argument("--chunks", type=int, default=16, help="chunks per batch")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1, help="GRU inter-layer dropout")
    p.add_argument("--aux", type=float, default=0.1)
    p.add_argument("--shift", action="store_true", help="random sub-window phase offset augmentation")
    p.add_argument(
        "--drift",
        type=float,
        default=0.0,
        help="weight of the integrated-error loss mean_t |sum_{k<=t}(v_hat-v)|/sqrt(t) (targets ATE20)",
    )
    p.add_argument("--phys", action="store_true", help="add body-law strap-down features (15 per window)")
    p.add_argument(
        "--phys-world", action="store_true", help="add body- and world-law strap-down features (28)"
    )
    p.add_argument("--grav", action="store_true", help="add 6 per-sample gravity-direction input channels")
    p.add_argument(
        "--dense", type=float, default=0.0, help="weight of a 10-sub-step dense velocity loss (0 = off)"
    )
    p.add_argument(
        "--traj-uniform", action="store_true", help="sample trajectories uniformly within a platform"
    )
    p.add_argument("--warp-p", type=float, default=0.0, help="probability to time-warp a chunk (0 = off)")
    p.add_argument("--warp-min", type=float, default=1.0, help="time-warp speed factor range (log-uniform)")
    p.add_argument("--warp-max", type=float, default=1.6)
    p.add_argument(
        "--warp-platforms", default="drone", help="comma-separated platforms eligible for time warp"
    )
    p.add_argument(
        "--warp-frame",
        choices=("gravity", "motion"),
        default="gravity",
        help="sensor-frame label for the warp's gravity reaction: gravity-only check (calls 19 level body-frame "
        "racing IMUs world) or the motion check (timu.augment.frame_from_motion)",
    )
    p.add_argument(
        "--mirror-p",
        type=float,
        default=0.0,
        help="probability to rotate a chunk 180 deg about body z (0 = off)",
    )
    p.add_argument(
        "--mirror-platforms", default="car,dog", help="platforms eligible for the 180 deg rotation"
    )
    p.add_argument(
        "--rot-p",
        type=float,
        default=0.0,
        help="probability to rotate a chunk's IMU mount (sensor axes and target velocity) by a random rotation; "
        "only recordings with a body-frame sensor (0 = off)",
    )
    p.add_argument(
        "--rot-max", type=float, default=45.0, help="mount rotation: max angle in degrees, random axis"
    )
    p.add_argument("--tokens", type=int, default=1, help="sub-second tokens per window fed to the GRU")
    p.add_argument("--film", action="store_true", help="chunk-embedding FiLM conditioning of the GRU output")
    p.add_argument(
        "--enc-width",
        type=int,
        default=1,
        help="encoder channel multiplier (!= 1: encoder trained from scratch)",
    )
    p.add_argument(
        "--enc-lr-mult", type=float, default=1.0, help="encoder peak learning rate as a fraction of --lr"
    )
    p.add_argument(
        "--enc-arch",
        choices=("base", "dilated"),
        default="base",
        help="encoder layout (timu.models.ENCODER_ARCHS); --init must be a window model of the same layout",
    )
    p.add_argument(
        "--seq", choices=("gru", "transformer"), default="gru", help="sequence model over the tokens"
    )
    p.add_argument("--seq-layers", type=int, default=2, help="GRU / transformer layers")
    p.add_argument("--heads", type=int, default=8, help="transformer attention heads")
    p.add_argument(
        "--token-mix",
        choices=("seq", "concat"),
        default="seq",
        help="seq: sub-second tokens are sequence steps; concat: mixed per second first (K x fewer GRU steps)",
    )
    p.add_argument("--hidden", type=int, default=128, help="GRU hidden size (per direction)")
    p.add_argument(
        "--train-on-val",
        action="store_true",
        help="also train on val (final-submission model): val is no longer held out, the last epoch is kept",
    )
    p.add_argument(
        "--no-extras", action="store_true", help="skip TTA / dense-blend / warped-speed evaluation"
    )
    p.add_argument(
        "--workers", type=int, default=3, help="background batch-preparation processes (0 = inline)"
    )
    p.add_argument(
        "--eval-every",
        type=int,
        default=25,
        help="score val every k epochs (always the first and the last 10)",
    )
    p.add_argument(
        "--amp", choices=("off", "bf16", "fp16"), default="off", help="autocast precision for the model"
    )
    p.add_argument(
        "--loss-norm",
        choices=("window", "chunk"),
        default="window",
        help="average the losses over all valid windows (window) or per chunk, then over chunks (chunk)",
    )
    p.add_argument(
        "--amp-scope",
        choices=("all", "encoder", "no-gru"),
        default="all",
        help="where --amp applies: everywhere, only the CNN encoder, or everywhere but the GRU",
    )
    # validated on the A10G 2026-12-02 (same accuracy, 62 -> 23 min per 600 epochs with --chunks 32 --lr 1.4e-3)
    bool_opt = argparse.BooleanOptionalAction
    p.add_argument(
        "--tf32", action=bool_opt, default=True, help="TF32 tensor-core math for matmul/cuDNN (Ampere+)"
    )
    p.add_argument(
        "--cudnn-benchmark", action=bool_opt, default=True, help="let cuDNN autotune conv/RNN algorithms"
    )
    p.add_argument("--fused-adam", action=bool_opt, default=True, help="fused AdamW kernel (CUDA)")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--exclude",
        default=None,
        help="train recordings kept out of training and scored as a second held-out set (a timu.data.HOLDOUTS "
        "name or ids); pair with an --init trained with the same --exclude",
    )
    p.add_argument(
        "--ema",
        type=float,
        default=0.0,
        help="EMA decay of the weights, e.g. 0.999 (0 = off); evaluates and keeps the EMA weights, logs the raw "
        "weights' score as val_raw",
    )
    return p.parse_args(argv)


class Feat:
    """What the model consumes besides the normalised raw IMU, derived from the flags."""

    def __init__(self, a):
        self.world = bool(a.phys_world)
        self.n_phys = N_PHYS_WORLD if a.phys_world else (N_PHYS if a.phys else 0)
        self.grav = bool(a.grav)
        self.in_ch = 6 + (N_GRAV if a.grav else 0)


def prep_traj(raw, feat):
    """Per-trajectory inputs, computed once: raw IMU (float32), strap-down track, gravity channels."""
    raw = np.asarray(raw, dtype=np.float32)
    track = StrapdownTrack(raw, world=feat.world) if feat.n_phys else None
    return {
        "raw": raw,
        "track": track,
        # reuse the track's gyro attitude: one integration per trajectory (or warped chunk) instead of two
        "grav": gravity_channels(raw, q=None if track is None else track.q) if feat.grav else None,
    }


def windows(d, a, m, mean, std):
    """m consecutive windows starting at sample a -> normalised (m, C, 200) float32 and phys (m, n_phys)."""
    x = (d["raw"][a : a + m * WIN] - mean) / std
    if d["grav"] is not None:
        x = np.concatenate([x, d["grav"][a : a + m * WIN]], axis=1)
    x = x.reshape(m, WIN, -1).transpose(0, 2, 1)
    ph = d["track"].features(a, m) if d["track"] is not None else None
    return np.ascontiguousarray(x, dtype=np.float32), ph


def _prep_cache(kind: str, feat, extra: str = ""):
    """Path of a cached preparation result under $TIMU_CACHE (None if unset). The key includes a hash of the code
    that builds it (feature + augmentation modules and the preparation functions), so code changes rebuild it."""
    root = os.environ.get("TIMU_CACHE")
    if not root:
        return None
    import timu.augment
    import timu.integration

    src = b"".join(
        [
            Path(timu.integration.__file__).read_bytes(),
            Path(timu.augment.__file__).read_bytes(),
            inspect.getsource(prep_traj).encode(),
            inspect.getsource(_load_train_trajs).encode(),
            inspect.getsource(_prep_split).encode(),
        ]
    )
    h = hashlib.sha1(src).hexdigest()[:12]
    return Path(root) / f"{kind}_phys{feat.n_phys}_grav{int(feat.grav)}_{extra}_{h}.pkl"


def _cached(path, build):
    if path is not None and path.exists():
        t0 = time.time()
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        print(f"loaded cached {path.name} in {time.time() - t0:.1f} s", flush=True)
        return obj
    t0 = time.time()
    obj = build()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        with open(tmp, "wb") as fh:
            pickle.dump(obj, fh, protocol=5)
        os.replace(tmp, path)  # atomic: concurrent runs never read a half-written file
        print(f"built and cached {path.name} in {time.time() - t0:.1f} s", flush=True)
    return obj


def load_train_trajs(feat, splits=("train",), warp_platforms=(), exclude=()):
    key = "-".join(splits) + "_warp-" + "-".join(warp_platforms)
    if exclude:
        key += "_ex-" + hashlib.sha1(",".join(sorted(exclude)).encode()).hexdigest()[:8]
    return _cached(
        _prep_cache("trajs", feat, key), lambda: _load_train_trajs(feat, splits, warp_platforms, exclude)
    )


def _load_train_trajs(feat, splits=("train",), warp_platforms=(), exclude=()):
    trajs = []
    for tid, platform, rows, z in (t for split in splits for t in iter_trajs(split)):
        if tid in exclude:
            continue
        d = prep_traj(z["imu"], feat)
        d.update(vb=z["vel_body"].astype(np.float32), p=PLATFORMS.index(platform), n=len(rows))
        # sensor frame from motion: every car/dog/human is body-frame; drones by gyro + accelerometer vs GT motion
        mframe = (
            frame_from_motion(z["imu"], z["quat"], z["ts"], z["vel_body"]) if platform == "drone" else "body"
        )
        d["rot_ok"] = mframe == "body"  # mount rotation is exact only for a body-frame sensor
        if (
            platform in warp_platforms
        ):  # GT attitude and sensor law, only to synthesise warped training chunks
            gframe = classify_frame(z["imu"], z["quat"])
            # frame: gravity-only check (misses level body-frame racing IMUs); mframe: motion check, else gravity
            d.update(quat=z["quat"].astype(np.float32), frame=gframe, mframe=mframe or gframe)
        trajs.append(d)
    return trajs


def warped_chunk(t, rng, L, wmin, wmax, feat, frame_key="frame"):
    """Replay a random stretch of trajectory t at a random speed s (log-uniform in [wmin, wmax]).

    frame_key: which sensor-frame label sets the gravity reaction ("frame" gravity-only, "mframe" motion check).

    Returns (prepared inputs of the warped stretch, its velocity, m windows) or None if t is too short.
    Strap-down features and gravity channels are recomputed on the warped signal.
    """
    s = float(np.exp(rng.uniform(np.log(wmin), np.log(wmax))))
    N = len(t["raw"])
    m = min(L, int((N - 2) / (s * WIN)))
    if m < 1:
        return None
    need = int(np.ceil((m * WIN - 1) * s)) + 2
    a = int(rng.integers(0, N - need + 1))
    imu, vel = time_warp(
        t["raw"][a : a + need], t["vb"][a : a + need], t["quat"][a : a + need], s, t[frame_key]
    )
    return prep_traj(imu[: m * WIN], feat), vel[: m * WIN], m


MIRROR = np.array(
    [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0], np.float32
)  # 180 deg about body z: x, y flip (acc, gyro)


def random_rotation(rng, max_rad):
    """3x3 rotation about a uniformly random axis by an angle uniform in [0, max_rad]."""
    axis = rng.normal(size=3)
    k = axis / np.linalg.norm(axis)
    a = rng.uniform(0.0, max_rad)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K).astype(np.float32)


def rotate_mount(raw, R):
    """IMU samples (n, 6) of a sensor mounted rotated by R: accel and gyro both become R @ x."""
    return np.concatenate([raw[:, :3] @ R.T, raw[:, 3:] @ R.T], axis=1)


def sample_batch(trajs, by_platform, rng, B, L, shift, mean, std, feat, warp=None, mirror=None, rot=None):
    """warp: None or (p, wmin, wmax, frame key); applies to trajectories loaded with quat/frame (see load_train_trajs).
    mirror: None or (p, platform indices): the chunk is rotated 180 deg about the body z axis (exact for body-frame
    sensors: accel, gyro and velocity x/y change sign); features are recomputed on the rotated signal.
    rot: None or (p, max angle in rad): random mount rotation of unwarped, unmirrored chunks of body-frame
    recordings (sensor axes and target velocity rotate together; features recomputed)."""
    x = np.zeros((B, L, feat.in_ch, WIN), np.float32)
    y = np.zeros((B, L, 3), np.float32)
    yd = np.zeros((B, L, N_SUB, 3), np.float32)
    f = np.zeros((B, L, max(feat.n_phys, 1)), np.float32)
    ps, lens = [], []
    for i in range(B):
        ids, prob = by_platform[rng.integers(4)]
        t = trajs[ids[rng.choice(len(ids), p=prob)]]
        w = None
        if warp and "quat" in t and rng.random() < warp[0]:
            w = warped_chunk(t, rng, L, warp[1], warp[2], feat, warp[3])
        if w is not None:
            dw, vb, m = w
            xi, ph = windows(dw, 0, m, mean, std)
        else:
            off = int(rng.integers(WIN)) if shift else 0
            n = (len(t["raw"]) - off) // WIN
            m = min(L, n)
            a = off + int(rng.integers(n - m + 1)) * WIN
            vb = t["vb"][a : a + m * WIN]
            if mirror and t["p"] in mirror[1] and rng.random() < mirror[0]:
                xi, ph = windows(prep_traj(t["raw"][a : a + m * WIN] * MIRROR, feat), 0, m, mean, std)
                vb = vb * MIRROR[:3]
            elif rot and t["rot_ok"] and rng.random() < rot[0]:
                R = random_rotation(rng, rot[1])
                xi, ph = windows(prep_traj(rotate_mount(t["raw"][a : a + m * WIN], R), feat), 0, m, mean, std)
                vb = vb @ R.T
            else:
                xi, ph = windows(t, a, m, mean, std)
        x[i, :m], y[i, :m] = xi, vb.reshape(m, WIN, 3).mean(1)
        yd[i, :m] = vb.reshape(m, N_SUB, WIN // N_SUB, 3).mean(2)
        if ph is not None:
            f[i, :m] = ph
        ps.append(t["p"])
        lens.append(m)
    # longest chunk first: the GRU can then pack without index permutations (no host<->device syncs)
    o = np.argsort(-np.asarray(lens), kind="stable")
    x, y, yd, f = x[o], y[o], yd[o], f[o]
    ps, lens = [ps[i] for i in o], [lens[i] for i in o]
    return (
        torch.from_numpy(x),
        torch.from_numpy(y),
        torch.from_numpy(yd),
        torch.from_numpy(f) if feat.n_phys else None,
        torch.tensor(ps),
        torch.tensor(lens),
    )


@torch.no_grad()
def predict_traj(model, d, n, L, mean, std, start=0, with_dense=False):
    """n windows of a prepared trajectory starting at sample `start` -> (n, 3) velocities.

    with_dense: also return the mean of the dense sub-step head per window (or None if the model has none);
    "full" returns the sub-steps themselves, (n, N_SUB, 3).
    """
    model.eval()
    dev = next(model.parameters()).device
    x, _ = windows({**d, "track": None}, start, n, mean, std)
    x = torch.from_numpy(x)
    fs, subs, toks = [], [], []
    for i in range(0, n, 2048):
        h = model.encoder.feature_map(x[i : i + 2048].to(dev))
        fs.append(model.encoder.pool(h))
        if with_dense and model.n_sub:
            subs.append(adaptive_mean(h, model.n_sub))
        if model.tokens > 1:
            toks.append(adaptive_mean(h, model.tokens))
    f = torch.cat(fs)
    sub = torch.cat(subs) if subs else None
    tok = torch.cat(toks) if toks else None

    if n <= L:
        starts, Lc = [0], n
    else:
        stride = max(1, L // 4)
        starts, Lc = sorted(set(list(range(0, n - L + 1, stride)) + [n - L])), L
    ph = None
    if d["track"] is not None:  # one host->device copy for all chunks
        ph = torch.from_numpy(np.stack([d["track"].features(start + s * WIN, Lc) for s in starts])).to(dev)
    sb = torch.stack([sub[s : s + Lc] for s in starts]) if sub is not None else None
    tb = torch.stack([tok[s : s + Lc] for s in starts]) if tok is not None else None
    v, _, dense = model.forward_features(
        torch.stack([f[s : s + Lc] for s in starts]), phys=ph, sub=sb, tok=tb
    )
    w = (np.hanning(Lc + 2)[1:-1] + 0.1).astype(np.float32)[:, None]
    full = with_dense == "full"
    acc, wsum = np.zeros((n, 3), np.float32), np.zeros((n, 1), np.float32)
    accd = np.zeros((n, N_SUB, 3) if full else (n, 3), np.float32)
    v = v.float().cpu().numpy()  # one device->host copy, not one per chunk
    vd = None
    if dense is not None:
        vd = dense.float().cpu().numpy() if full else dense.float().mean(2).cpu().numpy()
    wd = w[:, :, None] if full else w
    for j, s in enumerate(starts):
        acc[s : s + Lc] += v[j] * w
        if vd is not None:
            accd[s : s + Lc] += vd[j] * wd
        wsum[s : s + Lc] += w
    if with_dense:
        return acc / wsum, (accd / (wsum[:, :, None] if full else wsum) if vd is not None else None)
    return acc / wsum


def predict_offsets(model, d, n, L, mean, std, offsets=TTA_OFFSETS):
    """Offset TTA: average reads whose windows are shifted by a few samples (window k gets the read of the
    window starting at k*200 + delta); edge windows use the offsets that exist for them."""
    acc, cnt = np.zeros((n, 3), np.float32), np.zeros((n, 1), np.float32)
    for delta in offsets:
        if delta == 0:
            acc += predict_traj(model, d, n, L, mean, std)
            cnt += 1
        elif n > 1:
            start, k0 = (delta, 0) if delta > 0 else (WIN + delta, 1)
            acc[k0 : k0 + n - 1] += predict_traj(model, d, n - 1, L, mean, std, start=start)
            cnt[k0 : k0 + n - 1] += 1
    return acc / cnt


def prep_split(idx, Xraw, feat):
    """Cached _prep_split; the split is identified by its first window id and size."""
    key = f"split{int(idx['window_id'].iloc[0])}-{len(idx)}"
    return _cached(_prep_cache("split", feat, key), lambda: _prep_split(idx, Xraw, feat))


def _prep_split(idx, Xraw, feat):
    """{traj_id: (prepared inputs, window positions)} for a split, from its cached windows."""
    return {
        tid: (prep_traj(Xraw[pos].reshape(-1, 6), feat), pos)
        for tid, pos in idx.groupby("traj_id", sort=False).indices.items()
    }


def predict_split(model, idx, cache, L, mean, std, mode="plain"):
    """mode: plain | dense (returns (window, dense-mean) frames) | tta."""
    out = np.zeros((len(idx), 3), np.float32)
    outd = np.zeros((len(idx), 3), np.float32) if mode == "dense" else None
    for d, pos in cache.values():
        if mode == "tta":
            out[pos] = predict_offsets(model, d, len(pos), L, mean, std)
        elif mode == "dense":
            v, vd = predict_traj(model, d, len(pos), L, mean, std, with_dense=True)
            out[pos] = v
            outd[pos] = vd if vd is not None else v
        else:
            out[pos] = predict_traj(model, d, len(pos), L, mean, std)

    def frame(o):
        return pd.DataFrame(
            {"window_id": idx["window_id"].to_numpy(), "vx": o[:, 0], "vy": o[:, 1], "vz": o[:, 2]}
        )

    return (frame(out), frame(outd)) if mode == "dense" else frame(out)


def warp_check(model, feat, L, mean, std, speeds=WARP_SPEEDS):
    """Fast-drone check: every val drone replayed at speed s (GT-exact warp); AVE and predicted/true speed."""
    idx = load_index("val")
    rows = []
    for tid in idx.loc[idx.platform == "drone", "traj_id"].unique():
        z = load_traj("val", tid, "drone")
        frame = classify_frame(z["imu"], z["quat"])
        for s in speeds:
            imu, vel = time_warp(z["imu"], z["vel_body"], z["quat"], s, frame)
            n = len(imu) // WIN
            if n < 2:
                continue
            pred = predict_traj(model, prep_traj(imu, feat), n, L, mean, std)
            true = vel[: n * WIN].reshape(n, WIN, 3).mean(1)
            rows.append(
                {
                    "traj": tid,
                    "frame": frame,
                    "s": s,
                    "AVE": float(np.linalg.norm(pred - true, axis=1).mean()),
                    "speed_pred": float(np.linalg.norm(pred, axis=1).mean()),
                    "speed_true": float(np.linalg.norm(true, axis=1).mean()),
                }
            )
    df = pd.DataFrame(rows)
    g = df.groupby("s")
    return pd.DataFrame(
        {"AVE": g["AVE"].mean(), "speed_ratio": g["speed_pred"].sum() / g["speed_true"].sum(), "n": g.size()}
    )


ROT_CHECK = {"none": None, "pitch45": ("y", 45.0), "roll45": ("x", 45.0), "yaw90": ("z", 90.0)}


def rot_check(model, feat, L, mean, std, Xva, iva):
    """Mount-rotation check: body-frame val recordings with the IMU (and target) rotated by fixed mount rotations;
    mean per-recording AVE per platform (drones: drone_val_0000-0008, the body-frame ones)."""
    from scipy.spatial.transform import Rotation

    rows = []
    for tid, pos in iva.groupby("traj_id", sort=False).indices.items():
        platform = iva["platform"].iloc[pos[0]]
        if platform == "drone":
            z = load_traj("val", tid, platform)
            if frame_from_motion(z["imu"], z["quat"], z["ts"], z["vel_body"]) != "body":
                continue
        raw = Xva[pos].reshape(-1, 6)
        true = iva[["vx", "vy", "vz"]].to_numpy(np.float32)[pos]
        for name, spec in ROT_CHECK.items():
            R = np.eye(3, dtype=np.float32)
            if spec is not None:
                R = Rotation.from_euler(spec[0], spec[1], degrees=True).as_matrix().astype(np.float32)
            pred = predict_traj(model, prep_traj(rotate_mount(raw, R), feat), len(pos), L, mean, std)
            rows.append(
                {
                    "platform": platform,
                    "rot": name,
                    "AVE": float(np.linalg.norm(pred - true @ R.T, axis=1).mean()),
                }
            )
    df = pd.DataFrame(rows)
    return df.pivot_table(index="platform", columns="rot", values="AVE", aggfunc="mean")[list(ROT_CHECK)]


def final_eval(model, a, feat, mean, std, out, iva, cva, sol, header, ho=None):
    """Write val_pred.csv, test_submission.csv, report.txt and extra.json for the loaded (best) model.

    ho: (index, prepared inputs, solution) of the --exclude recordings, scored as a second held-out set."""
    Li = a.infer_L or a.L
    vpred, vdense = predict_split(model, iva, cva, Li, mean, std, mode="dense")
    vpred.to_csv(out / "val_pred.csv", index=False)
    d = score_detailed(vpred, sol)
    lines = [f"{header}\n{format_report(d)}\n"]
    extra = {"val_score": d["score"]}
    if ho is not None:
        hpred = predict_split(model, ho[0], ho[1], Li, mean, std)
        hpred.to_csv(out / "holdout_pred.csv", index=False)
        dh = score_detailed(hpred, ho[2])
        extra.update(holdout_score=dh["score"], holdout_AVE=dh["AVE"], holdout_ATE20=dh["ATE20"])
        pt = dh["per_traj"].set_index("traj_id")[["n_win", "AVE", "ATE20"]].round(4)
        lines.append(
            f"holdout --exclude {a.exclude} ({len(ho[0])} windows):\n{format_report(dh)}\n{pt.to_string()}\n"
        )
    if not a.no_extras:
        if model.n_sub:
            sweep = {}
            for wgt in (0.25, 0.5, 0.75, 1.0):
                b = vpred.copy()
                b[["vx", "vy", "vz"]] = (1 - wgt) * vpred[["vx", "vy", "vz"]] + wgt * vdense[
                    ["vx", "vy", "vz"]
                ]
                sweep[wgt] = score_detailed(b, sol, check=False)["score"]
            extra["dense_blend"] = sweep
            lines.append(
                "dense-head blend (weight -> val score): "
                + ", ".join(f"{k}: {v:.4f}" for k, v in sweep.items())
            )
        dt = score_detailed(predict_split(model, iva, cva, Li, mean, std, mode="tta"), sol)
        extra["tta_val_score"] = dt["score"]
        lines.append(f"offset TTA {TTA_OFFSETS}: val {dt['score']:.4f} (plain {d['score']:.4f})")
        wc = warp_check(model, feat, Li, mean, std)
        extra["warp_check"] = wc.reset_index().to_dict(orient="records")
        lines.append("fast-drone check (val drones replayed at speed s):\n" + wc.round(4).to_string())
        Xva, _ = load_windows("val")
        rc = rot_check(model, feat, Li, mean, std, Xva, iva)
        extra["rot_check"] = rc.reset_index().to_dict(orient="records")
        lines.append(
            "mount-rotation check (body-frame val recordings, mean AVE):\n" + rc.round(4).to_string()
        )
    report = "\n".join(lines) + "\n"
    (out / "report.txt").write_text(report)
    (out / "extra.json").write_text(json.dumps(extra, indent=2))
    print(report, flush=True)

    Xte, ite = load_windows("test")
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    tsub = predict_split(model, ite, prep_split(ite, Xte, feat), Li, mean, std)
    tsub = tsub.set_index("window_id").loc[sample["window_id"]].reset_index()
    assert len(tsub) == len(load_index("test")) and np.isfinite(tsub[["vx", "vy", "vz"]].to_numpy()).all()
    tsub.to_csv(out / "test_submission.csv", index=False, float_format="%.5f")
    print(f"wrote {out / 'test_submission.csv'}", flush=True)


class BatchStream(torch.utils.data.IterableDataset):
    """Endless training batches; with DataLoader workers they are prepared in parallel while the GPU trains.

    Each worker draws from its own RNG stream (seed, worker id), so runs stay reproducible for a given
    number of workers. Trajectory arrays are shared with the workers copy-on-write (fork).
    """

    def __init__(self, trajs, by_platform, a, mean, std, feat, warp, mirror=None, rot=None):
        self.args = (trajs, by_platform, a.chunks, a.L, a.shift, mean, std, feat, warp, mirror, rot)
        self.seed = a.seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, 0 if info is None else info.id + 1])
        trajs, by_platform, B, L, shift, mean, std, feat, warp, mirror, rot = self.args
        while True:
            yield sample_batch(trajs, by_platform, rng, B, L, shift, mean, std, feat, warp, mirror, rot)


def _worker_init(_):
    torch.set_num_threads(1)  # workers do numpy; keep torch from oversubscribing the cores


def batch_loader(stream, workers, pin):
    if workers <= 0:
        return iter(stream)
    loader = torch.utils.data.DataLoader(
        stream,
        batch_size=None,
        num_workers=workers,
        prefetch_factor=4,
        pin_memory=pin,
        persistent_workers=True,
        worker_init_fn=_worker_init,
    )
    return iter(loader)


def _masked_mean(x, m, per_chunk=False):
    """Mean of x over valid (B, L) positions without boolean indexing (no device-to-host sync).

    per_chunk: average within each chunk first, then over chunks, so every sampled chunk (and so every platform,
    which the sampler draws uniformly) weighs the same however many valid windows it has. The pooled mean lets a
    32-window chunk count 3x a 10-window one: short and fast-warped drone flights get less weight than intended.
    """
    m = m.to(x.dtype)
    while m.dim() < x.dim():
        m = m[..., None]
    m = m.expand_as(x)
    if per_chunk:
        dims = tuple(range(1, x.dim()))
        return ((x * m).sum(dims) / m.sum(dims).clamp(min=1)).mean()
    return (x * m).sum() / m.sum().clamp(min=1)


def train_step(model, opt, batch, a, dev, amp_dtype=None, scaler=None):
    """One optimisation step; returns the detached per-window velocity loss. Losses are computed in fp32."""
    x, y, yd, ph, p, lens = batch
    x, y, yd, p = (t.to(dev, non_blocking=True) for t in (x, y, yd, p))
    ph = None if ph is None else ph.to(dev, non_blocking=True)
    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None and dev.type == "cuda"):
        v, logits, dense = model(x, lens, ph)
    v = v.float()
    L = v.shape[1]
    pc = a.loss_norm == "chunk"
    mask = torch.arange(L, device=dev)[None, :] < lens.to(dev, non_blocking=True)[:, None]
    loss_v = _masked_mean(torch.sqrt(((v - y) ** 2).sum(-1) + 1e-6), mask, pc)
    loss = loss_v
    if a.aux:
        ce = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), p.repeat_interleave(L), reduction="none"
        )
        loss = loss + a.aux * _masked_mean(ce.view(-1, L), mask, pc)
        if model.film:
            loss = loss + a.aux * F.cross_entropy(model.last_chunk_logits.float(), p)
    if a.dense:
        loss = loss + a.dense * _masked_mean(torch.sqrt(((dense.float() - yd) ** 2).sum(-1) + 1e-6), mask, pc)
    if a.drift:
        cum = torch.cumsum((v - y) * mask[..., None], dim=1)
        t = torch.arange(1, L + 1, dtype=v.dtype, device=dev)
        loss = loss + a.drift * _masked_mean(
            torch.sqrt((cum**2).sum(-1) + 1e-6) / torch.sqrt(t)[None, :], mask, pc
        )
    opt.zero_grad(set_to_none=True)
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return loss_v.detach()


class WeightEMA:
    """Exponential moving average of the weights and float buffers (BatchNorm statistics).

    One foreach lerp per optimiser step and no host<->device syncs (torch's AveragedModel reads its step
    counter back from the device on every update). The decay warms up as min(decay, (1 + t) / (10 + t)).
    """

    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval()
        self.decay, self.t = decay, 0
        pairs = [
            (e, s)
            for e, s in zip(
                [*self.model.parameters(), *self.model.buffers()], [*model.parameters(), *model.buffers()]
            )
            if e.dtype.is_floating_point
        ]
        for e, _ in pairs:
            e.requires_grad_(False)
        self.dst, self.src = [e for e, _ in pairs], [s for _, s in pairs]

    @torch.no_grad()
    def update(self):
        self.t += 1
        torch._foreach_lerp_(self.dst, self.src, 1 - min(self.decay, (1 + self.t) / (10 + self.t)))


def setup_backends(a):
    """Precision / autotuning switches; returns (autocast dtype or None, GradScaler or None)."""
    torch.backends.cuda.matmul.allow_tf32 = bool(a.tf32)
    torch.backends.cudnn.allow_tf32 = bool(a.tf32)
    torch.backends.cudnn.benchmark = bool(a.cudnn_benchmark)
    amp = {"off": None, "bf16": torch.bfloat16, "fp16": torch.float16}[a.amp]
    scaler = torch.amp.GradScaler("cuda") if a.amp == "fp16" else None
    return amp, scaler


def build_model(a, feat):
    w = getattr(a, "enc_width", 1)
    return ContextModel(
        channels=tuple(c * w for c in (32, 48, 64, 96)),
        hidden=a.hidden,
        dropout=a.dropout,
        n_phys=feat.n_phys,
        n_sub=N_SUB if a.dense else 0,
        in_ch=feat.in_ch,
        tokens=getattr(a, "tokens", 1),
        film=getattr(a, "film", False),
        seq=getattr(a, "seq", "gru"),
        layers=getattr(a, "seq_layers", 2),
        heads=getattr(a, "heads", 8),
        token_mix=getattr(a, "token_mix", "seq"),
        amp_scope=getattr(a, "amp_scope", "all"),
        enc_arch=getattr(a, "enc_arch", "base"),
    )


def init_model(a, feat):
    """Build the model and take the encoder + normalisation from --init (if given). Returns (model, mean, std)."""
    if getattr(a, "enc_arch", "base") != "base" and a.enc_width != 1:
        raise SystemExit("--enc-width scales only the base encoder; the dilated layout has fixed widths")
    model = build_model(a, feat)
    if (
        a.init and a.init != "none"
    ):  # "none": train the encoder from scratch (the Modal launcher always passes --init)
        init = REPO / a.init
        norm = np.load(init / "norm.npz")
        mean, std = norm["mean"][0], norm["std"][0]
        cfg = init / "config.json"  # window inits record their encoder layout; older ones have none ("base")
        init_arch = json.loads(cfg.read_text()).get("arch", "base") if cfg.exists() else "base"
        enc_arch = getattr(a, "enc_arch", "base")
        if a.enc_width == 1 and init_arch != enc_arch:
            raise SystemExit(f"--init {a.init} has encoder layout {init_arch!r}, the model {enc_arch!r}")
        if a.enc_width == 1:  # a wider encoder cannot take the small one's weights: it starts fresh
            sd = {
                k[len("encoder.") :]: v
                for k, v in torch.load(init / "best.pt", map_location="cpu").items()
                if k.startswith("encoder.")
            }
            stem = sd["stem.0.weight"]  # (C0, 6, 7): extra input channels start at zero, init unchanged
            if stem.shape[1] < feat.in_ch:
                sd["stem.0.weight"] = torch.cat(
                    [stem, stem.new_zeros(stem.shape[0], feat.in_ch - stem.shape[1], stem.shape[2])], 1
                )
            model.encoder.load_state_dict(sd)
    else:
        Xtr, _ = load_windows("train")
        mean, std = Xtr.mean((0, 1)), Xtr.std((0, 1))
    return model, mean, std


def _cpu_model():
    """CPU model name: the GPU step is close to the CPU's kernel-launch speed, so a slow host shows in s/epoch."""
    try:
        head = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    except OSError:
        return "unknown"
    info = {k.strip(): v.strip() for k, v in (ln.split(":", 1) for ln in head.splitlines() if ":" in ln)}
    keys = ("vendor_id", "cpu family", "model", "cpu MHz")
    return info.get("model name") or " ".join(f"{k} {info[k]}" for k in keys if k in info) or "unknown"


def main():
    a = parse()
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    out = REPO / "experiments" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    feat = Feat(a)

    model, mean, std = init_model(a, feat)
    np.savez(out / "norm.npz", mean=mean[None], std=std[None])

    warp_platforms = tuple(a.warp_platforms.split(",")) if a.warp_p > 0 else ()

    exclude = holdout_ids(a.exclude)
    trajs = load_train_trajs(
        feat, ("train", "val") if a.train_on_val else ("train",), warp_platforms, exclude
    )
    warp = (
        (a.warp_p, a.warp_min, a.warp_max, "mframe" if a.warp_frame == "motion" else "frame")
        if a.warp_p > 0
        else None
    )
    mirror_ids = tuple(PLATFORMS.index(q) for q in a.mirror_platforms.split(","))
    mirror = (a.mirror_p, mirror_ids) if a.mirror_p > 0 else None
    rot = (a.rot_p, np.radians(a.rot_max)) if a.rot_p > 0 else None
    by_platform = []
    for p in range(4):
        ids = [i for i, t in enumerate(trajs) if t["p"] == p]
        n = np.ones(len(ids)) if a.traj_uniform else np.array([trajs[i]["n"] for i in ids], float)
        by_platform.append((ids, n / n.sum()))
    steps = sum(t["n"] for t in trajs) // (a.chunks * a.L)

    Xva, iva = load_windows("val")
    cva = prep_split(iva, Xva, feat)
    sol = load_solution("val")
    Li = a.infer_L or a.L
    ho = None
    if exclude:  # the held-out train recordings: a second held-out set, scored but never used to select
        Xtr, itr = load_windows("train")
        m = itr["traj_id"].isin(exclude).to_numpy()
        iho = itr[m].reset_index(drop=True)
        solho = load_solution("train")
        ho = (
            iho,
            prep_split(iho, Xtr[m], feat),
            solho[solho["traj_id"].isin(exclude)].reset_index(drop=True),
        )

    dev = torch.device(a.device)
    model.to(dev)
    amp_dtype, scaler = setup_backends(a)
    # --enc-lr-mult < 1: the (pretrained) encoder learns at a fraction of the peak rate, the rest at the full rate
    mult = getattr(a, "enc_lr_mult", 1.0)
    enc_params = list(model.encoder.parameters())
    enc_ids = {id(q) for q in enc_params}
    groups = [
        {"params": enc_params, "lr": a.lr * mult},
        {"params": [q for q in model.parameters() if id(q) not in enc_ids], "lr": a.lr},
    ]
    opt = torch.optim.AdamW(
        groups, lr=a.lr, weight_decay=a.wd, fused=bool(a.fused_adam) and dev.type == "cuda"
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[a.lr * mult, a.lr], total_steps=a.epochs * steps, pct_start=0.1
    )
    ema = WeightEMA(model, a.ema) if a.ema > 0 else None
    eval_model = ema.model if ema is not None else model  # the weights that are scored, kept and submitted
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"{a.name}: {n_params:,} params, {steps} steps/epoch of {a.chunks}x{a.L}, in_ch {feat.in_ch}, "
        f"n_phys {feat.n_phys}, shift={a.shift}, workers {a.workers}, "
        f"{torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}, host CPU {_cpu_model()}",
        flush=True,
    )

    batches = batch_loader(
        BatchStream(trajs, by_platform, a, mean, std, feat, warp, mirror, rot),
        a.workers,
        pin=dev.type == "cuda",
    )
    log, best = [], (np.inf, None)
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot = torch.zeros((), device=dev)
        wait = 0.0  # seconds this epoch spent waiting for the batch workers
        for _ in range(steps):
            tw = time.perf_counter()
            batch = next(batches)
            wait += time.perf_counter() - tw
            tot += train_step(model, opt, batch, a, dev, amp_dtype, scaler)  # no per-step GPU sync
            sched.step()
            if ema is not None:
                ema.update()
        diag = {"wait": wait}
        if dev.type == "cuda":  # allocator retries free cached blocks with a device-wide sync
            diag["alloc_retries"] = torch.cuda.memory_stats(dev).get("num_alloc_retries", 0)
        if not (ep == 1 or ep % a.eval_every == 0 or ep > a.epochs - 10):
            row = {"epoch": ep, "train_ave": tot.item() / steps, "sec": time.time() - t0, **diag}
            log.append(row)
            continue
        d = score_detailed(predict_split(eval_model, iva, cva, Li, mean, std), sol, check=False)
        if ema is not None:
            diag["val_raw"] = score_detailed(predict_split(model, iva, cva, Li, mean, std), sol, check=False)[
                "score"
            ]
        if ho is not None:
            dh = score_detailed(predict_split(eval_model, ho[0], ho[1], Li, mean, std), ho[2], check=False)
            diag.update(ho_score=dh["score"], ho_AVE=dh["AVE"], ho_ATE20=dh["ATE20"])
        row = {
            "epoch": ep,
            "train_ave": tot.item() / steps,
            "val_score": d["score"],
            "val_AVE": d["AVE"],
            "val_ATE20": d["ATE20"],
            "sec": time.time() - t0,
            **diag,
            **{f"AVE_{q}": d["per_platform"].loc[q, "AVE"] for q in PLATFORMS},
        }
        log.append(row)
        pd.DataFrame(log).to_csv(out / "log.csv", index=False)
        print(
            " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
            flush=True,
        )
        if a.train_on_val or d["score"] < best[0]:  # trained on val: its score can't select, keep the last
            best = (d["score"], ep)
            torch.save(eval_model.state_dict(), out / "best.pt")

    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    held = "VAL WAS TRAINED ON (not held out), last epoch kept" if a.train_on_val else f"best epoch {best[1]}"
    final_eval(
        model,
        a,
        feat,
        mean,
        std,
        out,
        iva,
        cva,
        sol,
        f"{a.name}: {held} of {a.epochs}, {n_params:,} params",
        ho,
    )


if __name__ == "__main__":
    main()
