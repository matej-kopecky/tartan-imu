"""Loading the competition data.

Layout under DATA_DIR (default <repo>/data/raw, override with TIMU_DATA):
    train/<platform>/<traj_id>.npz   imu(N,6) ts(N) pos(N,3) quat(N,4, xyzw) vel_body(N,3) platform_id fs
    val/<platform>/<traj_id>.npz     same as train
    test/<traj_id>.npz               imu ts fs only (platform-anonymized)
    index/{train,val,test}_windows.csv, index/{train,val}_targets.csv, sample_submission.csv

A window is imu[k*200:(k+1)*200] (1.0 s, non-overlapping); its target is the mean body-frame velocity.
"""

import os
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("TIMU_DATA", REPO / "data" / "raw"))
PROCESSED_DIR = REPO / "data" / "processed"

PLATFORMS = ("car", "dog", "drone", "human")  # platform_id 0..3 in the npz files
WIN = 200
FS = 200.0
SPLITS = ("train", "val", "test")

# Train recordings that can be kept out of training and scored as a second held-out set (--exclude NAME).
# racing: the racing-drone flights drone_train_0027-0042, eight physical flights x two IMUs (each pair stays
# together). drone_train_0019-0026 (four more racing flights) stay in train, so the family is seen but these
# flights are not, as on test. Val has only two racing flights (drone_val_0005-0008).
# racing: drone-A racing IMUs. dB0-dB3: the world-frame drone-B recordings in four contiguous id blocks, cut so that
# no near-repeat trajectory (GT body velocity within 30 %) crosses a block (fold networks for out-of-fold predictions)
_DB_BLOCKS = ((43, 115), (115, 171), (171, 227), (227, 289))
HOLDOUTS = {
    "racing": tuple(f"drone_train_{i:04d}" for i in range(27, 43)),
    "slowA": tuple(f"drone_train_{i:04d}" for i in range(19)),  # drone-A slow family (0.008 m/s^2 accel step)
    **{f"dB{k}": tuple(f"drone_train_{i:04d}" for i in range(a, b)) for k, (a, b) in enumerate(_DB_BLOCKS)},
}


def holdout_ids(spec: str | None) -> tuple[str, ...]:
    """--exclude value -> train traj_ids: a HOLDOUTS name or a comma-separated list of ids."""
    if not spec:
        return ()
    ids = HOLDOUTS.get(spec) or tuple(s.strip() for s in spec.split(",") if s.strip())
    missing = set(ids) - set(load_index("train")["traj_id"])
    if missing:
        raise ValueError(f"--exclude: not train trajectories: {sorted(missing)}")
    return ids


def traj_path(split: str, traj_id: str, platform: str | None = None) -> Path:
    if split == "test":
        return DATA_DIR / "test" / f"{traj_id}.npz"
    if platform is None:
        platform = traj_id.split("_")[0]
    return DATA_DIR / split / platform / f"{traj_id}.npz"


def load_traj(split: str, traj_id: str, platform: str | None = None) -> dict[str, np.ndarray]:
    with np.load(traj_path(split, traj_id, platform), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@cache
def load_index(split: str) -> pd.DataFrame:
    """Window index for a split, with targets (vx, vy, vz) joined for train/val. Sorted by traj, win_idx."""
    idx = pd.read_csv(DATA_DIR / "index" / f"{split}_windows.csv")
    tpath = DATA_DIR / "index" / f"{split}_targets.csv"
    if tpath.exists():
        idx = idx.merge(pd.read_csv(tpath), on="window_id", how="left", validate="1:1")
    return idx.sort_values(["traj_id", "win_idx"]).reset_index(drop=True)


def iter_trajs(split: str):
    """Yield (traj_id, platform_or_None, index_rows, npz_dict) per trajectory."""
    idx = load_index(split)
    for traj_id, rows in idx.groupby("traj_id", sort=True):
        platform = rows["platform"].iloc[0] if "platform" in rows else None
        yield traj_id, platform, rows, load_traj(split, traj_id, platform)


def load_windows(split: str, cache: bool = True) -> tuple[np.ndarray, pd.DataFrame]:
    """All windows of a split as X (n_win, 200, 6) float32, aligned row-for-row with load_index(split).

    Cached to data/processed/<split>_X.npy after the first call.
    """
    idx = load_index(split)
    cpath = PROCESSED_DIR / f"{split}_X.npy"
    if cache and cpath.exists():
        X = np.load(cpath)
        if len(X) == len(idx):
            return X, idx
    X = np.empty((len(idx), WIN, 6), dtype=np.float32)
    pos = 0
    for _, _, rows, z in iter_trajs(split):
        imu = z["imu"]
        for k in rows["win_idx"].to_numpy():
            X[pos] = imu[k * WIN : (k + 1) * WIN]
            pos += 1
    assert pos == len(idx)
    if cache:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cpath, X)
    return X, idx


def targets(idx: pd.DataFrame) -> np.ndarray:
    return idx[["vx", "vy", "vz"]].to_numpy(np.float32)
