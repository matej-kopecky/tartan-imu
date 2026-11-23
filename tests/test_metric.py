"""Loader + local scorer on a synthetic dataset (no competition data needed)."""

import numpy as np
import pandas as pd
import pytest

from timu import data
from timu.metric import build_solution, score, score_detailed


def _yaw_quat(yaw):
    return np.stack([np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2), np.cos(yaw / 2)], axis=1)


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    """One trajectory per platform: constant forward speed on a circle, yaw following the heading."""
    rows, targets, wid = [], [], 0
    for p, (speed, radius) in zip(data.PLATFORMS, [(10, 80), (1, 5), (8, 30), (1.4, 10)]):
        n_win = 60
        n = n_win * data.WIN + 1
        t = np.arange(n) / data.FS
        yaw = speed / radius * t
        pos = np.stack([radius * np.sin(yaw), radius * (1 - np.cos(yaw)), np.zeros(n)], axis=1)
        vel_body = np.tile([speed, 0.0, 0.0], (n, 1))
        d = tmp_path / "val" / p
        d.mkdir(parents=True)
        traj = f"{p}_val_0000"
        np.savez(
            d / f"{traj}.npz",
            imu=np.zeros((n, 6)),
            ts=t,
            pos=pos,
            quat=_yaw_quat(yaw),
            vel_body=vel_body,
            platform_id=data.PLATFORMS.index(p),
            fs=data.FS,
        )
        for k in range(n_win):
            rows.append((wid, p, traj, k))
            targets.append((wid, *vel_body[k * data.WIN : (k + 1) * data.WIN].mean(0)))
            wid += 1
    (tmp_path / "index").mkdir()
    pd.DataFrame(rows, columns=["window_id", "platform", "traj_id", "win_idx"]).to_csv(
        tmp_path / "index" / "val_windows.csv", index=False
    )
    pd.DataFrame(targets, columns=["window_id", "vx", "vy", "vz"]).to_csv(
        tmp_path / "index" / "val_targets.csv", index=False
    )
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data, "PROCESSED_DIR", tmp_path / "processed")
    data.load_index.cache_clear()
    yield data.load_index("val")
    data.load_index.cache_clear()


def _sub(idx, v):
    return pd.DataFrame({"window_id": idx["window_id"], "vx": v[:, 0], "vy": v[:, 1], "vz": v[:, 2]})


def test_loader_shapes(synthetic):
    X, idx = data.load_windows("val", cache=False)
    assert X.shape == (len(idx), data.WIN, 6) and X.dtype == np.float32


def test_gt_beats_zero_and_matches_official(synthetic):
    idx = synthetic
    sol = build_solution("val")
    gt = score_detailed(_sub(idx, idx[["vx", "vy", "vz"]].to_numpy()), sol)
    zero = score_detailed(_sub(idx, np.zeros((len(idx), 3))), sol)
    assert gt["AVE"] == pytest.approx(0.0, abs=1e-9)
    assert gt["ATE20"] < 0.2 * zero["ATE20"]
    assert gt["score"] < zero["score"]
    assert set(gt["per_platform"].index) == set(data.PLATFORMS)
    assert zero["score"] == pytest.approx(score(_sub(idx, np.zeros((len(idx), 3))), sol))


def test_shrinking_hurts(synthetic):
    idx = synthetic
    sol = build_solution("val")
    v = idx[["vx", "vy", "vz"]].to_numpy()
    assert score(_sub(idx, v), sol) < score(_sub(idx, 0.8 * v), sol)
