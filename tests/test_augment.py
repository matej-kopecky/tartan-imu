"""Time warp must be physically exact on a synthetic body-frame turn."""

import numpy as np

from timu.augment import classify_frame, time_warp
from timu.data import FS


def test_time_warp_turn():
    t = np.arange(40 * FS) / FS
    v, om = 3.0, 0.2  # forward speed m/s, yaw rate rad/s
    yaw = om * t
    quat = np.stack([np.zeros_like(t), np.zeros_like(t), np.sin(yaw / 2), np.cos(yaw / 2)], 1)
    imu = np.zeros((len(t), 6))
    imu[:, 1] = v * om  # centripetal, body y
    imu[:, 2] = 9.81
    imu[:, 5] = om
    vel = np.tile([v, 0.0, 0.0], (len(t), 1))
    s = 2.0
    imu2, vel2 = time_warp(imu, vel, quat, s, "body")
    assert abs(len(imu2) - len(t) / s) <= 1
    np.testing.assert_allclose(vel2[:, 0], s * v, atol=1e-5)
    np.testing.assert_allclose(imu2[:, 5], s * om, atol=1e-5)  # yaw rate doubles
    np.testing.assert_allclose(imu2[:, 1], s * v * s * om, atol=1e-4)  # centripetal (s v)(s om) = s^2 v om
    np.testing.assert_allclose(imu2[:, 2], 9.81, atol=1e-4)  # gravity reaction unchanged


def test_classify_frame_tilted():
    n = 4000
    tilt = 0.4  # constant pitch: the two laws predict different gravity reactions
    quat = np.tile([0.0, np.sin(tilt / 2), 0.0, np.cos(tilt / 2)], (n, 1))
    g_body = 9.81 * np.array([-np.sin(tilt), 0.0, np.cos(tilt)])  # R^T e_z g for a pitch about y
    body = np.zeros((n, 6))
    body[:, :3] = g_body
    world = np.zeros((n, 6))
    world[:, 2] = 9.81
    assert classify_frame(body, quat) == "body"
    assert classify_frame(world, quat) == "world"


def test_mount_rotation_is_a_proper_rotation():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_context import random_rotation, rotate_mount

    rng = np.random.default_rng(0)
    for _ in range(20):
        R = random_rotation(rng, np.radians(45))
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-6) and np.isclose(np.linalg.det(R), 1.0, atol=1e-6)
        assert np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))) <= 45 + 1e-3
    raw = rng.normal(size=(5, 6)).astype(np.float32)
    out = rotate_mount(raw, R)
    assert np.allclose(np.linalg.norm(out[:, :3], axis=1), np.linalg.norm(raw[:, :3], axis=1), atol=1e-5)
    assert np.allclose(out[:, 3:], raw[:, 3:] @ R.T)
