"""StrapdownTrack (integrate once, read chunks off prefix sums) must equal per-chunk integration."""

import numpy as np
from scipy.spatial.transform import Rotation

from timu.data import FS, WIN
from timu.integration import N_PHYS, StrapdownTrack, _cumprod_quat, chunk_features, quat_exp, quat_to_R


def chunk_features_reference(imu, n, dt=1 / FS):
    """The original per-chunk implementation (integrates the gyro from the chunk start)."""
    x = imu[: n * WIN].astype(np.float64)
    w, f = x[:, 3:], x[:, :3]
    dq = quat_exp(0.5 * (w[:-1] + w[1:]) * dt)
    R = quat_to_R(_cumprod_quat(np.concatenate([np.array([[0.0, 0.0, 0.0, 1.0]]), dq])))
    f_c = np.einsum("tij,tj->ti", R, f)
    g_c = f_c.mean(0)
    v_c = np.cumsum((f_c - g_c) * dt, axis=0)
    mids = np.arange(n) * WIN + WIN // 2
    Rm, vm = R[mids], v_c[mids]
    out = np.zeros((n, N_PHYS))
    out[:, 0:3] = np.einsum("nji,j->ni", Rm, g_c / np.linalg.norm(g_c))
    dv = np.diff(vm, axis=0)
    out[1:, 3:6] = np.einsum("nji,nj->ni", Rm[1:], dv) / 2.0
    out[:-1, 6:9] = np.einsum("nji,nj->ni", Rm[:-1], dv) / 2.0
    rv = Rotation.from_matrix(np.einsum("nji,njk->nik", Rm[:-1], Rm[1:])).as_rotvec()
    out[1:, 9:12], out[:-1, 12:15] = rv, rv
    return out


def _imu(n_samples, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / FS
    imu = rng.normal(0, 0.5, (n_samples, 6))
    imu[:, 2] += 9.81
    imu[:, 3:] += np.stack([np.sin(0.3 * t), np.cos(0.2 * t), 0.8 * np.sin(0.05 * t)], 1)  # large rotations
    return imu


def test_track_matches_per_chunk_integration():
    imu = _imu(300 * WIN + 37)
    track = StrapdownTrack(imu)
    for a, n in [(0, 64), (5 * WIN + 113, 64), (200 * WIN + 7, 40), (17, 1), (250 * WIN, 50)]:
        ref = chunk_features_reference(imu[a:], n)
        got = track.features(a, n)
        np.testing.assert_allclose(got, ref, atol=2e-5, rtol=1e-4)


def test_chunk_features_wrapper():
    imu = _imu(70 * WIN)
    np.testing.assert_allclose(
        chunk_features(imu, 64), chunk_features_reference(imu, 64), atol=2e-5, rtol=1e-4
    )


def test_world_law_features():
    """World-frame IMU (accel = a_w + g e_z, gyro = diag(1,-1,-1) w_world): world features recover the truth."""
    from timu.integration import N_PHYS_WORLD

    n_win = 40
    t = np.arange(n_win * WIN + 1) / FS
    om = 0.4  # world yaw rate, rad/s
    acc_w = np.stack([0.5 * np.cos(0.3 * t), 0.2 * np.sin(0.7 * t), 0.1 * np.sin(1.1 * t)], 1)  # world accel
    imu = np.zeros((len(t), 6))
    imu[:, :3] = acc_w + [0, 0, 9.81]
    imu[:, 5] = -om  # mirrored z
    feats = StrapdownTrack(imu, world=True).features(0, n_win)
    assert feats.shape == (n_win, N_PHYS_WORLD)
    np.testing.assert_allclose(feats[:, :N_PHYS], StrapdownTrack(imu).features(0, n_win), atol=1e-6)
    v = np.cumsum(acc_w, 0) / FS  # true world velocity (up to a constant)
    mids = np.arange(n_win) * WIN + WIN // 2
    dv_true = v[mids[1:]] - v[mids[:-1]]
    dv_true -= acc_w[: n_win * WIN].mean(0) * WIN / FS  # gravity estimate = chunk-mean specific force
    np.testing.assert_allclose(2 * feats[1:, 15:18], dv_true, atol=2e-3)
    np.testing.assert_allclose(feats[1:, 21:24], np.tile([0, 0, om], (n_win - 1, 1)), atol=1e-6)


def test_gravity_channels_static_tilt():
    from timu.integration import gravity_channels

    g = 9.81 * np.array([np.sin(0.3), 0.0, np.cos(0.3)])
    imu = np.zeros((2000, 6))
    imu[:, :3] = g
    ch = gravity_channels(imu)
    np.testing.assert_allclose(ch[:, :3], np.tile(g / 9.81, (2000, 1)), atol=1e-6)
    np.testing.assert_allclose(ch[:, 3:], np.tile(g / 9.81, (2000, 1)), atol=1e-6)
