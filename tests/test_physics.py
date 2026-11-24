"""The body-law fit must recover an exactly IMU-consistent velocity from noisy predictions."""

import numpy as np

from timu.data import FS, WIN
from timu.physics import body_fit


def test_body_fit_recovers_truth():
    rng = np.random.default_rng(0)
    m = 16
    t = np.arange(m * WIN) / FS
    v = np.stack(
        [3 + np.sin(0.5 * t), 0.5 * np.cos(0.3 * t), np.zeros_like(t)], 1
    )  # body velocity, no rotation
    a = np.gradient(v, 1 / FS, axis=0)
    imu = np.zeros((len(t), 6))
    imu[:, :3] = a + [0.0, 0.0, 9.81]  # level body: specific force = a + gravity reaction
    vbar = v.reshape(m, WIN, 3).mean(1)
    vhat = vbar + rng.normal(0, 0.3, vbar.shape)  # noisy "network"
    prop, res = body_fit(imu, vhat)
    assert np.abs(prop - vbar).mean() < 0.45 * np.abs(vhat - vbar).mean()  # fit removes most of the noise
    assert 0.3 < res < 0.7  # ~ sqrt(3) * 0.3: the residual measures the prediction noise


def test_gv_smoother_removes_noise_on_tilted_turning_body():
    from scipy.spatial.transform import Rotation as Rot

    from timu.physics import gv_smooth, gv_transitions

    rng = np.random.default_rng(1)
    n = 60
    t = np.arange(n * WIN) / FS
    eul = np.stack([0.4 * t, 0.15 * np.sin(0.7 * t), 0.1 * np.cos(0.5 * t)], 1)
    R = Rot.from_euler("ZYX", eul).as_matrix()  # body -> world
    vb = np.stack([4 + np.sin(0.3 * t), 0.3 * np.sin(1.1 * t), 0.1 * np.cos(0.9 * t)], 1)
    aw = np.gradient(np.einsum("tij,tj->ti", R, vb), 1 / FS, axis=0)
    f = np.einsum("tji,tj->ti", R, aw + [0, 0, 9.81])
    Om = np.einsum("tji,tjk->tik", R, np.gradient(R, 1 / FS, axis=0))
    raw = np.c_[f, np.stack([Om[:, 2, 1], Om[:, 0, 2], Om[:, 1, 0]], 1)]
    vbar = vb.reshape(n, WIN, 3).mean(1)
    vhat = vbar + rng.normal(0, 0.3, vbar.shape)
    Phi, a, D = gv_transitions(raw, n)
    g_true = np.einsum("tji,j->ti", R, [0, 0, -9.81])[np.arange(n) * WIN + WIN // 2]
    xs, nis = gv_smooth(vhat, Phi, a, D, g_true + rng.normal(0, 0.5, g_true.shape), 0.3, 0.05, 0.02, 3.0)
    err_net = np.linalg.norm(vhat - vbar, axis=1).mean()
    err_sm = np.linalg.norm(xs - vbar, axis=1).mean()
    assert err_sm < 0.5 * err_net
    assert 0.3 < nis < 1.5
