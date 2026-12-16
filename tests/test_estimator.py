"""The whole-recording estimator must recover the truth from a miscalibrated, noisy network on synthetic motion."""

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from timu.data import FS, WIN
from timu.estimator import Sigmas, estimate, factors


def _synthetic(n=120, seed=1, b_a=(0.0, 0.0, 0.0)):
    rng = np.random.default_rng(seed)
    t = np.arange(n * WIN) / FS
    # turning left and right with changing speed: a constant turn rate would make a network offset/scale
    # indistinguishable from an accelerometer bias (only the priors would separate them)
    eul = np.stack([2.0 * np.sin(0.2 * t), 0.15 * np.sin(0.7 * t), 0.1 * np.cos(0.5 * t)], 1)
    R = Rot.from_euler("ZYX", eul).as_matrix()  # body -> world
    vb = np.stack([4 + 2 * np.sin(0.3 * t), 0.3 * np.sin(1.1 * t), 0.1 * np.cos(0.9 * t)], 1)
    aw = np.gradient(np.einsum("tij,tj->ti", R, vb), 1 / FS, axis=0)
    f = np.einsum("tji,tj->ti", R, aw + [0, 0, 9.81]) + np.asarray(b_a)
    Om = np.einsum("tji,tjk->tik", R, np.gradient(R, 1 / FS, axis=0))
    raw = np.c_[f, np.stack([Om[:, 2, 1], Om[:, 0, 2], Om[:, 1, 0]], 1)]
    up = np.einsum("tji,j->ti", R, [0, 0, 1.0])[np.arange(n) * WIN + WIN // 2]
    return rng, raw, vb.reshape(n, WIN, 3).mean(1), up


def test_estimator_removes_noise():
    rng, raw, vbar, up = _synthetic()
    vhat = vbar + rng.normal(0, 0.3, vbar.shape)
    out = estimate(factors(raw, len(vbar)), vhat, up, Sigmas(meas=0.3, v=0.02, g=0.02, g0=3.0))
    assert (
        np.linalg.norm(out["vbar"] - vbar, axis=1).mean() < 0.45 * np.linalg.norm(vhat - vbar, axis=1).mean()
    )


def test_estimator_recovers_network_scale_rotation_offset_and_accel_bias():
    rng, raw, vbar, up = _synthetic(b_a=(0.1, -0.05, 0.08))
    th, ds, bv = np.array([0.0, 0.0, 0.08]), 0.1, np.array([0.2, -0.1, 0.0])
    # network = distorted truth + noise: vhat = (1 + ds) R(th) vbar + bv + noise
    vhat = (1 + ds) * Rot.from_rotvec(th).apply(vbar) + bv + rng.normal(0, 0.1, vbar.shape)
    out = estimate(
        factors(raw, len(vbar)),
        vhat,
        up,
        Sigmas(meas=0.1, v=0.02, g=0.02, g0=3.0, ba=0.3, th=0.3, s=0.3, bv=0.5),
    )
    err_net = np.linalg.norm(vhat - vbar, axis=1).mean()
    assert np.linalg.norm(out["vbar"] - vbar, axis=1).mean() < 0.2 * err_net
    # scale and yaw are observable from turns and speed changes (roll about the velocity axis is not)
    assert abs(out["ds"] - ds) < 0.05 and abs(out["theta"][2] - th[2]) < 0.04
