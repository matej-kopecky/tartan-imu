"""Classical strapdown inertial integration (no learning).

Static alignment from the first second of accelerometer (roll/pitch; yaw is arbitrary and does not
matter for body-frame velocity), orientation propagated by integrating the gyro, specific force
rotated to the world frame, gravity subtracted, integrated to velocity from v0 = 0, rotated back to
the body frame. Optional leak (time constant tau) bounds the drift: v_k = (1 - dt/tau) v_{k-1} + a_k dt.

Quaternions are (x, y, z, w), Hamilton, body-to-world, as in the data files.
"""

import numpy as np
from scipy.signal import lfilter

from timu.data import FS, WIN
from timu.official_metric import _quat_to_R as quat_to_R

__all__ = ["gyro_orientation", "quat_exp", "quat_mul", "quat_to_R", "strapdown_velocity", "window_means"]


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a ⊗ b for (..., 4) arrays in (x, y, z, w) order."""
    x1, y1, z1, w1 = np.moveaxis(a, -1, 0)
    x2, y2, z2, w2 = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    )


def quat_exp(rotvec: np.ndarray) -> np.ndarray:
    """Rotation vector (N, 3) -> unit quaternion (N, 4)."""
    th = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    small = th < 1e-8
    s = np.where(small, 0.5 - th**2 / 48.0, np.sin(th / 2) / np.where(small, 1.0, th))
    return np.concatenate([rotvec * s, np.cos(th / 2)], axis=-1)


def _cumprod_quat(q: np.ndarray) -> np.ndarray:
    """Prefix products q[0] ⊗ q[1] ⊗ ... ⊗ q[i] via a log-depth (Hillis-Steele) scan."""
    q = q.copy()
    off = 1
    while off < len(q):
        q[off:] = quat_mul(q[:-off], q[off:])
        off *= 2
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _align_to_up(f: np.ndarray) -> np.ndarray:
    """Shortest-arc quaternion rotating body vector f onto world +z (static roll/pitch alignment)."""
    u = f / np.linalg.norm(f)
    z = np.array([0.0, 0.0, 1.0])
    c = float(u @ z)
    if c < -1 + 1e-9:  # upside down: rotate pi about x
        return np.array([1.0, 0.0, 0.0, 0.0])
    q = np.concatenate([np.cross(u, z), [1.0 + c]])
    return q / np.linalg.norm(q)


def gyro_orientation(imu: np.ndarray, init_seconds: float = 1.0, dt: float = 1 / FS) -> np.ndarray:
    """Body-to-world rotation matrices (N, 3, 3) from static alignment + gyro integration."""
    n0 = max(1, int(init_seconds * FS))
    q0 = _align_to_up(imu[:n0, :3].mean(0))
    w = imu[:, 3:]
    dq = quat_exp(0.5 * (w[:-1] + w[1:]) * dt)  # trapezoidal increment between samples
    q = _cumprod_quat(np.concatenate([q0[None], dq]))
    return quat_to_R(q)


def strapdown_velocity(
    imu: np.ndarray,
    R: np.ndarray,
    taus: tuple[float | None, ...] = (None,),
    g: float | None = None,
    dt: float = 1 / FS,
) -> list[np.ndarray]:
    """Body-frame velocity (N, 3) for each leak time constant in taus (None = pure integration).

    g: gravity magnitude to subtract; default = |mean accel| over the first second (static alignment).
    """
    f_w = np.einsum("nij,nj->ni", R, imu[:, :3])
    if g is None:
        g = float(np.linalg.norm(imu[: int(FS), :3].mean(0)))
    a_w = f_w - np.array([0.0, 0.0, g])
    out = []
    for tau in taus:
        lam = 1.0 if tau is None else max(0.0, 1.0 - dt / tau)
        v_w = np.cumsum(a_w * dt, axis=0) if lam == 1.0 else lfilter([1.0], [1.0, -lam], a_w * dt, axis=0)
        out.append(np.einsum("nji,nj->ni", R, v_w))
    return out


def window_means(v: np.ndarray, win_idx: np.ndarray) -> np.ndarray:
    """Mean of per-sample velocity over each requested window k = [k*200, (k+1)*200)."""
    n_full = len(v) // WIN
    m = v[: n_full * WIN].reshape(n_full, WIN, 3).mean(1)
    return m[win_idx]
