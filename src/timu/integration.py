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


N_PHYS = 15


def _quat_rotvec(q: np.ndarray) -> np.ndarray:
    """Unit quaternions (n, 4) xyzw -> rotation vectors (n, 3)."""
    q = np.where(q[:, 3:4] < 0, -q, q)
    v, w = q[:, :3], q[:, 3]
    s = np.linalg.norm(v, axis=1)
    k = np.where(s > 1e-12, 2.0 * np.arctan2(s, w) / np.maximum(s, 1e-12), 2.0 / np.maximum(w, 1e-12))
    return v * k[:, None]


class StrapdownTrack:
    """Gyro attitude and specific-force prefix sums for one trajectory, integrated once.

    Every chunk feature below depends on the chunk only through its gravity estimate (the chunk mean of the
    specific force in a fixed frame); the rest is relative rotation between window midpoints and sums of the
    specific force between them. Integrating the whole trajectory once and reading chunks off prefix sums gives
    exactly the per-chunk integration (the chunk-start rotation cancels), at O(windows) cost per chunk.
    """

    def __init__(self, imu: np.ndarray, dt: float = 1 / FS):
        x = np.asarray(imu, dtype=np.float64)
        w = x[:, 3:]
        dq = quat_exp(0.5 * (w[:-1] + w[1:]) * dt)  # same trapezoidal increments as gyro_orientation
        self.q = _cumprod_quat(np.concatenate([np.array([[0.0, 0.0, 0.0, 1.0]]), dq]))  # body(t) -> frame(0)
        F = np.einsum("tij,tj->ti", quat_to_R(self.q), x[:, :3])
        self.CF = np.concatenate([np.zeros((1, 3)), np.cumsum(F, axis=0)])  # CF[i] = sum_{j<i} F_j
        self.dt = dt

    def features(self, a: int, n: int) -> np.ndarray:
        """Features (n, N_PHYS) for the chunk of n windows starting at sample a. See chunk_features."""
        T = n * WIN
        G = (self.CF[a + T] - self.CF[a]) / T  # chunk-mean specific force (gravity reaction), frame(0)
        mids = a + np.arange(n) * WIN + WIN // 2
        qm = self.q[mids]
        Rm = quat_to_R(qm)
        out = np.zeros((n, N_PHYS), np.float64)
        out[:, 0:3] = np.einsum("nji,j->ni", Rm, G / max(np.linalg.norm(G), 1e-9))
        if n > 1:
            # sum over samples m_{k-1}+1 .. m_k of (F - G) dt, frame(0)
            dv = (self.CF[mids[1:] + 1] - self.CF[mids[:-1] + 1] - G * WIN) * self.dt
            out[1:, 3:6] = np.einsum("nji,nj->ni", Rm[1:], dv) / 2.0
            out[:-1, 6:9] = np.einsum("nji,nj->ni", Rm[:-1], dv) / 2.0
            conj = qm[:-1] * np.array([-1.0, -1.0, -1.0, 1.0])
            rv = _quat_rotvec(quat_mul(conj, qm[1:]))  # R_{k-1}^T R_k
            out[1:, 9:12] = rv
            out[:-1, 12:15] = rv
        return out.astype(np.float32)


def chunk_features(imu: np.ndarray, n: int, dt: float = 1 / FS) -> np.ndarray:
    """Strap-down features per window for a chunk of n consecutive windows (raw imu, SI units).

    The gyro is integrated from the chunk start; gravity is estimated as the chunk mean of the specific force in
    that frame (fine over tens of seconds, where net acceleration averages out). Per window k, at its midpoint:
      [0:3]   gravity direction in the body frame (unit vector; a tilt estimate averaged over the chunk)
      [3:6]   gravity-free velocity change from mid(k-1) to mid(k), in body frame k   (/2 m/s; 0 for k = 0)
      [6:9]   same from mid(k) to mid(k+1), in body frame k                           (0 for the last window)
      [9:12]  rotation vector body(k) -> body(k-1) frame change, i.e. of R_{k-1}^T R_k (rad; 0 for k = 0)
      [12:15] rotation vector of R_k^T R_{k+1}                                         (rad; 0 for the last)
    With these, v_k ≈ (R_{k-1}^T R_k)^T v_{k-1} + dv_prev_k: the GRU can carry velocity across seconds.
    For many chunks of one trajectory, build a StrapdownTrack once and call .features(a, n) instead.
    """
    return StrapdownTrack(imu[: n * WIN], dt).features(0, n)
