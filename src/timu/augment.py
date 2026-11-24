"""Training-time helpers that use ground truth (never at inference): sensor-frame classification and time warp.

Most drone recordings store a world-frame IMU (accel = a_world + g e_z, gyro = diag(1,-1,-1) omega_world);
the rest of the data is body-frame (accel = R^T (a_world + g e_z), gyro = omega_body). See docs/winners/README.md.
"""

import numpy as np
from scipy.ndimage import uniform_filter1d

from timu.official_metric import _quat_to_R as quat_to_R

G = 9.81


def gravity_reaction(imu: np.ndarray, quat: np.ndarray, frame: str) -> np.ndarray:
    """Per-sample gravity reaction (N, 3) in the sensor's axes: R^T g e_z (body) or g e_z (world).

    The magnitude is fitted per recording (sensor scale), so that removing it leaves no spurious bias.
    """
    if frame == "world":
        direction = np.tile([0.0, 0.0, 1.0], (len(imu), 1))
    else:
        direction = np.einsum("nji,j->ni", quat_to_R(quat.astype(np.float64)), np.array([0.0, 0.0, 1.0]))
    mag = float(np.mean(np.einsum("ni,ni->n", imu[:, :3].astype(np.float64), direction)))
    return direction * mag


def classify_frame(imu: np.ndarray, quat: np.ndarray) -> str:
    """'body' or 'world': which law the 2-s low-passed accelerometer follows better (needs GT attitude)."""
    f = uniform_filter1d(imu[:, :3].astype(np.float64), 400, axis=0)
    e_body = np.linalg.norm(f - gravity_reaction(imu, quat, "body"), axis=1).mean()
    e_world = np.linalg.norm(f - gravity_reaction(imu, quat, "world"), axis=1).mean()
    return "body" if e_body < e_world else "world"


def time_warp(imu: np.ndarray, vel: np.ndarray, quat: np.ndarray, s: float, frame: str):
    """Replay a recording at speed s: same path and attitude sequence, traversed s times faster.

    Resampled at fractional index tau = i*s; gyro x s, non-gravity specific force x s^2, velocity x s.
    Returns (imu', vel') with len ~ N/s. Exact up to linear interpolation (the gravity reaction is
    interpolated from the GT attitude, so it stays a gravity reaction).
    """
    imu = imu.astype(np.float64)
    vel = vel.astype(np.float64)
    g = gravity_reaction(imu, quat, frame)
    n = len(imu)
    tau = np.arange(int((n - 1) / s) + 1) * s
    i0 = np.floor(tau).astype(int)
    fr = (tau - i0)[:, None]
    i1 = np.minimum(i0 + 1, n - 1)

    def lerp(a):
        return a[i0] * (1 - fr) + a[i1] * fr

    f, w, gv, v = lerp(imu[:, :3]), lerp(imu[:, 3:]), lerp(g), lerp(vel)
    imu_new = np.concatenate([s * s * (f - gv) + gv, s * w], axis=1)
    return imu_new.astype(np.float32), (s * v).astype(np.float32)
