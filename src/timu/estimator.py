"""Per-recording physics estimator (after the 1st-place "Marco" smoother): whole-recording least squares that fuses
the network's window velocities with body-frame IMU kinematics and calibrates the NETWORK, not the IMU.

Unknowns: per window k the body velocity v_k and gravity vector g_k (body frame, pointing down, |g| ~ 9.81) at the
window's mid sample; shared over the recording the accelerometer bias b_a, and a calibration of the network's
prediction: small rotation theta, scale ds and offset b_v (vhat ~ true + theta x true + ds true + b_v: the network
is modelled as a distorted copy of the truth, so its noise sits on the measured side; putting the distortion on
vhat instead biases the fitted scale toward shrinkage, errors-in-variables).

Factors (linear given a reference vbar for the calibration terms; estimate() iterates, Gauss-Newton style):
    network     vhat_k = vbar_k + theta x vbar_k + ds vbar_k + b_v, vbar_k = mean_t v(t)   (sigma_meas)
                (exact window-mean factor: v(t) propagated from the mid by the gyro and accelerometer)
    dynamics    v_{k+1} = Phi_k (v_k + D g_k) + a_k - B_k b_a                                     (sigma_v)
    gravity     g_{k+1} = Phi_k g_k                                                              (sigma_g)
    gravity prior  g_k = -9.81 * (low-passed up direction)                                        (sigma_g0)
    priors      b_a, theta, ds, b_v ~ 0                                       (sigma_ba, sigma_th, sigma_s, sigma_bv)

Only for body-frame sensors (accel and gyro in the body axes); world-frame drone IMUs follow another law.
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from timu.data import FS, WIN
from timu.integration import _cumprod_quat, quat_exp, quat_to_R

G = 9.81


@dataclass(frozen=True)
class Sigmas:
    meas: float = 0.2  # network window velocity, m/s
    v: float = 0.1  # velocity process noise per 1-s step, m/s
    g: float = 0.05  # gravity transport noise per step, m/s^2
    g0: float = 2.0  # per-window gravity prior from the low-passed accelerometer, m/s^2
    ba: float = 0.1  # accelerometer bias prior, m/s^2
    th: float = 0.1  # network rotation prior, rad
    s: float = 0.1  # network scale prior
    bv: float = 0.1  # network offset prior, m/s


@dataclass(frozen=True)
class Factors:
    """IMU-derived quantities of one recording (n windows)."""

    Phi: np.ndarray  # (n-1,3,3) body(mid k) -> body(mid k+1)
    a: np.ndarray  # (n-1,3) specific-force velocity change between mids, body frame k+1
    B: np.ndarray  # (n-1,3,3) how a constant body accel bias enters that change
    Am: np.ndarray  # (n,3,3) window mean of v(t) = Am v_k + Tm g_k + cm - Bm b_a
    Tm: np.ndarray  # (n,3,3)
    cm: np.ndarray  # (n,3)
    Bm: np.ndarray  # (n,3,3)
    D: float  # seconds between mids


def factors(raw: np.ndarray, n: int, dt: float = 1 / FS) -> Factors:
    """raw: (n*WIN, 6) SI samples. Gyro integrated over the whole recording; only relative rotations are used."""
    x = raw[: n * WIN].astype(np.float64)
    f, w = x[:, :3], x[:, 3:]
    dq = quat_exp(0.5 * (w[:-1] + w[1:]) * dt)
    R = quat_to_R(_cumprod_quat(np.concatenate([np.array([[0.0, 0.0, 0.0, 1.0]]), dq])))  # body(t) -> frame 0
    T = len(x)
    C = np.concatenate(
        [np.zeros((1, 3)), np.cumsum(np.einsum("tij,tj->ti", R, f), axis=0) * dt]
    )  # C[i]=sum_{j<i}
    CR = np.concatenate([np.zeros((1, 3, 3)), np.cumsum(R, axis=0) * dt])
    mids = np.arange(n) * WIN + WIN // 2
    Rm = R[mids]
    Phi = np.einsum("kji,kjl->kil", Rm[1:], Rm[:-1])
    a = np.einsum("kji,kj->ki", Rm[1:], C[mids[1:]] - C[mids[:-1]])
    B = np.einsum("kji,kjl->kil", Rm[1:], CR[mids[1:]] - CR[mids[:-1]])
    # window means: v(t) = R_t^T [R_m v + (C(t) - C(m)) + R_m g (t - t_m) - (CR(t) - CR(m)) b_a]
    k_of = np.arange(T) // WIN
    m_of = mids[k_of]
    RtT = np.transpose(R, (0, 2, 1))
    rel = np.einsum("tij,tjk->tik", RtT, Rm[k_of])  # R_t^T R_m
    tau = (np.arange(T) - m_of) * dt
    Am = rel.reshape(n, WIN, 3, 3).mean(1)
    Tm = (rel * tau[:, None, None]).reshape(n, WIN, 3, 3).mean(1)
    cm = np.einsum("tij,tj->ti", RtT, C[np.arange(T)] - C[m_of]).reshape(n, WIN, 3).mean(1)
    Bm = np.einsum("tij,tjk->tik", RtT, CR[np.arange(T)] - CR[m_of]).reshape(n, WIN, 3, 3).mean(1)
    return Factors(Phi, a, B, Am, Tm, cm, Bm, WIN * dt)


def _skew(v):
    """(n,3) -> (n,3,3) cross-product matrices: [v]x u = v x u."""
    z = np.zeros(len(v))
    return np.stack(
        [
            np.stack([z, -v[:, 2], v[:, 1]], 1),
            np.stack([v[:, 2], z, -v[:, 0]], 1),
            np.stack([-v[:, 1], v[:, 0], z], 1),
        ],
        1,
    )


def solve(
    F: Factors,
    vhat: np.ndarray,
    up: np.ndarray,
    s: Sigmas,
    vref: np.ndarray | None = None,
    w_meas: np.ndarray | None = None,
):
    """One linear solve. vhat (n,3) network window velocities; up (n,3) unit up direction per window (body frame)
    for the gravity prior; vref (n,3) current estimate of the true window means, used in the calibration terms
    (None: calibration frozen at zero); w_meas (n,) optional per-window weights on the network factor (IRLS).

    Returns dict: vbar (n,3) estimated window means, vcal (n,3) the network with its fitted distortion removed,
    shared b_a, theta, ds, b_v, and g (n,3).
    """
    if vref is None:
        s = Sigmas(**{**s.__dict__, "th": 1e-9, "s": 1e-9, "bv": 1e-9})
        vref = vhat
    n = len(vhat)
    nv, ng = 3 * n, 3 * n
    iba, ith, ids, ibv = nv + ng, nv + ng + 3, nv + ng + 6, nv + ng + 7
    N = nv + ng + 10
    rows, cols, vals, rhs = [], [], [], []
    r0 = 0

    def block(r, c, M, wgt):
        """Add the (m,3,3) or (m,3) blocks M at row offsets r (m,) and column offsets c (m,), scaled by wgt."""
        M = np.asarray(M)
        if M.ndim == 2:  # (m,3): one column
            M = M[:, :, None]
        _, p, q = M.shape
        rr = (r[:, None, None] + np.arange(p)[None, :, None]) + 0 * np.arange(q)[None, None, :]
        cc = (c[:, None, None] + np.arange(q)[None, None, :]) + 0 * np.arange(p)[None, :, None]
        rows.append(rr.ravel())
        cols.append(cc.ravel())
        vals.append((M * np.asarray(wgt).reshape(-1, 1, 1)).ravel())

    k = np.arange(n)
    wm = (np.ones(n) if w_meas is None else w_meas) / s.meas
    # network factor: Am v + Tm g - Bm b_a - [vref]x theta + vref ds + b_v = vhat - cm
    r = r0 + 3 * k
    I3 = np.broadcast_to(np.eye(3), (n, 3, 3))
    block(r, 3 * k, F.Am, wm)
    block(r, nv + 3 * k, F.Tm, wm)
    block(r, np.full(n, iba), -F.Bm, wm)
    block(r, np.full(n, ith), -_skew(vref), wm)
    block(r, np.full(n, ids), vref, wm)
    block(r, np.full(n, ibv), I3, wm)
    rhs.append(((vhat - F.cm) * wm[:, None]).ravel())
    r0 += 3 * n
    if n > 1:
        k1 = np.arange(n - 1)
        I1 = np.broadcast_to(np.eye(3), (n - 1, 3, 3))
        # dynamics: v_{k+1} - Phi v_k - D Phi g_k + B b_a = a_k
        r = r0 + 3 * k1
        wv = np.full(n - 1, 1 / s.v)
        block(r, 3 * (k1 + 1), I1, wv)
        block(r, 3 * k1, -F.Phi, wv)
        block(r, nv + 3 * k1, -F.D * F.Phi, wv)
        block(r, np.full(n - 1, iba), F.B, wv)
        rhs.append((F.a / s.v).ravel())
        r0 += 3 * (n - 1)
        # gravity transport: g_{k+1} - Phi g_k = 0
        r = r0 + 3 * k1
        wg = np.full(n - 1, 1 / s.g)
        block(r, nv + 3 * (k1 + 1), I1, wg)
        block(r, nv + 3 * k1, -F.Phi, wg)
        rhs.append(np.zeros(3 * (n - 1)))
        r0 += 3 * (n - 1)
    # gravity prior
    r = r0 + 3 * k
    block(r, nv + 3 * k, I3, np.full(n, 1 / s.g0))
    rhs.append((-G * up / s.g0).ravel())
    r0 += 3 * n
    # priors on the shared block
    for i0, m, sig in ((iba, 3, s.ba), (ith, 3, s.th), (ids, 1, s.s), (ibv, 3, s.bv)):
        rows.append(r0 + np.arange(m))
        cols.append(i0 + np.arange(m))
        vals.append(np.full(m, 1 / sig))
        rhs.append(np.zeros(m))
        r0 += m
    J = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r0, N))
    y = np.concatenate(rhs)
    xs = spsolve((J.T @ J).tocsc(), J.T @ y)
    v, g = xs[:nv].reshape(n, 3), xs[nv : nv + ng].reshape(n, 3)
    ba, th, ds, bv = xs[iba : iba + 3], xs[ith : ith + 3], xs[ids], xs[ibv : ibv + 3]
    vbar = (
        np.einsum("kij,kj->ki", F.Am, v)
        + np.einsum("kij,kj->ki", F.Tm, g)
        + F.cm
        - np.einsum("kij,j->ki", F.Bm, ba)
    )
    vcal = vhat - np.cross(th, vref) - ds * vref - bv
    return {"vbar": vbar, "vcal": vcal, "b_a": ba, "theta": th, "ds": float(ds), "b_v": bv, "g": g}


def estimate(F: Factors, vhat: np.ndarray, up: np.ndarray, s: Sigmas, iters: int = 3, w_meas=None):
    """Calibration frozen first, then `iters` re-linearisations of the calibration terms around the last vbar."""
    out = solve(F, vhat, up, s, None, w_meas)
    for _ in range(iters):
        out = solve(F, vhat, up, s, out["vbar"], w_meas)
    return out
