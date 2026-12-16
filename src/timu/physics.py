"""Physics post-processing: fit IMU-consistent velocity curves to the network's window predictions.

The IMU pins down the *shape* of the velocity over seconds very precisely; it cannot give the level (initial
velocity), the gravity direction or the accelerometer bias. The network gives the level but is noisy per window.
Per chunk of consecutive windows we fit the few unknowns of the IMU model to the network's predictions by least
squares and return the IMU-consistent window means ("proposal"). Every trajectory gets the same treatment; how far
to move toward a proposal is decided from the fit residual (see blend), never from a platform label.

Body law (sensor in body axes; gyro integrated from the chunk start, R_t = body(t) -> frame(0)):
    v_b(t) = R_t^T (V0 + A(t) - B(t) b_a + G t),   A(t) = int_0^t R f,  B(t) = int_0^t R
unknowns V0 (velocity at chunk start, frame 0), b_a (accel bias, body), G (gravity + residual, frame 0): linear.
"""

import numpy as np

from timu.data import FS, WIN
from timu.integration import _cumprod_quat, quat_exp, quat_to_R


def _body_design(raw: np.ndarray, m: int, dt: float = 1 / FS):
    """Per-window linear model of the window-mean body velocity: vbar_k = D_k theta + c_k (theta: V0, b_a, G).

    raw: (m*WIN, 6) SI samples of the chunk. Returns D (m, 3, 9) and c (m, 3).
    """
    x = raw.astype(np.float64)
    f, w = x[:, :3], x[:, 3:]
    dq = quat_exp(0.5 * (w[:-1] + w[1:]) * dt)
    R = quat_to_R(_cumprod_quat(np.concatenate([np.array([[0.0, 0.0, 0.0, 1.0]]), dq])))  # (T,3,3)
    T = len(x)
    A = np.cumsum(np.einsum("tij,tj->ti", R, f), axis=0) * dt  # int R f  (T,3)
    B = np.cumsum(R, axis=0) * dt  # int R  (T,3,3)
    t = (np.arange(T) + 1) * dt
    Rt = np.transpose(R, (0, 2, 1))  # R^T
    c = np.einsum("tij,tj->ti", Rt, A)  # R^T A
    D = np.concatenate(
        [Rt, -np.einsum("tij,tjk->tik", Rt, B), Rt * t[:, None, None]], axis=2
    )  # (T,3,9): [R^T, -R^T B, R^T t]
    return D.reshape(m, WIN, 3, 9).mean(1), c.reshape(m, WIN, 3).mean(1)


def body_fit(raw: np.ndarray, vhat: np.ndarray, bias_sigma: float = 0.05, noise_sigma: float = 0.3):
    """Least-squares body-law fit of one chunk to network predictions vhat (m, 3).

    Ridge prior on the accel bias (sigma bias_sigma m/s^2 against prediction noise noise_sigma m/s) keeps
    bias and gravity apart on chunks with little rotation. Returns (proposal (m,3), rms residual).
    """
    m = len(vhat)
    D, c = _body_design(raw, m)
    Aeq = D.reshape(m * 3, 9)
    y = (vhat - c).reshape(m * 3)
    lam = (noise_sigma / bias_sigma) ** 2
    P = np.zeros((9, 9))
    P[3:6, 3:6] = np.eye(3) * lam
    theta = np.linalg.solve(Aeq.T @ Aeq + P + 1e-9 * np.eye(9), Aeq.T @ y)
    prop = np.einsum("kij,j->ki", D, theta) + c
    return prop, float(np.sqrt(np.mean(np.sum((prop - vhat) ** 2, axis=1))))


def chunked(fit, raw: np.ndarray, vhat: np.ndarray, L: int = 16, stride: int = 4):
    """Apply a chunk fit over overlapping chunks of L windows; Hann-weighted average of proposals and residuals.

    Returns (proposal (n,3), residual per window (n,)). Trajectories shorter than L are fitted as one chunk.
    """
    n = len(vhat)
    if n < 3:
        return vhat.copy(), np.full(n, np.inf)
    Lc = min(L, n)
    starts = sorted(set(list(range(0, n - Lc + 1, stride)) + [n - Lc]))
    w = (np.hanning(Lc + 2)[1:-1] + 0.05)[:, None]
    acc, racc, wsum = np.zeros((n, 3)), np.zeros(n), np.zeros((n, 1))
    for s in starts:
        prop, res = fit(raw[s * WIN : (s + Lc) * WIN], vhat[s : s + Lc])
        acc[s : s + Lc] += prop * w
        racc[s : s + Lc] += res * w[:, 0]
        wsum[s : s + Lc] += w
    return acc / wsum, racc / wsum[:, 0]


def body_transitions(raw: np.ndarray, n: int, grav_dir: np.ndarray, dt: float = 1 / FS, g: float = 9.81):
    """Window-mid to window-mid transitions under the body law: v_{k+1} = Phi_k v_k + u_k.

    raw: (n*WIN, 6) samples; grav_dir: (n*WIN, 3) unit up-direction in the body frame per sample (e.g.
    timu.integration.gravity_channels[:, :3]). Phi_k = R_{k+1}^T R_k from the gyro; u_k = the gravity-free
    velocity change between the two mids, expressed in body frame k+1. Returns Phi (n-1,3,3), u (n-1,3).
    """
    x = raw.astype(np.float64)
    f, w = x[:, :3], x[:, 3:]
    dq = quat_exp(0.5 * (w[:-1] + w[1:]) * dt)
    R = quat_to_R(_cumprod_quat(np.concatenate([np.array([[0.0, 0.0, 0.0, 1.0]]), dq])))
    a_frame = np.einsum("tij,tj->ti", R, f - g * grav_dir)  # gravity-free acceleration, frame 0
    C = np.concatenate([np.zeros((1, 3)), np.cumsum(a_frame, axis=0) * dt])  # C[i] = sum_{j<i}
    mids = np.arange(n) * WIN + WIN // 2
    Rm = R[mids]
    Phi = np.einsum("kji,kjl->kil", Rm[1:], Rm[:-1])  # R_{k+1}^T R_k
    u = np.einsum("kji,kj->ki", Rm[1:], C[mids[1:] + 1] - C[mids[:-1] + 1])
    return Phi, u


def rts_smooth(vhat: np.ndarray, Phi: np.ndarray, u: np.ndarray, sig_meas: float, sig_proc: float):
    """Linear Kalman filter + RTS smoother over windows: x_{k+1} = Phi_k x_k + u_k + w, z_k = x_k + n.

    Returns (smoothed (n,3), mean normalised innovation squared per dimension; ~1 when the model fits).
    """
    n = len(vhat)
    Rm, Q = np.eye(3) * sig_meas**2, np.eye(3) * sig_proc**2
    xf, Pf = np.zeros((n, 3)), np.zeros((n, 3, 3))
    xp, Pp = np.zeros((n, 3)), np.zeros((n, 3, 3))
    x, P = vhat[0].copy(), Rm.copy()
    nis = 0.0
    for k in range(n):
        if k > 0:
            x = Phi[k - 1] @ x + u[k - 1]
            P = Phi[k - 1] @ P @ Phi[k - 1].T + Q
        xp[k], Pp[k] = x, P
        S = P + Rm
        r = vhat[k] - x
        if k > 0:
            nis += float(r @ np.linalg.solve(S, r))
        K = P @ np.linalg.inv(S)
        x = x + K @ r
        P = (np.eye(3) - K) @ P
        xf[k], Pf[k] = x, P
    xs = xf.copy()
    for k in range(n - 2, -1, -1):
        G = Pf[k] @ Phi[k].T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xf[k] + G @ (xs[k + 1] - xp[k + 1])
    return xs, nis / max(3 * (n - 1), 1)


def gv_transitions(raw: np.ndarray, n: int, dt: float = 1 / FS):
    """Transitions for the joint velocity + gravity smoother (body law), window mid to window mid.

    In the gyro-integrated frame d(R v)/dt = R f + R g with R g constant, so with Phi_k = R_{k+1}^T R_k and
    a_k = R_{k+1}^T sum R_t f_t dt (specific force only):  g_{k+1} = Phi_k g_k,  v_{k+1} = Phi_k (v_k + g_k D) + a_k,
    D = time between mids. g is the gravity vector in the body frame (points down, |g| ~ 9.81).
    Returns Phi (n-1,3,3), a (n-1,3), D (s).
    """
    x = raw.astype(np.float64)
    f, w = x[:, :3], x[:, 3:]
    dq = quat_exp(0.5 * (w[:-1] + w[1:]) * dt)
    R = quat_to_R(_cumprod_quat(np.concatenate([np.array([[0.0, 0.0, 0.0, 1.0]]), dq])))
    C = np.concatenate([np.zeros((1, 3)), np.cumsum(np.einsum("tij,tj->ti", R, f), axis=0) * dt])
    mids = np.arange(n) * WIN + WIN // 2
    Rm = R[mids]
    Phi = np.einsum("kji,kjl->kil", Rm[1:], Rm[:-1])
    a = np.einsum("kji,kj->ki", Rm[1:], C[mids[1:] + 1] - C[mids[:-1] + 1])
    return Phi, a, WIN * dt


def gv_smooth(vhat, Phi, a, D, g0, sig_meas, sig_v, sig_g, sig_g0):
    """Kalman + RTS over state [v (3), g (3)]: network velocity measurements, a weak prior on gravity (g0, e.g.
    -9.81 x the filtered up-direction at each window mid; sigma sig_g0), process noise sig_v / sig_g per step.

    Returns (smoothed v (n,3), mean NIS per velocity dimension).
    """
    n = len(vhat)
    I3, Z3 = np.eye(3), np.zeros((3, 3))
    H = np.block([[I3, Z3], [Z3, I3]])  # measure v (network) and g (prior)
    Rm = np.diag([sig_meas**2] * 3 + [sig_g0**2] * 3)
    Q = np.diag([sig_v**2] * 3 + [sig_g**2] * 3)
    xf, Pf, xp, Pp = np.zeros((n, 6)), np.zeros((n, 6, 6)), np.zeros((n, 6)), np.zeros((n, 6, 6))
    Fs = np.zeros((max(n - 1, 0), 6, 6))
    x = np.concatenate([vhat[0], g0[0]])
    P = np.diag([sig_meas**2] * 3 + [sig_g0**2] * 3)
    nis = 0.0
    for k in range(n):
        if k > 0:
            Fk = np.block([[Phi[k - 1], Phi[k - 1] * D], [Z3, Phi[k - 1]]])
            Fs[k - 1] = Fk
            x = Fk @ x + np.concatenate([a[k - 1], np.zeros(3)])
            P = Fk @ P @ Fk.T + Q
        xp[k], Pp[k] = x, P
        z = np.concatenate([vhat[k], g0[k]])
        S = H @ P @ H.T + Rm
        r = z - H @ x
        if k > 0:
            nis += float(r[:3] @ np.linalg.solve(S[:3, :3], r[:3]))
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ r
        P = (np.eye(6) - K @ H) @ P
        xf[k], Pf[k] = x, P
    xs = xf.copy()
    for k in range(n - 2, -1, -1):
        G = Pf[k] @ Fs[k].T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xf[k] + G @ (xs[k + 1] - xp[k + 1])
    return xs[:, :3], nis / max(3 * (n - 1), 1)


def cal_transitions(raw: np.ndarray, n: int, dt: float = 1 / FS):
    """gv_transitions plus B_k = R_{k+1}^T sum R_t dt (how a constant body-frame accel bias enters v_{k+1})."""
    x = raw.astype(np.float64)
    f, w = x[:, :3], x[:, 3:]
    dq = quat_exp(0.5 * (w[:-1] + w[1:]) * dt)
    R = quat_to_R(_cumprod_quat(np.concatenate([np.array([[0.0, 0.0, 0.0, 1.0]]), dq])))
    C = np.concatenate([np.zeros((1, 3)), np.cumsum(np.einsum("tij,tj->ti", R, f), axis=0) * dt])
    CR = np.concatenate([np.zeros((1, 3, 3)), np.cumsum(R, axis=0) * dt])
    mids = np.arange(n) * WIN + WIN // 2
    Rm = R[mids]
    Phi = np.einsum("kji,kjl->kil", Rm[1:], Rm[:-1])
    a = np.einsum("kji,kj->ki", Rm[1:], C[mids[1:] + 1] - C[mids[:-1] + 1])
    B = np.einsum("kji,kjl->kil", Rm[1:], CR[mids[1:] + 1] - CR[mids[:-1] + 1])
    return Phi, a, B, WIN * dt


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def cal_smooth(vhat, Phi, a, B, D, g0, p):
    """Kalman + RTS over state [v, g, b_a, dtheta, ds] (13): velocity and gravity per window (body frame), plus
    per-recording constants estimated from the network: accelerometer bias b_a (body), a small mounting rotation
    dtheta and scale ds of the IMU-derived velocity change (first order: a -> a + dtheta x a + ds a).

        v_{k+1} = Phi (v + g D) + a - B b_a + dtheta x a + ds a,   g_{k+1} = Phi g,   constants fixed.

    p: dict sig_meas, sig_v, sig_g, sig_g0 (gravity prior per window), sig_b0, sig_th0 (rad), sig_s0.
    Returns (smoothed v (n,3), mean NIS per velocity dimension).
    """
    n, N = len(vhat), 13
    I3 = np.eye(3)
    H = np.zeros((6, N))
    H[0:3, 0:3] = I3
    H[3:6, 3:6] = I3
    Rm = np.diag([p["sig_meas"] ** 2] * 3 + [p["sig_g0"] ** 2] * 3)
    Q = np.diag([p["sig_v"] ** 2] * 3 + [p["sig_g"] ** 2] * 3 + [1e-8] * 7)
    xf, Pf, xp, Pp = np.zeros((n, N)), np.zeros((n, N, N)), np.zeros((n, N)), np.zeros((n, N, N))
    Fs = np.zeros((max(n - 1, 0), N, N))
    x = np.concatenate([vhat[0], g0[0], np.zeros(7)])
    P = np.diag(
        [p["sig_meas"] ** 2] * 3
        + [p["sig_g0"] ** 2] * 3
        + [p["sig_b0"] ** 2] * 3
        + [p["sig_th0"] ** 2] * 3
        + [p["sig_s0"] ** 2]
    )
    nis = 0.0
    for k in range(n):
        if k > 0:
            Ph, ak = Phi[k - 1], a[k - 1]
            F = np.eye(N)
            F[0:3, 0:3] = Ph
            F[0:3, 3:6] = Ph * D
            F[0:3, 6:9] = -B[k - 1]
            F[0:3, 9:12] = -_skew(ak)  # dtheta x a = -[a]x dtheta
            F[0:3, 12] = ak
            F[3:6, 3:6] = Ph
            Fs[k - 1] = F
            x = F @ x
            x[0:3] += ak
            P = F @ P @ F.T + Q
        xp[k], Pp[k] = x, P
        z = np.concatenate([vhat[k], g0[k]])
        S = H @ P @ H.T + Rm
        r = z - H @ x
        if k > 0:
            nis += float(r[:3] @ np.linalg.solve(S[:3, :3], r[:3]))
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ r
        P = (np.eye(N) - K @ H) @ P
        xf[k], Pf[k] = x, P
    xs = xf.copy()
    for k in range(n - 2, -1, -1):
        G = Pf[k] @ Fs[k].T @ np.linalg.pinv(Pp[k + 1])
        xs[k] = xf[k] + G @ (xs[k + 1] - xp[k + 1])
    return xs[:, :3], nis / max(3 * (n - 1), 1)


def _world_design(raw: np.ndarray, m: int, dt: float = 1 / FS, g: float = 9.81):
    """World law (accel = a_world + g e_z, gyro = diag(1,-1,-1) omega_world) for one chunk of m windows.

    Body velocity v_b(t) = R0^T Q_t^T (V0 + A(t) + d t), Q_t = world-frame rotation since the chunk start (from the
    un-mirrored gyro, composed on the left), A(t) = int (f - g e_z), R0 = body attitude at the start (unknown).
    Window mean = R0^T u_k with u_k = M0_k V0 + c_k + Md_k d. Returns M0 (m,3,3), c (m,3), Md (m,3,3).
    """
    x = raw.astype(np.float64)
    f, w = x[:, :3], x[:, 3:] * np.array([1.0, -1.0, -1.0])
    conj = np.array([-1.0, -1.0, -1.0, 1.0])
    dq = quat_exp(0.5 * (w[:-1] + w[1:]) * dt) * conj
    Qt = quat_to_R(_cumprod_quat(np.concatenate([np.array([[0.0, 0.0, 0.0, 1.0]]), dq])))  # = Q_t^T
    T = len(x)
    A = np.cumsum(f - np.array([0.0, 0.0, g]), axis=0) * dt
    t = (np.arange(T) + 1) * dt
    M0 = Qt.reshape(m, WIN, 3, 3).mean(1)
    c = np.einsum("tij,tj->ti", Qt, A).reshape(m, WIN, 3).mean(1)
    Md = (Qt * t[:, None, None]).reshape(m, WIN, 3, 3).mean(1)
    return M0, c, Md


def world_fit(
    raw: np.ndarray, vhat: np.ndarray, drift_sigma: float = 0.05, noise_sigma: float = 0.3, iters: int = 8
):
    """Least-squares world-law fit of one chunk: alternate (V0, d) by ridge LS and R0 by orthogonal Procrustes,
    from four yaw starts; keep the best. Returns (proposal (m,3), rms residual)."""
    m = len(vhat)
    M0, c, Md = _world_design(raw, m)
    Aeq = np.concatenate([M0, Md], axis=2).reshape(m * 3, 6)
    lam = (noise_sigma / drift_sigma) ** 2
    Preg = np.diag([0.0, 0.0, 0.0, lam, lam, lam])
    best = (np.inf, vhat.copy())
    for yaw in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
        cy, sy = np.cos(yaw), np.sin(yaw)
        R0 = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        for _ in range(iters):
            y = (vhat @ R0.T - c).reshape(m * 3)  # R0 vhat_k = u_k
            theta = np.linalg.solve(Aeq.T @ Aeq + Preg + 1e-9 * np.eye(6), Aeq.T @ y)
            u = np.einsum("kij,j->ki", M0, theta[:3]) + c + np.einsum("kij,j->ki", Md, theta[3:])
            U, _, Vt = np.linalg.svd(u.T @ vhat)  # R0^T = argmin sum |vhat_k - R0^T u_k|^2
            D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
            R0 = U @ D @ Vt  # rows/cols: vhat ~ u @ R0  <=> vhat_k = R0^T u_k
        prop = u @ R0
        res = float(np.sqrt(np.mean(np.sum((prop - vhat) ** 2, axis=1))))
        if res < best[0]:
            best = (res, prop)
    return best[1], best[0]


def _world_terms(raw: np.ndarray, m: int, b_g: np.ndarray, dt: float = 1 / FS, g: float = 9.81):
    """_world_design with a gyro bias b_g (raw gyro axes) removed, plus the quadratic drift term Mq (window mean of
    Q_t^T t^2). Returns M0, c, Md, Mq (m,3,3)/(m,3)."""
    x = raw.astype(np.float64)
    f, w = x[:, :3], (x[:, 3:] - b_g) * np.array([1.0, -1.0, -1.0])
    conj = np.array([-1.0, -1.0, -1.0, 1.0])
    dq = quat_exp(0.5 * (w[:-1] + w[1:]) * dt) * conj
    Qt = quat_to_R(_cumprod_quat(np.concatenate([np.array([[0.0, 0.0, 0.0, 1.0]]), dq])))
    T = len(x)
    A = np.cumsum(f - np.array([0.0, 0.0, g]), axis=0) * dt
    t = (np.arange(T) + 1) * dt
    M0 = Qt.reshape(m, WIN, 3, 3).mean(1)
    c = np.einsum("tij,tj->ti", Qt, A).reshape(m, WIN, 3).mean(1)
    Md = (Qt * t[:, None, None]).reshape(m, WIN, 3, 3).mean(1)
    Mq = (Qt * (t * t / 2)[:, None, None]).reshape(m, WIN, 3, 3).mean(1)
    return M0, c, Md, Mq


def world_fit_full(
    raw: np.ndarray,
    vhat: np.ndarray,
    gyro_bias: bool = True,
    quad: bool = True,
    drift_sigma: float = 0.05,
    quad_sigma: float = 0.005,
    gb_max: float = 0.06,
    noise_sigma: float = 0.3,
):
    """Whole-recording world-law fit (after 1st place): start velocity V0, accel bias (linear velocity drift d),
    optionally a linearly changing accel bias (quadratic drift q), start attitude R0 (Procrustes, 4 yaw starts) and
    a gyro bias b_g (|b_g| <= gb_max rad/s per axis, Nelder-Mead from several starts). Returns (proposal, rms residual,
    b_g)."""
    from scipy.optimize import minimize

    m = len(vhat)
    nq = 9 if quad else 6

    def inner(bg):
        M0, c, Md, Mq = _world_terms(raw, m, bg)
        cols = [M0, Md] + ([Mq] if quad else [])
        Aeq = np.concatenate(cols, axis=2).reshape(m * 3, nq)
        lam_d, lam_q = (noise_sigma / drift_sigma) ** 2, (noise_sigma / quad_sigma) ** 2
        Preg = np.diag([0.0] * 3 + [lam_d] * 3 + ([lam_q] * 3 if quad else []))
        best = (np.inf, None)
        for yaw in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
            cy, sy = np.cos(yaw), np.sin(yaw)
            R0 = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
            for _ in range(8):
                y = (vhat @ R0.T - c).reshape(m * 3)
                theta = np.linalg.solve(Aeq.T @ Aeq + Preg + 1e-9 * np.eye(nq), Aeq.T @ y)
                u = (Aeq @ theta).reshape(m, 3) + c
                U, _, Vt = np.linalg.svd(u.T @ vhat)
                D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
                R0 = U @ D @ Vt
            prop = u @ R0
            res = float(np.sqrt(np.mean(np.sum((prop - vhat) ** 2, axis=1))))
            if res < best[0]:
                best = (res, prop)
        return best

    if not gyro_bias:
        res, prop = inner(np.zeros(3))
        return prop, res, np.zeros(3)
    best = (np.inf, None, None)
    for x0 in ([0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 0.02], [0.0, 0.0, -0.02]):

        def cost(bg):
            if np.abs(bg).max() > gb_max:
                return 1e3 + np.abs(bg).max()
            return inner(bg)[0]

        r = minimize(
            cost, np.array(x0), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 200}
        )
        if r.fun < best[0]:
            res, prop = inner(r.x)
            best = (res, prop, r.x)
    return best[1], best[0], best[2]
