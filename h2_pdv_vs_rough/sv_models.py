"""Stochastic-volatility comparison engines for the H2 kill test.

* 2-Factor Bergomi (Bergomi 2005/2016), exact-variance OU discretisation, forward-variance driven.
* Rough Bergomi (Bayer-Friz-Gatheral 2016), H = 0.1, hybrid scheme (Bennedsen-Lunde-Pakkanen, kappa = 1)
  with exact discrete-variance compensator so that E[V_t] = xi_0(t) holds exactly on the grid.

Both engines return, per path and per time segment [b_s, b_{s+1}), the Romano-Touzi sufficient statistics
    M_s = int sqrt(v) dW^{par}      (the part of the spot Brownian spanned by the vol drivers)
    Q_s = int v dt
so that, conditional on the variance path, log(S_{b_{s+1}}/S_{b_s}) ~ N(M_s - Q_s/2, (1 - r2) Q_s) with
r2 = Var(dW^{par})/dt.  European / forward-start prices are then E[BS(F_eff, K, (1-r2) Q)], a smooth CRN
estimator suitable for deterministic least-squares calibration.

Crash conditioning: the first `n_force` steps can be forced onto a deterministic log-spot path
(d log S_i given); the spot Brownian increment is then dW^S_i = (dlogS_i + v_i dt / 2) / sqrt(v_i) and the vol
Brownians are drawn from their exact Gaussian conditional law given dW^S_i.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from numba import njit
from scipy.special import ndtr

# ---------------------------------------------------------------------------
# Black-Scholes helpers (r = q = 0, forward measure, vectorised)
# ---------------------------------------------------------------------------


def bs_otm(F, K, w, is_call):
    """OTM-style Black price with total variance w (call if is_call else put). Broadcasts."""
    F = np.asarray(F, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    w = np.maximum(np.asarray(w, dtype=np.float64), 1e-300)
    sw = np.sqrt(w)
    d1 = (np.log(F / K) + 0.5 * w) / sw
    d2 = d1 - sw
    call = F * ndtr(d1) - K * ndtr(d2)
    return np.where(is_call, call, call - F + K)


def bs_put_delta_np(F, K, w):
    sw = np.sqrt(np.maximum(w, 1e-300))
    d1 = (np.log(F / K) + 0.5 * w) / sw
    return ndtr(d1) - 1.0


def bs_vega_np(F, K, T, sig):
    w = sig * sig * T
    sw = np.sqrt(np.maximum(w, 1e-300))
    d1 = (np.log(F / K) + 0.5 * w) / sw
    return F * np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) * np.sqrt(T)


def iv_bisect(price, K, T, is_call, F=1.0, lo=1e-4, hi=5.0, n_iter=64):
    """Vectorised Black implied vol by bisection (robust, monotone). NaN if price outside bounds."""
    price = np.asarray(price, dtype=np.float64)
    K = np.broadcast_to(np.asarray(K, dtype=np.float64), price.shape)
    T = np.broadcast_to(np.asarray(T, dtype=np.float64), price.shape)
    is_call = np.broadcast_to(np.asarray(is_call), price.shape)
    F = np.broadcast_to(np.asarray(F, dtype=np.float64), price.shape)
    a = np.full(price.shape, lo)
    b = np.full(price.shape, hi)
    p_lo = bs_otm(F, K, a * a * T, is_call)
    p_hi = bs_otm(F, K, b * b * T, is_call)
    bad = (price <= p_lo) | (price >= p_hi) | ~np.isfinite(price)
    for _ in range(n_iter):
        m = 0.5 * (a + b)
        pm = bs_otm(F, K, m * m * T, is_call)
        up = pm < price
        a = np.where(up, m, a)
        b = np.where(up, b, m)
    out = 0.5 * (a + b)
    return np.where(bad, np.nan, out)


def gauss_legendre(a: float, b: float, n: int):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def smile_slope_curv(logk: np.ndarray, iv: np.ndarray):
    """Quadratic fit iv = a + b k + c k^2 ; returns (a, b) = (ATM vol, ATM skew dIV/dlnK)."""
    A = np.column_stack([np.ones_like(logk), logk, logk * logk])
    coef, *_ = np.linalg.lstsq(A, iv, rcond=None)
    return float(coef[0]), float(coef[1]), float(coef[2])


# ---------------------------------------------------------------------------
# Rough Bergomi, hybrid scheme kappa = 1
# ---------------------------------------------------------------------------


@dataclass
class RBGrid:
    H: float
    dt: float
    N: int

    def __post_init__(self):
        H, dt, N = self.H, self.dt, self.N
        a = H - 0.5
        self.alpha = a
        self.c11 = dt
        self.c12 = dt ** (a + 1.0) / (a + 1.0)
        self.c22 = dt ** (2.0 * a + 1.0) / (2.0 * a + 1.0)
        w = np.zeros(N + 1)
        j = np.arange(2, N + 1, dtype=np.float64)
        b = ((j ** (a + 1.0) - (j - 1.0) ** (a + 1.0)) / (a + 1.0)) ** (1.0 / a)
        w[2:] = (b * dt) ** a
        self.w = w
        # discrete variance of What_i = Y_{i-1} + sum_{j=2}^{i} w_j dW_{i-j}
        var = np.zeros(N + 1)
        cs = np.cumsum(w * w) * dt
        var[1:] = self.c22 + cs[1:]
        self.var = var  # var[i] for What at t_i
        # E[What_i | dW_0 = 1] : impulse response to a unit shock in the first increment
        imp = np.zeros(N + 1)
        imp[1] = self.c12 / self.c11
        imp[2:] = w[2:]
        self.impulse = imp


@njit(cache=True)
def rb_precompute(Z1, Z2, w, c11, c12, c22, dt):
    """Unforced hybrid-scheme Volterra process What (n, N) at left points t_0..t_{N-1} and increments dW (n, N)."""
    n, N = Z1.shape
    What = np.zeros((n, N))
    dW = np.empty((n, N))
    sdt = np.sqrt(dt)
    beta = c12 / c11
    sres = np.sqrt(max(c22 - c12 * c12 / c11, 0.0))
    for p in range(n):
        y_prev = 0.0
        for i in range(N):
            if i > 0:
                acc = y_prev
                for j in range(2, i + 1):
                    acc += w[j] * dW[p, i - j]
                What[p, i] = acc
            d = sdt * Z1[p, i]
            dW[p, i] = d
            y_prev = beta * d + sres * Z2[p, i]
    return What, dW


@njit(cache=True)
def rb_eval_segments(What, dW, xi, eta, H, var, breaks, dt):
    """Given precomputed What, dW: per-segment M = int sqrt(V) dW1, Q = int V dt."""
    n, N = What.shape
    nseg = breaks.shape[0] - 1
    M = np.zeros((n, nseg))
    Q = np.zeros((n, nseg))
    c = eta * np.sqrt(2.0 * H)
    h2 = 0.5 * eta * eta * 2.0 * H
    for p in range(n):
        s = 0
        for i in range(breaks[0], breaks[nseg]):
            while i >= breaks[s + 1]:
                s += 1
            v = xi[i] * np.exp(c * What[p, i] - h2 * var[i])
            M[p, s] += np.sqrt(v) * dW[p, i]
            Q[p, s] += v * dt
    return M, Q


@njit(cache=True)
def rb_sim(Z1, Z2, xi, eta, H, rho, dt, w, c11, c12, c22, var, n_force, dlogS_force, breaks, vmult,
           vix_step, Wbar):
    """Sequential rough-Bergomi simulation with optional crash forcing.

    Returns M (n, nseg), Q (n, nseg) [Q already multiplied by dt], G (n, n_nodes) Volterra integrals at vix_step
    G_m = sum_{k < vix_step} Wbar[m, k] dW_k (for VIX), and logS at the end of forcing (n,).
    """
    n, N = Z1.shape
    nseg = breaks.shape[0] - 1
    n_nodes = Wbar.shape[0]
    M = np.zeros((n, nseg))
    Q = np.zeros((n, nseg))
    G = np.zeros((n, n_nodes))
    logS_f = np.zeros(n)
    dW = np.empty(N)
    sdt = np.sqrt(dt)
    beta = c12 / c11
    sres = np.sqrt(max(c22 - c12 * c12 / c11, 0.0))
    c = eta * np.sqrt(2.0 * H)
    h2 = 0.5 * eta * eta * 2.0 * H
    sro = np.sqrt(max(1.0 - rho * rho, 0.0))
    n_end = breaks[nseg]
    for p in range(n):
        y_prev = 0.0
        s = 0
        ls = 0.0
        for i in range(n_end):
            wh = 0.0
            if i > 0:
                wh = y_prev
                for j in range(2, i + 1):
                    wh += w[j] * dW[i - j]
            v = xi[i] * vmult[i] * np.exp(c * wh - h2 * var[i])
            sv = np.sqrt(v)
            if i < n_force:
                dWS = (dlogS_force[i] + 0.5 * v * dt) / sv
                d = rho * dWS + sro * sdt * Z1[p, i]
                ls += dlogS_force[i]
            else:
                d = sdt * Z1[p, i]
                if i >= breaks[0]:
                    while i >= breaks[s + 1]:
                        s += 1
                    M[p, s] += sv * d
                    Q[p, s] += v * dt
            dW[i] = d
            y_prev = beta * d + sres * Z2[p, i]
        if vix_step > 0:
            for m in range(n_nodes):
                acc = 0.0
                for k in range(vix_step):
                    acc += Wbar[m, k] * dW[k]
                G[p, m] = acc
        logS_f[p] = ls
    return M, Q, G, logS_f


def rb_vix_weights(H: float, dt: float, n_steps_T: int, nodes: np.ndarray) -> np.ndarray:
    """Wbar[m, k] = sqrt(2H) * average over step k of (u_m - s)^(H - 1/2): conditional-mean kernel weights."""
    a = H - 0.5
    s0 = np.arange(n_steps_T) * dt
    s1 = s0 + dt
    u = nodes[:, None]
    Wbar = np.sqrt(2 * H) * ((u - s0) ** (a + 1.0) - (u - s1) ** (a + 1.0)) / ((a + 1.0) * dt)
    return Wbar


def rb_vix_from_G(G, xi_nodes, gw, eta, Wbar, dt, Delta):
    """VIX_T from Volterra integrals: xi_T^u = xi_0^u exp(eta G_u - eta^2/2 Var G_u)."""
    varG = np.sum(Wbar * Wbar, axis=1) * dt
    fwd = xi_nodes[None, :] * np.exp(eta * G - 0.5 * eta * eta * varG[None, :])
    return np.sqrt(np.maximum(fwd @ gw / Delta, 0.0))


# ---------------------------------------------------------------------------
# Two-Factor Bergomi
# ---------------------------------------------------------------------------


@dataclass
class B2FParams:
    omega: float = 4.0      # = 2 * nu
    theta: float = 0.3
    k1: float = 20.0
    k2: float = 1.0
    rhoS1: float = -0.8
    rhoS2: float = -0.6
    rho12: float = 0.5

    def to_dict(self):
        return {k: float(v) for k, v in asdict(self).items()}

    @property
    def alpha(self) -> float:
        th = self.theta
        return 1.0 / np.sqrt((1 - th) ** 2 + th ** 2 + 2 * self.rho12 * th * (1 - th))

    def loadings(self):
        """dW^S = a1 dW1 + a2 dW2 + c dW_perp; returns a1, a2, r2 = 1 - c^2."""
        r = self.rho12
        det = 1 - r * r
        a1 = (self.rhoS1 - r * self.rhoS2) / det
        a2 = (self.rhoS2 - r * self.rhoS1) / det
        r2 = a1 * a1 + a2 * a2 + 2 * a1 * a2 * r
        return a1, a2, r2

    def min_eig(self) -> float:
        C = np.array([[1, self.rhoS1, self.rhoS2], [self.rhoS1, 1, self.rho12], [self.rhoS2, self.rho12, 1]])
        return float(np.linalg.eigvalsh(C).min())


def b2f_var_arrays(p: B2FParams, dt: float, N: int):
    e1, e2 = np.exp(-p.k1 * dt), np.exp(-p.k2 * dt)
    s1 = np.sqrt((1 - e1 * e1) / (2 * p.k1 * dt))
    s2 = np.sqrt((1 - e2 * e2) / (2 * p.k2 * dt))
    V11, V22, V12 = np.zeros(N + 1), np.zeros(N + 1), np.zeros(N + 1)
    for i in range(N):
        V11[i + 1] = e1 * e1 * V11[i] + s1 * s1 * dt
        V22[i + 1] = e2 * e2 * V22[i] + s2 * s2 * dt
        V12[i + 1] = e1 * e2 * V12[i] + s1 * s2 * p.rho12 * dt
    return V11, V22, V12


@njit(cache=True)
def b2f_sim(Za, Zb, xi, omega, theta, alpha, k1, k2, rho12, a1, a2, rhoS1, rhoS2, dt,
            V11, V22, V12, n_force, dlogS_force, breaks, X10, X20, state_step):
    """Sequential 2F-Bergomi simulation. Returns M, Q per segment, (X1, X2) at state_step, logS at end of forcing."""
    n, N = Za.shape
    nseg = breaks.shape[0] - 1
    M = np.zeros((n, nseg))
    Q = np.zeros((n, nseg))
    X1s = np.zeros(n)
    X2s = np.zeros(n)
    logS_f = np.zeros(n)
    sdt = np.sqrt(dt)
    e1, e2 = np.exp(-k1 * dt), np.exp(-k2 * dt)
    s1 = np.sqrt((1 - e1 * e1) / (2 * k1 * dt))
    s2 = np.sqrt((1 - e2 * e2) / (2 * k2 * dt))
    r12c = np.sqrt(max(1 - rho12 * rho12, 0.0))
    w1 = alpha * (1 - theta)
    w2 = alpha * theta
    # conditional Cholesky given dW^S (forcing)
    l11 = np.sqrt(max(1 - rhoS1 * rhoS1, 1e-14))
    l21 = (rho12 - rhoS1 * rhoS2) / l11
    l22 = np.sqrt(max(1 - rhoS2 * rhoS2 - l21 * l21, 0.0))
    n_end = breaks[nseg]
    for p in range(n):
        X1 = X10
        X2 = X20
        s = 0
        ls = 0.0
        for i in range(n_end):
            if i == state_step:
                X1s[p] = X1
                X2s[p] = X2
            xv = w1 * X1 + w2 * X2
            varx = w1 * w1 * V11[i] + w2 * w2 * V22[i] + 2 * w1 * w2 * V12[i]
            v = xi[i] * np.exp(omega * xv - 0.5 * omega * omega * varx)
            sv = np.sqrt(v)
            if i < n_force:
                dWS = (dlogS_force[i] + 0.5 * v * dt) / sv
                d1 = rhoS1 * dWS + l11 * sdt * Za[p, i]
                d2 = rhoS2 * dWS + sdt * (l21 * Za[p, i] + l22 * Zb[p, i])
                ls += dlogS_force[i]
            else:
                d1 = sdt * Za[p, i]
                d2 = sdt * (rho12 * Za[p, i] + r12c * Zb[p, i])
                if i >= breaks[0]:
                    while i >= breaks[s + 1]:
                        s += 1
                    M[p, s] += sv * (a1 * d1 + a2 * d2)
                    Q[p, s] += v * dt
            X1 = e1 * X1 + s1 * d1
            X2 = e2 * X2 + s2 * d2
        if state_step >= n_end:
            X1s[p] = X1
            X2s[p] = X2
        logS_f[p] = ls
    return M, Q, X1s, X2s, logS_f


def b2f_vix(X1, X2, p: B2FParams, T_idx: int, V11, V22, V12, xi_nodes, nodes, gw, T: float, Delta: float):
    """VIX_T^2 = (1/Delta) int_T^{T+Delta} xi_T^u du, xi_T^u = xi_0^u exp(omega x_T^u - omega^2/2 Var x_T^u)."""
    al = p.alpha
    w1, w2 = al * (1 - p.theta), al * p.theta
    tau = nodes - T
    f1 = w1 * np.exp(-p.k1 * tau)
    f2 = w2 * np.exp(-p.k2 * tau)
    xu = X1[:, None] * f1[None, :] + X2[:, None] * f2[None, :]
    varu = f1 * f1 * V11[T_idx] + f2 * f2 * V22[T_idx] + 2 * f1 * f2 * V12[T_idx]
    fwd = xi_nodes[None, :] * np.exp(p.omega * xu - 0.5 * p.omega ** 2 * varu[None, :])
    return np.sqrt(np.maximum(fwd @ gw / Delta, 0.0))


# ---------------------------------------------------------------------------
# Romano-Touzi conditional pricing
# ---------------------------------------------------------------------------


def rt_prices(M, Q, r2, strikes, is_call):
    """Conditional-MC (Romano-Touzi) prices of options on exp(log-return) with log-return | vol ~ N(M - Q/2, (1-r2)Q).

    Returns per-path conditional prices (n, n_strikes) so callers can pair antithetics / batch with Welford.
    """
    Feff = np.exp(M - 0.5 * r2 * Q)
    w = (1.0 - r2) * Q
    return bs_otm(Feff[:, None], strikes[None, :], w[:, None], is_call[None, :])
