"""
Part 1 -- Exact market surface, multiscale Bergomi LSV factor models, and grid
Fokker-Planck (McKean-Vlasov) ground-truth solvers.

Contents
--------
* SSVIMarket        : arbitrage-free power-law SSVI surface (steep SPX-like skew).  C_mkt, p_mkt(t,x)
                      (x = log S/S0), d_x log p, d_xx log p, d_t log p and sigma_Dup^2 are all obtained
                      by JAX forward/reverse autodiff of the closed-form SSVI total variance -> exact to
                      float64 round-off (verified below against Breeden-Litzenberger and the Dupire FP
                      identity).
* FactorModel       : 1F Bergomi (d=2), 2F Bergomi (d=3), 3F lifted-rough Bergomi (d=4) with
                      psi = omega0 * w.Y,  dY_k = -kappa_k Y_k dt + sqrt(2 kappa_k) dZ_k,
                      Corr(dW, dZ_k) = rho_k,  Var(psi_inf) = omega0^2.
                      Instantaneous variance  v = L(t,x)^2 sigma0^2 exp(2 eta psi - 2 eta^2 Var psi_t).
                      eta = "mixing fraction" (eta = 1 <-> full base vol-of-vol omega0).
* Gaussian-copula small-time initial law at t0 (shared by every method -> exact common reference).
* FPSolver          : Hundsdorfer-Verwer ADI scheme for the 2D / 3D Fokker-Planck equation in scaled
                      factor coordinates  yt_k = Y_k / s_k(t),  s_k(t)^2 = 1 - exp(-2 kappa_k t)
                      (keeps the conditional law O(1)-resolved from t0 = 0.02 to T = 1.5).
                      Modes: McKean-Vlasov (L computed from the density), frozen-L (pricing), barrier.
* CNSolver2D        : independent fully-coupled Crank-Nicolson (+Rannacher) scheme with sparse LU
                      (scheme B, used to certify the 1F ground truth and the mixing sweep).

Run as a script to execute all Part-1 validations; results are written to results_h3.json["part1"].
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import configure_cpu, get_rss_mb, WelfordAccumulator, bs_price, implied_vol, dupire_local_vol_from_iv, setup_style  # noqa: E402,F401

configure_cpu(threads=2, enable_x64=True)

import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Callable  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numba as nb  # noqa: E402
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402
from jax.scipy.special import ndtr as jndtr  # noqa: E402
from scipy.special import ndtri  # noqa: E402

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
CACHE_DIR = HERE / "cache"
RESULTS_PATH = HERE / "results_h3.json"
FIG_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

T0 = 0.02            # common start time of every method (small-time Gaussian-copula law)
SIGMA0 = 0.20        # SV base level
X_TAIL = (math.log(0.55), math.log(0.70))   # 3.5-5 sigma left-tail window (K/S0 in [0.55, 0.70])
X_REPORT = np.linspace(math.log(0.45), math.log(1.35), 361)   # common reporting grid for L(t,x)


# ----------------------------------------------------------------------------------------------
# results I/O
# ----------------------------------------------------------------------------------------------
def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (jnp.ndarray,)):
        return np.asarray(o).tolist()
    raise TypeError(type(o))


def update_results(key: str, payload: dict) -> None:
    data = {}
    if RESULTS_PATH.exists():
        try:
            data = json.loads(RESULTS_PATH.read_text())
        except json.JSONDecodeError:
            data = {}
    data[key] = payload
    RESULTS_PATH.write_text(json.dumps(data, indent=2, default=_json_default))


def load_results() -> dict:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return {}


# ----------------------------------------------------------------------------------------------
# Exact market: power-law SSVI (Gatheral-Jacquier 2014), r = q = 0, S0 = 1, x = k = log K
# ----------------------------------------------------------------------------------------------
class SSVIMarket:
    """Arbitrage-free SSVI with theta_T = sigma_atm^2 T, phi(theta) = eta theta^-gamma (1+theta)^(gamma-1).

    Static-arbitrage-free iff eta (1+|rho|) <= 2 and 0 < gamma <= 1/2 (GJ14, Remark 4.4).
    All derived quantities are exact closed forms evaluated with JAX autodiff (no finite differences).
    """

    def __init__(self, sigma_atm: float = 0.20, rho: float = -0.70, eta: float = 1.10, gamma: float = 0.50):
        assert eta * (1 + abs(rho)) <= 2.0 + 1e-12 and 0 < gamma <= 0.5
        self.sigma_atm, self.rho, self.eta, self.gamma = sigma_atm, rho, eta, gamma
        sa2 = sigma_atm ** 2

        def w(k, T):
            th = sa2 * T
            phi = eta / (th ** gamma * (1.0 + th) ** (1.0 - gamma))
            return 0.5 * th * (1.0 + rho * phi * k + jnp.sqrt((phi * k + rho) ** 2 + 1.0 - rho ** 2))

        wk = jax.grad(w, 0)
        wkk = jax.grad(wk, 0)
        wT = jax.grad(w, 1)

        def gfun(k, T):
            ww, a, b = w(k, T), wk(k, T), wkk(k, T)
            return (1.0 - k * a / (2.0 * ww)) ** 2 - 0.25 * a * a * (1.0 / ww + 0.25) + 0.5 * b

        def logp(T, x):  # density of x_T = log S_T
            ww = w(x, T)
            sw = jnp.sqrt(ww)
            dm = -x / sw - 0.5 * sw
            return jnp.log(gfun(x, T)) - 0.5 * jnp.log(2.0 * jnp.pi * ww) - 0.5 * dm * dm

        def Dfun(T, x):  # sigma_Dup^2(T, x) (Gatheral)
            return wT(x, T) / gfun(x, T)

        s_f = jax.grad(logp, 1)
        h_f = jax.grad(s_f, 1)
        tau_direct = jax.grad(logp, 0)
        Dx_f = jax.grad(Dfun, 1)
        Dxx_f = jax.grad(Dx_f, 1)

        def call(K, T):
            k = jnp.log(K)
            sw = jnp.sqrt(w(k, T))
            dp = -k / sw + 0.5 * sw
            return jndtr(dp) - K * jndtr(dp - sw)

        def put(K, T):
            k = jnp.log(K)
            sw = jnp.sqrt(w(k, T))
            dp = -k / sw + 0.5 * sw
            return K * jndtr(-(dp - sw)) - jndtr(-dp)

        cdf_K = jax.grad(put, 0)           # P(S_T <= K)
        d2C = jax.grad(jax.grad(call, 0), 0)

        def bundle(T, x):
            D = Dfun(T, x)
            Dx = Dx_f(T, x)
            Dxx = Dxx_f(T, x)
            s = s_f(T, x)
            h = h_f(T, x)
            tau_id = 0.5 * Dxx + (s + 0.5) * Dx + 0.5 * (h + s * s + s) * D
            return D, Dx, Dxx, s, h, tau_id

        vec = lambda f: jax.jit(jnp.vectorize(f))  # noqa: E731
        self._w = w
        self.w = vec(w)
        self.logp_j = vec(logp)
        self.D_j = vec(Dfun)
        self.score_j = vec(s_f)
        self.hess_j = vec(h_f)
        self.tau_direct_j = vec(tau_direct)
        self.call_j = vec(call)
        self.put_j = vec(put)
        self.cdf_j = vec(lambda T, x: cdf_K(jnp.exp(x), T))
        self.d2C_j = vec(d2C)
        self._bundle_j = jax.jit(jnp.vectorize(bundle))
        self.Dfun_scalar = Dfun

    # numpy convenience wrappers ---------------------------------------------------------------
    def D(self, T, x):
        return np.asarray(self.D_j(T, x))

    def sigma_dup(self, T, x):
        return np.sqrt(self.D(T, x))

    def logp(self, T, x):
        return np.asarray(self.logp_j(T, x))

    def p(self, T, x):
        return np.exp(self.logp(T, x))

    def iv(self, T, x):
        return np.sqrt(np.asarray(self.w(x, T)) / T)

    def call(self, K, T):
        return np.asarray(self.call_j(K, T))

    def put(self, K, T):
        return np.asarray(self.put_j(K, T))

    def cdf(self, T, x):
        return np.asarray(self.cdf_j(T, x))

    def bundle(self, T, x):
        """(D, D_x, D_xx, s = d_x log p, h = d_xx log p, tau = d_t log p via Dupire-FP identity)."""
        return tuple(np.asarray(v) for v in self._bundle_j(T, x))


class TableMarket:
    """Market defined by a (t, x) table of sigma_Dup^2 (e.g. the Gyongy projection of a pure SV model)."""

    def __init__(self, t_grid: np.ndarray, x_grid: np.ndarray, D_tab: np.ndarray, P_tab: np.ndarray | None = None):
        self.t, self.x, self.Dt = np.asarray(t_grid), np.asarray(x_grid), np.asarray(D_tab)
        self.Pt = P_tab

    def D(self, T, x):
        T = float(T)
        i = int(np.clip(np.searchsorted(self.t, T) - 1, 0, len(self.t) - 2))
        w = (T - self.t[i]) / (self.t[i + 1] - self.t[i])
        w = min(max(w, 0.0), 1.0)
        row = (1 - w) * self.Dt[i] + w * self.Dt[i + 1]
        return np.interp(x, self.x, row)

    def sigma_dup(self, T, x):
        return np.sqrt(self.D(T, x))


# ----------------------------------------------------------------------------------------------
# Factor models
# ----------------------------------------------------------------------------------------------
@dataclass
class FactorModel:
    name: str
    kappa: np.ndarray        # (m,) mean-reversion speeds
    rho: np.ndarray          # (m,) spot-vol correlations Corr(dW, dZ_k)
    R: np.ndarray            # (m,m) Corr(dZ_k, dZ_l)
    w_raw: np.ndarray        # (m,) raw factor weights
    omega0: float = 0.5      # base vol-of-vol: stationary std of psi
    sigma0: float = SIGMA0

    def __post_init__(self):
        self.kappa = np.asarray(self.kappa, float)
        self.rho = np.asarray(self.rho, float)
        self.R = np.asarray(self.R, float)
        self.w_raw = np.asarray(self.w_raw, float)
        kk = self.kappa
        self.Cinf = self.R * 2.0 * np.sqrt(np.outer(kk, kk)) / np.add.outer(kk, kk)
        self.wv = self.w_raw / math.sqrt(self.w_raw @ self.Cinf @ self.w_raw)
        full = np.eye(self.m + 1)
        full[0, 1:] = full[1:, 0] = self.rho
        full[1:, 1:] = self.R
        ev = np.linalg.eigvalsh(full)
        if ev.min() < -1e-10:
            raise ValueError(f"{self.name}: invalid correlation matrix, min eig {ev.min():.3e}")
        self.corr_full = full
        self.Dy = self.R * np.sqrt(np.outer(2 * kk, 2 * kk))

    @property
    def m(self) -> int:
        return len(self.kappa)

    def covY(self, t: float) -> np.ndarray:
        kk = self.kappa
        ks = np.add.outer(kk, kk)
        return self.R * 2.0 * np.sqrt(np.outer(kk, kk)) / ks * (1.0 - np.exp(-ks * t))

    def sY(self, t: float) -> np.ndarray:
        return np.sqrt(1.0 - np.exp(-2.0 * self.kappa * t))

    def var_psi(self, t: float) -> float:
        return float(self.omega0 ** 2 * self.wv @ self.covY(t) @ self.wv)

    def lam(self, eta: float) -> np.ndarray:
        """2 eta psi = lam . Y"""
        return 2.0 * eta * self.omega0 * self.wv

    def cW(self, t: float) -> np.ndarray:
        """Cov(Y_k(t), W_t) for the spot Brownian motion W."""
        return self.rho * np.sqrt(2 * self.kappa) * (1.0 - np.exp(-self.kappa * t)) / self.kappa

    def copula_cond(self, t0: float, u: np.ndarray):
        """Small-time Gaussian-copula conditional law Y_t0 | x_t0 with u = Phi^-1(F_mkt(t0, x)).

        Y | W_t0 = sqrt(t0) u  ~  N(c u / sqrt(t0), C(t0) - c c^T / t0).
        """
        c = self.cW(t0)
        mean = np.outer(u, c) / math.sqrt(t0)
        S = self.covY(t0) - np.outer(c, c) / t0
        return mean, S

    def describe(self) -> dict:
        return dict(name=self.name, kappa=self.kappa, rho=self.rho, R=self.R, weights=self.wv,
                    omega0=self.omega0, sigma0=self.sigma0)


def make_1f(rho: float = -0.7, kappa: float = 1.5, omega0: float = 0.5) -> FactorModel:
    return FactorModel("1F-Bergomi", np.array([kappa]), np.array([rho]), np.eye(1), np.array([1.0]), omega0)


def make_2f(rho: float = -0.7, k1: float = 8.0, k2: float = 0.35, theta: float = 0.25, r12: float = 0.7,
            omega0: float = 0.5) -> FactorModel:
    R = np.array([[1.0, r12], [r12, 1.0]])
    return FactorModel("2F-Bergomi", np.array([k1, k2]), np.array([rho, rho]), R,
                       np.array([1.0 - theta, theta]), omega0)


def lifted_rough_weights(H: float = 0.1, edges=(0.1, 1.0, 10.0, 100.0)):
    """Abi Jaber-El Euch quadrature of K(t)=t^{H-1/2}/Gamma(H+1/2) = int e^{-g t} mu(dg)."""
    a = H + 0.5
    const = 1.0 / (math.gamma(a) * math.gamma(1.0 - a))
    c, g = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        ck = const * (hi ** (1 - a) - lo ** (1 - a)) / (1 - a)
        mk = const * (hi ** (2 - a) - lo ** (2 - a)) / (2 - a)
        c.append(ck)
        g.append(mk / ck)
    return np.array(c), np.array(g)


def make_3f_lifted(rho: float = -0.7, H: float = 0.1, omega0: float = 0.5) -> FactorModel:
    """3-factor lifted rough Bergomi: all factors driven by ONE Brownian motion Z (R = 1)."""
    c, g = lifted_rough_weights(H)
    w_raw = c / np.sqrt(2.0 * g)          # X_k = Y_k / sqrt(2 g_k)
    m = len(g)
    return FactorModel("3F-lifted-rough", g, np.full(m, rho), np.ones((m, m)), w_raw, omega0)


# ----------------------------------------------------------------------------------------------
# Initial law at t0 (common to all methods)
# ----------------------------------------------------------------------------------------------
def copula_u(market, t0: float, x: np.ndarray) -> np.ndarray:
    F = np.clip(market.cdf(t0, x), 1e-300, 1 - 1e-16)
    return ndtri(F)


def sample_initial(market, model: FactorModel, t0: float, n: int, rng: np.random.Generator):
    """Exact sampling of (x_t0, Y_t0) from p_mkt(t0, x) * N(Y; copula mean, cov)."""
    from scipy.special import ndtr as sndtr
    xs = np.linspace(-1.0, 0.6, 8001)
    F = np.maximum.accumulate(market.cdf(t0, xs))
    u = rng.standard_normal(n)
    x = np.interp(sndtr(u), F, xs)
    mean, S = model.copula_cond(t0, u)
    Ls = np.linalg.cholesky(S + 1e-15 * np.eye(model.m))
    Y = mean + rng.standard_normal((n, model.m)) @ Ls.T
    return x, Y


# ----------------------------------------------------------------------------------------------
# Grids & finite differences
# ----------------------------------------------------------------------------------------------
def sinh_grid(xmin: float, xmax: float, xc: float, beta: float, n: int) -> np.ndarray:
    a, b = np.arcsinh((xmin - xc) / beta), np.arcsinh((xmax - xc) / beta)
    x = xc + beta * np.sinh(np.linspace(a, b, n))
    x[0], x[-1] = xmin, xmax
    return x


def fd_coeffs(x: np.ndarray):
    n = len(x)
    hm = np.diff(x)[:-1]
    hp = np.diff(x)[1:]
    l1 = -hp / (hm * (hm + hp))
    c1 = (hp - hm) / (hm * hp)
    u1 = hm / (hp * (hm + hp))
    l2 = 2.0 / (hm * (hm + hp))
    c2 = -2.0 / (hm * hp)
    u2 = 2.0 / (hp * (hm + hp))
    return l1, c1, u1, l2, c2, u2


def trap_weights(x: np.ndarray) -> np.ndarray:
    w = np.zeros_like(x)
    w[1:-1] = 0.5 * (x[2:] - x[:-2])
    w[0] = 0.5 * (x[1] - x[0])
    w[-1] = 0.5 * (x[-1] - x[-2])
    return w


@nb.njit(cache=True)
def _thomas_full(lo, di, up, rhs):
    n, M = rhs.shape
    cp = np.empty((n, M))
    dp = np.empty((n, M))
    out = np.empty((n, M))
    for j in range(M):
        cp[0, j] = up[0, j] / di[0, j]
        dp[0, j] = rhs[0, j] / di[0, j]
    for i in range(1, n):
        for j in range(M):
            den = di[i, j] - lo[i, j] * cp[i - 1, j]
            cp[i, j] = up[i, j] / den
            dp[i, j] = (rhs[i, j] - lo[i, j] * dp[i - 1, j]) / den
    for j in range(M):
        out[n - 1, j] = dp[n - 1, j]
    for i in range(n - 2, -1, -1):
        for j in range(M):
            out[i, j] = dp[i, j] - cp[i, j] * out[i + 1, j]
    return out


@nb.njit(cache=True)
def _thomas_const(lo, di, up, rhs):
    n, M = rhs.shape
    cp = np.empty(n)
    den = np.empty(n)
    den[0] = di[0]
    cp[0] = up[0] / di[0]
    for i in range(1, n):
        den[i] = di[i] - lo[i] * cp[i - 1]
        cp[i] = up[i] / den[i]
    dp = np.empty((n, M))
    out = np.empty((n, M))
    for j in range(M):
        dp[0, j] = rhs[0, j] / den[0]
    for i in range(1, n):
        for j in range(M):
            dp[i, j] = (rhs[i, j] - lo[i] * dp[i - 1, j]) / den[i]
    for j in range(M):
        out[n - 1, j] = dp[n - 1, j]
    for i in range(n - 2, -1, -1):
        for j in range(M):
            out[i, j] = dp[i, j] - cp[i] * out[i + 1, j]
    return out


def graded_times(t0: float, T: float, g: float = 0.05, dt_max: float = 0.0025) -> np.ndarray:
    ts = [t0]
    while ts[-1] < T - 1e-12:
        dt = min(g * ts[-1], dt_max, T - ts[-1])
        ts.append(ts[-1] + dt)
    ts[-1] = T
    return np.array(ts)


# ----------------------------------------------------------------------------------------------
# Hundsdorfer-Verwer ADI Fokker-Planck solver for (x, yt_1, ..., yt_m), m in {1, 2}
# ----------------------------------------------------------------------------------------------
class FPSolver:
    """Fokker-Planck for the LSV state in scaled factor coordinates yt_k = Y_k / s_k(t).

    dx  = -a/2 dt + sqrt(a) dW,     a(t,x,yt) = L^2 sigma0^2 exp(lam_t . yt - 2 eta^2 Var psi_t),
    dyt_k = -(kappa_k / s_k^2) yt_k dt + (sqrt(2 kappa_k)/s_k) dZ_k,    lam_t = lam * s(t).
    FP:  p_t = 1/2 (a p)_xx + 1/2 (a p)_x + sum_k kt_k [(yt_k p)_k + p_kk]
               + sum_k (c_k sqrt(a) p)_{x k} + sum_{k<l} Dt_kl p_{kl},
    c_k = rho_k sqrt(2 kappa_k)/s_k,  kt_k = kappa_k / s_k^2,  Dt_kl = R_kl sqrt(4 kappa_k kappa_l)/(s_k s_l).
    """

    def __init__(self, model: FactorModel, eta: float, market, x: np.ndarray, ygrids: list[np.ndarray],
                 theta: float = 0.5 + math.sqrt(3.0) / 6.0):
        self.model, self.eta, self.market = model, eta, market
        self.m = model.m
        assert self.m == len(ygrids) and self.m in (1, 2)
        self.x = np.asarray(x, float)
        self.ys = [np.asarray(y, float) for y in ygrids]
        self.hy = [y[1] - y[0] for y in self.ys]
        self.theta = theta
        self.Nx = len(x)
        self.shape = (self.Nx,) + tuple(len(y) for y in self.ys)
        l1, c1, u1, l2, c2, u2 = fd_coeffs(self.x)
        ex = (slice(None),) + (None,) * self.m
        self.l1, self.c1, self.u1 = l1[ex], c1[ex], u1[ex]
        self.axl, self.axc, self.axu = (0.5 * (l2 + l1))[ex], (0.5 * (c2 + c1))[ex], (0.5 * (u2 + u1))[ex]
        self.wx = trap_weights(self.x)
        self.wy = [trap_weights(y) for y in self.ys]
        self.lam = model.lam(eta)
        # broadcast grids
        self.Ygr = []
        for k, y in enumerate(self.ys):
            shp = [1] * (self.m + 1)
            shp[k + 1] = len(y)
            self.Ygr.append(y.reshape(shp))
        wy_full = self.wy[0] if self.m == 1 else np.outer(self.wy[0], self.wy[1])
        self.wy_full = wy_full[None, ...]

    # --- coefficient helpers ---------------------------------------------------------------
    def lam_t(self, t):
        return self.lam * self.model.sY(t)

    def expo(self, t):
        """exp(lam_t . yt) on the factor grid, shape (1, Ny...)."""
        lt = self.lam_t(t)
        e = sum(lt[k] * self.Ygr[k] for k in range(self.m))
        return np.exp(e)

    def marginal(self, p):
        return np.sum(p * self.wy_full, axis=tuple(range(1, self.m + 1)))

    def cond_expo(self, p, t, rel_tol=1e-13):
        """E[exp(lam_t . yt) | x] with flat extrapolation where the x-marginal is numerically void."""
        P = self.marginal(p)
        num = np.sum(p * self.expo(t) * self.wy_full, axis=tuple(range(1, self.m + 1)))
        valid = (P > rel_tol * P.max()) & (num > 0)
        E = np.full_like(P, np.nan)
        E[valid] = num[valid] / P[valid]
        idx = np.where(valid)[0]
        if len(idx) == 0:
            return np.ones_like(P), P, valid
        E[: idx[0]] = E[idx[0]]
        E[idx[-1] + 1:] = E[idx[-1]]
        # interior holes: interpolate in log
        bad = ~np.isfinite(E)
        if bad.any():
            E[bad] = np.exp(np.interp(self.x[bad], self.x[~bad], np.log(E[~bad])))
        return E, P, valid

    def leverage_from_E(self, t, E):
        """L(t,x) = sigma_Dup / (sigma0 sqrt(E[f|x])), f = exp(lam.Y - 2 eta^2 Var psi_t)."""
        D = self.market.D(t, self.x)
        Ef = E * math.exp(-2.0 * self.eta ** 2 * self.model.var_psi(t))
        return np.sqrt(D / (self.model.sigma0 ** 2 * Ef))

    # --- operator assembly -------------------------------------------------------------------
    def _ops(self, t, a):
        sq = np.sqrt(a)
        s = self.model.sY(t)
        kt = self.model.kappa / s ** 2
        cxk = self.model.rho * np.sqrt(2 * self.model.kappa) / s
        ops = dict(a=a, sq=sq, kt=kt, cxk=cxk)
        if self.m == 2:
            ops["D12"] = self.model.R[0, 1] * math.sqrt(4 * self.model.kappa[0] * self.model.kappa[1]) / (s[0] * s[1])
        ycoef = []
        for k, y in enumerate(self.ys):
            h = self.hy[k]
            n = len(y)
            lo = np.zeros(n)
            di = np.zeros(n)
            up = np.zeros(n)
            lo[1:-1] = kt[k] * (-y[:-2] / (2 * h) + 1.0 / h ** 2)
            di[1:-1] = -2.0 * kt[k] / h ** 2
            up[1:-1] = kt[k] * (y[2:] / (2 * h) + 1.0 / h ** 2)
            ycoef.append((lo, di, up))
        ops["ycoef"] = ycoef
        return ops

    def _Ax(self, p, ops):
        u = ops["a"] * p
        out = np.zeros_like(p)
        out[1:-1] = self.axl * u[:-2] + self.axc * u[1:-1] + self.axu * u[2:]
        return out

    def _Ay(self, p, ops, k):
        lo, di, up = ops["ycoef"][k]
        q = np.moveaxis(p, k + 1, 0)
        out = np.zeros_like(q)
        sh = (-1,) + (1,) * (q.ndim - 1)
        out[1:-1] = lo[1:-1].reshape(sh) * q[:-2] + di[1:-1].reshape(sh) * q[1:-1] + up[1:-1].reshape(sh) * q[2:]
        return np.moveaxis(out, 0, k + 1)

    def _D1y(self, u, k):
        q = np.moveaxis(u, k + 1, 0)
        out = np.zeros_like(q)
        out[1:-1] = (q[2:] - q[:-2]) / (2 * self.hy[k])
        return np.moveaxis(out, 0, k + 1)

    def _A0(self, p, ops):
        out = np.zeros_like(p)
        for k in range(self.m):
            if self.model.rho[k] == 0.0:
                continue
            v = self._D1y(ops["cxk"][k] * ops["sq"] * p, k)
            out[1:-1] += self.l1 * v[:-2] + self.c1 * v[1:-1] + self.u1 * v[2:]
        if self.m == 2 and ops["D12"] != 0.0:
            out += ops["D12"] * self._D1y(self._D1y(p, 1), 0)
        out[0] = 0.0
        out[-1] = 0.0
        return out

    def _split(self, p, ops):
        return self._A0(p, ops), [self._Ax(p, ops)] + [self._Ay(p, ops, k) for k in range(self.m)]

    def _solve(self, d, rhs, ops, c):
        """Solve (I - c A_d) u = rhs."""
        if d == 0:
            a = ops["a"]
            M = int(np.prod(self.shape[1:]))
            A = a.reshape(self.Nx, M)
            lo = np.zeros((self.Nx, M))
            di = np.ones((self.Nx, M))
            up = np.zeros((self.Nx, M))
            lo[1:-1] = -c * self.axl.reshape(-1, 1) * A[:-2]
            di[1:-1] = 1.0 - c * self.axc.reshape(-1, 1) * A[1:-1]
            up[1:-1] = -c * self.axu.reshape(-1, 1) * A[2:]
            out = _thomas_full(lo, di, up, np.ascontiguousarray(rhs.reshape(self.Nx, M)))
            return out.reshape(self.shape)
        k = d - 1
        lo, di, up = ops["ycoef"][k]
        q = np.ascontiguousarray(np.moveaxis(rhs, k + 1, 0))
        shp = q.shape
        out = _thomas_const(-c * lo, 1.0 - c * di, -c * up, q.reshape(shp[0], -1))
        return np.moveaxis(out.reshape(shp), 0, k + 1)

    def hv_step(self, p, dt, ops):
        th = self.theta * dt
        A0p, Adp = self._split(p, ops)
        Y0 = p + dt * (A0p + sum(Adp))
        Y = Y0
        for d in range(self.m + 1):
            Y = self._solve(d, Y - th * Adp[d], ops, th)
        A0Y, AdY = self._split(Y, ops)
        Z = Y0 + 0.5 * dt * ((A0Y + sum(AdY)) - (A0p + sum(Adp)))
        for d in range(self.m + 1):
            Z = self._solve(d, Z - th * AdY[d], ops, th)
        return Z

    # --- initial condition ---------------------------------------------------------------------
    def initial_density(self, t0: float, mask_below: float | None = None):
        mk = self.market
        u = copula_u(mk, t0, self.x)
        mean, S = self.model.copula_cond(t0, u)
        s = self.model.sY(t0)
        mt = mean / s            # scaled coords
        St = S / np.outer(s, s)
        Si = np.linalg.inv(St)
        det = np.linalg.det(St)
        px = mk.p(t0, self.x)
        if self.m == 1:
            dy = self.Ygr[0] - mt[:, 0].reshape(-1, 1)
            q = np.exp(-0.5 * Si[0, 0] * dy ** 2) / math.sqrt(2 * math.pi * det)
        else:
            d0 = self.Ygr[0] - mt[:, 0].reshape(-1, 1, 1)
            d1 = self.Ygr[1] - mt[:, 1].reshape(-1, 1, 1)
            Q = Si[0, 0] * d0 ** 2 + 2 * Si[0, 1] * d0 * d1 + Si[1, 1] * d1 ** 2
            q = np.exp(-0.5 * Q) / (2 * math.pi * math.sqrt(det))
        p = px.reshape((-1,) + (1,) * self.m) * q
        if mask_below is not None:
            p[self.x <= mask_below] = 0.0
        self._fix_boundary(p)
        if mask_below is None:
            p /= np.sum(self.marginal(p) * self.wx)
        return p

    def _fix_boundary(self, p):
        p[0] = 0.0
        p[-1] = 0.0
        for k in range(self.m):
            q = np.moveaxis(p, k + 1, 0)
            q[0] = 0.0
            q[-1] = 0.0

    # --- main driver ---------------------------------------------------------------------------
    def run(self, T: float, t0: float = T0, mode: str = "mv", L_fn: Callable | None = None,
            g: float = 0.05, dt_max: float = 0.0025, record_times=(), p0=None, x_barrier=None,
            callback=None, extrap: bool = True):
        """mode='mv': McKean-Vlasov (L from density); mode='frozen': L(t, x) = L_fn(t, x)."""
        times = graded_times(t0, T, g, dt_max)
        p = self.initial_density(t0, mask_below=x_barrier) if p0 is None else p0.copy()
        rec = {}
        rec_set = [float(r) for r in record_times]
        L_hist, t_hist = [], []
        logE_prev, dt_prev = None, None
        V = self.model.var_psi
        for n in range(len(times) - 1):
            t, t1 = times[n], times[n + 1]
            dt = t1 - t
            tm = t + 0.5 * dt
            if mode == "mv":
                E, P, valid = self.cond_expo(p, t)
                L_hist.append(self.leverage_from_E(t, E))
                t_hist.append(t)
                logE = np.log(E)
                if extrap and logE_prev is not None:
                    logE_m = logE + (0.5 * dt / dt_prev) * (logE - logE_prev)
                else:
                    logE_m = logE
                logE_prev, dt_prev = logE, dt
                a = (self.market.D(tm, self.x) * np.exp(-logE_m)).reshape((-1,) + (1,) * self.m) * self.expo(tm)
            else:
                Lx = L_fn(tm, self.x)
                a = (Lx ** 2 * self.model.sigma0 ** 2 * math.exp(-2 * self.eta ** 2 * V(tm))).reshape(
                    (-1,) + (1,) * self.m) * self.expo(tm)
            ops = self._ops(tm, a)
            p = self.hv_step(p, dt, ops)
            self._fix_boundary(p)
            if callback is not None:
                callback(t1, p)
            for r in rec_set:
                if abs(t1 - r) < 1e-9:
                    rec[r] = p.copy()
        if mode == "mv":
            E, P, valid = self.cond_expo(p, times[-1])
            L_hist.append(self.leverage_from_E(times[-1], E))
            t_hist.append(times[-1])
        return dict(p=p, times=times, rec=rec, L_hist=np.array(L_hist) if L_hist else None,
                    t_hist=np.array(t_hist) if t_hist else None)


# ----------------------------------------------------------------------------------------------
# Scheme B: fully coupled Crank-Nicolson (Rannacher start) with sparse LU, 1F only
# ----------------------------------------------------------------------------------------------
class CNSolver2D(FPSolver):
    def _assemble(self, ops):
        Nx, Ny = self.shape
        a, sq = ops["a"], ops["sq"]
        idx = np.arange(Nx * Ny).reshape(Nx, Ny)
        rows, cols, vals = [], [], []
        I_in = np.arange(1, Nx - 1)
        J_in = np.arange(1, Ny - 1)
        II, JJ = np.meshgrid(I_in, J_in, indexing="ij")
        r = idx[II, JJ].ravel()

        def add(di_, dj_, v):
            rows.append(r)
            cols.append(idx[II + di_, JJ + dj_].ravel())
            vals.append(np.broadcast_to(v, II.shape).ravel())

        # x part: alpha * a(i+di, j) * p(i+di, j)
        axl, axc, axu = self.axl[:, 0], self.axc[:, 0], self.axu[:, 0]
        add(-1, 0, axl[:, None] * a[II - 1, JJ])
        add(0, 0, axc[:, None] * a[II, JJ])
        add(1, 0, axu[:, None] * a[II + 1, JJ])
        lo, di, up = ops["ycoef"][0]
        add(0, -1, lo[JJ])
        add(0, 0, di[JJ])
        add(0, 1, up[JJ])
        ck = ops["cxk"][0]
        h = self.hy[0]
        l1, c1, u1 = self.l1[:, 0], self.c1[:, 0], self.u1[:, 0]
        for dI, cx in ((-1, l1), (0, c1), (1, u1)):
            cxa = cx[:, None]
            add(dI, 1, cxa * ck * sq[II + dI, JJ + 1] / (2 * h))
            add(dI, -1, -cxa * ck * sq[II + dI, JJ - 1] / (2 * h))
        A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(Nx * Ny, Nx * Ny))
        return A

    def run(self, T, t0=T0, mode="mv", L_fn=None, g=0.05, dt_max=0.0025, record_times=(), p0=None,
            x_barrier=None, callback=None, extrap=True, n_rannacher=4):
        times = graded_times(t0, T, g, dt_max)
        p = self.initial_density(t0, mask_below=x_barrier) if p0 is None else p0.copy()
        L_hist, t_hist = [], []
        logE_prev, dt_prev = None, None
        Nx, Ny = self.shape
        N = Nx * Ny
        I = sp.identity(N, format="csc")
        for n in range(len(times) - 1):
            t, t1 = times[n], times[n + 1]
            dt = t1 - t
            tm = t + 0.5 * dt
            E, P, valid = self.cond_expo(p, t)
            L_hist.append(self.leverage_from_E(t, E))
            t_hist.append(t)
            logE = np.log(E)
            logE_m = logE + (0.5 * dt / dt_prev) * (logE - logE_prev) if (extrap and logE_prev is not None) else logE
            logE_prev, dt_prev = logE, dt
            a = (self.market.D(tm, self.x) * np.exp(-logE_m))[:, None] * self.expo(tm)
            ops = self._ops(tm, a)
            A = self._assemble(ops).tocsc()
            v = p.ravel()
            if n < n_rannacher:   # two implicit-Euler half steps
                lu = spla.splu((I - 0.5 * dt * A).tocsc())
                v = lu.solve(lu.solve(v))
            else:
                lu = spla.splu((I - 0.5 * dt * A).tocsc())
                v = lu.solve(v + 0.5 * dt * (A @ v))
            p = v.reshape(Nx, Ny)
            self._fix_boundary(p)
        E, P, valid = self.cond_expo(p, times[-1])
        L_hist.append(self.leverage_from_E(times[-1], E))
        t_hist.append(times[-1])
        return dict(p=p, times=times, L_hist=np.array(L_hist), t_hist=np.array(t_hist))


# ----------------------------------------------------------------------------------------------
# Leverage tables & pricing helpers
# ----------------------------------------------------------------------------------------------
class LeverageTable:
    """L(t, x) on a (t_n, x_j) table with linear interpolation in t and x (flat outside)."""

    def __init__(self, t: np.ndarray, x: np.ndarray, L: np.ndarray):
        self.t, self.x, self.L = np.asarray(t), np.asarray(x), np.asarray(L)

    def __call__(self, T, x):
        T = float(T)
        i = int(np.clip(np.searchsorted(self.t, T) - 1, 0, len(self.t) - 2))
        w = min(max((T - self.t[i]) / (self.t[i + 1] - self.t[i]), 0.0), 1.0)
        row = (1 - w) * self.L[i] + w * self.L[i + 1]
        return np.interp(x, self.x, row)

    def at(self, T, x):
        return self(T, x)

    def save(self, path):
        np.savez_compressed(path, t=self.t, x=self.x, L=self.L)

    @staticmethod
    def load(path):
        d = np.load(path)
        return LeverageTable(d["t"], d["x"], d["L"])


def put_prices_from_marginal(x: np.ndarray, P: np.ndarray, strikes: np.ndarray, n_fine: int = 40001) -> np.ndarray:
    xf = np.linspace(x[0], x[-1], n_fine)
    Pf = np.interp(xf, x, P)
    Pf = np.maximum(Pf, 0.0)
    mass = np.trapezoid(Pf, xf)
    Sf = np.exp(xf)
    out = np.empty(len(strikes))
    for i, K in enumerate(strikes):
        out[i] = np.trapezoid(np.maximum(K - Sf, 0.0) * Pf, xf) / mass
    return out


def iv_from_puts(puts: np.ndarray, strikes: np.ndarray, T: float) -> np.ndarray:
    return np.array([implied_vol(float(pp), 1.0, float(K), T, 0.0, "put") for pp, K in zip(puts, strikes)])


def default_grid_1f(nx=241, ny=97, xmin=-3.5, xmax=1.3, beta=0.06, ymax=7.0):
    return sinh_grid(xmin, xmax, 0.0, beta, nx), [np.linspace(-ymax, ymax, ny)]


def default_grid_2f(nx=141, ny=(41, 41), xmin=-3.5, xmax=1.3, beta=0.08, ymax=(6.0, 6.0)):
    return sinh_grid(xmin, xmax, 0.0, beta, nx), [np.linspace(-ymax[0], ymax[0], ny[0]),
                                                   np.linspace(-ymax[1], ymax[1], ny[1])]


def interp_L_hist(res: dict, x_src: np.ndarray, x_dst: np.ndarray = X_REPORT) -> LeverageTable:
    Lh = res["L_hist"]
    out = np.array([np.interp(x_dst, x_src, row) for row in Lh])
    return LeverageTable(res["t_hist"], x_dst, out)


def tail_metrics(L: np.ndarray, Lref: np.ndarray, x: np.ndarray = X_REPORT, window=X_TAIL) -> dict:
    msk = (x >= window[0] - 1e-12) & (x <= window[1] + 1e-12)
    rel = (L[msk] - Lref[msk]) / Lref[msk]
    return dict(max_rel=float(np.max(np.abs(rel))), rms_rel=float(np.sqrt(np.mean(rel ** 2))),
                mean_rel=float(np.mean(rel)))


# ----------------------------------------------------------------------------------------------
# Part-1 validations
# ----------------------------------------------------------------------------------------------
def validate_market(mk: SSVIMarket) -> dict:
    out = {}
    # (1) Breeden-Litzenberger: p_x(x) = K^2 d2C/dK2 (in log-spot) vs closed-form Gatheral density
    T_list = [0.02, 0.25, 0.5, 1.0, 1.5]
    xs = np.linspace(-1.2, 0.6, 721)
    bl_err, mass_err, mart_err, fp_err, dup_err = [], [], [], [], []
    for T in T_list:
        K = np.exp(xs)
        p_bl = K * K * np.asarray(mk.d2C_j(K, T)) / K   # density of x: K * q_S(K)
        p_cf = mk.p(T, xs)
        msk = p_cf > 1e-12 * p_cf.max()
        bl_err.append(float(np.max(np.abs(p_bl[msk] / p_cf[msk] - 1.0))))
        # mass & martingale with Gauss-Legendre on wide range
        gx, gw = np.polynomial.legendre.leggauss(20)
        edges = np.linspace(-14.0, 3.0, 681)           # composite Gauss-Legendre, 680 panels
        xx = (0.5 * np.diff(edges)[:, None] * gx[None, :] + 0.5 * (edges[1:] + edges[:-1])[:, None]).ravel()
        ww = (0.5 * np.diff(edges)[:, None] * gw[None, :]).ravel()
        pp = mk.p(T, xx)
        mass_err.append(float(abs(np.sum(pp * ww) - 1.0)))
        mart_err.append(float(abs(np.sum(np.exp(xx) * pp * ww) - 1.0)))
        # Dupire FP identity: d_t log p == tau_identity (both by autodiff)
        D, Dx, Dxx, s, h, tau_id = mk.bundle(T, xs)
        tau_dir = np.asarray(mk.tau_direct_j(T, xs))
        scale = np.maximum(np.abs(tau_dir), 1.0 / T)
        fp_err.append(float(np.max(np.abs(tau_id - tau_dir) / scale)))
        # FD Dupire from the shared utility vs closed form (finite-difference truncation-limited)
        iv_fn = lambda KK, TT: mk.iv(TT, np.log(KK))  # noqa: E731
        Kd = np.exp(np.linspace(-0.6, 0.25, 35))
        sd_fd = dupire_local_vol_from_iv(Kd, T, 1.0, 0.0, iv_fn, eps_k=1e-4, eps_T=1e-5)
        sd_ex = mk.sigma_dup(T, np.log(Kd))
        dup_err.append(float(np.nanmax(np.abs(sd_fd / sd_ex - 1.0))))
    out["T_list"] = T_list
    out["bl_density_max_rel_err"] = bl_err
    out["mass_abs_err"] = mass_err
    out["martingale_abs_err"] = mart_err
    out["dupire_fp_identity_max_rel_err"] = fp_err
    out["shared_fd_dupire_vs_exact_max_rel_err"] = dup_err
    # smile summary
    Ks = np.array([0.55, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25])
    out["smile_strikes"] = Ks
    out["iv"] = {str(T): mk.iv(T, np.log(Ks)) for T in [0.25, 0.5, 1.0, 1.5]}
    out["atm_skew_dsigma_dk"] = {str(T): float((mk.iv(T, 0.01) - mk.iv(T, -0.01)) / 0.02) for T in [0.25, 0.5, 1.0, 1.5]}
    # tail sigma levels of the window
    out["tail_window_sigma_levels"] = {str(T): [float(-xx / (0.2 * math.sqrt(T))) for xx in X_TAIL] for T in [0.5, 1.0, 1.5]}
    out["tail_window_density_rel_peak"] = {
        str(T): [float(mk.p(T, xx) / mk.p(T, np.linspace(-0.3, 0.2, 501)).max()) for xx in X_TAIL] for T in [0.5, 1.0, 1.5]}
    out["tail_window_prob"] = {str(T): float(mk.cdf(T, X_TAIL[1]) - mk.cdf(T, X_TAIL[0])) for T in [0.5, 1.0, 1.5]}
    return out


def ground_truth_1f(mk, model, eta, T, fine: bool = False, scheme: str = "hv", dt_max=None, nx=None, ny=None):
    nx = nx or (361 if fine else 241)
    ny = ny or (145 if fine else 97)
    x, ys = default_grid_1f(nx=nx, ny=ny)
    dtm = dt_max or (0.00125 if fine else 0.0025)
    Solver = FPSolver if scheme == "hv" else CNSolver2D
    sol = Solver(model, eta, mk, x, ys)
    t = time.time()
    res = sol.run(T, mode="mv", dt_max=dtm, g=0.05 if not fine else 0.025)
    res["cpu"] = time.time() - t
    res["x"] = x
    res["solver"] = sol
    return res


def main():
    t_start = time.time()
    mk = SSVIMarket()
    print("[part1] validating exact SSVI market ...")
    mres = validate_market(mk)
    for k in ["bl_density_max_rel_err", "mass_abs_err", "martingale_abs_err", "dupire_fp_identity_max_rel_err",
              "shared_fd_dupire_vs_exact_max_rel_err"]:
        print(f"   {k}: {np.array(mres[k])}")
    print("   ATM skew:", mres["atm_skew_dsigma_dk"])
    print("   tail window prob:", mres["tail_window_prob"])

    models = {"1F": make_1f(), "2F": make_2f(), "3F": make_3f_lifted()}
    mdesc = {k: v.describe() for k, v in models.items()}
    for k, v in models.items():
        print(f"   {k}: kappa={v.kappa}, w={v.wv}, Var psi(1)={v.var_psi(1.0):.4f}")

    # 1F ground truth: HV-ADI (2 resolutions) + CN-LU scheme B
    T = 1.5
    eta = 1.0
    model = models["1F"]
    gt = {}
    print("[part1] 1F McKean-Vlasov ground truth (HV-ADI coarse/fine, CN-LU) ...")
    runs = {}
    for name, kw in [("hv_coarse", dict(fine=False)), ("hv_fine", dict(fine=True)),
                     ("cn_coarse", dict(fine=False, scheme="cn"))]:
        r = ground_truth_1f(mk, model, eta, T, **kw)
        tab = interp_L_hist(r, r["x"])
        runs[name] = (r, tab)
        sol = r["solver"]
        P = sol.marginal(r["p"])
        pm = mk.p(T, sol.x)
        msk = (sol.x > X_TAIL[0]) & (sol.x < 0.3)
        gt[name] = dict(cpu_s=r["cpu"], steps=len(r["times"]) - 1, mass=float(np.sum(P * sol.wx)),
                        marginal_max_rel_err_window=float(np.max(np.abs(P[msk] / pm[msk] - 1))))
        print(f"   {name}: cpu {r['cpu']:.1f}s, steps {len(r['times'])-1}, mass {gt[name]['mass']:.8f}, "
              f"marginal rel err {gt[name]['marginal_max_rel_err_window']:.2e}, RSS {get_rss_mb():.0f} MB")
    for Tm in [0.5, 1.0, 1.5]:
        Lf = runs["hv_fine"][1](Tm, X_REPORT)
        for name in ["hv_coarse", "cn_coarse"]:
            Lc = runs[name][1](Tm, X_REPORT)
            gt.setdefault("tail_diff_vs_fine", {}).setdefault(name, {})[str(Tm)] = tail_metrics(Lc, Lf)
    print("   tail diffs vs fine:", json.dumps(gt["tail_diff_vs_fine"], indent=None)[:600])
    runs["hv_fine"][1].save(CACHE_DIR / "Lstar_1F_eta1.0_rho-0.7.npz")
    update_results("part1", dict(market=dict(type="power-law SSVI", sigma_atm=mk.sigma_atm, rho=mk.rho,
                                             eta=mk.eta, gamma=mk.gamma, **mres),
                                 models=mdesc, t0=T0, sigma0=SIGMA0, ground_truth_1f=gt,
                                 wall_s=time.time() - t_start))
    print(f"[part1] done in {time.time()-t_start:.1f}s, RSS {get_rss_mb():.0f} MB")


if __name__ == "__main__":
    main()
