"""H6 -- Power-law propagator market, 4-mode Markov lift, matched 1-factor Obizhaeva-Wang,
exact piecewise-constant state-space simulator, exact LQ / Fredholm solver, policies.

Conventions (all costs in bps of the initial notional Q0*S0; Q0 = 1, T = 1 trading day):
  * time t in trading days, N = 78 decision bins of 5 minutes (dt = 1/78 day)
  * trading rate v in units of Q0/day (TWAP rate == 1);  q' = -v  (seller, 0 <= v <= v_max)
  * transient impact  D_t = sum_m I_m,  dI_m = (-rho_m I_m + alpha_m * m_t * g(v_t)) dt
        g(v) = sign(v) * ((|v| + eps)^delta - eps^delta)       (concave for delta < 1, g(1) ~= 1)
  * temporary impact  f(v) = eta * m_t * |v|^delta   ->   running cost v f(v) = eta m v^(1+delta)
  * liquidity/vol factor y_t (OU): dy = -kappa y dt + xi dW,  m_t = exp(y_t) (impact multiplier),
        sigma_t^2 = sigma_bar^2 exp(2 y_t)  -> risk penalty  risk * exp(2y) * q^2
  * expected implementation shortfall (S martingale)  E[ int v (D + f(v)) dt ] + risk penalty
  * the control is piecewise constant on the 5-min bins; the state-space step below integrates the
    impact/temporary/risk costs EXACTLY over a bin (exponential integrator), so the discrete
    simulator has no time-discretisation error w.r.t. piecewise-constant controls.

Run this file directly for the self-tests (kernel lift, OW matching, simulator vs kernel matrix).
"""
from __future__ import annotations

import os
import sys
import gc

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import configure_cpu, get_rss_mb, WelfordAccumulator, setup_style  # noqa: E402

configure_cpu(threads=1, enable_x64=True)

from dataclasses import dataclass, asdict, replace  # noqa: E402
from typing import Callable  # noqa: E402

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from scipy.linalg import toeplitz  # noqa: E402
from scipy.optimize import brentq, least_squares, minimize, nnls  # noqa: E402

H6_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(H6_DIR, "figures")

# --------------------------------------------------------------------------------------
# Global constants
# --------------------------------------------------------------------------------------
T_DAY = 1.0
MIN_PER_DAY = 390.0
N_STEPS = 78
DT = T_DAY / N_STEPS
TAU_5M = 5.0 / MIN_PER_DAY
Q0 = 1.0
GAMMA = 0.5
TAU0 = 1.0 / MIN_PER_DAY            # 1-minute regularisation of the power law
TWAP_TRANSIENT_BPS = 25.0           # calibration target: TWAP transient cost (delta=1, power law)
ETA_TEMP_BPS = 8.0                  # temporary impact f(1) = 8 bps at the TWAP rate
RISK_BPS = 10.0                     # lambda*sigma_bar^2 (bps / day / Q0^2)
UNCAPPED_VMAX = 40.0                # "no cap" == 40x TWAP rate (more than half the order per bin)


# --------------------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------------------
def K2_power(x, c, gamma=GAMMA, tau0=TAU0):
    """Second antiderivative of G(z)=c (z+tau0)^-gamma with K2(0)=K2'(0)=0."""
    x = np.asarray(x, dtype=np.float64)
    a = 1.0 - gamma
    b = 2.0 - gamma
    return c * (((x + tau0) ** b - tau0 ** b) / (a * b) - x * tau0 ** a / a)


def K1_power(x, c, gamma=GAMMA, tau0=TAU0):
    x = np.asarray(x, dtype=np.float64)
    a = 1.0 - gamma
    return c * ((x + tau0) ** a - tau0 ** a) / a


def G_power(tau, c, gamma=GAMMA, tau0=TAU0):
    return c * (np.asarray(tau, dtype=np.float64) + tau0) ** (-gamma)


def G_exp(tau, rho, alpha):
    tau = np.asarray(tau, dtype=np.float64)
    return np.sum(np.asarray(alpha)[None, :] * np.exp(-np.outer(tau.ravel(), rho)), axis=1).reshape(tau.shape)


def K1_exp(x, rho, alpha):
    x = np.asarray(x, dtype=np.float64)
    r = np.asarray(rho)
    out = np.sum(np.asarray(alpha)[None, :] * (-np.expm1(-np.outer(x.ravel(), r))) / r[None, :], axis=1)
    return out.reshape(x.shape)


def K2_exp(x, rho, alpha):
    x = np.asarray(x, dtype=np.float64)
    r = np.asarray(rho)
    rx = np.outer(x.ravel(), r)
    out = np.sum(np.asarray(alpha)[None, :] * (rx + np.expm1(-rx)) / r[None, :] ** 2, axis=1)
    return out.reshape(x.shape)


def calibrate_c() -> float:
    """c such that TWAP (v=1 over [0,1]) pays TWAP_TRANSIENT_BPS of transient cost: c*K2_unit(T)."""
    return TWAP_TRANSIENT_BPS / float(K2_power(T_DAY, 1.0))


def fit_exp_modes(c: float, M: int = 4, tau_min: float = 1e-4, n_grid: int = 600):
    """Variable-projection least squares lift G(tau) ~= sum_m alpha_m exp(-rho_m tau) on [0, T].

    Outer: log-rates via least_squares; inner: NNLS weights on relative error.  An extra row
    pins the cumulative 1-day integral int_0^T G (the quantity the OW match uses).
    """
    taus = np.concatenate([[0.0], np.logspace(np.log10(tau_min), np.log10(T_DAY), n_grid)])
    target = G_power(taus, c)
    w = 1.0 / target
    int_true = float(K1_power(T_DAY, c))

    def inner(logrho):
        rho = np.exp(logrho)
        Phi = np.exp(-np.outer(taus, rho)) * w[:, None]
        a, _ = nnls(Phi, target * w)
        return rho, a

    def resid(logrho):
        rho, a = inner(logrho)
        fit = np.exp(-np.outer(taus, rho)) @ a
        r = (fit - target) / target
        int_fit = float(np.sum(a * (-np.expm1(-rho * T_DAY)) / rho))
        return np.concatenate([r, [5.0 * (int_fit / int_true - 1.0)]])

    best = None
    for x0 in ([0.5, 8.0, 90.0, 1100.0], [1.0, 12.0, 150.0, 2000.0], [0.2, 5.0, 60.0, 700.0]):
        x0 = np.log(np.asarray(x0[:M]))
        sol = least_squares(resid, x0, xtol=1e-12, ftol=1e-12, max_nfev=4000)
        if best is None or sol.cost < best.cost:
            best = sol
    rho, a = inner(best.x)
    order = np.argsort(rho)
    rho, a = rho[order], a[order]
    fit = np.exp(-np.outer(taus, rho)) @ a
    rel = (fit - target) / target
    diag = {
        "max_rel_err_0_to_T": float(np.max(np.abs(rel))),
        "rms_rel_err_0_to_T": float(np.sqrt(np.mean(rel ** 2))),
        "int_0T_power": int_true,
        "int_0T_4mode": float(np.sum(a * (-np.expm1(-rho * T_DAY)) / rho)),
        "G5m_power": float(G_power(TAU_5M, c)),
        "G5m_4mode": float(G_exp(np.array([TAU_5M]), rho, a)[0]),
        "half_lives_min": (np.log(2.0) / rho * MIN_PER_DAY).tolist(),
    }
    return rho, a, diag


def match_ow(rho, alpha, T=T_DAY, tau5=TAU_5M):
    """Calibrate G_OW(tau) = kappa e^{-r tau} to the 4-mode kernel's int_0^T G and G(5 min).

    B e^{r tau5} (1 - e^{-rT}) / r = A  has two roots in r: the physical slow root (r < 1/tau5)
    and an unphysical fast root (r > 1/tau5, near-instantaneous decay).  Both are returned.
    """
    A = float(np.sum(alpha * (-np.expm1(-rho * T)) / rho))
    B = float(G_exp(np.array([tau5]), rho, alpha)[0])

    def f(r):
        return B * np.exp(r * tau5) * (-np.expm1(-r * T)) / r - A

    r_slow = brentq(f, 1e-8, 1.0 / tau5, xtol=1e-14)
    r_fast = brentq(f, 1.0 / tau5, 50.0 / tau5, xtol=1e-12)
    out = {}
    for name, r in (("slow", r_slow), ("fast", r_fast)):
        kappa = B * np.exp(r * tau5)
        out[name] = {
            "rho": float(r),
            "kappa": float(kappa),
            "half_life_min": float(np.log(2.0) / r * MIN_PER_DAY),
            "int_0T": float(kappa * (-np.expm1(-r * T)) / r),
            "G5m": float(kappa * np.exp(-r * tau5)),
        }
    out["targets"] = {"int_0T": A, "G5m": B}
    return out


# --------------------------------------------------------------------------------------
# Market configuration + exact bin integrator
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MarketConfig:
    delta: float = 1.0          # concavity of transient AND temporary impact
    eta: float = ETA_TEMP_BPS
    v_max: float = UNCAPPED_VMAX
    risk: float = RISK_BPS
    kappa_y: float = 5.0        # liquidity factor mean reversion (1/day) -> half-life ~54 min
    xi_y: float = 0.0           # vol of y (0 => deterministic market); stochastic: 0.3*sqrt(2*5)
    y0: float = 0.0
    eps_g: float = 1e-4
    K_term: float = 2.0e4       # leftover inventory at T is dumped at q*D_T + K q^2
    N: int = N_STEPS
    T: float = T_DAY
    q0: float = Q0

    @property
    def dt(self) -> float:
        return self.T / self.N


XI_STOCH = 0.3 * np.sqrt(2.0 * 5.0)   # stationary std(y)=0.3


def step_coeffs(rho, dt):
    x = np.asarray(rho) * dt
    e = np.exp(-x)
    phi1 = -np.expm1(-x) / rho
    phi2 = (x + np.expm1(-x)) / np.asarray(rho) ** 2
    return e, phi1, phi2


def g_impact(v, delta, eps, xp=np):
    av = xp.abs(v)
    return xp.sign(v) * ((av + eps) ** delta - eps ** delta)


class PropagatorMarket:
    """True market: 4-mode exponential lift of the power-law kernel + concave impact + cap + liquidity."""

    def __init__(self, rho, alpha, cfg: MarketConfig):
        self.rho = np.asarray(rho, dtype=np.float64)
        self.alpha = np.asarray(alpha, dtype=np.float64)
        self.cfg = cfg
        self.M = len(self.rho)
        self.e, self.phi1, self.phi2 = step_coeffs(self.rho, cfg.dt)
        a = np.exp(-cfg.kappa_y * cfg.dt)
        self.ou_a = a
        self.ou_b = cfg.xi_y * np.sqrt((1.0 - a * a) / (2.0 * cfg.kappa_y)) if cfg.xi_y > 0 else 0.0

    def with_cfg(self, **kw) -> "PropagatorMarket":
        return PropagatorMarket(self.rho, self.alpha, replace(self.cfg, **kw))

    # ---------- helpers -------------------------------------------------------------
    def mean_multipliers(self):
        """E[m_k], E[exp(2 y_k)] at bin starts (open-loop expected cost is linear in these)."""
        c = self.cfg
        k = np.arange(c.N)
        mean = c.y0 * self.ou_a ** k
        var = (c.xi_y ** 2) * (1.0 - self.ou_a ** (2 * k)) / (2.0 * c.kappa_y) if c.xi_y > 0 else 0.0 * k
        return np.exp(mean + 0.5 * var), np.exp(2.0 * mean + 2.0 * var)

    def theta(self) -> dict:
        c = self.cfg
        return {
            "alpha": jnp.asarray(self.alpha), "e": jnp.asarray(self.e),
            "phi1": jnp.asarray(self.phi1), "phi2": jnp.asarray(self.phi2),
            "delta": jnp.asarray(c.delta), "eta": jnp.asarray(c.eta), "risk": jnp.asarray(c.risk),
            "eps": jnp.asarray(c.eps_g), "dt": jnp.asarray(c.dt), "K_term": jnp.asarray(c.K_term),
            "q0": jnp.asarray(c.q0),
        }

    def project(self, k: int, q, v_raw):
        """Execution layer applied identically to every policy: no buying, no overselling,
        participation cap, and the minimum rate that keeps completion feasible under the cap."""
        c = self.cfg
        dt = c.dt
        remaining_after = (c.N - k - 1) * dt
        ceil = np.minimum(c.v_max, np.maximum(q, 0.0) / dt)
        floor = np.maximum(0.0, (q - c.v_max * remaining_after) / dt)
        floor = np.minimum(floor, ceil)
        return np.minimum(np.maximum(v_raw, floor), ceil)

    def step_np(self, q, I, y, v):
        """Exact bin integration.  q (n,), I (n,M), y (n,), v (n,).  Returns q', I', cost parts (n,4)."""
        c = self.cfg
        m = np.exp(y)
        s2 = np.exp(2.0 * y)
        j = self.alpha[None, :] * (m * g_impact(v, c.delta, c.eps_g))[:, None]
        imp = v * (I @ self.phi1 + j @ self.phi2)
        tmp = m * c.eta * v * np.abs(v) ** c.delta * c.dt
        rsk = c.risk * s2 * c.dt * (q * q - q * v * c.dt + v * v * c.dt * c.dt / 3.0)
        I_new = I * self.e[None, :] + j * self.phi1[None, :]
        return q - v * c.dt, I_new, np.stack([imp, tmp, rsk], axis=1)

    def terminal_np(self, q, I):
        return q * I.sum(axis=1) + self.cfg.K_term * q * q


# --------------------------------------------------------------------------------------
# JAX deterministic schedule cost (used by direct-transcription optimisers)
# --------------------------------------------------------------------------------------
def _schedule_cost(v, mpath, s2path, th):
    def body(carry, inp):
        q, I = carry
        vk, mk, s2k = inp
        gv = jnp.sign(vk) * ((jnp.abs(vk) + th["eps"]) ** th["delta"] - th["eps"] ** th["delta"])
        j = th["alpha"] * mk * gv
        imp = vk * (jnp.dot(I, th["phi1"]) + jnp.dot(j, th["phi2"]))
        tmp = mk * th["eta"] * vk * jnp.abs(vk) ** th["delta"] * th["dt"]
        rsk = th["risk"] * s2k * th["dt"] * (q * q - q * vk * th["dt"] + vk * vk * th["dt"] ** 2 / 3.0)
        I2 = I * th["e"] + j * th["phi1"]
        return (q - vk * th["dt"], I2), imp + tmp + rsk

    I0 = jnp.zeros_like(th["alpha"])
    (qT, IT), costs = jax.lax.scan(body, (th["q0"], I0), (v, mpath, s2path))
    return jnp.sum(costs) + qT * jnp.sum(IT) + th["K_term"] * qT * qT


schedule_cost_scan = jax.jit(_schedule_cost)


def _decay_mats(e, N):
    """W[m, k, i] = e_m^(k-1-i) for i <= k-1 (k = 0..N): I_k = sum_i W[k,i] j_i phi1."""
    k = jnp.arange(N + 1)[:, None]
    i = jnp.arange(N)[None, :]
    p = (k - 1 - i).astype(jnp.float64)
    lower = (i <= k - 1)
    return jnp.where(lower[None], e[:, None, None] ** jnp.where(lower, p, 0.0)[None], 0.0)


def _schedule_cost_mat(v, mpath, s2path, th):
    """Closed-form (non-recursive) evaluation of the same exact bin-integrated cost."""
    N = v.shape[0]
    W = _decay_mats(th["e"], N)                                       # (M, N+1, N)
    gv = jnp.sign(v) * ((jnp.abs(v) + th["eps"]) ** th["delta"] - th["eps"] ** th["delta"])
    j = th["alpha"][:, None] * (mpath * gv)[None, :]                   # (M, N)
    I = jnp.einsum("mki,mi->mk", W, j) * th["phi1"][:, None]          # (M, N+1)
    imp = v * (jnp.sum(I[:, :N] * th["phi1"][:, None], 0) + jnp.sum(j * th["phi2"][:, None], 0))
    tmp = mpath * th["eta"] * v * jnp.abs(v) ** th["delta"] * th["dt"]
    q = th["q0"] - th["dt"] * jnp.concatenate([jnp.zeros(1), jnp.cumsum(v)])
    qk = q[:N]
    rsk = th["risk"] * s2path * th["dt"] * (qk * qk - qk * v * th["dt"] + v * v * th["dt"] ** 2 / 3.0)
    qT = q[N]
    return jnp.sum(imp + tmp + rsk) + qT * jnp.sum(I[:, N]) + th["K_term"] * qT * qT


schedule_cost = jax.jit(_schedule_cost_mat)
schedule_cost_vg = jax.jit(jax.value_and_grad(_schedule_cost_mat))


def schedule_cost_np(mk: PropagatorMarket, v, mpath=None, s2path=None) -> float:
    N = mk.cfg.N
    mpath = np.ones(N) if mpath is None else mpath
    s2path = np.ones(N) if s2path is None else s2path
    return float(schedule_cost(jnp.asarray(v), jnp.asarray(mpath), jnp.asarray(s2path), mk.theta()))


# --------------------------------------------------------------------------------------
# Exact linear-quadratic (delta = 1) solver via the kernel matrix  (discrete Fredholm / E-L)
# --------------------------------------------------------------------------------------
def kernel_matrix(K2fn: Callable, N: int, h: float) -> np.ndarray:
    """A_jk = int_bin_j int_bin_k G(|t-s|) ds dt  for piecewise-constant v (exact, closed form)."""
    n = np.arange(N, dtype=np.float64)
    d = np.empty(N)
    d[0] = 2.0 * K2fn(np.array([h]))[0]
    nn = n[1:]
    d[1:] = K2fn((nn + 1) * h) - 2.0 * K2fn(nn * h) + K2fn((nn - 1) * h)
    return toeplitz(d)


def lq_quadratic(A: np.ndarray, eta: float, risk: float, h: float, Q: float = Q0):
    """J(v) = 1/2 v'Pv + b'v + const for delta=1, m=s2=1 (no state-space code involved)."""
    N = A.shape[0]
    L = np.tril(np.ones((N, N)), -1)
    Id = np.eye(N)
    P = A + 2.0 * eta * h * Id + risk * (2.0 * h ** 3 * (L.T @ L) + h ** 3 * (L + L.T) + (2.0 * h ** 3 / 3.0) * Id)
    b = risk * (-2.0 * h ** 2 * Q * (L.T @ np.ones(N)) - h ** 2 * Q * np.ones(N))
    const = risk * h * N * Q * Q
    return P, b, const


def solve_lq_kkt(P, b, h, Q=Q0):
    N = P.shape[0]
    K = np.zeros((N + 1, N + 1))
    K[:N, :N] = P
    K[:N, N] = -h
    K[N, :N] = h
    rhs = np.concatenate([-b, [Q]])
    sol = np.linalg.solve(K, rhs)
    return sol[:N], sol[N]          # v, Lagrange multiplier nu


def solve_lq_box(P, b, h, v_max, Q=Q0, v_init=None):
    """Convex box-constrained QP (cap-aware LQ policy) via SLSQP with exact gradients."""
    N = P.shape[0]
    x0 = np.full(N, Q / (N * h)) if v_init is None else np.clip(v_init, 0, v_max)
    res = minimize(lambda v: (0.5 * v @ P @ v + b @ v, P @ v + b), x0, jac=True, method="SLSQP",
                   bounds=[(0.0, v_max)] * N,
                   constraints=[{"type": "eq", "fun": lambda v: h * v.sum() - Q, "jac": lambda v: h * np.ones(N)}],
                   options={"maxiter": 1000, "ftol": 1e-14})
    return res.x


def lq_cost(P, b, const, v):
    return float(0.5 * v @ P @ v + b @ v + const)


# --------------------------------------------------------------------------------------
# Feasible-set projection and nonlinear direct transcription (Pontryagin-equivalent KKT)
# --------------------------------------------------------------------------------------
def project_box_sum(v, lo, hi, total, h):
    """Euclidean projection onto {lo<=v<=hi, h*sum(v)=total} via bisection on a scalar shift."""
    a, b = -hi - np.max(np.abs(v)) - 1.0, hi + np.max(np.abs(v)) + 1.0
    for _ in range(200):
        s = 0.5 * (a + b)
        if h * np.clip(v + s, lo, hi).sum() > total:
            b = s
        else:
            a = s
    return np.clip(v + 0.5 * (a + b), lo, hi)


def solve_nl_schedule(mk: PropagatorMarket, starts, mpath=None, s2path=None, maxiter=600):
    """Direct transcription of the deterministic optimal-control problem (exact discrete KKT,
    i.e. the discrete Pontryagin conditions) with SLSQP + exact JAX adjoint gradients.
    Non-convex for delta < 1 -> multi-start; returns best solution and all start values."""
    c = mk.cfg
    N, h = c.N, c.dt
    mpath = np.ones(N) if mpath is None else np.asarray(mpath)
    s2path = np.ones(N) if s2path is None else np.asarray(s2path)
    th = mk.theta()
    mj, sj = jnp.asarray(mpath), jnp.asarray(s2path)

    def fun(v):
        val, gr = schedule_cost_vg(jnp.asarray(v), mj, sj, th)
        return float(val), np.asarray(gr, dtype=np.float64)

    cons = [{"type": "eq", "fun": lambda v: h * v.sum() - c.q0, "jac": lambda v: h * np.ones(N)}]
    best_v, best_f, vals = None, np.inf, []
    for v0 in starts:
        v0 = project_box_sum(np.asarray(v0, dtype=np.float64), 0.0, c.v_max, c.q0, h)
        try:
            res = minimize(fun, v0, jac=True, method="SLSQP", bounds=[(0.0, c.v_max)] * N,
                           constraints=cons, options={"maxiter": maxiter, "ftol": 1e-13})
            v = project_box_sum(res.x, 0.0, c.v_max, c.q0, h)
        except Exception:  # pragma: no cover
            continue
        f = fun(v)[0]
        vals.append(f)
        if f < best_f:
            best_f, best_v = f, v
    return best_v, best_f, vals


def _slsqp(fun, x0, lo, hi, h, q0, mask=None, maxiter=600):
    """SLSQP on the box/sum polytope; optional support mask (bins outside are frozen at 0)."""
    N = len(x0)
    if mask is None:
        mask = np.ones(N, dtype=bool)
    idx = np.where(mask)[0]
    if h * hi * len(idx) < q0 - 1e-12:
        return None, np.inf

    def f_sub(z):
        v = np.zeros(N)
        v[idx] = z
        val, gr = fun(v)
        return val, gr[idx]

    z0 = project_box_sum(np.asarray(x0)[idx], lo, hi, q0, h)
    res = minimize(f_sub, z0, jac=True, method="SLSQP", bounds=[(lo, hi)] * len(idx),
                   constraints=[{"type": "eq", "fun": lambda z: h * z.sum() - q0, "jac": lambda z: h * np.ones(len(idx))}],
                   options={"maxiter": maxiter, "ftol": 1e-13})
    v = np.zeros(N)
    v[idx] = project_box_sum(res.x, lo, hi, q0, h)
    return v, fun(v)[0]


def solve_nl_global(mk: PropagatorMarket, starts, rng, mpath=None, s2path=None, n_hops=60,
                    eps_path=(3e-2, 3e-3), periods=(2, 3, 4, 5, 6), verbose=False):
    """Global search for the non-convex (delta<1) direct-transcription problem:
       (1) multi-start SLSQP with an eps-homotopy of g (smooths the kink at v=0),
       (2) support-restricted re-optimisation on periodic on/off patterns (all phases),
       (3) basin hopping: random mass moves between bins + polish, Metropolis-free (greedy).
    Returns (v_best, J_best, diagnostics)."""
    c = mk.cfg
    N, h = c.N, c.dt
    mpath = np.ones(N) if mpath is None else np.asarray(mpath)
    s2path = np.ones(N) if s2path is None else np.asarray(s2path)
    mj, sj = jnp.asarray(mpath), jnp.asarray(s2path)

    def make_fun(eps):
        th = mk.with_cfg(eps_g=eps).theta() if eps != c.eps_g else mk.theta()

        def fun(v):
            val, gr = schedule_cost_vg(jnp.asarray(v), mj, sj, th)
            return float(val), np.asarray(gr, dtype=np.float64)
        return fun

    fun = make_fun(c.eps_g)
    pool = []
    homotopy = c.delta < 1.0 - 1e-12
    for v0 in starts:
        v = project_box_sum(np.asarray(v0, dtype=np.float64), 0.0, c.v_max, c.q0, h)
        if homotopy:
            for eps in eps_path:
                v, _ = _slsqp(make_fun(eps), v, 0.0, c.v_max, h, c.q0)
        v, f = _slsqp(fun, v, 0.0, c.v_max, h, c.q0)
        pool.append((f, v))
        # polish raw start without homotopy too (keeps exact patterns)
        v2, f2 = _slsqp(fun, v0, 0.0, c.v_max, h, c.q0)
        if v2 is not None:
            pool.append((f2, v2))
    n_multistart = len(pool)
    if homotopy:
        for p in periods:
            for duty in range(1, min(p, 3)):
                for ph in range(p):
                    mask = ((np.arange(N) + ph) % p) < duty
                    mask[-1] = True     # completion bin always allowed
                    v, f = _slsqp(fun, np.where(mask, 1.0, 0.0), 0.0, c.v_max, h, c.q0, mask=mask)
                    if v is not None:
                        pool.append((f, v))
    pool.sort(key=lambda z: z[0])
    best_f, best_v = pool[0]
    accepted = 0
    if homotopy and n_hops > 0:
        for it in range(n_hops):
            base = pool[min(int(rng.integers(0, 3)), len(pool) - 1)][1] if it % 4 == 3 else best_v
            v = base.copy()
            for _ in range(int(rng.integers(1, 4))):
                on = np.where(v > 1e-6)[0]
                i = int(rng.choice(on))
                j = int(rng.integers(0, N))
                frac = 1.0 if rng.random() < 0.6 else rng.uniform(0.2, 0.8)
                amt = min(frac * v[i], c.v_max - v[j])
                v[i] -= amt
                v[j] += amt
            mask = v > 1e-6
            mask[-1] = True
            v1, f1 = _slsqp(fun, v, 0.0, c.v_max, h, c.q0, mask=mask)
            if v1 is None:
                continue
            v2, f2 = _slsqp(fun, v1, 0.0, c.v_max, h, c.q0)
            if f2 > f1:
                v2, f2 = v1, f1
            if f2 < best_f - 1e-10:
                best_f, best_v = f2, v2
                accepted += 1
            pool.append((f2, v2))
            pool.sort(key=lambda z: z[0])
            pool = pool[:10]
    allf = np.array([p_[0] for p_ in pool])
    diag = {"n_multistart": n_multistart, "hops": n_hops, "hops_accepted": accepted,
            "top5": sorted(allf.tolist())[:5]}
    if verbose:
        print("   global:", diag)
    return best_v, best_f, diag


def random_burst_starts(rng, n, N, v_max, h, q0=Q0):
    out = []
    for i in range(n):
        kind = i % 3
        if kind == 0:   # Dirichlet bursts
            w = rng.dirichlet(np.full(N, 0.15))
            v = w * q0 / h
        elif kind == 1:  # periodic on/off at cap
            period = rng.integers(2, 7)
            duty = rng.integers(1, period)
            phase = rng.integers(0, period)
            v = np.where(((np.arange(N) + phase) % period) < duty, v_max, 0.0)
        else:           # smooth random U/front-loaded
            x = np.linspace(0, 1, N)
            v = 1.0 + rng.normal(0, 0.6) * (x - 0.5) + rng.uniform(0, 2) * ((x - 0.5) ** 2 - 1 / 12)
            v = np.maximum(v, 0)
        out.append(project_box_sum(v, 0.0, v_max, q0, h))
    return out


# --------------------------------------------------------------------------------------
# Policies + Monte Carlo evaluation in the TRUE market (common random numbers, chunked)
# --------------------------------------------------------------------------------------
class ScheduleTracker:
    """Open-loop plan expressed as a target inventory path; executed by tracking (then projected)."""

    def __init__(self, v_plan, dt=DT, q0=Q0, name="schedule"):
        v_plan = np.asarray(v_plan, dtype=np.float64)
        self.v_plan = v_plan
        self.q_target = q0 - dt * np.concatenate([[0.0], np.cumsum(v_plan)])
        self.dt = dt
        self.name = name

    def act(self, k, q, I, y):
        return (q - self.q_target[k + 1]) / self.dt


def simulate(mk: PropagatorMarket, policies: dict, n_paths: int = 20000, seed: int = 1234,
             chunk: int = 10000, keep_paths: int = 0):
    """Evaluate policies on identical liquidity paths. Returns per-policy summary dicts and,
    for paired comparisons, per-policy total-cost arrays are NOT kept (Welford over differences
    vs the first policy instead)."""
    c = mk.cfg
    names = list(policies)
    acc = {n: WelfordAccumulator() for n in names}
    acc_parts = {n: WelfordAccumulator((4,)) for n in names}
    acc_v = {n: WelfordAccumulator((c.N,)) for n in names}
    acc_idle = {n: WelfordAccumulator() for n in names}
    acc_left = {n: WelfordAccumulator() for n in names}
    acc_diff = {n: WelfordAccumulator() for n in names}   # paired diff vs reference = names[0]
    sample_paths = {n: [] for n in names}
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_paths:
        n = min(chunk, n_paths - done)
        Z = rng.standard_normal((n, c.N))
        ref_cost = None
        for name in names:
            pol = policies[name]
            q = np.full(n, c.q0)
            I = np.zeros((n, mk.M))
            y = np.full(n, c.y0)
            parts = np.zeros((n, 4))
            vs = np.zeros((n, c.N))
            for k in range(c.N):
                v = mk.project(k, q, np.asarray(pol.act(k, q, I, y), dtype=np.float64))
                q, I, cp = mk.step_np(q, I, y, v)
                parts[:, :3] += cp
                vs[:, k] = v
                y = y * mk.ou_a + mk.ou_b * Z[:, k]
            parts[:, 3] = mk.terminal_np(q, I)
            tot = parts.sum(axis=1)
            acc[name].update(tot)
            acc_parts[name].update(parts)
            acc_v[name].update(vs)
            active = vs > 1e-9
            # idle fraction among bins strictly before completion
            last = np.where(active.any(1), c.N - np.argmax(active[:, ::-1], axis=1), 0)
            idle = np.array([(vs[i, :last[i]] < 0.05).mean() if last[i] > 0 else 0.0 for i in range(min(n, 2000))])
            acc_idle[name].update(idle)
            acc_left[name].update(q)
            if ref_cost is None:
                ref_cost = tot
            acc_diff[name].update(tot - ref_cost)
            if keep_paths and len(sample_paths[name]) < keep_paths:
                sample_paths[name].extend(list(vs[: keep_paths - len(sample_paths[name])]))
            del q, I, y, parts, vs
        done += n
        del Z
        gc.collect()
    out = {}
    for name in names:
        s = acc[name].summary()
        out[name] = {
            "cost_mean": s["mean"], "cost_se": s["se"], "cost_std": s["std"],
            "parts_mean": dict(zip(["transient", "temporary", "risk", "terminal"], acc_parts[name].mean.tolist())),
            "diff_vs_ref_mean": float(acc_diff[name].mean), "diff_vs_ref_se": float(acc_diff[name].se) if acc_diff[name].count > 1 else 0.0,
            "mean_v": acc_v[name].mean.tolist(),
            "idle_frac": float(acc_idle[name].mean),
            "leftover_mean": float(acc_left[name].mean),
            "n_paths": int(acc[name].count),
        }
        if keep_paths:
            out[name]["sample_v"] = np.asarray(sample_paths[name]).tolist()
    return out


def burstiness(v, tol=0.05):
    v = np.asarray(v)
    active = np.where(v > 1e-9)[0]
    if len(active) == 0:
        return {"idle_frac": 0.0, "switches": 0, "cv": 0.0}
    seg = v[: active[-1] + 1]
    on = seg > tol
    return {"idle_frac": float(1.0 - on.mean()), "switches": int(np.sum(on[1:] != on[:-1])),
            "cv": float(seg.std() / max(seg.mean(), 1e-12))}


# --------------------------------------------------------------------------------------
# Default model construction (cached)
# --------------------------------------------------------------------------------------
_CACHE: dict = {}


def default_kernel():
    if "kernel" not in _CACHE:
        c = calibrate_c()
        rho, alpha, diag = fit_exp_modes(c)
        ow = match_ow(rho, alpha)
        _CACHE["kernel"] = (c, rho, alpha, diag, ow)
    return _CACHE["kernel"]


def make_market(**kw) -> PropagatorMarket:
    c, rho, alpha, _, _ = default_kernel()
    return PropagatorMarket(rho, alpha, MarketConfig(**kw))


# --------------------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    import time
    t0 = time.time()
    c, rho, alpha, diag, ow = default_kernel()
    np.set_printoptions(precision=5, suppress=False)
    print(f"c = {c:.4f} bps/day^0.5 ; rho = {rho} ; alpha = {alpha}")
    print("lift diag:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in diag.items()})
    print("OW match:", ow)
    mk = make_market(delta=1.0)
    h = mk.cfg.dt
    # (1) state-space simulator vs independent kernel-matrix quadratic form (delta=1)
    A4 = kernel_matrix(lambda x: K2_exp(x, rho, alpha), N_STEPS, h)
    P, b, const = lq_quadratic(A4, mk.cfg.eta, mk.cfg.risk, h)
    v_kkt, nu = solve_lq_kkt(P, b, h)
    rng = np.random.default_rng(0)
    for v in (np.ones(N_STEPS), v_kkt, project_box_sum(rng.uniform(0, 3, N_STEPS), 0, 40, 1, h)):
        jq = lq_cost(P, b, const, v)
        js = schedule_cost_np(mk, v)
        print(f"  quad-form {jq:.10f}  state-space {js:.10f}  |diff| {abs(jq - js):.2e}")
    # (2) numpy MC simulator == JAX schedule cost (deterministic market, feasible plan)
    pol = {"kkt": ScheduleTracker(v_kkt)}
    r = simulate(mk, pol, n_paths=10, chunk=10)
    print("  np-sim", r["kkt"]["cost_mean"], " jax", schedule_cost_np(mk, v_kkt))
    # (3) stochastic market: MC mean of open-loop schedule == exact formula with mean multipliers
    mks = make_market(delta=0.5, v_max=2.0, xi_y=XI_STOCH)
    vt = np.ones(N_STEPS)
    em, es2 = mks.mean_multipliers()
    exact = schedule_cost_np(mks, vt, em, es2)
    r = simulate(mks, {"twap": ScheduleTracker(vt)}, n_paths=20000)
    print(f"  stoch TWAP exact {exact:.5f}  MC {r['twap']['cost_mean']:.5f} +- {1.96 * r['twap']['cost_se']:.5f}")
    print(f"done in {time.time() - t0:.1f}s, RSS {get_rss_mb():.0f} MB")
