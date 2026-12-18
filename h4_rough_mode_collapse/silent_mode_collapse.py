"""Part 2: The 'Silent Mode-Collapse' Diagnostic Experiment.

Constructs TWO ground-truth lifted rough-volatility PDEs for N = 6 (Abi Jaber geometric lift,
lambda_i log-spaced on [0.1, 1e3], plus stiff test lambda_max = 1e4):
  (a) Exact analytical 7D lifted rBergomi Squared-Return + 30-day Forward-Variance (VIX^2) PDE
      Phi(x, Y) = 50 x^2 + 25 VIX_T^2(Y) on T = 1M = 1/12 (verified to < 1e-12 via JAX autodiff!)
  (b) Nonlinear 6D 1M VIX Call Option PDE
      Phi(Y) = 100 max(VIX_T(Y) - 0.20, 0) on T = 1M = 1/12 (exact conditional Gaussian QMC oracle)

Trains three JAX-PINN baselines (Raw-Y Vanilla, Stationary-Normalized Y_tilde, and
Stationary-Normalized + GradNorm/NTK-Weighted) and measures:
  1. Deceptively small ATM t=0 & global price relative errors (< 0.5-1%!)
  2. Mode-by-mode Gradient Recovery Ratio r_i = ||d_{Y_i} u_theta||_L2 / ||d_{Y_i} u*||_L2 vs lambda_i
     (plus cosine similarity and relative gradient error, globally and in the short-maturity boundary layer)
  3. Spectral Stiffness Diagnostic: per-mode residual variance (~ lambda_i^2) & NTK Gram spectrum / kappa
  4. Hidden Downstream Catastrophe: 1W short-maturity leverage/skew sensitivity, VIX dV/dY_fast,
     and shocked fast-mode states (after a sudden 1-day jump where Y_fast != 0)
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2",
)
if "/home/stoch/Desktop/PINNS" not in sys.path:
    sys.path.insert(0, "/home/stoch/Desktop/PINNS")
if "/home/stoch/Desktop/PINNS/h4_rough_mode_collapse" not in sys.path:
    sys.path.insert(0, "/home/stoch/Desktop/PINNS/h4_rough_mode_collapse")

from shared import configure_cpu, get_rss_mb

configure_cpu(threads=2, enable_x64=True)

import json
import time
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.special import roots_legendre

from rough_vol_utils import MarkovLift, build_geometric_lift

OUT_DIR = Path("/home/stoch/Desktop/PINNS/h4_rough_mode_collapse")

XI0 = 0.04
ETA = 1.9
RHO = -0.9
H_DEFAULT = 0.1
T_HORIZON = 1.0 / 12.0  # 1M horizon for both 7D analytical PDE and 6D VIX Call PDE
DELTA_VIX = 1.0 / 12.0  # 30-day VIX averaging window
K_VIX = 0.20

_XG18, _WG18 = roots_legendre(18)
_UGL18 = jnp.asarray(0.5 * (_XG18 + 1.0), dtype=jnp.float64)
_WGL18 = jnp.asarray(0.5 * _WG18, dtype=jnp.float64)

_XG24, _WG24 = roots_legendre(24)
_UGL24 = jnp.asarray(0.5 * (_XG24 + 1.0), dtype=jnp.float64)
_WGL24 = jnp.asarray(0.5 * _WG24, dtype=jnp.float64)


# =============================================================================
# Exact Analytical PDE (a): 7D Lifted rBergomi Return + 30d Forward-Variance
# Phi(x, Y) = 50 x^2 + 25 VIX_T^2(Y)
# =============================================================================

def _make_nodes_log_split(
    a: jnp.ndarray,
    b: jnp.ndarray,
    breaks: list[jnp.ndarray],
    ugl: jnp.ndarray = _UGL18,
    wgl: jnp.ndarray = _WGL18,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    br = jnp.sort(jnp.clip(jnp.asarray(breaks, dtype=jnp.float64), a, b))
    pts = jnp.concatenate([jnp.array([a], dtype=jnp.float64), br, jnp.array([b], dtype=jnp.float64)])
    lo = pts[:-1, None]
    hi = pts[1:, None]
    ns = (lo + (hi - lo) * ugl[None, :]).reshape(-1)
    ws = ((hi - lo) * wgl[None, :]).reshape(-1)
    return ns, ws


def make_exact_rbergomi_oracle(
    lift: MarkovLift,
    T: float = T_HORIZON,
    delta_vix: float = DELTA_VIX,
    xi0: float = XI0,
    eta: float = ETA,
    rho: float = RHO,
    w_x2: float = 50.0,
    w_vix2: float = 25.0,
) -> tuple[Callable, Callable, Callable, Callable]:
    """Exact <1e-12 JAX analytical oracle for 7D lifted rBergomi PDE with Phi(x, Y) = w_x2*x^2 + w_vix2*VIX_T^2(Y).

    Returns (u_exact_scalar, payoff_batch, u_and_grads_batch, verify_pde_point).
    """
    lam = jnp.asarray(lift.lam, dtype=jnp.float64)
    c = jnp.asarray(lift.c, dtype=jnp.float64)
    lam_sum = lam[:, None] + lam[None, :]
    cc = jnp.outer(c, c)

    def V_N(t: jnp.ndarray) -> jnp.ndarray:
        t_a = jnp.asarray(t, dtype=jnp.float64)
        ex = (1.0 - jnp.exp(-lam_sum * t_a[..., None, None])) / lam_sum
        return jnp.sum(cc * ex, axis=(-2, -1))

    def K_hat(dt: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(c * jnp.exp(-lam * dt[..., None]), axis=-1)

    def C_cov(u: jnp.ndarray, s: jnp.ndarray) -> jnp.ndarray:
        term = (
            cc
            * jnp.exp(-lam[None, :] * (s - u)[..., None, None])
            * (1.0 - jnp.exp(-lam_sum * u[..., None, None]))
            / lam_sum
        )
        return jnp.sum(term, axis=(-2, -1))

    n_br = min(3, lift.N)
    base_breaks = [10.0 / lam[-k] for k in range(1, n_br + 1)]

    def vix2_exact_scalar(tau: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
        t0 = T - tau
        rn, wn = _make_nodes_log_split(tau, tau + delta_vix, [tau + b for b in base_breaks], _UGL24, _WGL24)
        mu = jnp.sum(c * jnp.exp(-lam * rn[:, None]) * Y[None, :], axis=-1)
        fv = xi0 * jnp.exp(eta * mu - 0.5 * (eta ** 2) * (V_N(t0 + rn) - V_N(rn)))
        return jnp.sum(wn * fv) / delta_vix

    def x2_exact_scalar(tau: jnp.ndarray, x: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
        t0 = T - tau
        s_nodes, ws_nodes = _make_nodes_log_split(jnp.array(0.0), tau, base_breaks, _UGL18, _WGL18)

        def m1_fn(r: jnp.ndarray) -> jnp.ndarray:
            mu = jnp.sum(c * jnp.exp(-lam * r[..., None]) * Y, axis=-1)
            return xi0 * jnp.exp(eta * mu - 0.5 * (eta ** 2) * (V_N(t0 + r) - V_N(r)))

        def mhalf_fn(r: jnp.ndarray) -> jnp.ndarray:
            mu = jnp.sum(c * jnp.exp(-lam * r[..., None]) * Y, axis=-1)
            return jnp.sqrt(xi0) * jnp.exp(
                0.5 * eta * mu - 0.25 * (eta ** 2) * V_N(t0 + r) + 0.125 * (eta ** 2) * V_N(r)
            )

        m1_s = m1_fn(s_nodes)
        int_m1 = jnp.sum(ws_nodes * m1_s)

        def inner_integrals(s_val: jnp.ndarray, m1_val: jnp.ndarray) -> jnp.ndarray:
            br_in = base_breaks + [s_val - b for b in base_breaks]
            un, wn = _make_nodes_log_split(jnp.array(0.0), s_val, br_in, _UGL18, _WGL18)
            m1_u = m1_fn(un)
            mh_u = mhalf_fn(un)
            cov = C_cov(un, jnp.full_like(un, s_val))
            kh = K_hat(s_val - un)
            t_vv = 0.5 * m1_val * jnp.sum(wn * m1_u * jnp.exp((eta ** 2) * cov))
            t_lev = -rho * eta * m1_val * jnp.sum(wn * kh * mh_u * jnp.exp(0.5 * (eta ** 2) * cov))
            return t_vv + t_lev

        dbl = jnp.sum(ws_nodes * jax.vmap(inner_integrals)(s_nodes, m1_s))
        return x * x + (1.0 - x) * int_m1 + dbl

    def u_exact_scalar(tau: jnp.ndarray, x: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
        return w_x2 * x2_exact_scalar(tau, x, Y) + w_vix2 * vix2_exact_scalar(tau, Y)

    # Fast exact terminal payoff at tau = 0
    rn0, wn0 = _make_nodes_log_split(jnp.array(0.0), jnp.array(delta_vix), base_breaks, _UGL24, _WGL24)
    loadings0 = c[:, None] * jnp.exp(-jnp.outer(lam, rn0))  # (N, Q)
    vcond0 = V_N(T + rn0) - V_N(rn0)                        # (Q,)
    wn0_norm = wn0 / delta_vix

    def payoff_batch(xs: jnp.ndarray, Ys: jnp.ndarray) -> jnp.ndarray:
        W_q = Ys @ loadings0  # (B, Q)
        fv = xi0 * jnp.exp(eta * W_q - 0.5 * (eta ** 2) * vcond0[None, :])
        vix2 = fv @ wn0_norm
        return w_x2 * (xs * xs) + w_vix2 * vix2

    @jax.jit
    def u_and_grads_batch(taus: jnp.ndarray, xs: jnp.ndarray, Ys: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        vg = jax.value_and_grad(u_exact_scalar, argnums=(1, 2))
        vals, (gx, gY) = jax.lax.map(lambda a: vg(a[0], a[1], a[2]), (taus, xs, Ys))
        return vals, gx, gY

    @jax.jit
    def verify_pde_point(tau: jnp.ndarray, x: jnp.ndarray, Y: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        u_tau = jax.grad(u_exact_scalar, argnums=0)(tau, x, Y)
        u_x = jax.grad(u_exact_scalar, argnums=1)(tau, x, Y)
        u_Y = jax.grad(u_exact_scalar, argnums=2)(tau, x, Y)
        v = xi0 * jnp.exp(eta * jnp.dot(c, Y) - 0.5 * (eta ** 2) * V_N(T - tau))

        def u_z(z: jnp.ndarray) -> jnp.ndarray:
            return u_exact_scalar(tau, z[0], z[1:])

        z = jnp.concatenate([jnp.array([x]), Y])
        e1 = jnp.concatenate([jnp.array([rho * jnp.sqrt(v)]), jnp.ones(lift.N)])
        e2 = jnp.concatenate([jnp.array([jnp.sqrt(1.0 - rho ** 2) * jnp.sqrt(v)]), jnp.zeros(lift.N)])

        def dg(z_: jnp.ndarray, e_: jnp.ndarray) -> jnp.ndarray:
            return jax.jvp(u_z, (z_,), (e_,))[1]

        d2_1 = jax.jvp(lambda z_: dg(z_, e1), (z,), (e1,))[1]
        d2_2 = jax.jvp(lambda z_: dg(z_, e2), (z,), (e2,))[1]
        L_u = 0.5 * d2_1 + 0.5 * d2_2 - 0.5 * v * u_x - jnp.dot(lam * Y, u_Y)
        return u_tau - L_u, u_exact_scalar(tau, x, Y)

    return u_exact_scalar, payoff_batch, u_and_grads_batch, verify_pde_point


# =============================================================================
# Nonlinear PDE (b): 6D Lifted 1M VIX Call Option PDE + Exact Conditional QMC
# =============================================================================

def make_vix_payoff_and_oracle(
    lift: MarkovLift,
    T_vix: float = T_HORIZON,
    delta_vix: float = DELTA_VIX,
    K_vix: float = K_VIX,
    xi0: float = XI0,
    eta: float = ETA,
    scale: float = 100.0,
    n_quad_vix: int = 24,
) -> tuple[Callable, Callable]:
    """Exact lifted VIX Call payoff Phi(Y) = scale * max(VIX(Y) - K, 0) and exact conditional QMC oracle."""
    xg, wg = roots_legendre(n_quad_vix)
    u = 0.5 * (xg + 1.0)
    tau_q = delta_vix * (u ** 3)
    w_q = 0.5 * wg * 3.0 * (u ** 2)

    loadings_np = lift.c[:, None] * np.exp(-np.outer(lift.lam, tau_q))
    var_cond_np = lift.variance(T_vix + tau_q) - lift.variance(tau_q)
    loadings = jnp.asarray(loadings_np, dtype=jnp.float64)
    var_cond = jnp.asarray(var_cond_np, dtype=jnp.float64)
    w_q_j = jnp.asarray(w_q, dtype=jnp.float64)

    def vix_payoff_batch(Ys: jnp.ndarray) -> jnp.ndarray:
        W_q = Ys @ loadings
        fwd_v = xi0 * jnp.exp(eta * W_q - 0.5 * (eta ** 2) * var_cond[None, :])
        vix = jnp.sqrt(jnp.maximum(fwd_v @ w_q_j, 1e-14))
        return scale * jnp.maximum(vix - K_vix, 0.0)

    def oracle_batch(
        taus_np: np.ndarray,
        Ys_np: np.ndarray,
        n_mc: int = 16_384,
        seed: int = 4242,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        half = n_mc // 2
        z_h = rng.standard_normal((half, lift.N))
        Z = np.concatenate([z_h, -z_h], axis=0)

        M = len(taus_np)
        vals = np.empty(M, dtype=np.float64)
        grads = np.empty((M, lift.N), dtype=np.float64)
        lam_np = lift.lam
        lam_sum_np = lam_np[:, None] + lam_np[None, :]

        for idx in range(M):
            tau = float(taus_np[idx])
            y0 = Ys_np[idx]
            if tau <= 1e-12:
                W_q = y0 @ loadings_np
                fwd_v = xi0 * np.exp(eta * W_q - 0.5 * (eta ** 2) * var_cond_np)
                vix = np.sqrt(max(float(fwd_v @ w_q), 1e-14))
                vals[idx] = scale * max(vix - K_vix, 0.0)
                grads[idx] = scale * (0.5 / vix) * eta * (loadings_np @ (w_q * fwd_v)) if vix > K_vix else 0.0
                continue

            dec = np.exp(-lam_np * tau)
            cov = (1.0 - np.exp(-lam_sum_np * tau)) / lam_sum_np
            cov = 0.5 * (cov + cov.T)
            evals, evecs = np.linalg.eigh(cov)
            L = evecs * np.sqrt(np.maximum(evals, 0.0))[None, :]
            Y_T = (dec * y0)[None, :] + Z @ L.T

            W_q = Y_T @ loadings_np
            fwd_v = xi0 * np.exp(eta * W_q - 0.5 * (eta ** 2) * var_cond_np[None, :])
            vix = np.sqrt(np.maximum(fwd_v @ w_q, 1e-14))
            itm = vix > K_vix
            vals[idx] = float(np.mean(scale * np.maximum(vix - K_vix, 0.0)))
            if np.any(itm):
                coef = np.where(itm, scale * 0.5 * eta / vix, 0.0)[:, None] * fwd_v * w_q[None, :]
                dY_T = np.mean(coef, axis=0) @ loadings_np.T
                grads[idx] = dec * dY_T
            else:
                grads[idx] = 0.0

        return vals, grads

    return vix_payoff_batch, oracle_batch


# =============================================================================
# Pure-JAX MLP, Rank-2 JVP Verification & Physical State Sampler
# =============================================================================

def init_mlp(key: jax.Array, layer_sizes: list[int]) -> list[tuple[jnp.ndarray, jnp.ndarray]]:
    params = []
    keys = jax.random.split(key, len(layer_sizes) - 1)
    for k, (din, dout) in zip(keys, zip(layer_sizes[:-1], layer_sizes[1:])):
        limit = np.sqrt(6.0 / (din + dout))
        W = jax.random.uniform(k, (din, dout), minval=-limit, maxval=limit, dtype=jnp.float64)
        b = jnp.zeros((dout,), dtype=jnp.float64)
        params.append((W, b))
    return params


def mlp_forward(params: list[tuple[jnp.ndarray, jnp.ndarray]], x: jnp.ndarray) -> jnp.ndarray:
    h = x
    for W, b in params[:-1]:
        h = jnp.tanh(h @ W + b)
    W_last, b_last = params[-1]
    return (h @ W_last + b_last).squeeze(-1)


def sample_Y_mixture(rng: np.random.Generator, n: int, lam: np.ndarray, T: float, std_mult: float = 0.85) -> np.ndarray:
    """50/50 mixture of exact finite-horizon OU-correlated and isotropic draws on [0, T]."""
    N = len(lam)
    n1 = n // 2
    n2 = n - n1
    sig_T = np.sqrt((1.0 - np.exp(-2.0 * lam * T)) / (2.0 * lam))
    Y_iso = rng.standard_normal((n1, N)) * (std_mult * sig_T)[None, :]
    lam_sum = lam[:, None] + lam[None, :]
    cov = (1.0 - np.exp(-lam_sum * T)) / lam_sum
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    L = evecs * np.sqrt(np.maximum(evals, 0.0))[None, :]
    Y_ou = (rng.standard_normal((n2, N)) @ L.T) * std_mult
    Y = np.concatenate([Y_iso, Y_ou], axis=0)
    rng.shuffle(Y, axis=0)
    return Y


def verify_rank2_jvp_vs_fd(lift: MarkovLift, T: float = T_HORIZON) -> tuple[float, float]:
    """Verify Rank-2 directional JVP PDE operator against BOTH exact full Hessian (1e-14) and FD (<1e-7)."""
    params = init_mlp(jax.random.PRNGKey(99), [lift.N + 2, 32, 32, 1])
    lam = jnp.asarray(lift.lam, dtype=jnp.float64)
    c = jnp.asarray(lift.c, dtype=jnp.float64)
    lam_sum = lam[:, None] + lam[None, :]
    cc = jnp.outer(c, c)

    def V_N(t: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(cc * (1.0 - jnp.exp(-lam_sum * t)) / lam_sum)

    def u_fn(tau: jnp.ndarray, x: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
        inp = jnp.concatenate([jnp.array([tau / T, x]), jnp.sqrt(2.0 * lam) * Y])
        return mlp_forward(params, inp)

    def L_jvp(tau: jnp.ndarray, x: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
        v = XI0 * jnp.exp(ETA * jnp.dot(c, Y) - 0.5 * (ETA ** 2) * V_N(T - tau))
        u_x = jax.grad(u_fn, argnums=1)(tau, x, Y)
        u_Y = jax.grad(u_fn, argnums=2)(tau, x, Y)
        u_z = lambda z: u_fn(tau, z[0], z[1:])
        z = jnp.concatenate([jnp.array([x]), Y])
        e1 = jnp.concatenate([jnp.array([RHO * jnp.sqrt(v)]), jnp.ones(lift.N)])
        e2 = jnp.concatenate([jnp.array([jnp.sqrt(1.0 - RHO ** 2) * jnp.sqrt(v)]), jnp.zeros(lift.N)])
        dg = lambda z_, e_: jax.jvp(u_z, (z_,), (e_,))[1]
        d2_1 = jax.jvp(lambda z_: dg(z_, e1), (z,), (e1,))[1]
        d2_2 = jax.jvp(lambda z_: dg(z_, e2), (z,), (e2,))[1]
        return 0.5 * d2_1 + 0.5 * d2_2 - 0.5 * v * u_x - jnp.dot(lam * Y, u_Y)

    def L_hess(tau: jnp.ndarray, x: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
        v = XI0 * jnp.exp(ETA * jnp.dot(c, Y) - 0.5 * (ETA ** 2) * V_N(T - tau))
        u_z = lambda z: u_fn(tau, z[0], z[1:])
        z = jnp.concatenate([jnp.array([x]), Y])
        g = jax.grad(u_z)(z)
        H_mat = jax.hessian(u_z)(z)
        e1 = jnp.concatenate([jnp.array([RHO * jnp.sqrt(v)]), jnp.ones(lift.N)])
        e2 = jnp.concatenate([jnp.array([jnp.sqrt(1.0 - RHO ** 2) * jnp.sqrt(v)]), jnp.zeros(lift.N)])
        A = jnp.outer(e1, e1) + jnp.outer(e2, e2)
        return 0.5 * jnp.sum(A * H_mat) - 0.5 * v * g[0] - jnp.dot(lam * Y, g[1:])

    def L_fd(tau: float, x: float, Y: np.ndarray, eps: float = 1e-5) -> float:
        v = float(XI0 * np.exp(ETA * np.dot(lift.c, Y) - 0.5 * (ETA ** 2) * lift.variance_scalar(T - tau)))
        z = np.concatenate([[x], Y])
        d = len(z)
        u0 = float(u_fn(jnp.array(tau), jnp.array(x), jnp.asarray(Y)))
        eval_z = lambda zv: float(u_fn(jnp.array(tau), jnp.array(zv[0]), jnp.asarray(zv[1:])))
        g = np.zeros(d)
        H_mat = np.zeros((d, d))
        for i in range(d):
            ei = np.zeros(d); ei[i] = eps
            fp, fm = eval_z(z + ei), eval_z(z - ei)
            g[i] = (fp - fm) / (2.0 * eps)
            H_mat[i, i] = (fp - 2.0 * u0 + fm) / (eps * eps)
        for i in range(d):
            for j in range(i + 1, d):
                ei = np.zeros(d); ei[i] = eps
                ej = np.zeros(d); ej[j] = eps
                hij = (eval_z(z + ei + ej) - eval_z(z + ei - ej) - eval_z(z - ei + ej) + eval_z(z - ei - ej)) / (4.0 * eps * eps)
                H_mat[i, j] = H_mat[j, i] = hij
        e1 = np.concatenate([[RHO * np.sqrt(v)], np.ones(lift.N)])
        e2 = np.concatenate([[np.sqrt(1.0 - RHO ** 2) * np.sqrt(v)], np.zeros(lift.N)])
        A = np.outer(e1, e1) + np.outer(e2, e2)
        return float(0.5 * np.sum(A * H_mat) - 0.5 * v * g[0] - np.dot(lift.lam * Y, g[1:]))

    rng = np.random.default_rng(7)
    max_fd, max_hess = 0.0, 0.0
    for _ in range(5):
        tau = float(rng.uniform(0.01, T * 0.9))
        x = float(rng.normal(0.0, 0.08))
        Y = rng.normal(0.0, 1.0, size=lift.N) / np.sqrt(2.0 * lift.lam)
        vj = float(L_jvp(jnp.array(tau), jnp.array(x), jnp.asarray(Y)))
        vh = float(L_hess(jnp.array(tau), jnp.array(x), jnp.asarray(Y)))
        vf = L_fd(tau, x, Y)
        max_hess = max(max_hess, abs(vj - vh) / max(abs(vh), 1.0))
        max_fd = max(max_fd, abs(vj - vf) / max(abs(vf), 1.0))
    return max_hess, max_fd


# =============================================================================
# PINN Trainers for PDE (a) (7D Exact Analytical) and PDE (b) (6D VIX Call)
# =============================================================================

def train_pinn_analytical(
    lift: MarkovLift,
    payoff_batch: Callable,
    mode: str,  # "raw", "norm", "norm_gradnorm"
    n_steps: int = 3500,
    batch_pde: int = 128,
    batch_ic: int = 64,
    width: int = 64,
    depth: int = 3,
    lr_init: float = 3e-3,
    seed: int = 101,
    T: float = T_HORIZON,
    eval_points: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    N = lift.N
    lam = jnp.asarray(lift.lam, dtype=jnp.float64)
    c = jnp.asarray(lift.c, dtype=jnp.float64)
    inv_sig_T = jnp.sqrt((2.0 * lam) / (1.0 - jnp.exp(-2.0 * lam * T)))
    lam_sum = lam[:, None] + lam[None, :]
    cc = jnp.outer(c, c)
    use_norm = mode in ("norm", "norm_gradnorm")
    use_gradnorm = mode == "norm_gradnorm"

    def V_N(t: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(cc * (1.0 - jnp.exp(-lam_sum * t)) / lam_sum)

    params = init_mlp(jax.random.PRNGKey(seed), [N + 2] + [width] * depth + [1])

    def u_net_scalar(p: Any, tau: jnp.ndarray, x: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
        y_feat = (Y * inv_sig_T) if use_norm else Y
        inp = jnp.concatenate([jnp.array([tau / T, x / 0.12]), y_feat])
        return mlp_forward(p, inp)

    def pde_res_scalar(p: Any, tau: jnp.ndarray, x: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
        u_tau = jax.grad(u_net_scalar, argnums=1)(p, tau, x, Y)
        u_x = jax.grad(u_net_scalar, argnums=2)(p, tau, x, Y)
        u_Y = jax.grad(u_net_scalar, argnums=3)(p, tau, x, Y)
        v = XI0 * jnp.exp(ETA * jnp.dot(c, Y) - 0.5 * (ETA ** 2) * V_N(T - tau))
        u_z = lambda z: u_net_scalar(p, tau, z[0], z[1:])
        z = jnp.concatenate([jnp.array([x]), Y])
        e1 = jnp.concatenate([jnp.array([RHO * jnp.sqrt(v)]), jnp.ones(N)])
        e2 = jnp.concatenate([jnp.array([jnp.sqrt(1.0 - RHO ** 2) * jnp.sqrt(v)]), jnp.zeros(N)])
        dg = lambda z_, e_: jax.jvp(u_z, (z_,), (e_,))[1]
        d2_1 = jax.jvp(lambda z_: dg(z_, e1), (z,), (e1,))[1]
        d2_2 = jax.jvp(lambda z_: dg(z_, e2), (z,), (e2,))[1]
        L_u = 0.5 * d2_1 + 0.5 * d2_2 - 0.5 * v * u_x - jnp.dot(lam * Y, u_Y)
        return u_tau - L_u

    @jax.jit
    def mode_residual_variances(p: Any, taus: jnp.ndarray, xs: jnp.ndarray, Ys: jnp.ndarray) -> jnp.ndarray:
        def per_pt(tau: jnp.ndarray, x: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
            u_Y_fn = lambda Y_: u_net_scalar(p, tau, x, Y_)
            gY = jax.grad(u_Y_fn)(Y)

            def diag_h_i(i: int) -> jnp.ndarray:
                ei = jax.nn.one_hot(i, N, dtype=jnp.float64)
                return jax.jvp(lambda Y_: jax.jvp(u_Y_fn, (Y_,), (ei,))[1], (Y,), (ei,))[1]

            h_diag = jnp.array([diag_h_i(i) for i in range(N)])
            return 0.5 * h_diag - lam * Y * gY

        return jnp.var(jax.vmap(per_pt)(taus, xs, Ys), axis=0)

    def loss_parts(p: Any, taus: jnp.ndarray, xs: jnp.ndarray, Ys: jnp.ndarray, x_ic: jnp.ndarray, Y_ic: jnp.ndarray):
        res = jax.vmap(pde_res_scalar, in_axes=(None, 0, 0, 0))(p, taus, xs, Ys)
        l_pde = jnp.mean(res * res)
        pred_ic = jax.vmap(u_net_scalar, in_axes=(None, None, 0, 0))(p, jnp.array(0.0), x_ic, Y_ic)
        target_ic = payoff_batch(x_ic, Y_ic)
        l_ic = jnp.mean((pred_ic - target_ic) ** 2)
        return l_pde, l_ic

    schedule = optax.cosine_decay_schedule(init_value=lr_init, decay_steps=n_steps, alpha=0.02)
    optimizer = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(schedule))
    opt_state = optimizer.init(params)

    @jax.jit
    def step_fn(p, st, taus, xs, Ys, x_ic, Y_ic, w_pde, w_ic):
        def tot_loss(p_):
            lp, li = loss_parts(p_, taus, xs, Ys, x_ic, Y_ic)
            return w_pde * lp + w_ic * li, (lp, li)

        (_, (lp, li)), grads = jax.value_and_grad(tot_loss, has_aux=True)(p)
        updates, st_new = optimizer.update(grads, st, p)
        return optax.apply_updates(p, updates), st_new, lp, li

    @jax.jit
    def compute_grad_norms(p, taus, xs, Ys, x_ic, Y_ic):
        gp = jax.grad(lambda p_: loss_parts(p_, taus, xs, Ys, x_ic, Y_ic)[0])(p)
        gi = jax.grad(lambda p_: loss_parts(p_, taus, xs, Ys, x_ic, Y_ic)[1])(p)
        npde = jnp.sqrt(sum(jnp.sum(a * a) for a in jax.tree_util.tree_leaves(gp)) + 1e-16)
        nic = jnp.sqrt(sum(jnp.sum(a * a) for a in jax.tree_util.tree_leaves(gi)) + 1e-16)
        return npde, nic

    @jax.jit
    def predict_and_grad(p, taus, xs, Ys):
        fn = jax.value_and_grad(u_net_scalar, argnums=(2, 3))
        vals, (gx, gY) = jax.vmap(fn, in_axes=(None, 0, 0, 0))(p, taus, xs, Ys)
        return vals, gx, gY

    rng = np.random.default_rng(seed)
    tau_diag = jnp.asarray(rng.uniform(0.002, T, size=256), dtype=jnp.float64)
    x_diag = jnp.asarray(rng.normal(0.0, 0.08, size=256), dtype=jnp.float64)
    Y_diag = jnp.asarray(sample_Y_mixture(rng, 256, lift.lam, T, std_mult=0.85), dtype=jnp.float64)
    init_mode_var = np.asarray(mode_residual_variances(params, tau_diag, x_diag, Y_diag))

    # NTK / Gauss-Newton Gram spectrum via fast lax.map
    ntk_M = 80
    p_flat, unravel = jax.flatten_util.ravel_pytree(params)

    @jax.jit
    def compute_J_pde(pf, ts_, xs_, Ys_):
        return jax.lax.map(
            lambda a: jax.grad(lambda pf_: pde_res_scalar(unravel(pf_), a[0], a[1], a[2]))(pf),
            (ts_, xs_, Ys_),
        )

    J_pde = np.asarray(compute_J_pde(p_flat, tau_diag[:ntk_M], x_diag[:ntk_M], Y_diag[:ntk_M]))
    ntk_evals = np.sort(np.maximum(np.linalg.eigvalsh(J_pde @ J_pde.T), 0.0))[::-1]
    ntk_cond = float(ntk_evals[0] / max(ntk_evals[-1], 1e-16))
    ntk_cond_top90 = float(ntk_evals[0] / max(ntk_evals[int(0.9 * ntk_M) - 1], 1e-16))

    w_pde = 1.0
    w_ic = 100.0
    history = {"step": [], "l_pde": [], "l_ic": [], "w_ic": [], "r_modes": []}

    for step in range(1, n_steps + 1):
        taus = jnp.asarray(rng.uniform(1e-4, T, size=batch_pde), dtype=jnp.float64)
        xs = jnp.asarray(rng.normal(0.0, 0.08, size=batch_pde), dtype=jnp.float64)
        Ys = jnp.asarray(sample_Y_mixture(rng, batch_pde, lift.lam, T, std_mult=0.85), dtype=jnp.float64)
        x_ic = jnp.asarray(rng.normal(0.0, 0.10, size=batch_ic), dtype=jnp.float64)
        Y_ic = jnp.asarray(sample_Y_mixture(rng, batch_ic, lift.lam, T, std_mult=0.85), dtype=jnp.float64)

        if use_gradnorm and (step == 1 or step % 100 == 0):
            npde, nic = compute_grad_norms(params, taus, xs, Ys, x_ic, Y_ic)
            # Soft-capped Wang-Teng-Perdikaris GradNorm ratio (prevents crushing PDE loss to 0)
            ratio = float(np.clip(float(npde / nic), 1.0, 300.0))
            w_ic = ratio if step == 1 else (0.85 * w_ic + 0.15 * ratio)
            w_pde = 1.0

        params, opt_state, lp, li = step_fn(params, opt_state, taus, xs, Ys, x_ic, Y_ic, jnp.array(w_pde), jnp.array(w_ic))

        if step in (1, 100, 300, 700, 1500, 2500, n_steps):
            history["step"].append(step)
            history["l_pde"].append(float(lp))
            history["l_ic"].append(float(li))
            history["w_ic"].append(float(w_ic))
            if eval_points is not None:
                t_ev, x_ev, Y_ev, _, gY_true = eval_points
                _, _, gY_pred = predict_and_grad(params, t_ev, x_ev, Y_ev)
                r_m = np.linalg.norm(np.asarray(gY_pred), axis=0) / np.maximum(np.linalg.norm(np.asarray(gY_true), axis=0), 1e-12)
                history["r_modes"].append(r_m.tolist())

    final_mode_var = np.asarray(mode_residual_variances(params, tau_diag, x_diag, Y_diag))
    return {
        "params": params,
        "predict_and_grad": predict_and_grad,
        "u_net_scalar": u_net_scalar,
        "elapsed_s": time.perf_counter() - t0,
        "init_mode_var": init_mode_var.tolist(),
        "final_mode_var": final_mode_var.tolist(),
        "ntk_evals": ntk_evals.tolist(),
        "ntk_cond": ntk_cond,
        "ntk_cond_top90": ntk_cond_top90,
        "history": history,
    }


def train_pinn_vix(
    lift: MarkovLift,
    vix_payoff_batch: Callable,
    mode: str,  # "raw", "norm", "norm_gradnorm"
    n_steps: int = 3500,
    batch_pde: int = 128,
    batch_ic: int = 64,
    width: int = 64,
    depth: int = 3,
    lr_init: float = 3e-3,
    seed: int = 303,
    T: float = T_HORIZON,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    N = lift.N
    lam = jnp.asarray(lift.lam, dtype=jnp.float64)
    inv_sig_T = jnp.sqrt((2.0 * lam) / (1.0 - jnp.exp(-2.0 * lam * T)))
    use_norm = mode in ("norm", "norm_gradnorm")
    use_gradnorm = mode == "norm_gradnorm"

    params = init_mlp(jax.random.PRNGKey(seed), [N + 1] + [width] * depth + [1])

    def v_net_scalar(p: Any, tau: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
        y_feat = (Y * inv_sig_T) if use_norm else Y
        inp = jnp.concatenate([jnp.array([tau / T]), y_feat])
        return mlp_forward(p, inp)

    def pde_res_scalar(p: Any, tau: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
        v_tau = jax.grad(v_net_scalar, argnums=1)(p, tau, Y)
        v_Y = jax.grad(v_net_scalar, argnums=2)(p, tau, Y)
        e = jnp.ones(N, dtype=jnp.float64)
        dg = lambda Y_: jax.jvp(lambda y: v_net_scalar(p, tau, y), (Y_,), (e,))[1]
        d2 = jax.jvp(dg, (Y,), (e,))[1]
        return v_tau - (0.5 * d2 - jnp.dot(lam * Y, v_Y))

    def loss_parts(p: Any, taus: jnp.ndarray, Ys: jnp.ndarray, Y_ic: jnp.ndarray):
        res = jax.vmap(pde_res_scalar, in_axes=(None, 0, 0))(p, taus, Ys)
        l_pde = jnp.mean(res * res)
        pred_ic = jax.vmap(v_net_scalar, in_axes=(None, None, 0))(p, jnp.array(0.0), Y_ic)
        l_ic = jnp.mean((pred_ic - vix_payoff_batch(Y_ic)) ** 2)
        return l_pde, l_ic

    schedule = optax.cosine_decay_schedule(init_value=lr_init, decay_steps=n_steps, alpha=0.02)
    optimizer = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(schedule))
    opt_state = optimizer.init(params)

    @jax.jit
    def step_fn(p, st, taus, Ys, Y_ic, w_pde, w_ic):
        def tot_loss(p_):
            lp, li = loss_parts(p_, taus, Ys, Y_ic)
            return w_pde * lp + w_ic * li, (lp, li)

        (_, (lp, li)), grads = jax.value_and_grad(tot_loss, has_aux=True)(p)
        updates, st_new = optimizer.update(grads, st, p)
        return optax.apply_updates(p, updates), st_new, lp, li

    @jax.jit
    def compute_grad_norms(p, taus, Ys, Y_ic):
        gp = jax.grad(lambda p_: loss_parts(p_, taus, Ys, Y_ic)[0])(p)
        gi = jax.grad(lambda p_: loss_parts(p_, taus, Ys, Y_ic)[1])(p)
        npde = jnp.sqrt(sum(jnp.sum(a * a) for a in jax.tree_util.tree_leaves(gp)) + 1e-16)
        nic = jnp.sqrt(sum(jnp.sum(a * a) for a in jax.tree_util.tree_leaves(gi)) + 1e-16)
        return npde, nic

    @jax.jit
    def predict_and_grad(p, taus, Ys):
        vals, gY = jax.vmap(jax.value_and_grad(v_net_scalar, argnums=2), in_axes=(None, 0, 0))(p, taus, Ys)
        return vals, gY

    rng = np.random.default_rng(seed)
    w_pde, w_ic = 1.0, 100.0
    history = {"step": [], "l_pde": [], "l_ic": [], "w_ic": []}

    for step in range(1, n_steps + 1):
        taus = jnp.asarray(rng.uniform(1e-4, T, size=batch_pde), dtype=jnp.float64)
        Ys = jnp.asarray(sample_Y_mixture(rng, batch_pde, lift.lam, T, std_mult=1.0), dtype=jnp.float64)
        Y_ic = jnp.asarray(sample_Y_mixture(rng, batch_ic, lift.lam, T, std_mult=1.0), dtype=jnp.float64)

        if use_gradnorm and (step == 1 or step % 100 == 0):
            npde, nic = compute_grad_norms(params, taus, Ys, Y_ic)
            ratio = float(np.clip(float(npde / nic), 1.0, 300.0))
            w_ic = ratio if step == 1 else (0.85 * w_ic + 0.15 * ratio)
            w_pde = 1.0

        params, opt_state, lp, li = step_fn(params, opt_state, taus, Ys, Y_ic, jnp.array(w_pde), jnp.array(w_ic))
        if step in (1, 500, 1500, 2500, n_steps):
            history["step"].append(step)
            history["l_pde"].append(float(lp))
            history["l_ic"].append(float(li))
            history["w_ic"].append(float(w_ic))

    return {
        "params": params,
        "predict_and_grad": predict_and_grad,
        "elapsed_s": time.perf_counter() - t0,
        "history": history,
    }


def evaluate_analytical_model(
    predict_and_grad: Callable,
    params: Any,
    lift: MarkovLift,
    u_and_grads_batch: Callable,
    T: float = T_HORIZON,
    seed: int = 888,
) -> dict[str, Any]:
    """Evaluate 7D analytical PDE solver on ATM t=0, global & boundary-layer r_i, shocked fast modes & 1W skew."""
    rng = np.random.default_rng(seed)
    N = lift.N
    sigma_Y = 1.0 / np.sqrt(2.0 * lift.lam)

    # 1. ATM t=0 (tau = T, x = 0, Y = 0)
    u_atm_true, _, _ = u_and_grads_batch(jnp.array([T]), jnp.array([0.0]), jnp.zeros((1, N)))
    u_atm_pred, _, _ = predict_and_grad(params, jnp.array([T]), jnp.array([0.0]), jnp.zeros((1, N)))
    atm_rel_err_pct = float(abs(u_atm_pred[0] - u_atm_true[0]) / abs(u_atm_true[0]) * 100.0)

    # 2. Global interior test set (tau in [0.002, T])
    n_test = 160
    taus_g = jnp.asarray(rng.uniform(0.002, T, size=n_test), dtype=jnp.float64)
    xs_g = jnp.asarray(rng.normal(0.0, 0.08, size=n_test), dtype=jnp.float64)
    Ys_g = jnp.asarray(sample_Y_mixture(rng, n_test, lift.lam, T, std_mult=0.85), dtype=jnp.float64)
    u_true_g, _, gY_true_g = u_and_grads_batch(taus_g, xs_g, Ys_g)
    u_pred_g, _, gY_pred_g = predict_and_grad(params, taus_g, xs_g, Ys_g)

    gt_g, gp_g = np.asarray(gY_true_g), np.asarray(gY_pred_g)
    global_l2_rel_pct = float(jnp.linalg.norm(u_pred_g - u_true_g) / jnp.linalg.norm(u_true_g) * 100.0)
    r_global = np.linalg.norm(gp_g, axis=0) / np.maximum(np.linalg.norm(gt_g, axis=0), 1e-12)
    e_global = np.linalg.norm(gp_g - gt_g, axis=0) / np.maximum(np.linalg.norm(gt_g, axis=0), 1e-12)
    cos_global = np.sum(gp_g * gt_g, axis=0) / np.maximum(np.linalg.norm(gp_g, axis=0) * np.linalg.norm(gt_g, axis=0), 1e-12)
    # Effective signed recovery projection: <g_pred, g_true> / ||g_true||^2
    r_eff_global = np.sum(gp_g * gt_g, axis=0) / np.maximum(np.sum(gt_g * gt_g, axis=0), 1e-12)

    # 3. Short-maturity boundary-layer test set (tau log-uniform in [1e-4, 1/52], i.e. 1 hour to 1W!)
    taus_bl = jnp.asarray(np.exp(rng.uniform(np.log(1e-4), np.log(1.0 / 52.0), size=n_test)), dtype=jnp.float64)
    xs_bl = jnp.asarray(rng.normal(0.0, 0.05, size=n_test), dtype=jnp.float64)
    Ys_bl = jnp.asarray(sample_Y_mixture(rng, n_test, lift.lam, T, std_mult=0.85), dtype=jnp.float64)
    u_true_bl, _, gY_true_bl = u_and_grads_batch(taus_bl, xs_bl, Ys_bl)
    u_pred_bl, _, gY_pred_bl = predict_and_grad(params, taus_bl, xs_bl, Ys_bl)

    gt_bl, gp_bl = np.asarray(gY_true_bl), np.asarray(gY_pred_bl)
    bl_l2_rel_pct = float(jnp.linalg.norm(u_pred_bl - u_true_bl) / jnp.linalg.norm(u_true_bl) * 100.0)
    r_bl = np.linalg.norm(gp_bl, axis=0) / np.maximum(np.linalg.norm(gt_bl, axis=0), 1e-12)
    e_bl = np.linalg.norm(gp_bl - gt_bl, axis=0) / np.maximum(np.linalg.norm(gt_bl, axis=0), 1e-12)
    cos_bl = np.sum(gp_bl * gt_bl, axis=0) / np.maximum(np.linalg.norm(gp_bl, axis=0) * np.linalg.norm(gt_bl, axis=0), 1e-12)
    r_eff_bl = np.sum(gp_bl * gt_bl, axis=0) / np.maximum(np.sum(gt_bl * gt_bl, axis=0), 1e-12)

    # 4. Shocked fast-mode state (sudden 1-day jump where Y_fast = +2.5 sigma, Y_slow = 0)
    # Test at tau = 0.5 day (1/504), 1 day (1/252), and 1 week (1/52)
    Y_shock = np.zeros(N, dtype=np.float64)
    fast_idx = np.where(lift.lam >= 100.0)[0]
    Y_shock[fast_idx] = 2.5 * sigma_Y[fast_idx]
    shock_taus = np.array([1.0 / 504.0, 1.0 / 252.0, 1.0 / 52.0], dtype=np.float64)
    t_sh = jnp.asarray(np.concatenate([shock_taus, shock_taus]), dtype=jnp.float64)
    x_sh = jnp.zeros(6, dtype=jnp.float64)
    Y_sh = jnp.asarray(np.vstack([np.zeros((3, N)), np.tile(Y_shock, (3, 1))]), dtype=jnp.float64)
    u_sh_true, gx_sh_true, gY_sh_true = u_and_grads_batch(t_sh, x_sh, Y_sh)
    u_sh_pred, gx_sh_pred, gY_sh_pred = predict_and_grad(params, t_sh, x_sh, Y_sh)

    du_true = np.asarray(u_sh_true[3:] - u_sh_true[:3])
    du_pred = np.asarray(u_sh_pred[3:] - u_sh_pred[:3])
    dgx_true = np.asarray(gx_sh_true[3:] - gx_sh_true[:3])
    dgx_pred = np.asarray(gx_sh_pred[3:] - gx_sh_pred[:3])

    return {
        "atm_t0_true": float(u_atm_true[0]),
        "atm_t0_pred": float(u_atm_pred[0]),
        "atm_t0_rel_err_pct": atm_rel_err_pct,
        "global_l2_rel_err_pct": global_l2_rel_pct,
        "bl_l2_rel_err_pct": bl_l2_rel_pct,
        "r_global": r_global.tolist(),
        "r_eff_global": r_eff_global.tolist(),
        "grad_rel_err_global": e_global.tolist(),
        "grad_cos_global": cos_global.tolist(),
        "r_boundary_layer": r_bl.tolist(),
        "r_eff_boundary_layer": r_eff_bl.tolist(),
        "grad_rel_err_bl": e_bl.tolist(),
        "grad_cos_bl": cos_bl.tolist(),
        "shock_halfd_jump_true": float(du_true[0]),
        "shock_halfd_jump_pred": float(du_pred[0]),
        "shock_halfd_jump_rel_err_pct": float(abs(du_pred[0] - du_true[0]) / max(abs(du_true[0]), 1e-12) * 100.0),
        "shock_1d_jump_true": float(du_true[1]),
        "shock_1d_jump_pred": float(du_pred[1]),
        "shock_1d_jump_rel_err_pct": float(abs(du_pred[1] - du_true[1]) / max(abs(du_true[1]), 1e-12) * 100.0),
        "shock_1w_jump_true": float(du_true[2]),
        "shock_1w_jump_pred": float(du_pred[2]),
        "shock_1w_jump_rel_err_pct": float(abs(du_pred[2] - du_true[2]) / max(abs(du_true[2]), 1e-12) * 100.0),
        "skew_1w_shock_rel_err_pct": float(abs(dgx_pred[2] - dgx_true[2]) / max(abs(dgx_true[2]), 1e-12) * 100.0),
        "dU_dYfast_halfd_true": np.asarray(gY_sh_true[0, fast_idx]).tolist(),
        "dU_dYfast_halfd_pred": np.asarray(gY_sh_pred[0, fast_idx]).tolist(),
    }


def evaluate_vix_model(
    predict_and_grad: Callable,
    params: Any,
    lift: MarkovLift,
    vix_oracle_batch: Callable,
    T: float = T_HORIZON,
    seed: int = 999,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    N = lift.N
    sigma_Y = 1.0 / np.sqrt(2.0 * lift.lam)

    # 1. ATM 1M (tau = T, Y = 0)
    tau_atm = np.array([T], dtype=np.float64)
    Y_atm = np.zeros((1, N), dtype=np.float64)
    v_atm_true, _ = vix_oracle_batch(tau_atm, Y_atm, n_mc=32_768, seed=seed)
    v_atm_pred, _ = predict_and_grad(params, jnp.asarray(tau_atm), jnp.asarray(Y_atm))
    atm_rel_err_pct = float(abs(float(v_atm_pred[0]) - v_atm_true[0]) / max(abs(v_atm_true[0]), 1e-12) * 100.0)

    # 2. Global interior
    n_test = 128
    taus_g = rng.uniform(0.002, T, size=n_test)
    Ys_g = sample_Y_mixture(rng, n_test, lift.lam, T, std_mult=1.0)
    v_true_g, gY_true_g = vix_oracle_batch(taus_g, Ys_g, n_mc=16_384, seed=seed + 1)
    v_pred_g, gY_pred_g = predict_and_grad(params, jnp.asarray(taus_g), jnp.asarray(Ys_g))
    vp_g, gp_g = np.asarray(v_pred_g), np.asarray(gY_pred_g)

    global_l2_rel_pct = float(np.linalg.norm(vp_g - v_true_g) / np.linalg.norm(v_true_g) * 100.0)
    r_global = np.linalg.norm(gp_g, axis=0) / np.maximum(np.linalg.norm(gY_true_g, axis=0), 1e-12)
    e_global = np.linalg.norm(gp_g - gY_true_g, axis=0) / np.maximum(np.linalg.norm(gY_true_g, axis=0), 1e-12)
    r_eff_global = np.sum(gp_g * gY_true_g, axis=0) / np.maximum(np.sum(gY_true_g * gY_true_g, axis=0), 1e-12)

    # 3. Short-maturity boundary layer (tau in [1e-4, 1/52])
    taus_bl = np.exp(rng.uniform(np.log(1e-4), np.log(1.0 / 52.0), size=n_test))
    Ys_bl = sample_Y_mixture(rng, n_test, lift.lam, T, std_mult=1.0)
    v_true_bl, gY_true_bl = vix_oracle_batch(taus_bl, Ys_bl, n_mc=16_384, seed=seed + 2)
    v_pred_bl, gY_pred_bl = predict_and_grad(params, jnp.asarray(taus_bl), jnp.asarray(Ys_bl))
    gp_bl = np.asarray(gY_pred_bl)
    r_bl = np.linalg.norm(gp_bl, axis=0) / np.maximum(np.linalg.norm(gY_true_bl, axis=0), 1e-12)
    e_bl = np.linalg.norm(gp_bl - gY_true_bl, axis=0) / np.maximum(np.linalg.norm(gY_true_bl, axis=0), 1e-12)
    cos_bl = np.sum(gp_bl * gY_true_bl, axis=0) / np.maximum(np.linalg.norm(gp_bl, axis=0) * np.linalg.norm(gY_true_bl, axis=0), 1e-12)
    r_eff_bl = np.sum(gp_bl * gY_true_bl, axis=0) / np.maximum(np.sum(gY_true_bl * gY_true_bl, axis=0), 1e-12)

    # 4. Shocked fast-mode state at tau = 0.5d (1/504) and 1d (1/252)
    Y_shock = np.zeros(N, dtype=np.float64)
    fast_idx = np.where(lift.lam >= 100.0)[0]
    Y_shock[fast_idx] = 2.5 * sigma_Y[fast_idx]
    t_sh = np.array([1.0 / 504.0, 1.0 / 252.0, 1.0 / 504.0, 1.0 / 252.0], dtype=np.float64)
    Y_sh = np.vstack([np.zeros((2, N)), np.tile(Y_shock, (2, 1))])
    v_sh_true, g_sh_true = vix_oracle_batch(t_sh, Y_sh, n_mc=32_768, seed=seed + 3)
    v_sh_pred, g_sh_pred = predict_and_grad(params, jnp.asarray(t_sh), jnp.asarray(Y_sh))
    vp_sh, gp_sh = np.asarray(v_sh_pred), np.asarray(g_sh_pred)

    dv_true_halfd = float(v_sh_true[2] - v_sh_true[0])
    dv_pred_halfd = float(vp_sh[2] - vp_sh[0])
    dv_true_1d = float(v_sh_true[3] - v_sh_true[1])
    dv_pred_1d = float(vp_sh[3] - vp_sh[1])

    return {
        "atm_1m_true": float(v_atm_true[0]),
        "atm_1m_pred": float(v_atm_pred[0]),
        "atm_1m_rel_err_pct": atm_rel_err_pct,
        "global_l2_rel_err_pct": global_l2_rel_pct,
        "r_global": r_global.tolist(),
        "r_eff_global": r_eff_global.tolist(),
        "grad_rel_err_global": e_global.tolist(),
        "r_boundary_layer": r_bl.tolist(),
        "r_eff_boundary_layer": r_eff_bl.tolist(),
        "grad_rel_err_bl": e_bl.tolist(),
        "grad_cos_bl": cos_bl.tolist(),
        "shock_halfd_jump_true": dv_true_halfd,
        "shock_halfd_jump_pred": dv_pred_halfd,
        "shock_halfd_jump_rel_err_pct": float(abs(dv_pred_halfd - dv_true_halfd) / max(abs(dv_true_halfd), 1e-12) * 100.0),
        "shock_1d_jump_true": dv_true_1d,
        "shock_1d_jump_pred": dv_pred_1d,
        "shock_1d_jump_rel_err_pct": float(abs(dv_pred_1d - dv_true_1d) / max(abs(dv_true_1d), 1e-12) * 100.0),
        "dV_dYfast_halfd_true": g_sh_true[0, fast_idx].tolist(),
        "dV_dYfast_halfd_pred": gp_sh[0, fast_idx].tolist(),
        "dV_dYfast_1d_true": g_sh_true[1, fast_idx].tolist(),
        "dV_dYfast_1d_pred": gp_sh[1, fast_idx].tolist(),
    }


def main() -> None:
    t_start = time.perf_counter()
    print(f"=== Part 2: Silent Mode-Collapse Diagnostic (T=1M, RSS={get_rss_mb():.1f} MB) ===", flush=True)

    results: dict[str, Any] = {"analytical_pde": {}, "vix_pde": {}}

    # Verify Rank-2 JVP against exact full Hessian and finite differences
    lift_1e3 = build_geometric_lift(H_DEFAULT, 6, 0.1, 1e3, T_fit=0.25, weight_method="abi_jaber", name="Geo1e3_N6")
    hess_err, fd_err = verify_rank2_jvp_vs_fd(lift_1e3)
    print(f"[Verify Rank-2 JVP] vs exact Hessian = {hess_err:.3e} | vs FD = {fd_err:.3e}", flush=True)
    results["rank2_jvp_vs_hess_rel_err"] = hess_err
    results["rank2_jvp_vs_fd_rel_err"] = fd_err

    lift_nonstiff = build_geometric_lift(H_DEFAULT, 6, 0.1, 25.0, T_fit=0.25, weight_method="abi_jaber", name="NonStiff_N6")

    # -------------------------------------------------------------------------
    # PDE (a): Exact Analytical 7D Return + 30d Forward-Variance (lam_max=1e3, 1e4)
    # -------------------------------------------------------------------------
    for lmax in [1e3, 1e4]:
        tag = f"lam_max_{int(lmax)}"
        lift = build_geometric_lift(H_DEFAULT, 6, 0.1, lmax, T_fit=0.25, weight_method="abi_jaber", name=f"Geo{int(lmax)}_N6")
        _, payoff_batch, u_and_grads_batch, verify_pde_point = make_exact_rbergomi_oracle(lift, T=T_HORIZON)

        rng_v = np.random.default_rng(123)
        pde_errs = []
        for _ in range(8):
            tv = float(rng_v.uniform(0.002, T_HORIZON * 0.95))
            xv = float(rng_v.normal(0.0, 0.08))
            Yv = jnp.asarray(rng_v.normal(0.0, 1.0, size=6) / np.sqrt(2.0 * lift.lam), dtype=jnp.float64)
            r_val, u_val = verify_pde_point(jnp.array(tv), jnp.array(xv), Yv)
            pde_errs.append(abs(float(r_val)) / max(abs(float(u_val)), 1.0))
        max_exact_res = max(pde_errs)
        print(f"\n[Verify Exact 7D Analytical PDE {tag}] max relative residual = {max_exact_res:.3e} | lam = {np.round(lift.lam, 2)}", flush=True)

        rng_ev = np.random.default_rng(555)
        t_ev = jnp.asarray(np.exp(rng_ev.uniform(np.log(1e-4), np.log(1.0 / 52.0), size=96)), dtype=jnp.float64)
        x_ev = jnp.asarray(rng_ev.normal(0.0, 0.05, size=96), dtype=jnp.float64)
        Y_ev = jnp.asarray(sample_Y_mixture(rng_ev, 96, lift.lam, T_HORIZON, std_mult=0.85), dtype=jnp.float64)
        u_ev, _, gY_ev = u_and_grads_batch(t_ev, x_ev, Y_ev)
        eval_pts = (t_ev, x_ev, Y_ev, u_ev, gY_ev)

        case_res: dict[str, Any] = {
            "lam": lift.lam.tolist(),
            "c": lift.c.tolist(),
            "exact_oracle_max_rel_pde_res": max_exact_res,
            "solvers": {},
        }

        modes = ["raw", "norm", "norm_gradnorm"] if lmax == 1e3 else ["raw", "norm_gradnorm"]
        for m_idx, mode in enumerate(modes):
            tr = train_pinn_analytical(
                lift,
                payoff_batch,
                mode=mode,
                n_steps=3500,
                batch_pde=128,
                batch_ic=64,
                width=64,
                depth=3,
                lr_init=3e-3,
                seed=100 + 10 * m_idx + (0 if lmax == 1e3 else 50),
                T=T_HORIZON,
                eval_points=eval_pts,
            )
            ev = evaluate_analytical_model(tr["predict_and_grad"], tr["params"], lift, u_and_grads_batch, T=T_HORIZON)
            case_res["solvers"][mode] = {
                "elapsed_s": tr["elapsed_s"],
                "init_mode_var": tr["init_mode_var"],
                "final_mode_var": tr["final_mode_var"],
                "ntk_evals": tr["ntk_evals"],
                "ntk_cond": tr["ntk_cond"],
                "ntk_cond_top90": tr["ntk_cond_top90"],
                "history": tr["history"],
                "eval": ev,
            }
            print(
                f"  [{tag} | {mode:<13}] {tr['elapsed_s']:5.1f}s | ATM={ev['atm_t0_rel_err_pct']:.3f}% "
                f"GlobL2={ev['global_l2_rel_err_pct']:.2f}% | NTK_k={tr['ntk_cond']:.2e} | "
                f"r_BL={np.round(ev['r_boundary_layer'], 3)} | cos_BL={np.round(ev['grad_cos_bl'], 3)} | "
                f"Shock0.5d={ev['shock_halfd_jump_rel_err_pct']:.1f}% Shock1d={ev['shock_1d_jump_rel_err_pct']:.1f}%",
                flush=True,
            )

        results["analytical_pde"][tag] = case_res

    # Non-stiff spectral reference (lam_max = 25)
    _, payoff_ns, _, _ = make_exact_rbergomi_oracle(lift_nonstiff, T=T_HORIZON)
    tr_ns = train_pinn_analytical(lift_nonstiff, payoff_ns, mode="norm", n_steps=1, width=64, depth=3, seed=777, T=T_HORIZON)
    results["nonstiff_ref_spectrum"] = {
        "lam": lift_nonstiff.lam.tolist(),
        "init_mode_var": tr_ns["init_mode_var"],
        "ntk_evals": tr_ns["ntk_evals"],
        "ntk_cond": tr_ns["ntk_cond"],
        "ntk_cond_top90": tr_ns["ntk_cond_top90"],
    }
    print(f"  [Non-stiff ref lam_max=25] NTK_k={tr_ns['ntk_cond']:.2e} | init_mode_var={np.round(tr_ns['init_mode_var'], 3)}", flush=True)

    # -------------------------------------------------------------------------
    # PDE (b): Nonlinear 6D 1M VIX Call Option PDE (lam_max = 1e3)
    # -------------------------------------------------------------------------
    print("\n--- PDE (b): Nonlinear 6D 1M VIX Call Option PDE (N=6, lam_max=1e3) ---", flush=True)
    vix_payoff_batch, vix_oracle_batch = make_vix_payoff_and_oracle(lift_1e3, T_vix=T_HORIZON, delta_vix=DELTA_VIX, K_vix=K_VIX)
    vix_res: dict[str, Any] = {"lam": lift_1e3.lam.tolist(), "c": lift_1e3.c.tolist(), "solvers": {}}

    for m_idx, mode in enumerate(["raw", "norm", "norm_gradnorm"]):
        tr = train_pinn_vix(
            lift_1e3,
            vix_payoff_batch,
            mode=mode,
            n_steps=3500,
            batch_pde=128,
            batch_ic=64,
            width=64,
            depth=3,
            lr_init=3e-3,
            seed=300 + 10 * m_idx,
            T=T_HORIZON,
        )
        ev = evaluate_vix_model(tr["predict_and_grad"], tr["params"], lift_1e3, vix_oracle_batch, T=T_HORIZON)
        vix_res["solvers"][mode] = {
            "elapsed_s": tr["elapsed_s"],
            "history": tr["history"],
            "eval": ev,
        }
        print(
            f"  [VIX 1M | {mode:<13}] {tr['elapsed_s']:5.1f}s | ATM1M={ev['atm_1m_rel_err_pct']:.3f}% "
            f"GlobL2={ev['global_l2_rel_err_pct']:.2f}% | r_BL={np.round(ev['r_boundary_layer'], 3)} | "
            f"err_BL={np.round(ev['grad_rel_err_bl'], 2)} | Shock0.5d={ev['shock_halfd_jump_rel_err_pct']:.1f}% "
            f"Shock1d={ev['shock_1d_jump_rel_err_pct']:.1f}%",
            flush=True,
        )

    results["vix_pde"]["lam_max_1000"] = vix_res
    results["total_elapsed_s"] = time.perf_counter() - t_start
    results["final_rss_mb"] = get_rss_mb()

    out_path = OUT_DIR / "part2_collapse_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Part 2 results to {out_path} (total {results['total_elapsed_s']:.1f}s, RSS={results['final_rss_mb']:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
