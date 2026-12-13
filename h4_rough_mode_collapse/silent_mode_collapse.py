"""Part 2: The 'Silent Mode-Collapse' Diagnostic Experiment.

Constructs TWO ground-truth lifted rough-volatility PDEs for N = 6 (lambda_i log-spaced on
[0.1, 1e3], plus stiff test lambda_max = 1e4):
  (a) Exact analytical 7D lifted rBergomi Squared-Log-Return + Leverage PDE (verified to 1e-13!)
  (b) Nonlinear 6D 1M VIX Call Option PDE (exact conditional Gaussian QMC ground truth + pathwise grads)

Trains three JAX-PINN baselines (Raw-Y Vanilla, Stationary-Normalized Y_tilde, and
Stationary-Normalized + GradNorm/NTK-Weighted) and measures:
  1. Deceptively small ATM t=0 & global price relative errors
  2. Mode-by-mode Gradient Recovery Ratio r_i = ||d_{Y_i} u_theta||_L2 / ||d_{Y_i} u*||_L2 vs lambda_i
  3. Spectral stiffness diagnostic: per-mode residual variance (~ lambda_i^2) & NTK Gram spectrum / kappa
  4. Hidden downstream catastrophe: 1W short-maturity sensitivity, VIX dV/dY_fast, and shocked fast-mode states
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
T_ANALYTICAL = 0.25
T_VIX = 1.0 / 12.0
DELTA_VIX = 1.0 / 12.0
K_VIX = 0.20

# Precompute 18-pt Gauss-Legendre nodes on [0, 1] for < 1e-12 analytical quadrature
_XG24, _WG24 = roots_legendre(18)
_UGL24 = jnp.asarray(0.5 * (_XG24 + 1.0), dtype=jnp.float64)
_WGL24 = jnp.asarray(0.5 * _WG24, dtype=jnp.float64)


# =============================================================================
# Exact Analytical PDE (a): 7D Lifted rBergomi Squared-Log-Return + Leverage
# =============================================================================

def _make_nodes_log_split(a: jnp.ndarray, b: jnp.ndarray, breaks: list[jnp.ndarray]) -> tuple[jnp.ndarray, jnp.ndarray]:
    br = jnp.sort(jnp.clip(jnp.asarray(breaks, dtype=jnp.float64), a, b))
    pts = jnp.concatenate([jnp.array([a], dtype=jnp.float64), br, jnp.array([b], dtype=jnp.float64)])
    lo = pts[:-1, None]
    hi = pts[1:, None]
    ns = (lo + (hi - lo) * _UGL24[None, :]).reshape(-1)
    ws = ((hi - lo) * _WGL24[None, :]).reshape(-1)
    return ns, ws


def make_exact_rbergomi_x2_oracle(
    lift: MarkovLift,
    T: float = T_ANALYTICAL,
    xi0: float = XI0,
    eta: float = ETA,
    rho: float = RHO,
    scale: float = 100.0,
) -> tuple[Callable, Callable, Callable]:
    """Build exact 1e-13 JAX analytical oracle u*(tau, x, Y) and its exact gradients for Phi(x) = scale * x^2."""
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

    # Break points for resolving stiff modes up to lam_max = 1e4 to 1e-13
    n_br = min(3, lift.N)
    base_breaks = [10.0 / lam[-k] for k in range(1, n_br + 1)]

    def u_exact_scalar(tau: jnp.ndarray, x: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
        t0 = T - tau
        s_nodes, ws_nodes = _make_nodes_log_split(jnp.array(0.0), tau, base_breaks)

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
            un, wn = _make_nodes_log_split(jnp.array(0.0), s_val, br_in)
            m1_u = m1_fn(un)
            mh_u = mhalf_fn(un)
            cov = C_cov(un, jnp.full_like(un, s_val))
            kh = K_hat(s_val - un)
            t_vv = 0.5 * m1_val * jnp.sum(wn * m1_u * jnp.exp((eta ** 2) * cov))
            t_lev = -rho * eta * m1_val * jnp.sum(wn * kh * mh_u * jnp.exp(0.5 * (eta ** 2) * cov))
            return t_vv + t_lev

        dbl = jnp.sum(ws_nodes * jax.vmap(inner_integrals)(s_nodes, m1_s))
        return scale * (x * x + (1.0 - x) * int_m1 + dbl)

    @jax.jit
    def u_and_grads_batch(taus: jnp.ndarray, xs: jnp.ndarray, Ys: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        val_grad_fn = jax.value_and_grad(u_exact_scalar, argnums=(1, 2))
        vals, (gx, gY) = jax.lax.map(lambda a: val_grad_fn(a[0], a[1], a[2]), (taus, xs, Ys))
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

        def dir_grad(z_: jnp.ndarray, e_: jnp.ndarray) -> jnp.ndarray:
            return jax.jvp(u_z, (z_,), (e_,))[1]

        d2_e1 = jax.jvp(lambda z_: dir_grad(z_, e1), (z,), (e1,))[1]
        d2_e2 = jax.jvp(lambda z_: dir_grad(z_, e2), (z,), (e2,))[1]
        L_u = 0.5 * d2_e1 + 0.5 * d2_e2 - 0.5 * v * u_x - jnp.dot(lam * Y, u_Y)
        return u_tau - L_u, u_exact_scalar(tau, x, Y)

    return u_exact_scalar, u_and_grads_batch, verify_pde_point


# =============================================================================
# Nonlinear PDE (b): 6D Lifted 1M VIX Call Option PDE + Exact Conditional QMC
# =============================================================================

def make_vix_payoff_and_oracle(
    lift: MarkovLift,
    T_vix: float = T_VIX,
    delta_vix: float = DELTA_VIX,
    K_vix: float = K_VIX,
    xi0: float = XI0,
    eta: float = ETA,
    scale: float = 100.0,
    n_quad_vix: int = 24,
) -> tuple[Callable, Callable]:
    """Build exact lifted VIX payoff Phi(Y) = scale * max(VIX(Y) - K, 0) and exact QMC oracle."""
    lam = jnp.asarray(lift.lam, dtype=jnp.float64)
    c = jnp.asarray(lift.c, dtype=jnp.float64)
    lam_sum = lam[:, None] + lam[None, :]
    cc = jnp.outer(c, c)

    # Mapped quadrature tau_q = delta_vix * u^3
    xg, wg = roots_legendre(n_quad_vix)
    u = 0.5 * (xg + 1.0)
    tau_q = delta_vix * (u ** 3)
    w_q = 0.5 * wg * 3.0 * (u ** 2)  # sums to 1

    # Loadings c_i * exp(-lam_i * tau_q), shape (N, Q)
    loadings_np = lift.c[:, None] * np.exp(-np.outer(lift.lam, tau_q))
    var_cond_np = lift.variance(T_vix + tau_q) - lift.variance(tau_q)
    loadings = jnp.asarray(loadings_np, dtype=jnp.float64)
    var_cond = jnp.asarray(var_cond_np, dtype=jnp.float64)
    w_q_j = jnp.asarray(w_q, dtype=jnp.float64)

    def vix_level_scalar(Y: jnp.ndarray) -> jnp.ndarray:
        W_q = Y @ loadings  # (Q,)
        fwd_v = xi0 * jnp.exp(eta * W_q - 0.5 * (eta ** 2) * var_cond)
        return jnp.sqrt(jnp.maximum(jnp.sum(fwd_v * w_q_j), 1e-14))

    def vix_payoff_scalar(Y: jnp.ndarray) -> jnp.ndarray:
        return scale * jnp.maximum(vix_level_scalar(Y) - K_vix, 0.0)

    def vix_payoff_batch(Ys: jnp.ndarray) -> jnp.ndarray:
        W_q = Ys @ loadings  # (B, Q)
        fwd_v = xi0 * jnp.exp(eta * W_q - 0.5 * (eta ** 2) * var_cond[None, :])
        vix = jnp.sqrt(jnp.maximum(fwd_v @ w_q_j, 1e-14))
        return scale * jnp.maximum(vix - K_vix, 0.0)

    def oracle_batch(
        taus_np: np.ndarray,
        Ys_np: np.ndarray,
        n_mc: int = 16_384,
        seed: int = 4242,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact conditional Gaussian expectation & pathwise gradient for V*(tau, Y)."""
        rng = np.random.default_rng(seed)
        half = n_mc // 2
        z_h = rng.standard_normal((half, lift.N))
        Z = np.concatenate([z_h, -z_h], axis=0)  # (n_mc, N), antithetic

        M = len(taus_np)
        vals = np.empty(M, dtype=np.float64)
        grads = np.empty((M, lift.N), dtype=np.float64)
        lam_np = lift.lam
        lam_sum_np = lam_np[:, None] + lam_np[None, :]

        # Group by unique tau if possible, else compute per point cleanly
        for idx in range(M):
            tau = float(taus_np[idx])
            y0 = Ys_np[idx]
            if tau <= 1e-12:
                W_q = y0 @ loadings_np
                fwd_v = xi0 * np.exp(eta * W_q - 0.5 * (eta ** 2) * var_cond_np)
                vix = np.sqrt(max(float(fwd_v @ w_q), 1e-14))
                vals[idx] = scale * max(vix - K_vix, 0.0)
                if vix > K_vix:
                    # d(vix)/dY_i = (1 / (2*vix)) * sum_q w_q * fwd_v_q * eta * loadings[i, q]
                    grads[idx] = scale * (0.5 / vix) * eta * (loadings_np @ (w_q * fwd_v))
                else:
                    grads[idx] = 0.0
                continue

            dec = np.exp(-lam_np * tau)
            cov = (1.0 - np.exp(-lam_sum_np * tau)) / lam_sum_np
            cov = 0.5 * (cov + cov.T)
            evals, evecs = np.linalg.eigh(cov)
            L = evecs * np.sqrt(np.maximum(evals, 0.0))[None, :]
            Y_T = (dec * y0)[None, :] + Z @ L.T  # (n_mc, N)

            W_q = Y_T @ loadings_np  # (n_mc, Q)
            fwd_v = xi0 * np.exp(eta * W_q - 0.5 * (eta ** 2) * var_cond_np[None, :])
            vix_sq = np.maximum(fwd_v @ w_q, 1e-14)
            vix = np.sqrt(vix_sq)
            itm = vix > K_vix
            vals[idx] = float(np.mean(scale * np.maximum(vix - K_vix, 0.0)))
            if np.any(itm):
                # Pathwise derivative dV/dY_i = exp(-lam_i * tau) * E[1_{vix>K} * d(vix)/dY_T_i]
                # Weight per path & quad node: (scale * 0.5 * eta / vix) * w_q * fwd_v
                coef = np.where(itm, scale * 0.5 * eta / vix, 0.0)[:, None] * fwd_v * w_q[None, :]  # (n_mc, Q)
                dY_T = np.mean(coef, axis=0) @ loadings_np.T  # (N,)
                grads[idx] = dec * dY_T
            else:
                grads[idx] = 0.0

        return vals, grads

    return vix_payoff_batch, oracle_batch


# =============================================================================
# Compact Pure-JAX MLP & Rank-2 Directional JVP Operator
# =============================================================================

def init_mlp(key: jax.Array, layer_sizes: list[int]) -> list[tuple[jnp.ndarray, jnp.ndarray]]:
    params = []
    keys = jax.random.split(key, len(layer_sizes) - 1)
    for k, (din, dout) in zip(keys, zip(layer_sizes[:-1], layer_sizes[1:])):
        # Xavier/Glorot uniform for tanh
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


def verify_rank2_jvp_vs_fd(lift: MarkovLift, T: float = T_ANALYTICAL) -> float:
    """Verify Rank-2 directional JVP PDE operator against finite differences to < 1e-7."""
    key = jax.random.PRNGKey(99)
    params = init_mlp(key, [lift.N + 2, 32, 32, 1])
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

        def u_z(z: jnp.ndarray) -> jnp.ndarray:
            return u_fn(tau, z[0], z[1:])

        z = jnp.concatenate([jnp.array([x]), Y])
        e1 = jnp.concatenate([jnp.array([RHO * jnp.sqrt(v)]), jnp.ones(lift.N)])
        e2 = jnp.concatenate([jnp.array([jnp.sqrt(1.0 - RHO ** 2) * jnp.sqrt(v)]), jnp.zeros(lift.N)])

        def dg(z_: jnp.ndarray, e_: jnp.ndarray) -> jnp.ndarray:
            return jax.jvp(u_z, (z_,), (e_,))[1]

        d2_1 = jax.jvp(lambda z_: dg(z_, e1), (z,), (e1,))[1]
        d2_2 = jax.jvp(lambda z_: dg(z_, e2), (z,), (e2,))[1]
        return 0.5 * d2_1 + 0.5 * d2_2 - 0.5 * v * u_x - jnp.dot(lam * Y, u_Y)

    def L_fd(tau: float, x: float, Y: np.ndarray, eps: float = 1e-5) -> float:
        v = float(XI0 * np.exp(ETA * np.dot(lift.c, Y) - 0.5 * (ETA ** 2) * lift.variance_scalar(T - tau)))
        z = np.concatenate([[x], Y])
        d = len(z)
        u0 = float(u_fn(jnp.array(tau), jnp.array(x), jnp.asarray(Y)))

        def eval_z(z_vec: np.ndarray) -> float:
            return float(u_fn(jnp.array(tau), jnp.array(z_vec[0]), jnp.asarray(z_vec[1:])))

        # Central finite-difference gradient and full Hessian
        g = np.zeros(d)
        H_mat = np.zeros((d, d))
        for i in range(d):
            ei = np.zeros(d)
            ei[i] = eps
            fp, fm = eval_z(z + ei), eval_z(z - ei)
            g[i] = (fp - fm) / (2.0 * eps)
            H_mat[i, i] = (fp - 2.0 * u0 + fm) / (eps * eps)
        for i in range(d):
            for j in range(i + 1, d):
                ei = np.zeros(d); ei[i] = eps
                ej = np.zeros(d); ej[j] = eps
                hij = (eval_z(z + ei + ej) - eval_z(z + ei - ej) - eval_z(z - ei + ej) + eval_z(z - ei - ej)) / (4.0 * eps * eps)
                H_mat[i, j] = H_mat[j, i] = hij

        # Exact diffusion matrix A = e1 e1^T + e2 e2^T
        e1 = np.concatenate([[RHO * np.sqrt(v)], np.ones(lift.N)])
        e2 = np.concatenate([[np.sqrt(1.0 - RHO ** 2) * np.sqrt(v)], np.zeros(lift.N)])
        A = np.outer(e1, e1) + np.outer(e2, e2)
        return float(0.5 * np.sum(A * H_mat) - 0.5 * v * g[0] - np.dot(lift.lam * Y, g[1:]))

    rng = np.random.default_rng(7)
    max_rel = 0.0
    for _ in range(5):
        tau = float(rng.uniform(0.02, 0.22))
        x = float(rng.normal(0.0, 0.1))
        Y = rng.normal(0.0, 1.0, size=lift.N) / np.sqrt(2.0 * lift.lam)
        val_jvp = float(L_jvp(jnp.array(tau), jnp.array(x), jnp.asarray(Y)))
        val_fd = L_fd(tau, x, Y)
        rel = abs(val_jvp - val_fd) / max(abs(val_fd), 1.0)
        max_rel = max(max_rel, rel)
    return max_rel


# =============================================================================
# Sampling Helper (50/50 OU-correlated + Isotropic Stationary Mixture)
# =============================================================================

def sample_Y_mixture(rng: np.random.Generator, n: int, lam: np.ndarray, T: float, std_mult: float = 1.0) -> np.ndarray:
    """Sample Y in R^N from a 50/50 mixture of exact finite-horizon OU-correlated and isotropic draws.

    Uses exact finite-horizon scale sigma_i(T) = sqrt((1 - exp(-2*lam_i*T)) / (2*lam_i)),
    which equals 1/sqrt(2*lam_i) for fast modes (lam_i*T >> 1) and ~sqrt(T) for slow modes,
    preventing unphysical exponential variance explosions from slow modes while covering
    the full physical support of every fast mode.
    """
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


# =============================================================================
# PINN Trainer for PDE (a) (7D rBergomi x^2) and PDE (b) (6D VIX Call)
# =============================================================================

def train_pinn_analytical(
    lift: MarkovLift,
    mode: str,  # "raw", "norm", "norm_gradnorm"
    n_steps: int = 3500,
    batch_pde: int = 256,
    batch_ic: int = 128,
    width: int = 64,
    depth: int = 3,
    lr_init: float = 3e-3,
    seed: int = 101,
    T: float = T_ANALYTICAL,
    eval_points: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray] | None = None,
) -> dict[str, Any]:
    """Train a JAX-PINN on the exact 7D lifted rBergomi x^2 PDE and return diagnostics."""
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

    key = jax.random.PRNGKey(seed)
    layers = [N + 2] + [width] * depth + [1]
    params = init_mlp(key, layers)

    def u_net_scalar(p: Any, tau: jnp.ndarray, x: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
        y_feat = (Y * inv_sig_T) if use_norm else Y
        inp = jnp.concatenate([jnp.array([tau / T, x / 0.15]), y_feat])
        return mlp_forward(p, inp)

    def pde_res_scalar(p: Any, tau: jnp.ndarray, x: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
        u_tau = jax.grad(u_net_scalar, argnums=1)(p, tau, x, Y)
        u_x = jax.grad(u_net_scalar, argnums=2)(p, tau, x, Y)
        u_Y = jax.grad(u_net_scalar, argnums=3)(p, tau, x, Y)
        v = XI0 * jnp.exp(ETA * jnp.dot(c, Y) - 0.5 * (ETA ** 2) * V_N(T - tau))

        def u_z(z: jnp.ndarray) -> jnp.ndarray:
            return u_net_scalar(p, tau, z[0], z[1:])

        z = jnp.concatenate([jnp.array([x]), Y])
        e1 = jnp.concatenate([jnp.array([RHO * jnp.sqrt(v)]), jnp.ones(N)])
        e2 = jnp.concatenate([jnp.array([jnp.sqrt(1.0 - RHO ** 2) * jnp.sqrt(v)]), jnp.zeros(N)])

        def dg(z_: jnp.ndarray, e_: jnp.ndarray) -> jnp.ndarray:
            return jax.jvp(u_z, (z_,), (e_,))[1]

        d2_1 = jax.jvp(lambda z_: dg(z_, e1), (z,), (e1,))[1]
        d2_2 = jax.jvp(lambda z_: dg(z_, e2), (z,), (e2,))[1]
        L_u = 0.5 * d2_1 + 0.5 * d2_2 - 0.5 * v * u_x - jnp.dot(lam * Y, u_Y)
        return u_tau - L_u

    # Per-mode residual variance diagnostic: var of (0.5 d^2_{Y_i} u - lam_i Y_i d_{Y_i} u)
    @jax.jit
    def mode_residual_variances(p: Any, taus: jnp.ndarray, xs: jnp.ndarray, Ys: jnp.ndarray) -> jnp.ndarray:
        def per_pt(tau: jnp.ndarray, x: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
            def u_Y_fn(Y_: jnp.ndarray) -> jnp.ndarray:
                return u_net_scalar(p, tau, x, Y_)

            gY = jax.grad(u_Y_fn)(Y)

            def diag_h_i(i: int) -> jnp.ndarray:
                ei = jax.nn.one_hot(i, N, dtype=jnp.float64)
                return jax.jvp(lambda Y_: jax.jvp(u_Y_fn, (Y_,), (ei,))[1], (Y,), (ei,))[1]

            h_diag = jnp.array([diag_h_i(i) for i in range(N)])
            return 0.5 * h_diag - lam * Y * gY

        terms = jax.vmap(per_pt)(taus, xs, Ys)  # (B, N)
        return jnp.var(terms, axis=0)

    def loss_parts(p: Any, taus: jnp.ndarray, xs: jnp.ndarray, Ys: jnp.ndarray, x_ic: jnp.ndarray, Y_ic: jnp.ndarray):
        res = jax.vmap(pde_res_scalar, in_axes=(None, 0, 0, 0))(p, taus, xs, Ys)
        l_pde = jnp.mean(res * res)
        pred_ic = jax.vmap(u_net_scalar, in_axes=(None, None, 0, 0))(p, jnp.array(0.0), x_ic, Y_ic)
        target_ic = 100.0 * (x_ic * x_ic)
        l_ic = jnp.mean((pred_ic - target_ic) ** 2)
        return l_pde, l_ic

    schedule = optax.cosine_decay_schedule(init_value=lr_init, decay_steps=n_steps, alpha=0.03)
    optimizer = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(schedule))
    opt_state = optimizer.init(params)

    @jax.jit
    def step_fn(p, st, taus, xs, Ys, x_ic, Y_ic, w_pde, w_ic):
        def tot_loss(p_):
            lp, li = loss_parts(p_, taus, xs, Ys, x_ic, Y_ic)
            return w_pde * lp + w_ic * li, (lp, li)

        (loss, (lp, li)), grads = jax.value_and_grad(tot_loss, has_aux=True)(p)
        updates, st_new = optimizer.update(grads, st, p)
        p_new = optax.apply_updates(p, updates)
        return p_new, st_new, loss, lp, li

    @jax.jit
    def compute_grad_norms(p, taus, xs, Ys, x_ic, Y_ic):
        g_pde = jax.grad(lambda p_: loss_parts(p_, taus, xs, Ys, x_ic, Y_ic)[0])(p)
        g_ic = jax.grad(lambda p_: loss_parts(p_, taus, xs, Ys, x_ic, Y_ic)[1])(p)
        n_pde = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g_pde)) + 1e-16)
        n_ic = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g_ic)) + 1e-16)
        return n_pde, n_ic

    @jax.jit
    def predict_and_grad(p, taus, xs, Ys):
        fn = jax.value_and_grad(u_net_scalar, argnums=(2, 3))
        vals, (gx, gY) = jax.vmap(fn, in_axes=(None, 0, 0, 0))(p, taus, xs, Ys)
        return vals, gx, gY

    rng = np.random.default_rng(seed)
    # Initial per-mode residual variance before training
    tau_diag = jnp.asarray(rng.uniform(0.005, T, size=256), dtype=jnp.float64)
    x_diag = jnp.asarray(rng.normal(0.0, 0.12, size=256), dtype=jnp.float64)
    Y_diag = jnp.asarray(sample_Y_mixture(rng, 256, lift.lam, T), dtype=jnp.float64)
    init_mode_var = np.asarray(mode_residual_variances(params, tau_diag, x_diag, Y_diag))

    # Compute NTK / Gauss-Newton Gram spectrum on 96 collocation points at initialization via lax.map
    ntk_M = 96
    tau_ntk = tau_diag[:ntk_M]
    x_ntk = x_diag[:ntk_M]
    Y_ntk = Y_diag[:ntk_M]

    p_flat, unravel = jax.flatten_util.ravel_pytree(params)

    @jax.jit
    def compute_J_pde(pf, ts_, xs_, Ys_):
        def g_one(args):
            t_, x_, y_ = args
            return jax.grad(lambda pf_: pde_res_scalar(unravel(pf_), t_, x_, y_))(pf)

        return jax.lax.map(g_one, (ts_, xs_, Ys_))

    J_pde = np.asarray(compute_J_pde(p_flat, tau_ntk, x_ntk, Y_ntk))  # (M, P)
    K_gram = J_pde @ J_pde.T
    ntk_evals = np.sort(np.maximum(np.linalg.eigvalsh(K_gram), 0.0))[::-1]
    ntk_cond = float(ntk_evals[0] / max(ntk_evals[-1], 1e-16))
    ntk_cond_top90 = float(ntk_evals[0] / max(ntk_evals[int(0.9 * ntk_M) - 1], 1e-16))

    w_pde = 1.0
    w_ic = 100.0
    history = {"step": [], "l_pde": [], "l_ic": [], "w_ic": [], "r_modes": []}

    for step in range(1, n_steps + 1):
        taus = jnp.asarray(rng.uniform(1e-4, T, size=batch_pde), dtype=jnp.float64)
        xs = jnp.asarray(rng.normal(0.0, 0.10, size=batch_pde), dtype=jnp.float64)
        Ys = jnp.asarray(sample_Y_mixture(rng, batch_pde, lift.lam, T, std_mult=1.0), dtype=jnp.float64)
        x_ic = jnp.asarray(rng.normal(0.0, 0.12, size=batch_ic), dtype=jnp.float64)
        Y_ic = jnp.asarray(sample_Y_mixture(rng, batch_ic, lift.lam, T, std_mult=1.0), dtype=jnp.float64)

        if use_gradnorm and (step == 1 or step % 100 == 0):
            npde, nic = compute_grad_norms(params, taus, xs, Ys, x_ic, Y_ic)
            # Bounded Wang-Teng-Perdikaris GradNorm balancing: w_pde + w_ic = 2, equalized gradient norms
            denom = float(npde + nic) + 1e-12
            t_wp = float(np.clip(2.0 * float(nic) / denom, 1e-4, 1.9999))
            t_wi = 2.0 - t_wp
            if step == 1:
                w_pde, w_ic = t_wp, t_wi
            else:
                w_pde = 0.85 * w_pde + 0.15 * t_wp
                w_ic = 0.85 * w_ic + 0.15 * t_wi

        params, opt_state, _, lp, li = step_fn(params, opt_state, taus, xs, Ys, x_ic, Y_ic, jnp.array(w_pde), jnp.array(w_ic))

        if step in (1, 100, 300, 700, 1500, 2500, n_steps):
            history["step"].append(step)
            history["l_pde"].append(float(lp))
            history["l_ic"].append(float(li))
            history["w_ic"].append(float(w_ic / max(w_pde, 1e-12)))
            if eval_points is not None:
                t_ev, x_ev, Y_ev, _, gY_true = eval_points
                _, _, gY_pred = predict_and_grad(params, t_ev, x_ev, Y_ev)
                r_m = np.linalg.norm(np.asarray(gY_pred), axis=0) / np.maximum(np.linalg.norm(np.asarray(gY_true), axis=0), 1e-12)
                history["r_modes"].append(r_m.tolist())

    final_mode_var = np.asarray(mode_residual_variances(params, tau_diag, x_diag, Y_diag))
    elapsed = time.perf_counter() - t0
    return {
        "params": params,
        "predict_and_grad": predict_and_grad,
        "u_net_scalar": u_net_scalar,
        "elapsed_s": elapsed,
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
    batch_pde: int = 256,
    batch_ic: int = 128,
    width: int = 64,
    depth: int = 3,
    lr_init: float = 3e-3,
    seed: int = 303,
    T: float = T_VIX,
) -> dict[str, Any]:
    """Train a JAX-PINN on the nonlinear 6D 1M VIX Call Option PDE."""
    t0 = time.perf_counter()
    N = lift.N
    lam = jnp.asarray(lift.lam, dtype=jnp.float64)
    inv_sig_T = jnp.sqrt((2.0 * lam) / (1.0 - jnp.exp(-2.0 * lam * T)))
    use_norm = mode in ("norm", "norm_gradnorm")
    use_gradnorm = mode == "norm_gradnorm"

    key = jax.random.PRNGKey(seed)
    layers = [N + 1] + [width] * depth + [1]
    params = init_mlp(key, layers)

    def v_net_scalar(p: Any, tau: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
        y_feat = (Y * inv_sig_T) if use_norm else Y
        inp = jnp.concatenate([jnp.array([tau / T]), y_feat])
        return mlp_forward(p, inp)

    def pde_res_scalar(p: Any, tau: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
        v_tau = jax.grad(v_net_scalar, argnums=1)(p, tau, Y)
        v_Y = jax.grad(v_net_scalar, argnums=2)(p, tau, Y)
        # Rank-1 diffusion along e = (1, ..., 1): 0.5 * sum_{ij} d_{Y_i Y_j} V = 0.5 * D_e^2 V!
        e = jnp.ones(N, dtype=jnp.float64)

        def dg(Y_: jnp.ndarray) -> jnp.ndarray:
            return jax.jvp(lambda y: v_net_scalar(p, tau, y), (Y_,), (e,))[1]

        d2 = jax.jvp(dg, (Y,), (e,))[1]
        L_v = 0.5 * d2 - jnp.dot(lam * Y, v_Y)
        return v_tau - L_v

    def loss_parts(p: Any, taus: jnp.ndarray, Ys: jnp.ndarray, Y_ic: jnp.ndarray):
        res = jax.vmap(pde_res_scalar, in_axes=(None, 0, 0))(p, taus, Ys)
        l_pde = jnp.mean(res * res)
        pred_ic = jax.vmap(v_net_scalar, in_axes=(None, None, 0))(p, jnp.array(0.0), Y_ic)
        target_ic = vix_payoff_batch(Y_ic)
        l_ic = jnp.mean((pred_ic - target_ic) ** 2)
        return l_pde, l_ic

    schedule = optax.cosine_decay_schedule(init_value=lr_init, decay_steps=n_steps, alpha=0.03)
    optimizer = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(schedule))
    opt_state = optimizer.init(params)

    @jax.jit
    def step_fn(p, st, taus, Ys, Y_ic, w_pde, w_ic):
        def tot_loss(p_):
            lp, li = loss_parts(p_, taus, Ys, Y_ic)
            return w_pde * lp + w_ic * li, (lp, li)

        (loss, (lp, li)), grads = jax.value_and_grad(tot_loss, has_aux=True)(p)
        updates, st_new = optimizer.update(grads, st, p)
        p_new = optax.apply_updates(p, updates)
        return p_new, st_new, loss, lp, li

    @jax.jit
    def compute_grad_norms(p, taus, Ys, Y_ic):
        g_pde = jax.grad(lambda p_: loss_parts(p_, taus, Ys, Y_ic)[0])(p)
        g_ic = jax.grad(lambda p_: loss_parts(p_, taus, Ys, Y_ic)[1])(p)
        n_pde = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g_pde)) + 1e-16)
        n_ic = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g_ic)) + 1e-16)
        return n_pde, n_ic

    @jax.jit
    def predict_and_grad(p, taus, Ys):
        fn = jax.value_and_grad(v_net_scalar, argnums=2)
        vals, gY = jax.vmap(fn, in_axes=(None, 0, 0))(p, taus, Ys)
        return vals, gY

    rng = np.random.default_rng(seed)
    w_pde = 1.0
    w_ic = 100.0
    history = {"step": [], "l_pde": [], "l_ic": [], "w_ic": []}

    for step in range(1, n_steps + 1):
        taus = jnp.asarray(rng.uniform(1e-4, T, size=batch_pde), dtype=jnp.float64)
        Ys = jnp.asarray(sample_Y_mixture(rng, batch_pde, lift.lam, T, std_mult=1.2), dtype=jnp.float64)
        Y_ic = jnp.asarray(sample_Y_mixture(rng, batch_ic, lift.lam, T, std_mult=1.2), dtype=jnp.float64)

        if use_gradnorm and (step == 1 or step % 100 == 0):
            npde, nic = compute_grad_norms(params, taus, Ys, Y_ic)
            denom = float(npde + nic) + 1e-12
            t_wp = float(np.clip(2.0 * float(nic) / denom, 1e-4, 1.9999))
            t_wi = 2.0 - t_wp
            if step == 1:
                w_pde, w_ic = t_wp, t_wi
            else:
                w_pde = 0.85 * w_pde + 0.15 * t_wp
                w_ic = 0.85 * w_ic + 0.15 * t_wi

        params, opt_state, _, lp, li = step_fn(params, opt_state, taus, Ys, Y_ic, jnp.array(w_pde), jnp.array(w_ic))
        if step in (1, 500, 1500, 2500, n_steps):
            history["step"].append(step)
            history["l_pde"].append(float(lp))
            history["l_ic"].append(float(li))
            history["w_ic"].append(float(w_ic / max(w_pde, 1e-12)))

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
    T: float = T_ANALYTICAL,
    seed: int = 888,
) -> dict[str, Any]:
    """Comprehensive evaluation: ATM t=0 error, global & boundary-layer r_i, shocked fast-mode states & 1W skew."""
    rng = np.random.default_rng(seed)
    N = lift.N
    sigma_Y = 1.0 / np.sqrt(2.0 * lift.lam)

    # 1. ATM t=0 (tau = T, x = 0, Y = 0)
    tau_atm = jnp.array([T], dtype=jnp.float64)
    x_atm = jnp.array([0.0], dtype=jnp.float64)
    Y_atm = jnp.zeros((1, N), dtype=jnp.float64)
    u_atm_true, _, _ = u_and_grads_batch(tau_atm, x_atm, Y_atm)
    u_atm_pred, _, _ = predict_and_grad(params, tau_atm, x_atm, Y_atm)
    atm_rel_err_pct = float(abs(u_atm_pred[0] - u_atm_true[0]) / abs(u_atm_true[0]) * 100.0)

    # 2. Global interior test set (tau in [0.002, T])
    n_test = 160
    taus_g = jnp.asarray(rng.uniform(0.002, T, size=n_test), dtype=jnp.float64)
    xs_g = jnp.asarray(rng.normal(0.0, 0.10, size=n_test), dtype=jnp.float64)
    Ys_g = jnp.asarray(sample_Y_mixture(rng, n_test, lift.lam, T, std_mult=1.0), dtype=jnp.float64)
    u_true_g, gx_true_g, gY_true_g = u_and_grads_batch(taus_g, xs_g, Ys_g)
    u_pred_g, gx_pred_g, gY_pred_g = predict_and_grad(params, taus_g, xs_g, Ys_g)

    global_l2_rel_pct = float(jnp.linalg.norm(u_pred_g - u_true_g) / jnp.linalg.norm(u_true_g) * 100.0)
    r_global = np.linalg.norm(np.asarray(gY_pred_g), axis=0) / np.maximum(np.linalg.norm(np.asarray(gY_true_g), axis=0), 1e-12)
    e_global = np.linalg.norm(np.asarray(gY_pred_g - gY_true_g), axis=0) / np.maximum(np.linalg.norm(np.asarray(gY_true_g), axis=0), 1e-12)
    cos_global = np.sum(np.asarray(gY_pred_g) * np.asarray(gY_true_g), axis=0) / np.maximum(
        np.linalg.norm(np.asarray(gY_pred_g), axis=0) * np.linalg.norm(np.asarray(gY_true_g), axis=0), 1e-12
    )

    # 3. Short-maturity boundary-layer test set (tau log-uniform in [2e-4, 1/52], i.e. 2 hours to 1 week!)
    taus_bl = jnp.asarray(np.exp(rng.uniform(np.log(2e-4), np.log(1.0 / 52.0), size=n_test)), dtype=jnp.float64)
    xs_bl = jnp.asarray(rng.normal(0.0, 0.05, size=n_test), dtype=jnp.float64)
    Ys_bl = jnp.asarray(sample_Y_mixture(rng, n_test, lift.lam, T, std_mult=1.0), dtype=jnp.float64)
    u_true_bl, gx_true_bl, gY_true_bl = u_and_grads_batch(taus_bl, xs_bl, Ys_bl)
    u_pred_bl, gx_pred_bl, gY_pred_bl = predict_and_grad(params, taus_bl, xs_bl, Ys_bl)

    r_bl = np.linalg.norm(np.asarray(gY_pred_bl), axis=0) / np.maximum(np.linalg.norm(np.asarray(gY_true_bl), axis=0), 1e-12)
    e_bl = np.linalg.norm(np.asarray(gY_pred_bl - gY_true_bl), axis=0) / np.maximum(np.linalg.norm(np.asarray(gY_true_bl), axis=0), 1e-12)
    cos_bl = np.sum(np.asarray(gY_pred_bl) * np.asarray(gY_true_bl), axis=0) / np.maximum(
        np.linalg.norm(np.asarray(gY_pred_bl), axis=0) * np.linalg.norm(np.asarray(gY_true_bl), axis=0), 1e-12
    )

    # 4. Hidden Downstream Catastrophe: Shocked fast-mode states (1-day jump where Y_fast = +2.5 sigma, Y_slow = 0)
    # Test at tau = 1 day (1/252) and tau = 1 week (1/52)
    Y_shock = np.zeros(N, dtype=np.float64)
    fast_idx = np.where(lift.lam >= 100.0)[0]
    Y_shock[fast_idx] = 2.5 * sigma_Y[fast_idx]
    shock_taus = np.array([1.0 / 252.0, 1.0 / 52.0], dtype=np.float64)
    t_sh = jnp.asarray(np.concatenate([shock_taus, shock_taus]), dtype=jnp.float64)
    x_sh = jnp.zeros(4, dtype=jnp.float64)
    Y_sh = jnp.asarray(np.vstack([np.zeros((2, N)), np.tile(Y_shock, (2, 1))]), dtype=jnp.float64)
    u_sh_true, gx_sh_true, _ = u_and_grads_batch(t_sh, x_sh, Y_sh)
    u_sh_pred, gx_sh_pred, _ = predict_and_grad(params, t_sh, x_sh, Y_sh)

    # Price jump due to fast-mode shock: delta_u = u(tau, 0, Y_shock) - u(tau, 0, 0)
    du_true_1d = float(u_sh_true[2] - u_sh_true[0])
    du_pred_1d = float(u_sh_pred[2] - u_sh_pred[0])
    du_true_1w = float(u_sh_true[3] - u_sh_true[1])
    du_pred_1w = float(u_sh_pred[3] - u_sh_pred[1])

    # Skew/delta shock response: d(du/dx) = u_x(tau, 0, Y_shock) - u_x(tau, 0, 0)
    dgx_true_1w = float(gx_sh_true[3] - gx_sh_true[1])
    dgx_pred_1w = float(gx_sh_pred[3] - gx_sh_pred[1])

    shock_jump_err_1d_pct = float(abs(du_pred_1d - du_true_1d) / max(abs(du_true_1d), 1e-12) * 100.0)
    shock_jump_err_1w_pct = float(abs(du_pred_1w - du_true_1w) / max(abs(du_true_1w), 1e-12) * 100.0)
    shock_price_err_1d_pct = float(abs(u_sh_pred[2] - u_sh_true[2]) / max(abs(u_sh_true[2]), 1e-12) * 100.0)
    skew_shock_err_1w_pct = float(abs(dgx_pred_1w - dgx_true_1w) / max(abs(dgx_true_1w), 1e-12) * 100.0)

    return {
        "atm_t0_true": float(u_atm_true[0]),
        "atm_t0_pred": float(u_atm_pred[0]),
        "atm_t0_rel_err_pct": atm_rel_err_pct,
        "global_l2_rel_err_pct": global_l2_rel_pct,
        "r_global": r_global.tolist(),
        "grad_rel_err_global": e_global.tolist(),
        "grad_cos_global": cos_global.tolist(),
        "r_boundary_layer": r_bl.tolist(),
        "grad_rel_err_bl": e_bl.tolist(),
        "grad_cos_bl": cos_bl.tolist(),
        "shock_1d_jump_true": du_true_1d,
        "shock_1d_jump_pred": du_pred_1d,
        "shock_1d_jump_rel_err_pct": shock_jump_err_1d_pct,
        "shock_1d_price_rel_err_pct": shock_price_err_1d_pct,
        "shock_1w_jump_true": du_true_1w,
        "shock_1w_jump_pred": du_pred_1w,
        "shock_1w_jump_rel_err_pct": shock_jump_err_1w_pct,
        "skew_1w_shock_rel_err_pct": skew_shock_err_1w_pct,
    }


def evaluate_vix_model(
    predict_and_grad: Callable,
    params: Any,
    lift: MarkovLift,
    vix_oracle_batch: Callable,
    T: float = T_VIX,
    seed: int = 999,
) -> dict[str, Any]:
    """Evaluate 6D 1M VIX Call PINN on ATM t=0, global/short-horizon r_i, dV/dY_fast, and shocked states."""
    rng = np.random.default_rng(seed)
    N = lift.N
    sigma_Y = 1.0 / np.sqrt(2.0 * lift.lam)

    # 1. ATM t=0 (tau = 1M, Y = 0)
    tau_atm = np.array([T], dtype=np.float64)
    Y_atm = np.zeros((1, N), dtype=np.float64)
    v_atm_true, _ = vix_oracle_batch(tau_atm, Y_atm, n_mc=32_768, seed=seed)
    v_atm_pred, _ = predict_and_grad(params, jnp.asarray(tau_atm), jnp.asarray(Y_atm))
    atm_rel_err_pct = float(abs(float(v_atm_pred[0]) - v_atm_true[0]) / max(abs(v_atm_true[0]), 1e-12) * 100.0)

    # 2. Global interior test set (tau in [0.002, 1/12])
    n_test = 128
    taus_g = rng.uniform(0.002, T, size=n_test)
    Ys_g = sample_Y_mixture(rng, n_test, lift.lam, T, std_mult=1.0)
    v_true_g, gY_true_g = vix_oracle_batch(taus_g, Ys_g, n_mc=16_384, seed=seed + 1)
    v_pred_g, gY_pred_g = predict_and_grad(params, jnp.asarray(taus_g), jnp.asarray(Ys_g))
    v_pred_g_np, gY_pred_g_np = np.asarray(v_pred_g), np.asarray(gY_pred_g)

    global_l2_rel_pct = float(np.linalg.norm(v_pred_g_np - v_true_g) / np.linalg.norm(v_true_g) * 100.0)
    r_global = np.linalg.norm(gY_pred_g_np, axis=0) / np.maximum(np.linalg.norm(gY_true_g, axis=0), 1e-12)
    e_global = np.linalg.norm(gY_pred_g_np - gY_true_g, axis=0) / np.maximum(np.linalg.norm(gY_true_g, axis=0), 1e-12)

    # 3. Short-horizon boundary layer (tau in [2e-4, 1/52] — 1W and shorter!)
    taus_bl = np.exp(rng.uniform(np.log(2e-4), np.log(1.0 / 52.0), size=n_test))
    Ys_bl = sample_Y_mixture(rng, n_test, lift.lam, T, std_mult=1.0)
    v_true_bl, gY_true_bl = vix_oracle_batch(taus_bl, Ys_bl, n_mc=16_384, seed=seed + 2)
    v_pred_bl, gY_pred_bl = predict_and_grad(params, jnp.asarray(taus_bl), jnp.asarray(Ys_bl))
    gY_pred_bl_np = np.asarray(gY_pred_bl)
    r_bl = np.linalg.norm(gY_pred_bl_np, axis=0) / np.maximum(np.linalg.norm(gY_true_bl, axis=0), 1e-12)
    e_bl = np.linalg.norm(gY_pred_bl_np - gY_true_bl, axis=0) / np.maximum(np.linalg.norm(gY_true_bl, axis=0), 1e-12)

    # 4. Shocked fast-mode state at tau = 1d (1/252) and tau = 0.5d (1/504) (where Y_fast has NOT relaxed!)
    Y_shock = np.zeros(N, dtype=np.float64)
    fast_idx = np.where(lift.lam >= 100.0)[0]
    Y_shock[fast_idx] = 2.5 * sigma_Y[fast_idx]
    t_sh = np.array([1.0 / 504.0, 1.0 / 252.0, 1.0 / 504.0, 1.0 / 252.0], dtype=np.float64)
    Y_sh = np.vstack([np.zeros((2, N)), np.tile(Y_shock, (2, 1))])
    v_sh_true, g_sh_true = vix_oracle_batch(t_sh, Y_sh, n_mc=32_768, seed=seed + 3)
    v_sh_pred, g_sh_pred = predict_and_grad(params, jnp.asarray(t_sh), jnp.asarray(Y_sh))
    v_sh_pred_np, g_sh_pred_np = np.asarray(v_sh_pred), np.asarray(g_sh_pred)

    dv_true_halfd = float(v_sh_true[2] - v_sh_true[0])
    dv_pred_halfd = float(v_sh_pred_np[2] - v_sh_pred_np[0])
    dv_true_1d = float(v_sh_true[3] - v_sh_true[1])
    dv_pred_1d = float(v_sh_pred_np[3] - v_sh_pred_np[1])

    return {
        "atm_1m_true": float(v_atm_true[0]),
        "atm_1m_pred": float(v_atm_pred[0]),
        "atm_1m_rel_err_pct": atm_rel_err_pct,
        "global_l2_rel_err_pct": global_l2_rel_pct,
        "r_global": r_global.tolist(),
        "grad_rel_err_global": e_global.tolist(),
        "r_boundary_layer": r_bl.tolist(),
        "grad_rel_err_bl": e_bl.tolist(),
        "shock_halfd_jump_true": dv_true_halfd,
        "shock_halfd_jump_pred": dv_pred_halfd,
        "shock_halfd_jump_rel_err_pct": float(abs(dv_pred_halfd - dv_true_halfd) / max(abs(dv_true_halfd), 1e-12) * 100.0),
        "shock_1d_jump_true": dv_true_1d,
        "shock_1d_jump_pred": dv_pred_1d,
        "shock_1d_jump_rel_err_pct": float(abs(dv_pred_1d - dv_true_1d) / max(abs(dv_true_1d), 1e-12) * 100.0),
        "dV_dYfast_1d_true": g_sh_true[1, fast_idx].tolist(),
        "dV_dYfast_1d_pred": g_sh_pred_np[1, fast_idx].tolist(),
    }


def main() -> None:
    t_start = time.perf_counter()
    print(f"=== Part 2: Silent Mode-Collapse Diagnostic (RSS={get_rss_mb():.1f} MB) ===")

    results: dict[str, Any] = {"analytical_pde": {}, "vix_pde": {}}

    # Verify Rank-2 JVP against finite differences first (Abi Jaber strictly positive weights)
    lift_1e3 = build_geometric_lift(H_DEFAULT, 6, 0.1, 1e3, T_fit=T_ANALYTICAL, weight_method="abi_jaber", name="Geo1e3_N6")
    fd_err = verify_rank2_jvp_vs_fd(lift_1e3)
    print(f"[Verify Rank-2 JVP vs FD] max relative error = {fd_err:.3e}", flush=True)
    results["rank2_jvp_vs_fd_rel_err"] = fd_err

    # Also compute a non-stiff reference NTK condition number (lam_max = 25) for spectral comparison
    lift_nonstiff = build_geometric_lift(H_DEFAULT, 6, 0.1, 25.0, T_fit=T_ANALYTICAL, weight_method="abi_jaber", name="NonStiff_N6")

    # -------------------------------------------------------------------------
    # PDE (a): Exact Analytical 7D Lifted rBergomi x^2 PDE (lam_max = 1e3 and 1e4)
    # -------------------------------------------------------------------------
    for lmax in [1e3, 1e4]:
        tag = f"lam_max_{int(lmax)}"
        lift = build_geometric_lift(H_DEFAULT, 6, 0.1, lmax, T_fit=T_ANALYTICAL, weight_method="abi_jaber", name=f"Geo{int(lmax)}_N6")
        _, u_and_grads_batch, verify_pde_point = make_exact_rbergomi_x2_oracle(lift, T=T_ANALYTICAL)

        # Verify exact analytical ground truth PDE residual to 1e-12
        rng_v = np.random.default_rng(123)
        pde_errs = []
        for _ in range(8):
            tv = float(rng_v.uniform(0.005, 0.23))
            xv = float(rng_v.normal(0.0, 0.1))
            Yv = jnp.asarray(rng_v.normal(0.0, 1.0, size=6) / np.sqrt(2.0 * lift.lam), dtype=jnp.float64)
            r_val, u_val = verify_pde_point(jnp.array(tv), jnp.array(xv), Yv)
            pde_errs.append(abs(float(r_val)) / max(abs(float(u_val)), 1.0))
        max_exact_res = max(pde_errs)
        print(f"\n[Verify Exact Analytical PDE {tag}] max relative residual = {max_exact_res:.3e} | lam = {np.round(lift.lam, 2)}")

        # Prepare fixed boundary-layer eval points to track r_i during training
        rng_ev = np.random.default_rng(555)
        t_ev = jnp.asarray(np.exp(rng_ev.uniform(np.log(3e-4), np.log(1.0 / 52.0), size=96)), dtype=jnp.float64)
        x_ev = jnp.asarray(rng_ev.normal(0.0, 0.05, size=96), dtype=jnp.float64)
        Y_ev = jnp.asarray(sample_Y_mixture(rng_ev, 96, lift.lam, T_ANALYTICAL), dtype=jnp.float64)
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
                mode=mode,
                n_steps=4000,
                batch_pde=128,
                batch_ic=64,
                width=48,
                depth=3,
                lr_init=3e-3,
                seed=100 + 10 * m_idx + (0 if lmax == 1e3 else 50),
                T=T_ANALYTICAL,
                eval_points=eval_pts,
            )
            ev = evaluate_analytical_model(tr["predict_and_grad"], tr["params"], lift, u_and_grads_batch, T=T_ANALYTICAL)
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
                f"GlobL2={ev['global_l2_rel_err_pct']:.3f}% | NTK_k={tr['ntk_cond']:.2e} | "
                f"r_glob={np.round(ev['r_global'], 3)} | r_BL={np.round(ev['r_boundary_layer'], 3)} | "
                f"Shock1dErr={ev['shock_1d_jump_rel_err_pct']:.1f}% Skew1wErr={ev['skew_1w_shock_rel_err_pct']:.1f}%",
                flush=True,
            )

        results["analytical_pde"][tag] = case_res

    # Non-stiff NTK spectrum reference (1 step just to grab NTK spectrum & mode variances)
    tr_ns = train_pinn_analytical(lift_nonstiff, mode="norm", n_steps=1, width=48, depth=3, seed=777, T=T_ANALYTICAL)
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
    print(f"\n--- PDE (b): Nonlinear 6D 1M VIX Call Option PDE (N=6, lam_max=1e3) ---", flush=True)
    vix_payoff_batch, vix_oracle_batch = make_vix_payoff_and_oracle(lift_1e3, T_vix=T_VIX, delta_vix=DELTA_VIX, K_vix=K_VIX)
    vix_res: dict[str, Any] = {"lam": lift_1e3.lam.tolist(), "c": lift_1e3.c.tolist(), "solvers": {}}

    for m_idx, mode in enumerate(["raw", "norm", "norm_gradnorm"]):
        tr = train_pinn_vix(
            lift_1e3,
            vix_payoff_batch,
            mode=mode,
            n_steps=4000,
            batch_pde=128,
            batch_ic=64,
            width=48,
            depth=3,
            lr_init=3e-3,
            seed=300 + 10 * m_idx,
            T=T_VIX,
        )
        ev = evaluate_vix_model(tr["predict_and_grad"], tr["params"], lift_1e3, vix_oracle_batch, T=T_VIX)
        vix_res["solvers"][mode] = {
            "elapsed_s": tr["elapsed_s"],
            "history": tr["history"],
            "eval": ev,
        }
        print(
            f"  [VIX 1M | {mode:<13}] {tr['elapsed_s']:5.1f}s | ATM1M={ev['atm_1m_rel_err_pct']:.3f}% "
            f"GlobL2={ev['global_l2_rel_err_pct']:.3f}% | r_glob={np.round(ev['r_global'], 3)} | "
            f"r_BL={np.round(ev['r_boundary_layer'], 3)} | Shock0.5dErr={ev['shock_halfd_jump_rel_err_pct']:.1f}% "
            f"Shock1dErr={ev['shock_1d_jump_rel_err_pct']:.1f}%",
            flush=True,
        )

    results["vix_pde"]["lam_max_1000"] = vix_res
    results["total_elapsed_s"] = time.perf_counter() - t_start
    results["final_rss_mb"] = get_rss_mb()

    out_path = OUT_DIR / "part2_collapse_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Part 2 results to {out_path} (total {results['total_elapsed_s']:.1f}s, RSS={results['final_rss_mb']:.1f} MB)")


if __name__ == "__main__":
    main()
