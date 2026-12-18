#!/usr/bin/env python
"""H7 Part B -- Non-Nested Sloppy-PINN Exact Dual Bounds for Fully Nonlinear
Uncertain Volatility Model (UVM) / Black-Scholes-Barenblatt (BSB) PDEs.

Part B.1 (1D verification):
  1D Bull-Call Spread g(S) = (S - 90)^+ - (S - 110)^+, r=0.05, T=1.0, sigma in [0.15, 0.45].
  - Exact 1D Crank-Nicolson BSB FD with Rannacher damping + Howard policy iteration
    (with 3-level grid refinement check).
  - Sloppy JAX-PINN -> feedback policy sigma_theta(t, x) -> Exact Non-Nested Lower Bound L_theta
    via piecewise-constant admissible SDE + zero-mean Ito control variate.
  - Supersolution JAX-PINN w_theta^+ -> Exact Certified Ito-Comparison Upper Bound U_theta:
      U_theta = w_theta^+(T, x_0) + e^{-rT} sup_x (g - w_theta^+(0, x))^+
                + int_0^T e^{-r(T - tau)} sup_x (N w_theta^+(tau, x))^+ d tau
    verified rigorously on a dense 1D grid: max_sigma V_BS(sigma) < L_theta <= V*_FD <= U_theta.

Part B.2 (5D genuine mixed-sign Gamma portfolio):
  5D Basket Bull-Call Spread + 2x Basket Butterfly + 2x Single-Name vs Basket Dispersion:
    g_5D(S) = [(B-90)^+ - (B-110)^+]
            + 2[(B-90)^+ - 2(B-100)^+ + (B-110)^+]
            + 2[(1/5) sum_i (S_i - 100)^+ - (B - 100)^+],   B = (1/5) sum_i S_i,
  under Loewner covariance uncertainty Sigma in [sigma_lo^2 I_5, sigma_hi^2 I_5],
  [sigma_lo, sigma_hi] = [0.15, 0.45], r=0.05, T=1.0, S_0 = (100,...,100).
  Hessian D^2 u simultaneously has positive eigenvalues (orthogonal dispersion modes)
  and negative eigenvalues (parallel butterfly mode near B=100, flipping positive near B=90,110).
  Picard iteration does not exist; static constant-vol bounds fail dramatically!

Usage:
  python uvm_5d_bsb_bounds.py --stage 1d
  python uvm_5d_bsb_bounds.py --stage 5d_train
  python uvm_5d_bsb_bounds.py --stage 5d_eval
"""
import os
import sys
import gc

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import configure_cpu, get_rss_mb, WelfordAccumulator, bs_price  # noqa: E402

configure_cpu(threads=2, enable_x64=True)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg import solve_banded  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.scipy.special import ndtr as jndtr  # noqa: E402
import equinox as eqx  # noqa: E402
import optax  # noqa: E402

H7 = "/home/stoch/Desktop/PINNS/h7_nonlinear_duals"

# ----------------------------------------------------------------------------- Problem constants
K0 = 100.0
K1 = 90.0
K2 = 110.0
R = 0.05
T = 1.0
SIG_LO = 0.15
SIG_HI = 0.45
SIG_MID = 0.30
D5 = 5


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------------- Payoffs & BS baselines
def payoff_1d_np(S):
    return np.maximum(S - K1, 0.0) - np.maximum(S - K2, 0.0)


def payoff_1d_jnp(S):
    return jnp.maximum(S - K1, 0.0) - jnp.maximum(S - K2, 0.0)


def payoff_5d_np(S):
    """S: (..., 5) spot prices."""
    B = np.mean(S, axis=-1)
    call_spread = np.maximum(B - K1, 0.0) - np.maximum(B - K2, 0.0)
    butterfly = 2.0 * (np.maximum(B - K1, 0.0) - 2.0 * np.maximum(B - K0, 0.0) + np.maximum(B - K2, 0.0))
    dispersion = 2.0 * (np.mean(np.maximum(S - K0, 0.0), axis=-1) - np.maximum(B - K0, 0.0))
    return call_spread + butterfly + dispersion


def payoff_5d_jnp(S):
    B = jnp.mean(S, axis=-1)
    call_spread = jnp.maximum(B - K1, 0.0) - jnp.maximum(B - K2, 0.0)
    butterfly = 2.0 * (jnp.maximum(B - K1, 0.0) - 2.0 * jnp.maximum(B - K0, 0.0) + jnp.maximum(B - K2, 0.0))
    dispersion = 2.0 * (jnp.mean(jnp.maximum(S - K0, 0.0), axis=-1) - jnp.maximum(B - K0, 0.0))
    return call_spread + butterfly + dispersion


def jbs_call(S, K, tau, r, sigma):
    """Differentiable Black-Scholes call in JAX, smooth for tau > 0."""
    tau_safe = jnp.maximum(tau, 1e-12)
    vs = sigma * jnp.sqrt(tau_safe)
    d1 = (jnp.log(jnp.maximum(S, 1e-12) / K) + (r + 0.5 * sigma * sigma) * tau_safe) / vs
    d2 = d1 - vs
    return S * jndtr(d1) - K * jnp.exp(-r * tau_safe) * jndtr(d2)


def v_base_1d(tau, x, tau0=0.0):
    """Asymptotically exact matched-vol BS baseline for 1D Call Spread:
      C(S, K1, tau; sig_hi) - C(S, K2, tau; sig_lo).
    EXACTLY equals g_1D(S) at tau=0 (when tau0=0), cancels ALL O(tau^{-1/2}) strike
    singularities exponentially fast as tau->0+, and is ALREADY a global BSB supersolution!"""
    S = K0 * jnp.exp(x)
    te = tau + tau0
    return jbs_call(S, K1, te, R, SIG_HI) - jbs_call(S, K2, te, R, SIG_LO)


def v_base_5d(tau, x, tau0=0.0):
    """Asymptotically exact matched-vol analytical baseline for 5D mixed-gamma portfolio:
    convex legs use high vol, concave basket leg uses low vol."""
    S = K0 * jnp.exp(x)
    B = jnp.mean(S)
    te = tau + tau0
    sig_b_hi = SIG_HI / jnp.sqrt(float(D5))
    sig_b_lo = SIG_LO / jnp.sqrt(float(D5))
    sig_s_eff = jnp.sqrt((SIG_LO ** 2 + (D5 - 1.0) * SIG_HI ** 2) / float(D5))
    c_b90 = jbs_call(B, K1, te, R, sig_b_hi)
    c_b100 = jbs_call(B, K0, te, R, sig_b_lo)
    c_b110 = jbs_call(B, K2, te, R, sig_b_hi)
    c_si = jnp.mean(jbs_call(S, K0, te, R, sig_s_eff))
    return 3.0 * c_b90 - 6.0 * c_b100 + c_b110 + 2.0 * c_si


def jlevy_basket_call(S, K, tau, r, sigma):
    """Levy (two-moment lognormal) basket call on B = mean_i S_i for iid GBMs with vol sigma:
    sigma_eff^2 tau = log(1 + (e^{sigma^2 tau} - 1) sum S_i^2 / (sum S_i)^2).  Exact payoff at tau=0 and the
    correct local basket vol sigma ||S||_2 / sum S as tau -> 0 (leading Gamma singularity matched)."""
    tau_safe = jnp.maximum(tau, 1e-12)
    B = jnp.mean(S)
    q = jnp.sum(S ** 2) / jnp.sum(S) ** 2
    var = jnp.log1p(jnp.expm1(sigma ** 2 * tau_safe) * q)
    vs = jnp.sqrt(var)
    d1 = (jnp.log(B / K) + r * tau_safe + 0.5 * var) / vs
    d2 = d1 - vs
    return B * jndtr(d1) - K * jnp.exp(-r * tau_safe) * jndtr(d2)


def v_base_5d_levy(tau, x):
    """Sublinear-decomposition base (T7): convex legs priced at sig_hi^2 I, concave leg at sig_lo^2 I,
    basket legs by the Levy approximation (so it is only APPROXIMATELY a supersolution; the residual of the
    full network is what the certificate measures).  Exactly g at tau = 0."""
    S = K0 * jnp.exp(x)
    return (3.0 * jlevy_basket_call(S, K1, tau, R, SIG_HI) + jlevy_basket_call(S, K2, tau, R, SIG_HI)
            - 6.0 * jlevy_basket_call(S, K0, tau, R, SIG_LO) + 2.0 * jnp.mean(jbs_call(S, K0, tau, R, SIG_HI)))


# ----------------------------------------------------------------------------- Exact 1D BSB Crank-Nicolson FD
def solve_1d_bsb_fd(Nx=500, Nt=400, xmin=-1.8, xmax=1.8, sig_lo=SIG_LO, sig_hi=SIG_HI, max_pi=20):
    """Exact 1D Crank-Nicolson BSB FD with Rannacher damping and Howard policy iteration.
    PDE in log-space x = log(S/K0), tau = T - t:
      v_tau = 0.5 * sig^2 * v_xx + (r - 0.5 * sig^2) * v_x - r * v,
      sig = sig_hi if (v_xx - v_x) >= 0 else sig_lo.
    """
    x = np.linspace(xmin, xmax, Nx + 1)
    h = x[1] - x[0]
    S = K0 * np.exp(x)
    v = payoff_1d_np(S).copy()
    n_int = Nx - 1

    # Time schedule: 4 Rannacher implicit half-steps for first 2 steps, then Crank-Nicolson
    dt_base = T / Nt
    steps = [(0.5 * dt_base, 1.0)] * 4 + [(dt_base, 0.5)] * (Nt - 2)
    tau = 0.0
    sig2 = np.full(n_int, 0.5 * (sig_lo ** 2 + sig_hi ** 2))
    total_pi_iters = 0

    def build_coeffs(s2):
        # L v_i = a_i v_{i-1} + b_i v_i + c_i v_{i+1}
        a = 0.5 * s2 / (h * h) - (R - 0.5 * s2) / (2.0 * h)
        c = 0.5 * s2 / (h * h) + (R - 0.5 * s2) / (2.0 * h)
        b = -s2 / (h * h) - R
        return a, b, c

    for dt, theta in steps:
        tau_next = tau + dt
        bc_lo_cur, bc_hi_cur = 0.0, (K2 - K1) * np.exp(-R * tau)
        bc_lo_nxt, bc_hi_nxt = 0.0, (K2 - K1) * np.exp(-R * tau_next)
        v_old = v[1:-1].copy()

        for pi_it in range(max_pi):
            total_pi_iters += 1
            a, b, c = build_coeffs(sig2)
            # Implicit matrix A = I - theta * dt * L
            ab = np.zeros((3, n_int))
            ab[0, 1:] = -theta * dt * c[:-1]   # upper diagonal
            ab[1, :] = 1.0 - theta * dt * b    # main diagonal
            ab[2, :-1] = -theta * dt * a[1:]   # lower diagonal

            # Explicit RHS: (I + (1 - theta) * dt * L) v_old + boundary contributions
            rhs = v_old.copy()
            if theta < 1.0:
                wt = (1.0 - theta) * dt
                Lv = b * v_old
                Lv[1:] += a[1:] * v_old[:-1]
                Lv[:-1] += c[:-1] * v_old[1:]
                Lv[0] += a[0] * bc_lo_cur
                Lv[-1] += c[-1] * bc_hi_cur
                rhs = v_old + wt * Lv
            rhs[0] += theta * dt * a[0] * bc_lo_nxt
            rhs[-1] += theta * dt * c[-1] * bc_hi_nxt

            v_new_int = solve_banded((1, 1), ab, rhs)
            v_cand = np.empty_like(v)
            v_cand[0] = bc_lo_nxt
            v_cand[-1] = bc_hi_nxt
            v_cand[1:-1] = v_new_int

            gamma = (v_cand[2:] - 2.0 * v_cand[1:-1] + v_cand[:-2]) / (h * h) - (v_cand[2:] - v_cand[:-2]) / (2.0 * h)
            sig2_new = np.where(np.abs(gamma) > 1e-12, np.where(gamma >= 0.0, sig_hi ** 2, sig_lo ** 2), sig2)
            diff_v = np.max(np.abs(v_cand - v))
            v = v_cand
            if np.array_equal(sig2_new, sig2) or diff_v < 1e-12:
                break
            sig2 = sig2_new
        tau = tau_next

    return {
        "x": x, "S": S, "v": v, "h": h, "Nx": Nx, "Nt": Nt,
        "avg_pi_iters": total_pi_iters / len(steps),
    }


def interp_1d_fd(fd, S_query):
    xq = np.log(np.asarray(S_query, dtype=np.float64) / K0)
    return np.interp(xq, fd["x"], fd["v"])


# ----------------------------------------------------------------------------- 1D PINN & Supersolution
class BSBNet1D(eqx.Module):
    mlp: eqx.nn.MLP
    tau0: float = eqx.field(static=True)
    r_env: float = eqx.field(static=True)
    free_terminal: bool = eqx.field(static=True)

    def __init__(self, key, width=48, depth=3, tau0=0.0, r_env=1.5, free_terminal=False):
        self.mlp = eqx.nn.MLP(4, 1, width, depth, activation=jax.nn.silu, key=key, dtype=jnp.float64)
        self.tau0 = float(tau0)
        self.r_env = float(r_env)
        self.free_terminal = bool(free_terminal)

    def __call__(self, tau, x):
        # tau, x scalars (float64)
        base = v_base_1d(tau, x, tau0=self.tau0)
        env = jnp.exp(-0.5 * (x / self.r_env) ** 2)
        feats = jnp.stack([tau / T, jnp.sqrt(jnp.maximum(tau, 0.0) / T + 1e-6), x, x * x])
        corr = 5.0 * env * self.mlp(feats)[0]
        if self.free_terminal:
            return base + corr
        return base + (tau / T) * corr


def bsb_residual_1d(net, tau, x):
    """Exact BSB operator N v = -v_tau + r v_x + 0.5 sup_{sig} sig^2 (v_xx - v_x) - r v."""
    v = net(tau, x)
    v_tau = jax.grad(lambda tt: net(tt, x))(tau)
    v_x = jax.grad(lambda xx: net(tau, xx))(x)
    v_xx = jax.grad(lambda xx: jax.grad(lambda z: net(tau, z))(xx))(x)
    gam = v_xx - v_x
    sup_term = 0.5 * (SIG_HI ** 2 * jnp.maximum(gam, 0.0) - SIG_LO ** 2 * jnp.maximum(-gam, 0.0))
    return -v_tau + R * v_x + sup_term - R * v


def train_1d_primal_pinn(seed=0, steps=2200, batch=256):
    key = jax.random.PRNGKey(seed)
    key, sk = jax.random.split(key)
    net = BSBNet1D(sk, width=36, depth=3, tau0=0.0, r_env=1.6, free_terminal=False)
    sched = optax.warmup_cosine_decay_schedule(2e-4, 4e-3, 100, steps, 1e-5)
    opt = optax.adam(sched)
    st = opt.init(eqx.filter(net, eqx.is_array))

    def loss_fn(net, taus, xs):
        res = jax.vmap(lambda t, x: bsb_residual_1d(net, t, x))(taus, xs)
        return jnp.mean(res ** 2)

    @eqx.filter_jit
    def step(net, st, key):
        k1, k2, k3 = jax.random.split(key, 3)
        u = jax.random.uniform(k1, (batch,), dtype=jnp.float64)
        taus = 1e-4 + (T - 1e-4) * (u ** 1.4)
        half = batch // 2
        xs_mid = 0.35 * jax.random.normal(k2, (half,), dtype=jnp.float64)
        xs_wide = jax.random.uniform(k3, (batch - half,), minval=-1.4, maxval=1.4, dtype=jnp.float64)
        xs = jnp.concatenate([xs_mid, xs_wide])
        l, gr = eqx.filter_value_and_grad(loss_fn)(net, taus, xs)
        up, st = opt.update(gr, st, eqx.filter(net, eqx.is_array))
        return eqx.apply_updates(net, up), st, l

    t0 = time.time()
    losses = []
    for it in range(steps):
        key, sk = jax.random.split(key)
        net, st, l = step(net, st, sk)
        if it % 400 == 0 or it == steps - 1:
            losses.append(float(l))
    return net, time.time() - t0, losses


def train_1d_supersol_pinn(init_net, seed=1, steps=1800, batch=256):
    """Warm-start smooth exact-terminal BSB supersolution from primal PINN.
    Because V_asym(0, x) === g_1D(S) identically, Delta_T === 0 EXACTLY!
    Balanced asymmetric loss eliminates positive residuals (N w)^+ while keeping w(T, x) ultra-tight."""
    key = jax.random.PRNGKey(seed)
    net = init_net
    sched = optax.warmup_cosine_decay_schedule(1e-4, 1.5e-3, 60, steps, 1e-5)
    opt = optax.adam(sched)
    st = opt.init(eqx.filter(net, eqx.is_array))

    xs_tight = jnp.log(jnp.array([80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0], dtype=jnp.float64) / K0)

    def loss_fn(net, taus, xs):
        res = jax.vmap(lambda t, x: bsb_residual_1d(net, t, x))(taus, xs)
        pos_r = jnp.maximum(res, 0.0)
        neg_r = jnp.maximum(-res, 0.0)
        pde_loss = 25.0 * jnp.mean(pos_r ** 2) + 4.0 * jnp.max(pos_r ** 2) + 1.0 * jnp.mean(neg_r ** 2)
        wT = jax.vmap(lambda x: net(jnp.float64(T), x))(xs_tight)
        tight_loss = 0.08 * jnp.mean(wT)
        return pde_loss + tight_loss

    @eqx.filter_jit
    def step(net, st, key):
        k1, k2, k3 = jax.random.split(key, 3)
        u = jax.random.uniform(k1, (batch,), dtype=jnp.float64)
        taus = 1e-4 + (T - 1e-4) * (u ** 1.5)
        half = batch // 2
        xs_mid = 0.35 * jax.random.normal(k2, (half,), dtype=jnp.float64)
        xs_wide = jax.random.uniform(k3, (batch - half,), minval=-1.4, maxval=1.4, dtype=jnp.float64)
        xs = jnp.concatenate([xs_mid, xs_wide])
        l, gr = eqx.filter_value_and_grad(loss_fn)(net, taus, xs)
        up, st = opt.update(gr, st, eqx.filter(net, eqx.is_array))
        return eqx.apply_updates(net, up), st, l

    t0 = time.time()
    losses = []
    for it in range(steps):
        key, sk = jax.random.split(key)
        net, st, l = step(net, st, sk)
        if it % 400 == 0 or it == steps - 1:
            losses.append(float(l))
    return net, time.time() - t0, losses


def eval_1d_lower_bound(net, S0_list, n_paths=40000, n_steps=100, chunk=10000, seed=101):
    """Exact non-nested lower bound via piecewise-constant admissible sigma_theta + Ito CV."""
    @eqx.filter_jit
    def delta_gamma_batch(tau, xs):
        def dg(x):
            vx = jax.grad(lambda z: net(tau, z))(x)
            vxx = jax.grad(lambda z: jax.grad(lambda w: net(tau, w))(z))(x)
            return vx, vxx - vx
        return jax.vmap(dg)(xs)

    dt = T / n_steps
    sqrt_dt = np.sqrt(dt)
    results = {}
    t0 = time.time()
    for idx_s, S0 in enumerate(S0_list):
        rng = np.random.default_rng(seed + idx_s)
        acc_raw = WelfordAccumulator()
        acc_cv = WelfordAccumulator()
        acc_raw_path = WelfordAccumulator()
        acc_cv_path = WelfordAccumulator()
        done = 0
        while done < n_paths:
            n = min(chunk, n_paths - done)
            n -= n % 2
            half = n // 2
            x = np.full(n, np.log(S0 / K0), dtype=np.float64)
            M = np.zeros(n, dtype=np.float64)
            for m in range(n_steps):
                t_m = m * dt
                tau_m = T - t_m
                vx, gam = delta_gamma_batch(jnp.float64(tau_m), jnp.asarray(x, dtype=jnp.float64))
                vx = np.asarray(vx, dtype=np.float64)
                gam = np.asarray(gam, dtype=np.float64)
                sig = np.where(gam >= 0.0, SIG_HI, SIG_LO)
                Zh = rng.standard_normal(half)
                dW = sqrt_dt * np.concatenate([Zh, -Zh])
                # Exact GBM martingale increment (conditional mean === 0)
                M += np.exp(-R * t_m) * vx * np.expm1(sig * dW - 0.5 * sig * sig * dt)
                # Exact log-GBM transition on [t_m, t_{m+1}) under piecewise-constant sig
                x = x + (R - 0.5 * sig * sig) * dt + sig * dW
            pay = np.exp(-R * T) * payoff_1d_np(K0 * np.exp(x))
            cv = pay - M
            acc_raw.update(0.5 * (pay[:half] + pay[half:]))
            acc_cv.update(0.5 * (cv[:half] + cv[half:]))
            acc_raw_path.update(pay)
            acc_cv_path.update(cv)
            done += n
        vr = float((acc_raw_path.variance) / max(acc_cv_path.variance, 1e-16))
        results[str(int(S0))] = {
            "L_raw": acc_raw.summary(),
            "L_cv": acc_cv.summary(),
            "var_reduction_ratio": vr,
        }
    return results, time.time() - t0


def eval_1d_certified_upper(w_net, S0_list, n_x=1200, n_tau=80):
    """Exact certified Ito-comparison upper bound on a dense 1D spatial + graded time grid."""
    @eqx.filter_jit
    def res_batch(tau, xs):
        return jax.vmap(lambda x: bsb_residual_1d(w_net, tau, x))(xs)

    @eqx.filter_jit
    def val_batch(tau, xs):
        return jax.vmap(lambda x: w_net(tau, x))(xs)

    t0 = time.time()
    xs = jnp.linspace(-2.2, 2.2, n_x, dtype=jnp.float64)
    gs = payoff_1d_jnp(K0 * jnp.exp(xs))
    w0 = np.asarray(val_batch(jnp.float64(0.0), xs), dtype=np.float64)
    delta_T = float(np.max(np.maximum(np.asarray(gs, dtype=np.float64) - w0, 0.0)))

    # Graded time grid denser near tau = 0
    s_nodes = np.linspace(0.0, 1.0, n_tau + 1)
    tau_edges = T * (s_nodes ** 2.0)
    tau_mids = 0.5 * (tau_edges[:-1] + tau_edges[1:])
    dtau = np.diff(tau_edges)

    r_plus_max = np.zeros(n_tau)
    for j in range(n_tau):
        rr = np.asarray(res_batch(jnp.float64(tau_mids[j]), xs), dtype=np.float64)
        r_plus_max[j] = float(np.max(np.maximum(rr, 0.0)))

    # Discounted integral int_0^T e^{-r(T - tau)} R_+(tau) dtau
    int_res = float(np.sum(np.exp(-R * (T - tau_mids)) * r_plus_max * dtau))
    penalty = np.exp(-R * T) * delta_T + int_res

    xs_q = jnp.log(jnp.asarray(S0_list, dtype=jnp.float64) / K0)
    wT_q = np.asarray(val_batch(jnp.float64(T), xs_q), dtype=np.float64)

    out = {
        "delta_T": delta_T,
        "int_res_penalty": int_res,
        "total_penalty": float(penalty),
        "max_r_plus_over_tau": float(np.max(r_plus_max)),
        "seconds": time.time() - t0,
        "by_S0": {},
    }
    for S0, wt in zip(S0_list, wT_q):
        out["by_S0"][str(int(S0))] = {
            "w_T": float(wt),
            "U_cert": float(wt + penalty),
        }
    return out


def train_1d_cert_supersol(init_net, S0_list, seed=2, steps=1500, n_tau=32, n_xr=64, beta=40.0):
    """Certificate-objective training (new, H7 audit).  Directly minimises the quantity that is certified:
         J(theta) = mean_{S0} w(T, x0) + sum_j e^{-r(T - tau_j)} dtau_j * softmax_x (N w)^+(tau_j, x)
    on a graded tau grid (jittered inside each cell) and a fixed+random x batch.  Terminal exactness
    w(0, .) = g (Delta_T = 0) is built into the architecture (free_terminal=False)."""
    key = jax.random.PRNGKey(seed)
    net = init_net
    sched = optax.warmup_cosine_decay_schedule(5e-5, 1e-3, min(80, steps // 4 + 1), steps + 1, 1e-5)
    opt = optax.adam(sched)
    st = opt.init(eqx.filter(net, eqx.is_array))
    s_nodes = jnp.linspace(0.0, 1.0, n_tau + 1)
    tau_edges = T * s_nodes ** 2
    dtau = jnp.diff(tau_edges)
    xs_fixed = jnp.linspace(-3.0, 3.0, 96)
    x0s = jnp.log(jnp.asarray(S0_list, dtype=jnp.float64) / K0)

    def loss_fn(net, taus, X):
        r = jax.vmap(lambda t, xr: jax.vmap(lambda x: bsb_residual_1d(net, t, x))(xr))(taus, X)
        rp = jnp.maximum(r, 0.0)
        sup_j = jax.nn.logsumexp(beta * rp, axis=1) / beta - jnp.log(X.shape[1]) / beta
        sup_j = jnp.maximum(sup_j, jnp.max(rp, axis=1))
        pen = jnp.sum(jnp.exp(-R * (T - taus)) * dtau * sup_j)
        wT = jnp.mean(jax.vmap(lambda x: net(jnp.float64(T), x))(x0s))
        return wT + pen + 1e-3 * jnp.mean(r ** 2), (wT, pen)

    @eqx.filter_jit
    def step(net, st, key):
        k1, k2, k3 = jax.random.split(key, 3)
        taus = tau_edges[:-1] + dtau * jax.random.uniform(k1, (n_tau,), dtype=jnp.float64)
        taus = jnp.maximum(taus, 1e-6)
        xr = jnp.concatenate([0.4 * jax.random.normal(k2, (n_tau, n_xr // 2), dtype=jnp.float64),
                              jax.random.uniform(k3, (n_tau, n_xr - n_xr // 2), minval=-3.0, maxval=3.0,
                                                 dtype=jnp.float64)], axis=1)
        X = jnp.concatenate([jnp.broadcast_to(xs_fixed, (n_tau, xs_fixed.shape[0])), xr], axis=1)
        (l, aux), gr = eqx.filter_value_and_grad(loss_fn, has_aux=True)(net, taus, X)
        up, st = opt.update(gr, st, eqx.filter(net, eqx.is_array))
        return eqx.apply_updates(net, up), st, l, aux

    t0 = time.time()
    hist = []
    for it in range(steps):
        key, sk = jax.random.split(key)
        net, st, l, (wT, pen) = step(net, st, sk)
        if it % 250 == 0 or it == steps - 1:
            hist.append([float(l), float(wT), float(pen)])
            print(f"  [1D cert-super] it={it:4d} J={float(l):.4f} mean w(T)={float(wT):.4f} pen={float(pen):.4f} "
                  f"t={time.time()-t0:.1f}s", flush=True)
    return net, time.time() - t0, hist


def certify_1d(w_net, S0_list, x_lo=-8.0, x_hi=8.0, n_x=8001, n_tau=200, grade=2.0, tau_min=1e-6,
               lip_safety=2.0):
    """A-posteriori verification of the Ito-comparison upper bound
         U(x0) = w(T, x0) + e^{-rT} Delta_T + int_0^T e^{-r(T-tau)} sup_x (N w)^+(tau, x) dtau
    (Delta_T = 0 by construction).  Three nested estimates of the penalty integral:
      'mid'   : sup over x-grid at the tau-cell midpoints only (what the original script did; sampled)
      'grid3' : max over x-grid at both cell end-points and the midpoint (sampled)
      'lip'   : 'grid3' + local empirical-Lipschitz cell corrections in x and tau (safety factor lip_safety),
                discount bounded by its cell maximum, + the [0, tau_min] sliver bounded by 2 tau_min sup R+.
    'lip' is rigorous modulo the empirical Lipschitz constants (no interval arithmetic) and the far-field
    decay beyond |x| > x_hi (reported as the residual sup on the outermost 5% of the grid)."""
    @eqx.filter_jit
    def res_batch(tau, xs):
        return jax.vmap(lambda x: bsb_residual_1d(w_net, tau, x))(xs)

    t0 = time.time()
    xs = jnp.linspace(x_lo, x_hi, n_x, dtype=jnp.float64)
    xs_np = np.asarray(xs)
    h = float(xs_np[1] - xs_np[0])
    s_nodes = np.linspace(0.0, 1.0, n_tau + 1)
    edges = T * s_nodes ** grade
    edges[0] = tau_min
    mids = 0.5 * (edges[:-1] + edges[1:])
    dt = np.diff(edges)
    outer = np.abs(xs_np) > (x_hi - 0.05 * (x_hi - x_lo))

    def level(tau):
        r = np.asarray(res_batch(jnp.float64(tau), xs), dtype=np.float64)
        rp = np.maximum(r, 0.0)
        slope = np.abs(np.diff(r)) / h
        Lloc = np.maximum(slope, np.concatenate([slope[1:], [0.0]]))
        Lloc = np.maximum(Lloc, np.concatenate([[0.0], slope[:-1]]))
        # sup of an L-Lipschitz R on [x_i, x_i+1] <= (R_i + R_i+1)/2 + L h/2  ->  sup R^+ <= max(0, .)
        cell = np.maximum(0.5 * (r[:-1] + r[1:]) + lip_safety * Lloc * h / 2.0, 0.0)
        cell = np.maximum(cell, np.maximum(rp[:-1], rp[1:]))
        return float(rp.max()), float(cell.max()), float(rp[outer].max()), float(r.min())

    lev_edges = [level(t) for t in edges]
    lev_mids = [level(t) for t in mids]
    sup_mid = np.array([lm[0] for lm in lev_mids])
    s_grid3 = np.array([max(lev_edges[j][0], lev_mids[j][0], lev_edges[j + 1][0]) for j in range(n_tau)])
    sa = np.array([lev_edges[j][1] for j in range(n_tau)])
    sm = np.array([lev_mids[j][1] for j in range(n_tau)])
    sb = np.array([lev_edges[j + 1][1] for j in range(n_tau)])
    s_lip = np.maximum(np.maximum(sa, sm), sb) + lip_safety * 0.5 * np.maximum(np.abs(sm - sa), np.abs(sb - sm))
    far = max(max(le[2] for le in lev_edges), max(lm[2] for lm in lev_mids))
    pen_mid = float(np.sum(np.exp(-R * (T - mids)) * sup_mid * dt))
    pen_grid3 = float(np.sum(np.exp(-R * (T - edges[1:])) * s_grid3 * dt))
    sliver = 2.0 * tau_min * lev_edges[0][1]
    pen_lip = float(np.sum(np.exp(-R * (T - edges[1:])) * s_lip * dt) + sliver)
    xq = jnp.log(jnp.asarray(S0_list, dtype=jnp.float64) / K0)
    wT = np.asarray(jax.vmap(lambda x: w_net(jnp.float64(T), x))(xq), dtype=np.float64)
    out = {
        "x_range": [x_lo, x_hi], "n_x": n_x, "h": h, "n_tau": n_tau, "tau_grade": grade, "tau_min": tau_min,
        "lip_safety": lip_safety, "delta_T": 0.0,
        "pen_mid": pen_mid, "pen_grid3": pen_grid3, "pen_lip": pen_lip,
        "max_R_plus": float(max(s_grid3.max(), 0.0)), "far_field_sup_R_plus": far,
        "min_R": float(min(min(le[3] for le in lev_edges), min(lm[3] for lm in lev_mids))),
        "tau_mids": mids.tolist(), "sup_R_plus_mid_curve": sup_mid.tolist(), "sup_R_plus_lip_curve": s_lip.tolist(),
        "seconds": time.time() - t0, "by_S0": {},
    }
    for S0, w in zip(S0_list, wT):
        out["by_S0"][str(int(S0))] = {"w_T": float(w), "U_mid": float(w + pen_mid), "U_grid3": float(w + pen_grid3),
                                      "U_lip": float(w + pen_lip)}
    return out


def stage_1d():
    print("=== Part B.1: 1D BSB Crank-Nicolson FD vs Sloppy-PINN Exact Bounds ===", flush=True)
    c_all, w_all = time.process_time(), time.time()
    # 1. Exact FD + grid refinement
    fd_coarse = solve_1d_bsb_fd(Nx=250, Nt=200)
    fd_med = solve_1d_bsb_fd(Nx=500, Nt=400)
    c0, w0 = time.process_time(), time.time()
    fd_fine = solve_1d_bsb_fd(Nx=1000, Nt=800)
    t_fd_fine = (time.process_time() - c0, time.time() - w0)

    S0_list = [80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0]
    v_c = interp_1d_fd(fd_coarse, S0_list)
    v_m = interp_1d_fd(fd_med, S0_list)
    v_f = interp_1d_fd(fd_fine, S0_list)
    max_diff_mf = float(np.max(np.abs(v_m - v_f)))
    print(f"[1D FD] S0=100: coarse={v_c[3]:.6f}, med={v_m[3]:.6f}, fine={v_f[3]:.6f}, "
          f"max|med-fine|={max_diff_mf:.2e}, avg PI iters={fd_fine['avg_pi_iters']:.2f}", flush=True)

    # Static constant-vol Black-Scholes prices (each is an admissible-control value => a LOWER bound)
    sig_grid = np.linspace(SIG_LO, SIG_HI, 61)
    static_by_S0 = {}
    for S0 in S0_list:
        vals = [float(bs_price(S0, K1, T, R, sg, "call") - bs_price(S0, K2, T, R, sg, "call")) for sg in sig_grid]
        static_by_S0[str(int(S0))] = {
            "sig_lo": vals[0],
            "sig_mid": float(bs_price(S0, K1, T, R, SIG_MID, "call") - bs_price(S0, K2, T, R, SIG_MID, "call")),
            "sig_hi": vals[-1],
            "min_const_vol": float(np.min(vals)),
            "max_const_vol": float(np.max(vals)),
            "argmax_sigma": float(sig_grid[int(np.argmax(vals))]),
            # analytic sublinear-decomposition supersolution (convex leg at sig_hi, concave leg at sig_lo):
            "U_analytic_base": float(bs_price(S0, K1, T, R, SIG_HI, "call") - bs_price(S0, K2, T, R, SIG_LO, "call")),
        }

    # 2. Train 1D primal PINN + lower bound
    c0 = time.process_time()
    net_primal, t_primal, loss_p = train_1d_primal_pinn(seed=0, steps=2200, batch=256)
    c_primal = time.process_time() - c0
    print(f"[1D Primal PINN] trained in {t_primal:.1f}s, loss {loss_p[0]:.3e} -> {loss_p[-1]:.3e}", flush=True)
    c0 = time.process_time()
    lower_res, t_low = eval_1d_lower_bound(net_primal, S0_list, n_paths=20000, n_steps=80)
    c_low = time.process_time() - c0
    print(f"[1D Lower MC] evaluated in {t_low:.1f}s", flush=True)

    # 3. Supersolution candidates.  (a) original asymmetric-loss supersolution (warm start from primal)
    c0 = time.process_time()
    net_super, t_super, loss_s = train_1d_supersol_pinn(net_primal, seed=1, steps=1800, batch=256)
    c_super = time.process_time() - c0
    print(f"[1D Super PINN] trained in {t_super:.1f}s, loss {loss_s[0]:.3e} -> {loss_s[-1]:.3e}", flush=True)
    upper_res = eval_1d_certified_upper(net_super, S0_list, n_x=1000, n_tau=80)  # original (mid-sampled) check
    print(f"[1D Upper (orig. check)] delta_T={upper_res['delta_T']:.4f}, int_res={upper_res['int_res_penalty']:.4f}",
          flush=True)
    # (b) NEW: certificate-objective supersolution (warm start from primal)
    c0 = time.process_time()
    net_cert, t_cert, hist_cert = train_1d_cert_supersol(net_primal, S0_list, seed=2, steps=1500)
    c_cert = time.process_time() - c0
    print(f"[1D Cert-Super PINN] trained in {t_cert:.1f}s", flush=True)

    cands = {"primal": net_primal, "super_orig": net_super, "cert_super": net_cert}
    certs = {}
    for nm, nt in cands.items():
        c0 = time.process_time()
        certs[nm] = certify_1d(nt, S0_list)
        certs[nm]["cpu_seconds"] = time.process_time() - c0
        cc = certs[nm]
        print(f"[1D certify {nm:10s}] pen mid={cc['pen_mid']:.4f} grid3={cc['pen_grid3']:.4f} lip={cc['pen_lip']:.4f} "
              f"far={cc['far_field_sup_R_plus']:.2e} w(T,100)={cc['by_S0']['100']['w_T']:.4f} "
              f"U_lip(100)={cc['by_S0']['100']['U_lip']:.4f} ({cc['seconds']:.1f}s)", flush=True)
    # refinement check of the best candidate's certificate (2x grids)
    best_nm = min(certs, key=lambda k: certs[k]["by_S0"]["100"]["U_lip"])
    c0 = time.process_time()
    cert_ref = certify_1d(cands[best_nm], S0_list, n_x=16001, n_tau=400)
    print(f"[1D certify refine {best_nm}] pen_lip {certs[best_nm]['pen_lip']:.5f} -> {cert_ref['pen_lip']:.5f} "
          f"(pen_grid3 {certs[best_nm]['pen_grid3']:.5f} -> {cert_ref['pen_grid3']:.5f})", flush=True)
    cert_ref["cpu_seconds"] = time.process_time() - c0
    pen_best = max(certs[best_nm]["pen_lip"], cert_ref["pen_lip"])  # conservative: the larger of the two

    # Dense curve for plotting (S in [70, 130])
    S_curve = np.linspace(70.0, 130.0, 61)
    x_curve = jnp.log(jnp.asarray(S_curve, dtype=jnp.float64) / K0)
    u_pinn_curve = np.asarray(jax.vmap(lambda x: net_primal(jnp.float64(T), x))(x_curve), dtype=np.float64)
    w_best_curve = np.asarray(jax.vmap(lambda x: cands[best_nm](jnp.float64(T), x))(x_curve), dtype=np.float64)
    w_orig_curve = np.asarray(jax.vmap(lambda x: net_super(jnp.float64(T), x))(x_curve), dtype=np.float64)
    fd_curve = interp_1d_fd(fd_fine, S_curve)
    bs_lo_curve = bs_price(S_curve, K1, T, R, SIG_LO, "call") - bs_price(S_curve, K2, T, R, SIG_LO, "call")
    bs_hi_curve = bs_price(S_curve, K1, T, R, SIG_HI, "call") - bs_price(S_curve, K2, T, R, SIG_HI, "call")
    base_curve = bs_price(S_curve, K1, T, R, SIG_HI, "call") - bs_price(S_curve, K2, T, R, SIG_LO, "call")
    st_max_curve = np.max([bs_price(S_curve, K1, T, R, sg, "call") - bs_price(S_curve, K2, T, R, sg, "call")
                           for sg in sig_grid], axis=0)

    summary = {}
    all_valid = True
    for i, S0 in enumerate(S0_list):
        k = str(int(S0))
        vf = float(v_f[i])
        L = lower_res[k]["L_cv"]["mean"]
        Lse = lower_res[k]["L_cv"]["se"]
        U = float(certs[best_nm]["by_S0"][k]["w_T"] + pen_best)
        U_orig = upper_res["by_S0"][k]["U_cert"]
        st_max = static_by_S0[k]["max_const_vol"]
        u_p = float(net_primal(jnp.float64(T), jnp.float64(np.log(S0 / K0))))
        ok = (L - 3.0 * Lse <= vf + 1e-4) and (vf <= U + 1e-6)
        all_valid = all_valid and ok
        summary[k] = {
            "S0": S0, "V_FD_fine": vf, "V_FD_med": float(v_m[i]), "V_FD_coarse": float(v_c[i]), "u_pinn": u_p,
            "L_cv": L, "L_cv_se": Lse,
            "L_raw": lower_res[k]["L_raw"]["mean"], "L_raw_se": lower_res[k]["L_raw"]["se"],
            "var_reduction_ratio": lower_res[k]["var_reduction_ratio"],
            "U_cert": U, "U_cert_candidate": best_nm,
            "U_orig_super_midsampled": U_orig,
            "U_cands_lip": {nm: certs[nm]["by_S0"][k]["U_lip"] for nm in certs},
            "U_analytic_base": static_by_S0[k]["U_analytic_base"],
            "gap": U - L, "rel_gap_pct": 100.0 * (U - L) / max(vf, 1e-8),
            "U_excess_over_FD": U - vf, "L_shortfall_vs_FD": vf - L,
            "static": static_by_S0[k],
            "static_underprice_pct": 100.0 * (vf - st_max) / max(vf, 1e-8),
            "ordering_ok": ok,
        }
        print(f"  S0={S0:5.1f} | static[min,max]=[{static_by_S0[k]['min_const_vol']:7.4f},{st_max:7.4f}] | "
              f"L_cv={L:7.4f}+-{Lse:.4f} | FD={vf:7.4f} | U_cert={U:7.4f} (orig {U_orig:7.4f}, base "
              f"{static_by_S0[k]['U_analytic_base']:7.4f}) | gap={U-L:.4f} ({100*(U-L)/vf:.2f}%) | ok={ok}", flush=True)

    strip = lambda c: {kk: vv for kk, vv in c.items() if kk not in ("tau_mids",)}  # noqa: E731
    out = {
        "params": dict(K1=K1, K2=K2, r=R, T=T, sig_lo=SIG_LO, sig_hi=SIG_HI),
        "fd_refinement_max_diff": max_diff_mf,
        "fd_fine_seconds_cpu_wall": t_fd_fine,
        "train_primal_seconds": t_primal, "train_primal_cpu": c_primal,
        "eval_lower_seconds": t_low, "eval_lower_cpu": c_low,
        "train_super_seconds": t_super, "train_super_cpu": c_super,
        "train_cert_seconds": t_cert, "train_cert_cpu": c_cert, "cert_train_hist": hist_cert,
        "upper_cert_meta": {k: v for k, v in upper_res.items() if k != "by_S0"},
        "certificates": {nm: strip(c) for nm, c in certs.items()},
        "certificate_refined": strip(cert_ref),
        "best_candidate": best_nm, "pen_best_lip": pen_best,
        "all_ordering_valid": all_valid,
        "by_S0": summary,
        "curve": {
            "S": S_curve.tolist(), "V_FD": fd_curve.tolist(), "u_pinn": u_pinn_curve.tolist(),
            "U_cert": (w_best_curve + pen_best).tolist(),
            "U_orig_super": (w_orig_curve + upper_res["total_penalty"]).tolist(),
            "U_analytic_base": np.asarray(base_curve).tolist(),
            "BS_lo": np.asarray(bs_lo_curve).tolist(), "BS_hi": np.asarray(bs_hi_curve).tolist(),
            "static_max": np.asarray(st_max_curve).tolist(),
        },
        "total_seconds": time.time() - w_all, "total_cpu": time.process_time() - c_all,
        "peak_rss_mb": get_rss_mb(),
    }
    save_json(os.path.join(H7, "partial_B_1d.json"), out)
    print(f"[1D DONE] all_ordering_valid={all_valid}, rss={get_rss_mb():.0f}MB", flush=True)


# ----------------------------------------------------------------------------- 5D BSB PINN & Supersolution
class BSBNet5D(eqx.Module):
    """Exact S_5 permutation-invariant C^infty PINN for 5D BSB PDE."""
    mlp: eqx.nn.MLP
    tau0: float = eqx.field(static=True)
    r_env: float = eqx.field(static=True)
    free_terminal: bool = eqx.field(static=True)
    base_kind: str = eqx.field(static=True)

    def __init__(self, key, width=64, depth=3, tau0=0.0, r_env=2.2, free_terminal=False, base_kind="orig"):
        # 14 smooth permutation-invariant features
        self.mlp = eqx.nn.MLP(14, 1, width, depth, activation=jax.nn.silu, key=key, dtype=jnp.float64)
        self.tau0 = float(tau0)
        self.r_env = float(r_env)
        self.free_terminal = bool(free_terminal)
        self.base_kind = str(base_kind)

    def __call__(self, tau, x):
        # tau: scalar, x: (5,) float64
        base = v_base_5d_levy(tau, x) if self.base_kind == "levy" else v_base_5d(tau, x, tau0=self.tau0)
        S = K0 * jnp.exp(x)
        B = jnp.mean(S)
        lb = jnp.log(B / K0)
        xm = jnp.mean(x)
        xc = x - xm
        var_x = jnp.mean(xc ** 2)
        sd_x = jnp.sqrt(var_x + 1e-6)
        m3 = jnp.mean(xc ** 3)
        m4 = jnp.sqrt(jnp.mean(xc ** 4) + 1e-8)
        # Smooth single-name & basket moneyness features
        b90 = jnp.log(B / K1)
        b110 = jnp.log(B / K2)
        sp_single = jnp.mean(jax.nn.softplus(10.0 * x) / 10.0)
        sp_b100 = jax.nn.softplus(10.0 * lb) / 10.0
        disp_feat = sp_single - sp_b100
        lse_hi = jax.nn.logsumexp(6.0 * x) / 6.0 - xm
        lse_lo = jax.nn.logsumexp(-6.0 * x) / 6.0 + xm

        feats = jnp.stack([
            tau / T,
            jnp.sqrt(jnp.maximum(tau, 0.0) / T + 1e-6),
            lb,
            lb * lb,
            b90,
            b110,
            xm,
            var_x,
            sd_x,
            m3,
            m4,
            disp_feat,
            lse_hi,
            lse_lo,
        ])
        r2 = jnp.mean(x * x)
        env = jnp.exp(-0.5 * r2 / (self.r_env ** 2))
        corr = 15.0 * env * self.mlp(feats)[0]
        if self.free_terminal:
            return base + corr
        return base + (tau / T) * corr


def bsb_hamiltonian_5d(H):
    """Exact 0.5 * sup_{sig_lo^2 I <= Sigma <= sig_hi^2 I} Tr(Sigma H).
    Using exact identity:
      sig_hi^2 lam^+ - sig_lo^2 lam^- = 0.5*(sig_hi^2+sig_lo^2)*lam + 0.5*(sig_hi^2-sig_lo^2)*|lam|.
    """
    H_sym = 0.5 * (H + H.T)
    eigs = jnp.linalg.eigvalsh(H_sym)
    # Safe smooth-free exact supremum
    return 0.5 * jnp.sum(SIG_HI ** 2 * jnp.maximum(eigs, 0.0) - SIG_LO ** 2 * jnp.maximum(-eigs, 0.0))


def bsb_residual_5d(net, tau, x):
    v = net(tau, x)
    v_tau = jax.grad(lambda tt: net(tt, x))(tau)
    gx = jax.grad(lambda xx: net(tau, xx))(x)
    D2 = jax.hessian(lambda xx: net(tau, xx))(x)
    H = D2 - jnp.diag(gx)
    sup_term = bsb_hamiltonian_5d(H)
    return -v_tau + R * jnp.sum(gx) + sup_term - R * v


def sample_5d_points(key, batch):
    """Mixed distribution: realistic trajectories + dispersion/butterfly stress states."""
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    u = jax.random.uniform(k1, (batch,), dtype=jnp.float64)
    taus = 2e-3 + (T - 2e-3) * (u ** 1.5)
    # Combine correlated + independent + wide samples
    b1 = batch // 2
    b2 = batch // 4
    b3 = batch - b1 - b2
    # 1) Standard spread around ATM (varying vol scales)
    s1 = jax.random.uniform(k2, (b1, 1), minval=0.08, maxval=0.50, dtype=jnp.float64)
    x1 = s1 * jax.random.normal(k3, (b1, D5), dtype=jnp.float64)
    # 2) Common basket shift + orthogonal dispersion (hits butterfly + dispersion jointly!)
    b_shift = 0.35 * jax.random.normal(k4, (b2, 1), dtype=jnp.float64)
    orth = 0.40 * jax.random.normal(k5, (b2, D5), dtype=jnp.float64)
    orth = orth - jnp.mean(orth, axis=1, keepdims=True)
    x2 = b_shift + orth
    # 3) Wider domain exploration
    x3 = jax.random.uniform(k5, (b3, D5), minval=-1.2, maxval=1.2, dtype=jnp.float64)
    return taus, jnp.concatenate([x1, x2, x3], axis=0)


def train_5d_primal_pinn(seed=10, steps=900, batch=160, tau0=0.003):
    key = jax.random.PRNGKey(seed)
    key, sk = jax.random.split(key)
    net = BSBNet5D(sk, width=48, depth=3, tau0=tau0, r_env=2.2, free_terminal=True)
    sched = optax.warmup_cosine_decay_schedule(1e-4, 3e-3, 60, steps, 2e-5)
    opt = optax.adam(sched)
    st = opt.init(eqx.filter(net, eqx.is_array))

    def loss_fn(net, taus, xs, xs_t):
        res = jax.vmap(lambda t, x: bsb_residual_5d(net, t, x))(taus, xs)
        w0 = jax.vmap(lambda x: net(jnp.float64(0.0), x))(xs_t)
        g0 = jax.vmap(lambda x: payoff_5d_jnp(K0 * jnp.exp(x)))(xs_t)
        return jnp.mean(res ** 2) + 15.0 * jnp.mean((w0 - g0) ** 2)

    @eqx.filter_jit
    def step(net, st, key):
        k1, k2, k3 = jax.random.split(key, 3)
        taus, xs = sample_5d_points(k1, batch)
        _, xs_t = sample_5d_points(k2, batch)
        xs = xs + 1e-6 * jax.random.normal(k3, xs.shape, dtype=jnp.float64)
        l, gr = eqx.filter_value_and_grad(loss_fn)(net, taus, xs, xs_t)
        up, st = opt.update(gr, st, eqx.filter(net, eqx.is_array))
        return eqx.apply_updates(net, up), st, l

    t0 = time.time()
    losses = []
    for it in range(steps):
        key, sk = jax.random.split(key)
        net, st, l = step(net, st, sk)
        if it % 150 == 0 or it == steps - 1:
            losses.append(float(l))
            print(f"  [5D primal] it={it:4d} loss={float(l):.4e} u(0)={float(net(jnp.float64(T), jnp.zeros(D5))):.3f} "
                  f"t={time.time()-t0:.1f}s rss={get_rss_mb():.0f}MB", flush=True)
    return net, time.time() - t0, losses


def train_5d_supersol_pinn(init_net, seed=20, steps=900, batch=144):
    """Warm-start smooth 5D BSB supersolution w_theta^+(tau, x) from primal PINN with
    balanced asymmetric positive-residual & terminal-shortfall penalties."""
    key = jax.random.PRNGKey(seed)
    net = init_net
    sched = optax.warmup_cosine_decay_schedule(1e-4, 1.5e-3, 60, steps, 2e-5)
    opt = optax.adam(sched)
    st = opt.init(eqx.filter(net, eqx.is_array))

    def loss_fn(net, taus, xs, xs_t):
        res = jax.vmap(lambda t, x: bsb_residual_5d(net, t, x))(taus, xs)
        pos_r = jnp.maximum(res, 0.0)
        neg_r = jnp.maximum(-res, 0.0)
        pde_loss = 30.0 * jnp.mean(pos_r ** 2) + 4.0 * jnp.max(pos_r ** 2) + 1.0 * jnp.mean(neg_r ** 2)

        w0 = jax.vmap(lambda x: net(jnp.float64(0.0), x))(xs_t)
        g0 = jax.vmap(lambda x: payoff_5d_jnp(K0 * jnp.exp(x)))(xs_t)
        shortfall = jnp.maximum(g0 - w0, 0.0)
        excess = jnp.maximum(w0 - g0, 0.0)
        term_loss = 80.0 * jnp.mean(shortfall ** 2) + 10.0 * jnp.max(shortfall ** 2) + 2.0 * jnp.mean(excess ** 2)

        w_atm = net(jnp.float64(T), jnp.zeros(D5, dtype=jnp.float64))
        tight_loss = 0.05 * w_atm
        return pde_loss + term_loss + tight_loss

    @eqx.filter_jit
    def step(net, st, key):
        k1, k2, k3 = jax.random.split(key, 3)
        taus, xs = sample_5d_points(k1, batch)
        _, xs_t = sample_5d_points(k2, batch)
        xs = xs + 1e-6 * jax.random.normal(k3, xs.shape, dtype=jnp.float64)
        l, gr = eqx.filter_value_and_grad(loss_fn)(net, taus, xs, xs_t)
        up, st = opt.update(gr, st, eqx.filter(net, eqx.is_array))
        return eqx.apply_updates(net, up), st, l

    t0 = time.time()
    losses = []
    for it in range(steps):
        key, sk = jax.random.split(key)
        net, st, l = step(net, st, sk)
        if it % 150 == 0 or it == steps - 1:
            losses.append(float(l))
            print(f"  [5D super ] it={it:4d} loss={float(l):.4e} w(0)={float(net(jnp.float64(T), jnp.zeros(D5))):.3f} "
                  f"t={time.time()-t0:.1f}s rss={get_rss_mb():.0f}MB", flush=True)
    return net, time.time() - t0, losses


def stage_5d_train():
    print("=== Part B.2: Training 5D BSB Primal & Supersolution PINNs ===", flush=True)
    c0 = time.process_time()
    net_p, t_p, loss_p = train_5d_primal_pinn(seed=10, steps=900, batch=160, tau0=0.003)
    c_p = time.process_time() - c0
    eqx.tree_serialise_leaves(os.path.join(H7, "bsb_5d_primal.eqx"), net_p)
    gc.collect()
    jax.clear_caches()

    c0 = time.process_time()
    net_s, t_s, loss_s = train_5d_supersol_pinn(net_p, seed=20, steps=900, batch=144)
    c_s = time.process_time() - c0
    eqx.tree_serialise_leaves(os.path.join(H7, "bsb_5d_super.eqx"), net_s)
    save_json(os.path.join(H7, "partial_B_5d_train.json"), {
        "primal_seconds": t_p,
        "primal_cpu": c_p,
        "super_cpu": c_s,
        "primal_losses": loss_p,
        "primal_u0": float(net_p(jnp.float64(T), jnp.zeros(D5, dtype=jnp.float64))),
        "super_seconds": t_s,
        "super_losses": loss_s,
        "super_w0": float(net_s(jnp.float64(T), jnp.zeros(D5, dtype=jnp.float64))),
        "peak_rss_mb": get_rss_mb(),
    })
    print(f"[5D TRAIN DONE] primal={t_p:.1f}s super={t_s:.1f}s rss={get_rss_mb():.0f}MB", flush=True)


def eval_5d_static_cov(Sigma, n_paths=40000, chunk=10000, seed=300):
    """Exact MC for static constant covariance matrix Sigma (5x5)."""
    Lc = np.linalg.cholesky(Sigma)
    diag_var = np.diag(Sigma)
    rng = np.random.default_rng(seed)
    acc = WelfordAccumulator()
    done = 0
    while done < n_paths:
        n = min(chunk, n_paths - done)
        n -= n % 2
        half = n // 2
        Zh = rng.standard_normal((half, D5))
        Z = np.concatenate([Zh, -Zh], axis=0) @ Lc.T
        xT = (R - 0.5 * diag_var)[None, :] * T + np.sqrt(T) * Z
        pay = np.exp(-R * T) * payoff_5d_np(K0 * np.exp(xT))
        acc.update(0.5 * (pay[:half] + pay[half:]))
        done += n
    return acc.summary()


def eval_5d_lower_bound(net_p, n_paths=20000, n_steps=60, chunk=4000, seed=500):
    """Exact non-nested lower bound under piecewise-constant admissible feedback covariance
    Sigma_theta(t_n, x_n) in [sig_lo^2 I, sig_hi^2 I] + exact zero-mean Ito control variate."""
    @eqx.filter_jit
    def policy_batch(tau, X):
        def one(x):
            gx = jax.grad(lambda z: net_p(tau, z))(x)
            D2 = jax.hessian(lambda z: net_p(tau, z))(x)
            H = D2 - jnp.diag(gx)
            H_sym = 0.5 * (H + H.T)
            eigs, Q = jnp.linalg.eigh(H_sym)
            sig_e = jnp.where(eigs >= 0.0, SIG_HI, SIG_LO)
            # Symmetric square-root volatility matrix: sig_mat @ sig_mat.T == Sigma^*
            sig_mat = (Q * sig_e[None, :]) @ Q.T
            diag_var = jnp.sum(sig_mat * sig_mat, axis=1)
            return gx, sig_mat, diag_var, eigs
        return jax.vmap(one)(X)

    dt = T / n_steps
    sqrt_dt = np.sqrt(dt)
    rng = np.random.default_rng(seed)
    acc_raw = WelfordAccumulator()
    acc_cv = WelfordAccumulator()
    acc_raw_path = WelfordAccumulator()
    acc_cv_path = WelfordAccumulator()
    mixed_count = 0
    total_evals = 0
    eig_min_sum = 0.0
    eig_max_sum = 0.0
    rho_eff_sum = 0.0

    t0 = time.time()
    done = 0
    while done < n_paths:
        n = min(chunk, n_paths - done)
        n -= n % 2
        half = n // 2
        x = np.zeros((n, D5), dtype=np.float64)
        M = np.zeros(n, dtype=np.float64)
        for m in range(n_steps):
            t_m = m * dt
            tau_m = T - t_m
            gx, sig_mat, diag_var, eigs = policy_batch(jnp.float64(tau_m), jnp.asarray(x, dtype=jnp.float64))
            gx = np.asarray(gx, dtype=np.float64)
            sig_mat = np.asarray(sig_mat, dtype=np.float64)  # (n, 5, 5)
            diag_var = np.asarray(diag_var, dtype=np.float64)  # (n, 5)
            eigs = np.asarray(eigs, dtype=np.float64)  # (n, 5)

            mixed_count += int(np.sum((eigs[:, 0] < 0.0) & (eigs[:, -1] > 0.0)))
            total_evals += n
            eig_min_sum += float(np.sum(eigs[:, 0]))
            eig_max_sum += float(np.sum(eigs[:, -1]))
            # Off-diagonal effective correlation of Sigma = sig_mat @ sig_mat.T
            if m == 0 and done == 0:
                S0_cov = sig_mat[0] @ sig_mat[0].T
                diag_sd = np.sqrt(np.diag(S0_cov))
                C0 = S0_cov / np.outer(diag_sd, diag_sd)
                off_idx = ~np.eye(D5, dtype=bool)
                rho0_eff = float(np.mean(C0[off_idx]))
            # Average off-diagonal correlation on this batch
            cov_b = np.einsum("nij,nkj->nik", sig_mat, sig_mat)
            sd_b = np.sqrt(np.maximum(np.diagonal(cov_b, axis1=1, axis2=2), 1e-12))
            corr_b = cov_b / (sd_b[:, :, None] * sd_b[:, None, :])
            off_sum = (np.sum(corr_b, axis=(1, 2)) - D5) / (D5 * (D5 - 1))
            rho_eff_sum += float(np.sum(off_sum))

            Zh = rng.standard_normal((half, D5))
            dW = sqrt_dt * np.concatenate([Zh, -Zh], axis=0)  # (n, 5)
            dY = np.einsum("nij,nj->ni", sig_mat, dW)  # (n, 5), exact cov Sigma_n * dt
            # Exact GBM delta-hedge martingale increment (E[expm1(dY_i - 0.5*diag_var_i*dt)] === 0!)
            M += np.exp(-R * t_m) * np.sum(gx * np.expm1(dY - 0.5 * diag_var * dt), axis=1)
            x = x + (R - 0.5 * diag_var) * dt + dY

        pay = np.exp(-R * T) * payoff_5d_np(K0 * np.exp(x))
        cv = pay - M
        acc_raw.update(0.5 * (pay[:half] + pay[half:]))
        acc_cv.update(0.5 * (cv[:half] + cv[half:]))
        acc_raw_path.update(pay)
        acc_cv_path.update(cv)
        done += n
        del x, M, pay, cv
        gc.collect()

    vr = float(acc_raw_path.variance / max(acc_cv_path.variance, 1e-16))
    return {
        "L_raw": acc_raw.summary(),
        "L_cv": acc_cv.summary(),
        "var_reduction_ratio": vr,
        "mixed_sign_hessian_frac": mixed_count / max(total_evals, 1),
        "mean_eig_min": eig_min_sum / max(total_evals, 1),
        "mean_eig_max": eig_max_sum / max(total_evals, 1),
        "mean_rho_eff": rho_eff_sum / max(total_evals, 1),
        "t0_rho_eff": rho0_eff,
        "n_paths": done,
        "n_steps": n_steps,
        "seconds": time.time() - t0,
    }


def eval_5d_supersol_upper(w_net, n_tau=24, n_probe=2048, n_starts=24, n_ascent=35, seed=700):
    """Numerical supersolution verification in 5D via broad MC probe + multi-start Adam ascent
    on R_+(tau, x) = (N w_theta^+(tau, x))^+ and terminal shortfall (g - w_theta^+(0, x))^+."""
    @eqx.filter_jit
    def res_batch(tau, X):
        return jax.vmap(lambda x: bsb_residual_5d(w_net, tau, x))(X)

    @eqx.filter_jit
    def val_batch_0(X):
        return jax.vmap(lambda x: w_net(jnp.float64(0.0), x))(X)

    @eqx.filter_jit
    def ascent_step_res(tau, X, lr):
        def fn(x):
            return bsb_residual_5d(w_net, tau, x)
        vals, grads = jax.vmap(jax.value_and_grad(fn))(X)
        # Normalized signed/clipped gradient ascent inside compact active box [-2.2, 2.2]^5
        gnorm = jnp.sqrt(jnp.sum(grads ** 2, axis=1, keepdims=True) + 1e-12)
        X_new = jnp.clip(X + lr * grads / jnp.maximum(gnorm, 1.0), -2.2, 2.2)
        return X_new, vals

    @eqx.filter_jit
    def ascent_step_term(X, lr):
        def fn(x):
            return payoff_5d_jnp(K0 * jnp.exp(x)) - w_net(jnp.float64(0.0), x)
        vals, grads = jax.vmap(jax.value_and_grad(fn))(X)
        gnorm = jnp.sqrt(jnp.sum(grads ** 2, axis=1, keepdims=True) + 1e-12)
        X_new = jnp.clip(X + lr * grads / jnp.maximum(gnorm, 1.0), -2.2, 2.2)
        return X_new, vals

    t0 = time.time()
    rng = np.random.default_rng(seed)

    def make_probes(n):
        a = n // 2
        b = n // 4
        c = n - a - b
        x1 = rng.normal(0.0, 0.35, size=(a, D5))
        bs = rng.normal(0.0, 0.35, size=(b, 1))
        o = rng.normal(0.0, 0.45, size=(b, D5))
        o -= o.mean(axis=1, keepdims=True)
        x2 = bs + o
        x3 = rng.uniform(-1.8, 1.8, size=(c, D5))
        return np.concatenate([x1, x2, x3], axis=0)

    # 1) Terminal shortfall Delta_T = sup_x (g - w(0, x))^+
    X_probe = make_probes(n_probe * 2)
    sf = payoff_5d_np(K0 * np.exp(X_probe)) - np.asarray(val_batch_0(jnp.asarray(X_probe)), dtype=np.float64)
    top_idx = np.argsort(sf)[-n_starts:]
    X_top = jnp.asarray(X_probe[top_idx], dtype=jnp.float64)
    best_sf = float(np.max(np.maximum(sf, 0.0)))
    for it in range(n_ascent):
        lr = 0.05 * (0.94 ** it)
        X_top, vals = ascent_step_term(X_top, jnp.float64(lr))
        best_sf = max(best_sf, float(np.max(np.maximum(np.asarray(vals), 0.0))))
    delta_T = best_sf

    # 2) Graded time slices for R_+(tau)
    s_nodes = np.linspace(0.0, 1.0, n_tau + 1)
    tau_edges = T * (s_nodes ** 1.8)
    tau_mids = 0.5 * (tau_edges[:-1] + tau_edges[1:])
    dtau = np.diff(tau_edges)

    r_probe_max = np.zeros(n_tau)
    r_pgd_max = np.zeros(n_tau)
    r_mc_mean = np.zeros(n_tau)

    for j in range(n_tau):
        tm = jnp.float64(tau_mids[j])
        Xp = make_probes(n_probe)
        rr = np.asarray(res_batch(tm, jnp.asarray(Xp, dtype=jnp.float64)), dtype=np.float64)
        r_mc_mean[j] = float(np.mean(np.maximum(rr, 0.0)))
        r_probe_max[j] = float(np.max(np.maximum(rr, 0.0)))
        top_idx = np.argsort(rr)[-n_starts:]
        Xt = jnp.asarray(Xp[top_idx] + 1e-6 * rng.standard_normal((n_starts, D5)), dtype=jnp.float64)
        best_r = r_probe_max[j]
        for it in range(n_ascent):
            lr = 0.05 * (0.94 ** it)
            Xt, vals = ascent_step_res(tm, Xt, jnp.float64(lr))
            best_r = max(best_r, float(np.max(np.maximum(np.asarray(vals), 0.0))))
        r_pgd_max[j] = best_r

    w0_atm = float(w_net(jnp.float64(T), jnp.zeros(D5, dtype=jnp.float64)))
    int_res_pgd = float(np.sum(np.exp(-R * (T - tau_mids)) * r_pgd_max * dtau))
    int_res_probe = float(np.sum(np.exp(-R * (T - tau_mids)) * r_probe_max * dtau))
    int_res_mc = float(np.sum(np.exp(-R * (T - tau_mids)) * r_mc_mean * dtau))
    pen_pgd = np.exp(-R * T) * delta_T + int_res_pgd

    return {
        "w_T_atm": w0_atm,
        "delta_T": delta_T,
        "int_res_pgd": int_res_pgd,
        "int_res_probe": int_res_probe,
        "int_res_mc_mean": int_res_mc,
        "U_sup_pgd": float(w0_atm + pen_pgd),
        "U_sup_probe": float(w0_atm + np.exp(-R * T) * delta_T + int_res_probe),
        "max_r_pgd_over_tau": float(np.max(r_pgd_max)),
        "tau_mids": tau_mids.tolist(),
        "r_pgd_max_curve": r_pgd_max.tolist(),
        "seconds": time.time() - t0,
    }


def eval_5d_decomposition_upper(n_paths=200000, chunk=20000, seed=900):
    """RIGOROUS (statistical) sublinear-decomposition upper bound.  BSB pricing is sublinear, so with
       g = g_cvx + g_ccv,  g_cvx = 3(B-90)^+ + (B-110)^+ + 2 mean_i (S_i-100)^+  (convex in S),
                           g_ccv = -6 (B-100)^+                                    (concave in S),
       V[g] <= V[g_cvx] + V[g_ccv] = E_{sig_hi^2 I}[e^{-rT} g_cvx] + E_{sig_lo^2 I}[e^{-rT} g_ccv]
    (for convex/concave payoffs the constant extreme covariance solves the BSB PDE: the BS value stays
    convex/concave in S, so the sup of tr(Sigma diag(S) D^2u diag(S)) sits at sig_hi^2 I / sig_lo^2 I).
    Single-name calls are closed form; the basket legs use antithetic MC (Welford)."""
    rng = np.random.default_rng(seed)
    acc_hi = WelfordAccumulator()
    acc_lo = WelfordAccumulator()
    done = 0
    while done < n_paths:
        n = min(chunk, n_paths - done)
        half = n // 2
        Zh = rng.standard_normal((half, D5))
        Z = np.concatenate([Zh, -Zh], axis=0)
        for sg, acc, fn in ((SIG_HI, acc_hi, lambda B: 3.0 * np.maximum(B - K1, 0.0) + np.maximum(B - K2, 0.0)),
                            (SIG_LO, acc_lo, lambda B: -6.0 * np.maximum(B - K0, 0.0))):
            ST = K0 * np.exp((R - 0.5 * sg ** 2) * T + sg * np.sqrt(T) * Z)
            pay = np.exp(-R * T) * fn(ST.mean(axis=1))
            acc.update(0.5 * (pay[:half] + pay[half:]))
        done += n
    single = 2.0 * float(bs_price(K0, K0, T, R, SIG_HI, "call"))
    U = float(acc_hi.mean + acc_lo.mean + single)
    se = float(np.sqrt(acc_hi.se ** 2 + acc_lo.se ** 2))
    return {"U_decomp": U, "U_decomp_se": se, "basket_cvx_hi": acc_hi.summary(), "basket_ccv_lo": acc_lo.summary(),
            "single_names_hi_closed_form": single}


def stage_5d_eval():
    print("=== Part B.2: Evaluating 5D Static Baselines, Lower Bound & Supersolution Upper Bound ===", flush=True)
    skel_p = BSBNet5D(jax.random.PRNGKey(0), width=48, depth=3, tau0=0.003, r_env=2.2, free_terminal=True)
    net_p = eqx.tree_deserialise_leaves(os.path.join(H7, "bsb_5d_primal.eqx"), skel_p)
    skel_s = BSBNet5D(jax.random.PRNGKey(0), width=48, depth=3, tau0=0.003, r_env=2.2, free_terminal=True)
    net_s = eqx.tree_deserialise_leaves(os.path.join(H7, "bsb_5d_super.eqx"), skel_s)
    train_meta = load_json(os.path.join(H7, "partial_B_5d_train.json"))

    # 1. Static constant-covariance prices: every constant Sigma in [sig_lo^2 I, sig_hi^2 I] is an admissible
    #    control, so each static price is a LOWER bound of V*; [min, max] over static Sigma is the classical
    #    "static vol range".  Isotropic grid + the two extreme anisotropic (basket / dispersion) covariances.
    c0, w0 = time.process_time(), time.time()
    static_iso = {}
    for idx, sg in enumerate(np.linspace(SIG_LO, SIG_HI, 7)):
        s = eval_5d_static_cov((sg ** 2) * np.eye(D5), n_paths=40000, seed=300 + idx)
        static_iso[f"{sg:.3f}"] = s
        print(f"  [Static iso sigma={sg:.3f}] V = {s['mean']:.4f} +- {s['se']:.4f}", flush=True)
    P_par = np.ones((D5, D5)) / D5
    P_perp = np.eye(D5) - P_par
    Sigma_aniso_lo_par = (SIG_LO ** 2) * P_par + (SIG_HI ** 2) * P_perp
    Sigma_aniso_hi_par = (SIG_HI ** 2) * P_par + (SIG_LO ** 2) * P_perp
    s_aniso_lp = eval_5d_static_cov(Sigma_aniso_lo_par, n_paths=40000, seed=350)
    s_aniso_hp = eval_5d_static_cov(Sigma_aniso_hi_par, n_paths=40000, seed=351)
    t_static = (time.process_time() - c0, time.time() - w0)
    print(f"  [Static aniso lo_par/hi_perp] V = {s_aniso_lp['mean']:.4f} +- {s_aniso_lp['se']:.4f}", flush=True)
    print(f"  [Static aniso hi_par/lo_perp] V = {s_aniso_hp['mean']:.4f} +- {s_aniso_hp['se']:.4f}", flush=True)
    decomp = eval_5d_decomposition_upper()
    print(f"  [Rigorous sublinear-decomposition upper] U = {decomp['U_decomp']:.4f} +- {decomp['U_decomp_se']:.4f}",
          flush=True)

    # 2. Exact non-nested lower bound from the primal PINN policy
    c0 = time.process_time()
    lower_res = eval_5d_lower_bound(net_p, n_paths=20000, n_steps=60, chunk=4000, seed=500)
    lower_res["cpu_seconds"] = time.process_time() - c0
    print(f"  [5D Primal Lower] L_raw={lower_res['L_raw']['mean']:.4f}+-{lower_res['L_raw']['se']:.4f} "
          f"L_cv={lower_res['L_cv']['mean']:.4f}+-{lower_res['L_cv']['se']:.4f} "
          f"(VR={lower_res['var_reduction_ratio']:.1f}x, mixed_H={100*lower_res['mixed_sign_hessian_frac']:.1f}%, "
          f"rho_eff={lower_res['mean_rho_eff']:.3f}, {lower_res['seconds']:.1f}s)", flush=True)

    # 3. Supersolution upper bounds (sampled residual sup: probes + multi-start ascent), two candidates
    uppers = {}
    for nm, nt in (("super", net_s), ("primal", net_p)):
        c0 = time.process_time()
        uppers[nm] = eval_5d_supersol_upper(nt, n_tau=24, n_probe=2048, n_starts=24, n_ascent=35, seed=700)
        uppers[nm]["cpu_seconds"] = time.process_time() - c0
        u = uppers[nm]
        print(f"  [5D Upper {nm:6s}] w(T,0)={u['w_T_atm']:.4f}, delta_T={u['delta_T']:.4f}, "
              f"int_res_pgd={u['int_res_pgd']:.4f}, U_sup_pgd={u['U_sup_pgd']:.4f} ({u['seconds']:.1f}s)", flush=True)
    best_up = min(uppers, key=lambda k: uppers[k]["U_sup_pgd"])
    upper_res = uppers[best_up]

    L = lower_res["L_cv"]["mean"]
    U = upper_res["U_sup_pgd"]
    iso_vals = [v["mean"] for v in static_iso.values()]
    best_iso = max(iso_vals)
    best_static_all = max(best_iso, s_aniso_lp["mean"], s_aniso_hp["mean"])
    min_static_all = min(min(iso_vals), s_aniso_lp["mean"], s_aniso_hp["mean"])
    pinn_cpu = train_meta.get("primal_cpu", 0.0) + train_meta.get("super_cpu", 0.0) \
        + lower_res["cpu_seconds"] + sum(u["cpu_seconds"] for u in uppers.values())
    out = {
        "params": dict(d=D5, K0=K0, K1=K1, K2=K2, r=R, T=T, sig_lo=SIG_LO, sig_hi=SIG_HI),
        "train": train_meta,
        "static_iso": static_iso,
        "static_aniso_lo_par_hi_perp": s_aniso_lp,
        "static_aniso_hi_par_lo_perp": s_aniso_hp,
        "static_seconds_cpu_wall": t_static,
        "decomposition_upper": decomp,
        "lower": lower_res,
        "upper": upper_res,
        "upper_candidates": uppers,
        "upper_best_candidate": best_up,
        "summary": {
            "L_cv": L,
            "L_cv_se": lower_res["L_cv"]["se"],
            "L_raw": lower_res["L_raw"]["mean"],
            "L_raw_se": lower_res["L_raw"]["se"],
            "ito_cv_vrf": lower_res["var_reduction_ratio"],
            "U_sup_pgd": U,
            "U_sup_probe": upper_res["U_sup_probe"],
            "U_decomp_rigorous": decomp["U_decomp"],
            "U_decomp_se": decomp["U_decomp_se"],
            "u_pinn_0": train_meta["primal_u0"],
            "w_super_0": upper_res["w_T_atm"],
            "gap": U - L,
            "rel_gap_pct": 100.0 * (U - L) / max(L, 1e-8),
            "gap_rigorous": decomp["U_decomp"] - L,
            "static_min": min_static_all,
            "static_max": best_static_all,
            "best_static_iso": best_iso,
            "best_static_aniso": best_static_all,
            "bsb_above_best_iso_pct": 100.0 * (L - best_iso) / max(best_iso, 1e-8),
            "bsb_above_best_aniso_pct": 100.0 * (L - best_static_all) / max(best_static_all, 1e-8),
            "pinn_total_cpu_seconds": pinn_cpu,
        },
        "peak_rss_mb": get_rss_mb(),
    }
    save_json(os.path.join(H7, "partial_B_5d.json"), out)
    print(f"[5D EVAL DONE] [L, U] = [{L:.4f}, {U:.4f}] (gap={U-L:.4f}, {100*(U-L)/L:.2f}%) rigorous U_decomp="
          f"{decomp['U_decomp']:.4f} | static [min,max]=[{min_static_all:.4f},{best_static_all:.4f}] "
          f"(L above static max by {100*(L-best_static_all)/best_static_all:.1f}%), rss={get_rss_mb():.0f}MB", flush=True)


def train_5d_cert_supersol(init_net=None, seed=30, steps=300, n_tau=12, n_x=48, beta=8.0, lam2=1.0, lr=3e-4):
    """5D certificate-objective supersolution (H7 audit fix).  Architecture is terminal-exact:
    w = base(tau, x; tau0=0) + (tau/T) * corr  =>  w(0, .) = g  (Delta_T = 0 up to float error), and
    J = w(T, 0) + sum_j e^{-r(T - tau_j)} dtau_j softmax_x (N w)^+(tau_j, x)  is minimised directly."""
    key = jax.random.PRNGKey(seed)
    net = BSBNet5D(jax.random.PRNGKey(0), width=48, depth=3, tau0=0.0, r_env=2.2, free_terminal=False,
                   base_kind="levy")
    # start from correction = 0 (w = Levy decomposition base, approx. the rigorous T7 bound); scale last layer
    net = eqx.tree_at(lambda n: n.mlp.layers[-1].weight, net, net.mlp.layers[-1].weight * 0.0)
    sched = optax.warmup_cosine_decay_schedule(1e-5, lr, min(50, steps // 4 + 1), steps + 1, 1e-6)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    st = opt.init(eqx.filter(net, eqx.is_array))
    tau_edges = T * jnp.linspace(0.0, 1.0, n_tau + 1) ** 1.8
    # fixed anchors (the evaluation point, the diagonal and pure dispersion states): the first version
    # without anchors diverged (w(T,0) -> -3000) through a residual spike the random batch never sampled
    one = jnp.ones(D5, dtype=jnp.float64) / jnp.sqrt(5.0)
    e1 = jnp.array([1.0, -1.0, 0.0, 0.0, 0.0], dtype=jnp.float64) / jnp.sqrt(2.0)
    anchors = jnp.concatenate([jnp.zeros((1, D5)), jnp.linspace(-0.6, 0.6, 7)[:, None] * one[None, :],
                               jnp.linspace(-0.5, 0.5, 6)[:, None] * e1[None, :]], axis=0)
    dtau = jnp.diff(tau_edges)

    def loss_fn(net, taus, X):
        r = jax.vmap(lambda t, xr: jax.vmap(lambda x: bsb_residual_5d(net, t, x))(xr))(taus, X)
        rp = jnp.maximum(r, 0.0)
        sup_j = jnp.maximum(jax.nn.logsumexp(beta * rp, axis=1) / beta - jnp.log(X.shape[1]) / beta,
                            jnp.max(rp, axis=1))
        pen = jnp.sum(jnp.exp(-R * (T - taus)) * dtau * sup_j)
        wT = net(jnp.float64(T), jnp.zeros(D5, dtype=jnp.float64))
        return wT + pen + lam2 * jnp.mean(rp ** 2) + 1e-3 * jnp.mean(r ** 2), (wT, pen)

    @eqx.filter_jit
    def step(net, st, key):
        k1, k2 = jax.random.split(key)
        taus = tau_edges[:-1] + dtau * jax.random.uniform(k1, (n_tau,), dtype=jnp.float64)
        taus = jnp.maximum(taus, 2e-3)
        _, X = sample_5d_points(k2, n_tau * n_x)
        X = jnp.concatenate([X.reshape(n_tau, n_x, D5), jnp.broadcast_to(anchors, (n_tau,) + anchors.shape)], axis=1)
        (l, aux), gr = eqx.filter_value_and_grad(loss_fn, has_aux=True)(net, taus, X)
        up, st = opt.update(gr, st, eqx.filter(net, eqx.is_array))
        return eqx.apply_updates(net, up), st, l, aux

    t0 = time.time()
    hist = []
    for it in range(steps):
        key, sk = jax.random.split(key)
        net, st, l, (wT, pen) = step(net, st, sk)
        if it % 50 == 0 or it == steps - 1:
            hist.append([float(l), float(wT), float(pen)])
            print(f"  [5D cert-super] it={it:4d} J={float(l):.4f} w(T,0)={float(wT):.4f} pen={float(pen):.4f} "
                  f"t={time.time()-t0:.1f}s rss={get_rss_mb():.0f}MB", flush=True)
    return net, time.time() - t0, hist


def stage_5d_cert():
    """Train the 5D certificate-objective supersolution and verify it with the same probe + multi-start
    ascent residual search as the other candidates; merges into partial_B_5d.json."""
    skel_p = BSBNet5D(jax.random.PRNGKey(0), width=48, depth=3, tau0=0.003, r_env=2.2, free_terminal=True)
    net_p = eqx.tree_deserialise_leaves(os.path.join(H7, "bsb_5d_primal.eqx"), skel_p)
    c0 = time.process_time()
    net_c, t_c, hist = train_5d_cert_supersol(net_p)
    c_c = time.process_time() - c0
    eqx.tree_serialise_leaves(os.path.join(H7, "bsb_5d_cert.eqx"), net_c)
    c0 = time.process_time()
    up = eval_5d_supersol_upper(net_c, n_tau=24, n_probe=2048, n_starts=24, n_ascent=35, seed=700)
    up["cpu_seconds"] = time.process_time() - c0
    print(f"  [5D Upper cert ] w(T,0)={up['w_T_atm']:.4f}, delta_T={up['delta_T']:.4f}, int_res_pgd={up['int_res_pgd']:.4f}, "
          f"U_sup_pgd={up['U_sup_pgd']:.4f} (probe-only {up['U_sup_probe']:.4f}) ({up['seconds']:.1f}s)", flush=True)
    res = load_json(os.path.join(H7, "partial_B_5d.json"))
    res["upper_candidates"]["cert_super"] = up
    res["cert_train"] = {"seconds": t_c, "cpu": c_c, "hist": hist}
    best = min(res["upper_candidates"], key=lambda k: res["upper_candidates"][k]["U_sup_pgd"])
    res["upper_best_candidate"] = best
    res["upper"] = res["upper_candidates"][best]
    sm = res["summary"]
    U = res["upper"]["U_sup_pgd"]
    sm["U_sup_pgd"] = U
    sm["U_sup_probe"] = res["upper"]["U_sup_probe"]
    sm["w_super_0"] = res["upper"]["w_T_atm"]
    sm["gap"] = U - sm["L_cv"]
    sm["rel_gap_pct"] = 100.0 * (U - sm["L_cv"]) / max(sm["L_cv"], 1e-8)
    sm["pinn_total_cpu_seconds"] = sm.get("pinn_total_cpu_seconds", 0.0) + c_c + up["cpu_seconds"]
    save_json(os.path.join(H7, "partial_B_5d.json"), res)
    print(f"[5D CERT DONE] best upper candidate={best}: [L, U] = [{sm['L_cv']:.4f}, {U:.4f}] "
          f"(rigorous decomposition U = {sm['U_decomp_rigorous']:.4f})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["1d", "5d_train", "5d_eval", "5d_cert"])
    a = ap.parse_args()
    if a.stage == "1d":
        stage_1d()
    elif a.stage == "5d_train":
        stage_5d_train()
    elif a.stage == "5d_eval":
        stage_5d_eval()
    elif a.stage == "5d_cert":
        stage_5d_cert()
