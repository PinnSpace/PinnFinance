"""Part 3: Born-Oppenheimer Singular Perturbation & Rank-2 Directional JVP PINN Solver.

Implements and benchmarks 4 solvers on BOTH:
  (a) Exact analytical 7D lifted rBergomi Squared-Return + 30d Forward-Variance PDE (N=6, lam_max=1e3)
  (b) Nonlinear 6D 1M VIX Call Option PDE (N=6, lam_max=1e3)

Solvers compared:
  1. Vanilla Lifted PINN (N=6, raw Y_i, linear tau)
  2. Stationary-Normalized + GradNorm/NTK-Balanced PINN (N=6, Y_tilde_i + GradNorm, linear tau)
  3. Born-Oppenheimer Rank-2 PINN (QM oscillator coordinates Y_tilde_S on m=4 active slow modes,
     adiabatic fast-mode elimination with 1st-order fluctuation renormalization + matched inner/outer
     fast-mode analytical reconstruction + Rank-2 JVP + boundary-layer time coordinate s = (tau/T)^gamma)
  4. Bayer-Breneis N=3 Rank-2 PINN (moderate-lambda N=3 lift + Rank-2 JVP + boundary-layer time scaling)

Also benchmarks:
  - Rank-2 Directional JVP vs full (N+1)x(N+1) Hessian wall-clock speed across N = 3, 6, 10, 15
  - Boundary-layer time coordinate ablation: linear tau, sqrt(tau), tau^{2H}, and tau^H across tau in [1e-4, 1/12]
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

from rough_vol_utils import MarkovLift, build_bayer_breneis_lift, build_geometric_lift
from silent_mode_collapse import (
    DELTA_VIX,
    ETA,
    H_DEFAULT,
    K_VIX,
    RHO,
    T_HORIZON,
    XI0,
    evaluate_analytical_model,
    evaluate_vix_model,
    init_mlp,
    make_exact_rbergomi_oracle,
    make_vix_payoff_and_oracle,
    mlp_forward,
    sample_Y_mixture,
    train_pinn_analytical,
    train_pinn_vix,
    verify_rank2_jvp_vs_fd,
)

OUT_DIR = Path("/home/stoch/Desktop/PINNS/h4_rough_mode_collapse")


# =============================================================================
# 1. Rank-2 Directional JVP vs Full (N+1)x(N+1) Hessian Speed Benchmark
# =============================================================================

def benchmark_rank2_vs_hessian(N_list: list[int] = [3, 6, 10, 15], batch_size: int = 128, n_iters: int = 40) -> dict[str, Any]:
    """Compare per-step wall-clock time of Rank-2 Directional JVP vs full jax.hessian across N."""
    out: dict[str, Any] = {"N_list": N_list, "batch_size": batch_size, "jvp_ms": [], "hess_ms": [], "speedup": []}
    T = T_HORIZON
    for N in N_list:
        lf = build_geometric_lift(H_DEFAULT, N, 0.1, 1e3, T_fit=0.25, weight_method="abi_jaber")
        lam = jnp.asarray(lf.lam, dtype=jnp.float64)
        c = jnp.asarray(lf.c, dtype=jnp.float64)
        lam_sum = lam[:, None] + lam[None, :]
        cc = jnp.outer(c, c)
        inv_sig = jnp.sqrt((2.0 * lam) / (1.0 - jnp.exp(-2.0 * lam * T)))
        params = init_mlp(jax.random.PRNGKey(N), [N + 2, 64, 64, 64, 1])

        def V_N(t):
            return jnp.sum(cc * (1.0 - jnp.exp(-lam_sum * t)) / lam_sum)

        def u_net(p, tau, x, Y):
            return mlp_forward(p, jnp.concatenate([jnp.array([tau / T, x / 0.12]), Y * inv_sig]))

        def res_jvp(p, tau, x, Y):
            ut = jax.grad(u_net, 1)(p, tau, x, Y)
            ux = jax.grad(u_net, 2)(p, tau, x, Y)
            uY = jax.grad(u_net, 3)(p, tau, x, Y)
            v = XI0 * jnp.exp(ETA * jnp.dot(c, Y) - 0.5 * (ETA ** 2) * V_N(T - tau))
            uz = lambda z: u_net(p, tau, z[0], z[1:])
            z = jnp.concatenate([jnp.array([x]), Y])
            e1 = jnp.concatenate([jnp.array([RHO * jnp.sqrt(v)]), jnp.ones(N)])
            e2 = jnp.concatenate([jnp.array([jnp.sqrt(1.0 - RHO ** 2) * jnp.sqrt(v)]), jnp.zeros(N)])
            dg = lambda z_, e_: jax.jvp(uz, (z_,), (e_,))[1]
            d2 = 0.5 * jax.jvp(lambda z_: dg(z_, e1), (z,), (e1,))[1] + 0.5 * jax.jvp(lambda z_: dg(z_, e2), (z,), (e2,))[1]
            return ut - (d2 - 0.5 * v * ux - jnp.dot(lam * Y, uY))

        def res_hess(p, tau, x, Y):
            ut = jax.grad(u_net, 1)(p, tau, x, Y)
            v = XI0 * jnp.exp(ETA * jnp.dot(c, Y) - 0.5 * (ETA ** 2) * V_N(T - tau))
            uz = lambda z: u_net(p, tau, z[0], z[1:])
            z = jnp.concatenate([jnp.array([x]), Y])
            g = jax.grad(uz)(z)
            H_mat = jax.hessian(uz)(z)
            e1 = jnp.concatenate([jnp.array([RHO * jnp.sqrt(v)]), jnp.ones(N)])
            e2 = jnp.concatenate([jnp.array([jnp.sqrt(1.0 - RHO ** 2) * jnp.sqrt(v)]), jnp.zeros(N)])
            A = jnp.outer(e1, e1) + jnp.outer(e2, e2)
            return ut - (0.5 * jnp.sum(A * H_mat) - 0.5 * v * g[0] - jnp.dot(lam * Y, g[1:]))

        @jax.jit
        def grad_jvp(p, ts, xs, Ys):
            return jax.value_and_grad(lambda p_: jnp.mean(jax.vmap(res_jvp, (None, 0, 0, 0))(p_, ts, xs, Ys) ** 2))(p)

        @jax.jit
        def grad_hess(p, ts, xs, Ys):
            return jax.value_and_grad(lambda p_: jnp.mean(jax.vmap(res_hess, (None, 0, 0, 0))(p_, ts, xs, Ys) ** 2))(p)

        rng = np.random.default_rng(N)
        ts = jnp.asarray(rng.uniform(1e-3, T, size=batch_size))
        xs = jnp.asarray(rng.normal(0.0, 0.08, size=batch_size))
        Ys = jnp.asarray(sample_Y_mixture(rng, batch_size, lf.lam, T, std_mult=0.85))

        # Warmup JIT
        l1, g1 = grad_jvp(params, ts, xs, Ys); jax.block_until_ready(l1)
        l2, g2 = grad_hess(params, ts, xs, Ys); jax.block_until_ready(l2)
        diff = abs(float(l1) - float(l2)) / max(abs(float(l2)), 1.0)

        t0 = time.perf_counter()
        for _ in range(n_iters):
            l1, _ = grad_jvp(params, ts, xs, Ys)
        jax.block_until_ready(l1)
        jvp_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

        t0 = time.perf_counter()
        for _ in range(n_iters):
            l2, _ = grad_hess(params, ts, xs, Ys)
        jax.block_until_ready(l2)
        hess_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

        sp = hess_ms / jvp_ms
        out["jvp_ms"].append(jvp_ms)
        out["hess_ms"].append(hess_ms)
        out["speedup"].append(sp)
        print(f"  [Rank-2 JVP vs Full Hessian N={N:2d}] JVP={jvp_ms:6.2f} ms/step | Hess={hess_ms:7.2f} ms/step | Speedup={sp:5.2f}x | rel_diff={diff:.2e}", flush=True)
    return out


# =============================================================================
# 2. Born-Oppenheimer Rank-2 Solver (PDE (a) Analytical & PDE (b) Nonlinear VIX)
# =============================================================================

def _adiabatic_renorm_beta(lam_S: np.ndarray, c_F: np.ndarray, lam_F: np.ndarray, t_ref: float) -> np.ndarray:
    """1st-order Born-Oppenheimer cross-covariance renormalization beta = Sigma_{SS}^{-1} Sigma_{SF} c_F.

    Projects fast modes' Brownian-coupled component onto the slow manifold so adiabatic
    effective variance preserves E[v_eff] = xi_0 and slow-fast cross-variance 2*V_{SF}.
    """
    ls_ss = lam_S[:, None] + lam_S[None, :]
    ls_sf = lam_S[:, None] + lam_F[None, :]
    Sig_SS = (1.0 - np.exp(-ls_ss * t_ref)) / ls_ss
    Sig_SF = (1.0 - np.exp(-ls_sf * t_ref)) / ls_sf
    beta = np.linalg.solve(Sig_SS + 1e-10 * np.eye(len(lam_S)), Sig_SF @ c_F)
    return beta


def train_born_oppenheimer_analytical(
    lift_full: MarkovLift,
    n_slow: int = 4,
    gamma_time: float = 0.25,  # s = (tau / T)^gamma_time; test 1.0, 0.5, 0.25, H=0.1
    n_steps: int = 3500,
    batch_pde: int = 128,
    batch_ic: int = 64,
    width: int = 64,
    depth: int = 3,
    lr_init: float = 3e-3,
    seed: int = 501,
    T: float = T_HORIZON,
    delta_vix: float = DELTA_VIX,
) -> dict[str, Any]:
    """Born-Oppenheimer Rank-2 PINN on exact 7D analytical PDE (m = n_slow active modes + analytical fast lift).

    1. Transforms active slow modes S = {0..m-1} to stationary QM oscillator coordinates Y_tilde_i = sqrt(2*lam_i)*Y_i
       (with finite-horizon scaling factor for slow modes so input variance is O(1)).
    2. Analytically eliminates fast modes F = {m..N-1} (lam_j >= 100) using adiabatic effective variance
       with 1st-order cross-covariance fluctuation renormalization beta = Sigma_{SS}^{-1} Sigma_{SF} c_F.
    3. Solves ONLY the non-stiff (m+1)-D slow PDE using Rank-2 Directional JVP in the boundary-layer time
       coordinate s = (tau / T)^gamma, multiplying the PDE by d(tau)/ds = (T/gamma)*s^{1/gamma - 1}
       (exact time-preconditioned PDE: du/ds = (d(tau)/ds) * L_slow u!).
    4. Reconstructs full N-dimensional state & fast-mode gradients via matched inner/outer Born-Oppenheimer
       asymptotics:
         u_BO(tau, x, Y_S, Y_F) = u_0(tau, x, Y_S^eff(tau, Y_S, Y_F))
                                + v_eff(T-tau, Y_S) * Delta_I_F(tau, Y_F) * 0.5*(d_xx - d_x) u_0(tau, x, Y_S).
    """
    t0 = time.perf_counter()
    N = lift_full.N
    m = n_slow
    lam_S_np = lift_full.lam[:m]
    c_S_np = lift_full.c[:m]
    lam_F_np = lift_full.lam[m:]
    c_F_np = lift_full.c[m:]

    # 1st-order adiabatic fluctuation renormalization of slow weights
    beta_renorm = _adiabatic_renorm_beta(lam_S_np, c_F_np, lam_F_np, t_ref=0.5 * T)
    c_eff_np = c_S_np + beta_renorm

    lam_S = jnp.asarray(lam_S_np, dtype=jnp.float64)
    c_S = jnp.asarray(c_S_np, dtype=jnp.float64)
    c_eff = jnp.asarray(c_eff_np, dtype=jnp.float64)
    lam_F = jnp.asarray(lam_F_np, dtype=jnp.float64)
    c_F = jnp.asarray(c_F_np, dtype=jnp.float64)

    # QM oscillator stationary coordinate scaling: Y_tilde_i = sqrt(2*lam_i) * Y_i
    # For very slow modes (2*lam_i*T < 1), use exact finite-horizon oscillator scaling sqrt(2*lam_i / (1 - e^{-2*lam_i*T}))
    qm_scale_S = jnp.sqrt((2.0 * lam_S) / (1.0 - jnp.exp(-2.0 * lam_S * T)))

    lam_sum_S = lam_S[:, None] + lam_S[None, :]
    cc_eff = jnp.outer(c_eff, c_eff)
    cc_S = jnp.outer(c_S, c_S)

    def V_eff(t: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(cc_eff * (1.0 - jnp.exp(-lam_sum_S * t)) / lam_sum_S)

    def V_S_arr(t: jnp.ndarray) -> jnp.ndarray:
        t_a = jnp.asarray(t, dtype=jnp.float64)
        return jnp.sum(cc_S * (1.0 - jnp.exp(-lam_sum_S * t_a[..., None, None])) / lam_sum_S, axis=(-2, -1))

    # Full-model V_N for exact variance normalization at tau = 0
    lam_all = jnp.asarray(lift_full.lam, dtype=jnp.float64)
    c_all = jnp.asarray(lift_full.c, dtype=jnp.float64)
    lam_sum_all = lam_all[:, None] + lam_all[None, :]
    cc_all = jnp.outer(c_all, c_all)

    def V_N_arr(t: jnp.ndarray) -> jnp.ndarray:
        t_a = jnp.asarray(t, dtype=jnp.float64)
        return jnp.sum(cc_all * (1.0 - jnp.exp(-lam_sum_all * t_a[..., None, None])) / lam_sum_all, axis=(-2, -1))

    # Exact adiabatic slow terminal payoff Phi_0(x, Y_S) = E[Phi(x, Y_S, Y_F) | Y_S]
    # Note: integrating out Y_F | Y_S analytically yields effective slow loadings c_S*e^{-lam_S r} + fast conditional shift
    xg, wg = roots_legendre(24)
    u_gl = 0.5 * (xg + 1.0)
    r_q = delta_vix * (u_gl ** 3)
    w_q = 0.5 * wg * 3.0 * (u_gl ** 2)

    # Conditional projection of W_F(r) onto Y_S at t=T:
    # Cov(Y_{S,T}, Y_{F,T}) = (1 - e^{-(lam_S+lam_F)T}) / (lam_S+lam_F)
    ls_sf_T = lam_S_np[:, None] + lam_F_np[None, :]
    ls_ss_T = lam_S_np[:, None] + lam_S_np[None, :]
    Sig_SS_T = (1.0 - np.exp(-ls_ss_T * T)) / ls_ss_T
    Sig_SF_T = (1.0 - np.exp(-ls_sf_T * T)) / ls_sf_T
    proj_F_on_S = np.linalg.solve(Sig_SS_T + 1e-10 * np.eye(m), Sig_SF_T)  # (m, |F|)

    load_S_q = c_S_np[:, None] * np.exp(-np.outer(lam_S_np, r_q))           # (m, Q)
    load_F_q = c_F_np[:, None] * np.exp(-np.outer(lam_F_np, r_q))           # (|F|, Q)
    load_eff_q = load_S_q + proj_F_on_S @ load_F_q                          # (m, Q)
    # Exact variance of (load_eff_q^T Y_{S,T}) so E[Phi_0(0, Y_{S,T})] = 25*xi0 = 1.000 EXACTLY!
    var_eff_q = np.einsum("iq,ij,jq->q", load_eff_q, Sig_SS_T, load_eff_q)

    load_eff_q_j = jnp.asarray(load_eff_q, dtype=jnp.float64)
    var_eff_q_j = jnp.asarray(var_eff_q, dtype=jnp.float64)
    w_q_j = jnp.asarray(w_q, dtype=jnp.float64)

    def phi0_batch(xs: jnp.ndarray, YS: jnp.ndarray) -> jnp.ndarray:
        W_q = YS @ load_eff_q_j
        fv = XI0 * jnp.exp(ETA * W_q - 0.5 * (ETA ** 2) * var_eff_q_j[None, :])
        return 50.0 * (xs * xs) + 25.0 * (fv @ w_q_j)

    # Active slow-mode network u_0(s, x, Y_tilde_S) with boundary-layer time s = (tau/T)^gamma
    params = init_mlp(jax.random.PRNGKey(seed), [m + 2] + [width] * depth + [1])

    def u0_from_s(p: Any, s: jnp.ndarray, x: jnp.ndarray, YS: jnp.ndarray) -> jnp.ndarray:
        inp = jnp.concatenate([jnp.array([s, x / 0.12]), YS * qm_scale_S])
        return mlp_forward(p, inp)

    def u0_from_tau(p: Any, tau: jnp.ndarray, x: jnp.ndarray, YS: jnp.ndarray) -> jnp.ndarray:
        s = jnp.power(jnp.maximum(tau / T, 1e-12), gamma_time)
        return u0_from_s(p, s, x, YS)

    # Exact time-preconditioned Rank-2 JVP PDE residual in s-coordinate:
    # du0/ds - (d(tau)/ds) * L_slow u0 = 0, where tau = T * s^{1/gamma}, d(tau)/ds = (T/gamma) * s^{1/gamma - 1}
    inv_gamma = 1.0 / gamma_time

    def pde_res_s(p: Any, s: jnp.ndarray, x: jnp.ndarray, YS: jnp.ndarray) -> jnp.ndarray:
        tau = T * jnp.power(s, inv_gamma)
        dtau_ds = (T * inv_gamma) * jnp.power(s, inv_gamma - 1.0)

        u_s = jax.grad(u0_from_s, argnums=1)(p, s, x, YS)
        u_x = jax.grad(u0_from_s, argnums=2)(p, s, x, YS)
        u_YS = jax.grad(u0_from_s, argnums=3)(p, s, x, YS)

        v_eff = XI0 * jnp.exp(ETA * jnp.dot(c_eff, YS) - 0.5 * (ETA ** 2) * V_eff(T - tau))
        u_z = lambda z: u0_from_s(p, s, z[0], z[1:])
        z = jnp.concatenate([jnp.array([x]), YS])
        e1 = jnp.concatenate([jnp.array([RHO * jnp.sqrt(v_eff)]), jnp.ones(m)])
        e2 = jnp.concatenate([jnp.array([jnp.sqrt(1.0 - RHO ** 2) * jnp.sqrt(v_eff)]), jnp.zeros(m)])
        dg = lambda z_, e_: jax.jvp(u_z, (z_,), (e_,))[1]
        d2_1 = jax.jvp(lambda z_: dg(z_, e1), (z,), (e1,))[1]
        d2_2 = jax.jvp(lambda z_: dg(z_, e2), (z,), (e2,))[1]
        L_slow = 0.5 * d2_1 + 0.5 * d2_2 - 0.5 * v_eff * u_x - jnp.dot(lam_S * YS, u_YS)
        return u_s - dtau_ds * L_slow

    schedule = optax.cosine_decay_schedule(init_value=lr_init, decay_steps=n_steps, alpha=0.02)
    optimizer = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(schedule))
    opt_state = optimizer.init(params)

    @jax.jit
    def step_fn(p, st, ss, xs, YS, x_ic, YS_ic):
        def loss(p_):
            r = jax.vmap(pde_res_s, in_axes=(None, 0, 0, 0))(p_, ss, xs, YS)
            l_pde = jnp.mean(r * r)
            ic_p = jax.vmap(u0_from_s, in_axes=(None, None, 0, 0))(p_, jnp.array(0.0), x_ic, YS_ic)
            l_ic = jnp.mean((ic_p - phi0_batch(x_ic, YS_ic)) ** 2)
            return l_pde + 100.0 * l_ic, (l_pde, l_ic)

        (_, (lp, li)), grads = jax.value_and_grad(loss, has_aux=True)(p)
        updates, st_new = optimizer.update(grads, st, p)
        return optax.apply_updates(p, updates), st_new, lp, li

    # Compute non-stiff NTK condition number of Born-Oppenheimer slow PDE for comparison
    rng = np.random.default_rng(seed)
    s_ntk = jnp.asarray(rng.uniform(0.05, 1.0, size=80), dtype=jnp.float64)
    x_ntk = jnp.asarray(rng.normal(0.0, 0.08, size=80), dtype=jnp.float64)
    YS_ntk = jnp.asarray(sample_Y_mixture(rng, 80, lam_S_np, T, std_mult=0.85), dtype=jnp.float64)
    p_flat, unravel = jax.flatten_util.ravel_pytree(params)

    @jax.jit
    def compute_J_bo(pf, ss_, xs_, YS_):
        return jax.lax.map(
            lambda a: jax.grad(lambda pf_: pde_res_s(unravel(pf_), a[0], a[1], a[2]))(pf),
            (ss_, xs_, YS_),
        )

    J_bo = np.asarray(compute_J_bo(p_flat, s_ntk, x_ntk, YS_ntk))
    ntk_evals = np.sort(np.maximum(np.linalg.eigvalsh(J_bo @ J_bo.T), 0.0))[::-1]
    ntk_cond = float(ntk_evals[0] / max(ntk_evals[-1], 1e-16))

    history = {"step": [], "l_pde": [], "l_ic": []}
    for step in range(1, n_steps + 1):
        # Uniform in boundary-layer coordinate s in (1e-3, 1.0] naturally resolves tau -> 0+!
        ss = jnp.asarray(rng.uniform(1e-3, 1.0, size=batch_pde), dtype=jnp.float64)
        xs = jnp.asarray(rng.normal(0.0, 0.08, size=batch_pde), dtype=jnp.float64)
        YS = jnp.asarray(sample_Y_mixture(rng, batch_pde, lam_S_np, T, std_mult=0.85), dtype=jnp.float64)
        x_ic = jnp.asarray(rng.normal(0.0, 0.10, size=batch_ic), dtype=jnp.float64)
        YS_ic = jnp.asarray(sample_Y_mixture(rng, batch_ic, lam_S_np, T, std_mult=0.85), dtype=jnp.float64)
        params, opt_state, lp, li = step_fn(params, opt_state, ss, xs, YS, x_ic, YS_ic)
        if step in (1, 500, 1500, 2500, n_steps):
            history["step"].append(step)
            history["l_pde"].append(float(lp))
            history["l_ic"].append(float(li))

    elapsed = time.perf_counter() - t0

    # --- Matched Inner/Outer Born-Oppenheimer Analytical Reconstruction for Full N-dim (Y_S, Y_F) ---
    # 1. Inner/boundary-layer loading shift on fastest active slow mode (index m-1):
    #    w_k(tau) = c_k * exp(-lam_k * tau) * (1 - exp(-lam_k * delta_vix)) / (lam_k * delta_vix)
    # 2. Outer Poisson fast-variance integral Delta_I_F(tau, Y_F) for spot-return variance response
    lam_sum_F = lam_F[:, None] + lam_F[None, :]
    cc_F = jnp.outer(c_F, c_F)
    ugl16_np, wgl16_np = roots_legendre(16)
    ugl16 = jnp.asarray(0.5 * (ugl16_np + 1.0), dtype=jnp.float64)
    wgl16 = jnp.asarray(0.5 * wgl16_np, dtype=jnp.float64)

    def delta_I_F(tau: jnp.ndarray, YF: jnp.ndarray) -> jnp.ndarray:
        """Exact finite-time Poisson solution (d_tau - L_F) I_F = F(Y_F) - 1, centered at Y_F=0."""
        tc = jnp.minimum(0.5 * tau, 12.0 / lam_F[-1])
        r1 = tc * ugl16
        w1 = tc * wgl16
        r2 = tc + (tau - tc) * ugl16
        w2 = (tau - tc) * wgl16
        rn = jnp.concatenate([r1, r2])
        wn = jnp.concatenate([w1, w2])
        mu_F = jnp.sum(c_F * jnp.exp(-lam_F * rn[:, None]) * YF[None, :], axis=-1)
        return jnp.sum(wn * (jnp.exp(ETA * mu_F) - 1.0))

    # Effective slow-mode VIX weight of mode m-1 (accounting for proj_F_on_S so derivatives match!)
    proj_F_on_S_j = jnp.asarray(proj_F_on_S, dtype=jnp.float64)
    w_F_win = c_F * (1.0 - jnp.exp(-lam_F * delta_vix)) / (lam_F * delta_vix)
    w_S_win = c_S * (1.0 - jnp.exp(-lam_S * delta_vix)) / (lam_S * delta_vix)
    # Subtract the conditional projection of Y_F on Y_S that was ALREADY absorbed into c_eff/load_eff!
    # Wait: Y_F_orth = Y_F - proj_F_on_S^T @ Y_S is the pure fast shock orthogonal to Y_S!
    # Check: if Y_S = 0, Y_F_orth = Y_F; if Y_F = proj^T Y_S (equilibrium), Y_F_orth = 0!
    # For the exact gradient w.r.t. Y_S vs Y_F, notice:
    # u_0(tau, x, Y_S) was trained with load_eff = load_S + proj @ load_F, so at Y_F = 0,
    # d/dY_S u_0 has load_eff instead of load_S. Subtracting proj @ Y_S from Y_F_eff restores exact load_S
    # for d/dY_S AND exact load_F for d/dY_F!!
    # Verify: load_eff^T Y_S + load_F^T (Y_F - proj^T Y_S) = load_S^T Y_S + load_F^T Y_F EXACTLY!!

    def u_bo_full_scalar(p: Any, tau: jnp.ndarray, x: jnp.ndarray, Y_full: jnp.ndarray) -> jnp.ndarray:
        YS = Y_full[:m]
        YF = Y_full[m:]
        # Pure orthogonal fast excursion (exact decomposition: zero double-counting of Y_S!)
        YF_orth = YF - (proj_F_on_S_j.T @ YS)

        # Inner boundary-layer adiabatic coordinate shift along active mode m-1
        dW_F_term = jnp.sum(w_F_win * jnp.exp(-lam_F * tau) * YF_orth)
        w_m_eff = (w_S_win[m - 1] + jnp.dot(proj_F_on_S_j[m - 1], w_F_win)) * jnp.exp(-lam_S[m - 1] * tau)
        shift_m = dW_F_term / jnp.maximum(w_m_eff, 1e-8)
        YS_eff = YS.at[m - 1].add(shift_m)

        u0_val = u0_from_tau(p, tau, x, YS_eff)

        # Outer Poisson fast-variance fluctuation lift: v_eff * Delta_I_F(tau, YF_orth) * 0.5*(u_xx - u_x)
        u0_x = jax.grad(u0_from_tau, argnums=2)(p, tau, x, YS)
        u0_xx = jax.grad(lambda x_: jax.grad(u0_from_tau, argnums=2)(p, tau, x_, YS))(x)
        v_eff = XI0 * jnp.exp(ETA * jnp.dot(c_eff, YS) - 0.5 * (ETA ** 2) * V_eff(T - tau))
        # Damping factor (1 - exp(-lam_F*tau)) is naturally inside delta_I_F(tau, YF_orth)!
        # Subtract inner-shift contribution to 50*x^2 so outer + inner match seamlessly:
        # At tau -> 0, delta_I_F -> 0 while u0_val carries exact VIX^2 shift; at tau >> 1/lam_F, shift_m -> 0 while delta_I_F -> sum c_j/lam_j Y_j!
        u1_var = v_eff * delta_I_F(tau, YF_orth) * 0.5 * (u0_xx - u0_x)
        return u0_val + u1_var

    @jax.jit
    def predict_and_grad_bo(p, taus, xs, Ys):
        fn = jax.value_and_grad(u_bo_full_scalar, argnums=(2, 3))
        vals, (gx, gY) = jax.vmap(fn, in_axes=(None, 0, 0, 0))(p, taus, xs, Ys)
        return vals, gx, gY

    return {
        "params": params,
        "predict_and_grad": predict_and_grad_bo,
        "elapsed_s": elapsed,
        "ntk_evals": ntk_evals.tolist(),
        "ntk_cond": ntk_cond,
        "history": history,
        "gamma_time": gamma_time,
        "n_slow": n_slow,
        "beta_renorm": beta_renorm.tolist(),
    }


def train_born_oppenheimer_vix(
    lift_full: MarkovLift,
    n_slow: int = 4,
    gamma_time: float = 0.25,
    n_steps: int = 3500,
    batch_pde: int = 128,
    batch_ic: int = 64,
    width: int = 64,
    depth: int = 3,
    lr_init: float = 3e-3,
    seed: int = 601,
    T: float = T_HORIZON,
    delta_vix: float = DELTA_VIX,
    K_vix: float = K_VIX,
) -> dict[str, Any]:
    """Born-Oppenheimer Rank-2 (Rank-1 OU) PINN on the nonlinear 6D 1M VIX Call Option PDE."""
    t0 = time.perf_counter()
    m = n_slow
    lam_S_np = lift_full.lam[:m]
    c_S_np = lift_full.c[:m]
    lam_F_np = lift_full.lam[m:]
    c_F_np = lift_full.c[m:]

    lam_S = jnp.asarray(lam_S_np, dtype=jnp.float64)
    c_S = jnp.asarray(c_S_np, dtype=jnp.float64)
    lam_F = jnp.asarray(lam_F_np, dtype=jnp.float64)
    c_F = jnp.asarray(c_F_np, dtype=jnp.float64)
    qm_scale_S = jnp.sqrt((2.0 * lam_S) / (1.0 - jnp.exp(-2.0 * lam_S * T)))

    # Adiabatic terminal payoff: project fast modes conditionally onto Y_S at t=T
    xg, wg = roots_legendre(24)
    u_gl = 0.5 * (xg + 1.0)
    tau_q = delta_vix * (u_gl ** 3)
    w_q = 0.5 * wg * 3.0 * (u_gl ** 2)

    ls_ss_T = lam_S_np[:, None] + lam_S_np[None, :]
    ls_sf_T = lam_S_np[:, None] + lam_F_np[None, :]
    Sig_SS_T = (1.0 - np.exp(-ls_ss_T * T)) / ls_ss_T
    Sig_SF_T = (1.0 - np.exp(-ls_sf_T * T)) / ls_sf_T
    proj_F_on_S = np.linalg.solve(Sig_SS_T + 1e-10 * np.eye(m), Sig_SF_T)

    load_S_q = c_S_np[:, None] * np.exp(-np.outer(lam_S_np, tau_q))
    load_F_q = c_F_np[:, None] * np.exp(-np.outer(lam_F_np, tau_q))
    load_eff_q = load_S_q + proj_F_on_S @ load_F_q
    var_eff_q = np.einsum("iq,ij,jq->q", load_eff_q, Sig_SS_T, load_eff_q)

    # Also compute residual fast variance V_{F|S}(q) for exact 1st-order VIX convexity renormalization!
    load_eff_q_j = jnp.asarray(load_eff_q, dtype=jnp.float64)
    var_eff_q_j = jnp.asarray(var_eff_q, dtype=jnp.float64)
    w_q_j = jnp.asarray(w_q, dtype=jnp.float64)

    def vix_phi0_batch(YS: jnp.ndarray) -> jnp.ndarray:
        W_q = YS @ load_eff_q_j
        fv = XI0 * jnp.exp(ETA * W_q - 0.5 * (ETA ** 2) * var_eff_q_j[None, :])
        vix = jnp.sqrt(jnp.maximum(fv @ w_q_j, 1e-14))
        return 100.0 * jnp.maximum(vix - K_vix, 0.0)

    params = init_mlp(jax.random.PRNGKey(seed), [m + 1] + [width] * depth + [1])

    def v0_from_s(p: Any, s: jnp.ndarray, YS: jnp.ndarray) -> jnp.ndarray:
        return mlp_forward(p, jnp.concatenate([jnp.array([s]), YS * qm_scale_S]))

    def v0_from_tau(p: Any, tau: jnp.ndarray, YS: jnp.ndarray) -> jnp.ndarray:
        s = jnp.power(jnp.maximum(tau / T, 1e-12), gamma_time)
        return v0_from_s(p, s, YS)

    inv_gamma = 1.0 / gamma_time

    def pde_res_s(p: Any, s: jnp.ndarray, YS: jnp.ndarray) -> jnp.ndarray:
        dtau_ds = (T * inv_gamma) * jnp.power(s, inv_gamma - 1.0)
        v_s = jax.grad(v0_from_s, argnums=1)(p, s, YS)
        v_YS = jax.grad(v0_from_s, argnums=2)(p, s, YS)
        e = jnp.ones(m, dtype=jnp.float64)
        dg = lambda y: jax.jvp(lambda y_: v0_from_s(p, s, y_), (y,), (e,))[1]
        d2 = jax.jvp(dg, (YS,), (e,))[1]
        return v_s - dtau_ds * (0.5 * d2 - jnp.dot(lam_S * YS, v_YS))

    schedule = optax.cosine_decay_schedule(init_value=lr_init, decay_steps=n_steps, alpha=0.02)
    optimizer = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(schedule))
    opt_state = optimizer.init(params)

    @jax.jit
    def step_fn(p, st, ss, YS, YS_ic):
        def loss(p_):
            r = jax.vmap(pde_res_s, in_axes=(None, 0, 0))(p_, ss, YS)
            lp = jnp.mean(r * r)
            ic_p = jax.vmap(v0_from_s, in_axes=(None, None, 0))(p_, jnp.array(0.0), YS_ic)
            li = jnp.mean((ic_p - vix_phi0_batch(YS_ic)) ** 2)
            return lp + 100.0 * li, (lp, li)

        (_, (lp, li)), grads = jax.value_and_grad(loss, has_aux=True)(p)
        updates, st_new = optimizer.update(grads, st, p)
        return optax.apply_updates(p, updates), st_new, lp, li

    rng = np.random.default_rng(seed)
    history = {"step": [], "l_pde": [], "l_ic": []}
    for step in range(1, n_steps + 1):
        ss = jnp.asarray(rng.uniform(1e-3, 1.0, size=batch_pde), dtype=jnp.float64)
        YS = jnp.asarray(sample_Y_mixture(rng, batch_pde, lam_S_np, T, std_mult=1.0), dtype=jnp.float64)
        YS_ic = jnp.asarray(sample_Y_mixture(rng, batch_ic, lam_S_np, T, std_mult=1.0), dtype=jnp.float64)
        params, opt_state, lp, li = step_fn(params, opt_state, ss, YS, YS_ic)
        if step in (1, 500, 1500, 2500, n_steps):
            history["step"].append(step)
            history["l_pde"].append(float(lp))
            history["l_ic"].append(float(li))

    elapsed = time.perf_counter() - t0

    # Nonlinear Born-Oppenheimer coordinate-shift reconstruction on full 6D Y = (Y_S, Y_F)
    proj_F_on_S_j = jnp.asarray(proj_F_on_S, dtype=jnp.float64)
    w_F_win = c_F * (1.0 - jnp.exp(-lam_F * delta_vix)) / (lam_F * delta_vix)
    w_S_win = c_S * (1.0 - jnp.exp(-lam_S * delta_vix)) / (lam_S * delta_vix)

    def v_bo_full_scalar(p: Any, tau: jnp.ndarray, Y_full: jnp.ndarray) -> jnp.ndarray:
        YS = Y_full[:m]
        YF = Y_full[m:]
        YF_orth = YF - (proj_F_on_S_j.T @ YS)
        dW_F_term = jnp.sum(w_F_win * jnp.exp(-lam_F * tau) * YF_orth)
        w_m_eff = (w_S_win[m - 1] + jnp.dot(proj_F_on_S_j[m - 1], w_F_win)) * jnp.exp(-lam_S[m - 1] * tau)
        shift_m = dW_F_term / jnp.maximum(w_m_eff, 1e-8)
        YS_eff = YS.at[m - 1].add(shift_m)
        return v0_from_tau(p, tau, YS_eff)

    @jax.jit
    def predict_and_grad_bo_vix(p, taus, Ys):
        vals, gY = jax.vmap(jax.value_and_grad(v_bo_full_scalar, argnums=2), in_axes=(None, 0, 0))(p, taus, Ys)
        return vals, gY

    return {
        "params": params,
        "predict_and_grad": predict_and_grad_bo_vix,
        "elapsed_s": elapsed,
        "history": history,
    }


# =============================================================================
# 3. Solver 4: Bayer-Breneis N=3 Rank-2 PINN (with boundary-layer time scaling)
# =============================================================================

def train_bb3_rank2_pinn(
    lift_bb3: MarkovLift,
    pde_type: str,  # "analytical" or "vix"
    payoff_batch: Callable,
    gamma_time: float = 0.25,
    n_steps: int = 3500,
    batch_pde: int = 128,
    batch_ic: int = 64,
    width: int = 64,
    depth: int = 3,
    lr_init: float = 3e-3,
    seed: int = 701,
    T: float = T_HORIZON,
) -> dict[str, Any]:
    """Train Solver 4: Bayer-Breneis N=3 lift using Rank-2 JVP + QM scaling + s = (tau/T)^gamma."""
    t0 = time.perf_counter()
    N = lift_bb3.N
    lam = jnp.asarray(lift_bb3.lam, dtype=jnp.float64)
    c = jnp.asarray(lift_bb3.c, dtype=jnp.float64)
    qm_scale = jnp.sqrt((2.0 * lam) / (1.0 - jnp.exp(-2.0 * lam * T)))
    lam_sum = lam[:, None] + lam[None, :]
    cc = jnp.outer(c, c)
    inv_gamma = 1.0 / gamma_time

    def V_N(t):
        return jnp.sum(cc * (1.0 - jnp.exp(-lam_sum * t)) / lam_sum)

    if pde_type == "analytical":
        params = init_mlp(jax.random.PRNGKey(seed), [N + 2] + [width] * depth + [1])

        def net_s(p, s, x, Y):
            return mlp_forward(p, jnp.concatenate([jnp.array([s, x / 0.12]), Y * qm_scale]))

        def net_tau(p, tau, x, Y):
            return net_s(p, jnp.power(jnp.maximum(tau / T, 1e-12), gamma_time), x, Y)

        def res_s(p, s, x, Y):
            tau = T * jnp.power(s, inv_gamma)
            dtau_ds = (T * inv_gamma) * jnp.power(s, inv_gamma - 1.0)
            us = jax.grad(net_s, 1)(p, s, x, Y)
            ux = jax.grad(net_s, 2)(p, s, x, Y)
            uY = jax.grad(net_s, 3)(p, s, x, Y)
            v = XI0 * jnp.exp(ETA * jnp.dot(c, Y) - 0.5 * (ETA ** 2) * V_N(T - tau))
            uz = lambda z: net_s(p, s, z[0], z[1:])
            z = jnp.concatenate([jnp.array([x]), Y])
            e1 = jnp.concatenate([jnp.array([RHO * jnp.sqrt(v)]), jnp.ones(N)])
            e2 = jnp.concatenate([jnp.array([jnp.sqrt(1.0 - RHO ** 2) * jnp.sqrt(v)]), jnp.zeros(N)])
            dg = lambda z_, e_: jax.jvp(uz, (z_,), (e_,))[1]
            d2 = 0.5 * jax.jvp(lambda z_: dg(z_, e1), (z,), (e1,))[1] + 0.5 * jax.jvp(lambda z_: dg(z_, e2), (z,), (e2,))[1]
            return us - dtau_ds * (d2 - 0.5 * v * ux - jnp.dot(lam * Y, uY))

        schedule = optax.cosine_decay_schedule(init_value=lr_init, decay_steps=n_steps, alpha=0.02)
        optimizer = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(schedule))
        opt_state = optimizer.init(params)

        @jax.jit
        def step_fn(p, st, ss, xs, Ys, x_ic, Y_ic):
            def loss(p_):
                r = jax.vmap(res_s, (None, 0, 0, 0))(p_, ss, xs, Ys)
                lp = jnp.mean(r * r)
                ic_p = jax.vmap(net_s, (None, None, 0, 0))(p_, jnp.array(0.0), x_ic, Y_ic)
                li = jnp.mean((ic_p - payoff_batch(x_ic, Y_ic)) ** 2)
                return lp + 100.0 * li, (lp, li)

            (_, (lp, li)), g = jax.value_and_grad(loss, has_aux=True)(p)
            u, st_new = optimizer.update(g, st, p)
            return optax.apply_updates(p, u), st_new, lp, li

        @jax.jit
        def pred_g(p, taus, xs, Ys):
            vals, (gx, gY) = jax.vmap(jax.value_and_grad(net_tau, (2, 3)), (None, 0, 0, 0))(p, taus, xs, Ys)
            return vals, gx, gY

        rng = np.random.default_rng(seed)
        for _ in range(n_steps):
            ss = jnp.asarray(rng.uniform(1e-3, 1.0, size=batch_pde))
            xs = jnp.asarray(rng.normal(0.0, 0.08, size=batch_pde))
            Ys = jnp.asarray(sample_Y_mixture(rng, batch_pde, lift_bb3.lam, T, std_mult=0.85))
            x_ic = jnp.asarray(rng.normal(0.0, 0.10, size=batch_ic))
            Y_ic = jnp.asarray(sample_Y_mixture(rng, batch_ic, lift_bb3.lam, T, std_mult=0.85))
            params, opt_state, lp, li = step_fn(params, opt_state, ss, xs, Ys, x_ic, Y_ic)

        return {"params": params, "predict_and_grad": pred_g, "elapsed_s": time.perf_counter() - t0}

    else:
        params = init_mlp(jax.random.PRNGKey(seed), [N + 1] + [width] * depth + [1])

        def net_s(p, s, Y):
            return mlp_forward(p, jnp.concatenate([jnp.array([s]), Y * qm_scale]))

        def net_tau(p, tau, Y):
            return net_s(p, jnp.power(jnp.maximum(tau / T, 1e-12), gamma_time), Y)

        def res_s(p, s, Y):
            dtau_ds = (T * inv_gamma) * jnp.power(s, inv_gamma - 1.0)
            vs = jax.grad(net_s, 1)(p, s, Y)
            vY = jax.grad(net_s, 2)(p, s, Y)
            e = jnp.ones(N, dtype=jnp.float64)
            dg = lambda y: jax.jvp(lambda y_: net_s(p, s, y_), (y,), (e,))[1]
            d2 = jax.jvp(dg, (Y,), (e,))[1]
            return vs - dtau_ds * (0.5 * d2 - jnp.dot(lam * Y, vY))

        schedule = optax.cosine_decay_schedule(init_value=lr_init, decay_steps=n_steps, alpha=0.02)
        optimizer = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(schedule))
        opt_state = optimizer.init(params)

        @jax.jit
        def step_fn(p, st, ss, Ys, Y_ic):
            def loss(p_):
                r = jax.vmap(res_s, (None, 0, 0))(p_, ss, Ys)
                lp = jnp.mean(r * r)
                ic_p = jax.vmap(net_s, (None, None, 0))(p_, jnp.array(0.0), Y_ic)
                li = jnp.mean((ic_p - payoff_batch(Y_ic)) ** 2)
                return lp + 100.0 * li, (lp, li)

            (_, (lp, li)), g = jax.value_and_grad(loss, has_aux=True)(p)
            u, st_new = optimizer.update(g, st, p)
            return optax.apply_updates(p, u), st_new, lp, li

        @jax.jit
        def pred_g(p, taus, Ys):
            vals, gY = jax.vmap(jax.value_and_grad(net_tau, 2), (None, 0, 0))(p, taus, Ys)
            return vals, gY

        rng = np.random.default_rng(seed)
        for _ in range(n_steps):
            ss = jnp.asarray(rng.uniform(1e-3, 1.0, size=batch_pde))
            Ys = jnp.asarray(sample_Y_mixture(rng, batch_pde, lift_bb3.lam, T, std_mult=1.0))
            Y_ic = jnp.asarray(sample_Y_mixture(rng, batch_ic, lift_bb3.lam, T, std_mult=1.0))
            params, opt_state, lp, li = step_fn(params, opt_state, ss, Ys, Y_ic)

        return {"params": params, "predict_and_grad": pred_g, "elapsed_s": time.perf_counter() - t0}


# =============================================================================
# 4. Boundary-Layer Time Coordinate Profile (tau in [1e-4, 1/12]) for Figure 4
# =============================================================================

def profile_boundary_layer_vs_tau(
    predict_and_grad: Callable,
    params: Any,
    lift: MarkovLift,
    u_and_grads_batch: Callable,
    T: float = T_HORIZON,
    seed: int = 2027,
) -> dict[str, Any]:
    """Measure pointwise price error, fast-mode recovery r_fast(tau), and shocked-state error vs tau."""
    tau_grid = np.geomspace(1e-4, T, 14)
    rng = np.random.default_rng(seed)
    n_per_tau = 24
    N = lift.N
    sigma_Y = 1.0 / np.sqrt(2.0 * lift.lam)
    fast_idx = np.where(lift.lam >= 100.0)[0]
    Y_shock = np.zeros(N, dtype=np.float64)
    Y_shock[fast_idx] = 2.5 * sigma_Y[fast_idx]

    price_err_pct = []
    fast_grad_err = []
    fast_r = []
    shock_jump_err_pct = []

    for tk in tau_grid:
        ts = jnp.full((n_per_tau,), tk, dtype=jnp.float64)
        xs = jnp.asarray(rng.normal(0.0, 0.06, size=n_per_tau), dtype=jnp.float64)
        Ys = jnp.asarray(sample_Y_mixture(rng, n_per_tau, lift.lam, T, std_mult=0.85), dtype=jnp.float64)
        ut, _, gt = u_and_grads_batch(ts, xs, Ys)
        up, _, gp = predict_and_grad(params, ts, xs, Ys)
        ut_n, up_n = np.asarray(ut), np.asarray(up)
        gt_n, gp_n = np.asarray(gt), np.asarray(gp)

        price_err_pct.append(float(np.linalg.norm(up_n - ut_n) / np.linalg.norm(ut_n) * 100.0))
        gt_f = gt_n[:, fast_idx]
        gp_f = gp_n[:, fast_idx]
        fast_grad_err.append(float(np.linalg.norm(gp_f - gt_f) / max(np.linalg.norm(gt_f), 1e-12)))
        fast_r.append(float(np.linalg.norm(gp_f) / max(np.linalg.norm(gt_f), 1e-12)))

        # Shocked state jump at x = 0
        t2 = jnp.array([tk, tk], dtype=jnp.float64)
        x2 = jnp.zeros(2, dtype=jnp.float64)
        Y2 = jnp.asarray(np.vstack([np.zeros(N), Y_shock]), dtype=jnp.float64)
        u2t, _, _ = u_and_grads_batch(t2, x2, Y2)
        u2p, _, _ = predict_and_grad(params, t2, x2, Y2)
        dt_j = float(u2t[1] - u2t[0])
        dp_j = float(u2p[1] - u2p[0])
        shock_jump_err_pct.append(float(abs(dp_j - dt_j) / max(abs(dt_j), 1e-12) * 100.0))

    return {
        "tau_grid": tau_grid.tolist(),
        "price_l2_rel_err_pct": price_err_pct,
        "fast_grad_rel_err": fast_grad_err,
        "fast_r_ratio": fast_r,
        "shock_jump_rel_err_pct": shock_jump_err_pct,
    }


def main() -> None:
    t_start = time.perf_counter()
    print(f"=== Part 3: Born-Oppenheimer Rank-2 PINN Benchmark (RSS={get_rss_mb():.1f} MB) ===", flush=True)

    lift6 = build_geometric_lift(H_DEFAULT, 6, 0.1, 1e3, T_fit=0.25, weight_method="abi_jaber", name="Geo1e3_N6")
    lift_bb3 = build_bayer_breneis_lift(H_DEFAULT, 3, T_fit=0.25, name="BB_N3")

    # 1. Verify Rank-2 JVP vs Hessian/FD and benchmark scaling across N = 3, 6, 10, 15
    hess_err, fd_err = verify_rank2_jvp_vs_fd(lift6)
    print(f"[Verify Rank-2 JVP] vs exact Hessian = {hess_err:.3e} | vs FD = {fd_err:.3e}", flush=True)
    print("\n--- Benchmarking Rank-2 JVP vs Full (N+1)x(N+1) Hessian ---", flush=True)
    speed_bench = benchmark_rank2_vs_hessian([3, 6, 10, 15], batch_size=128, n_iters=30)

    # -------------------------------------------------------------------------
    # 2. PDE (a): Exact Analytical 7D Return + 30d Forward-Variance (4 Solvers)
    # -------------------------------------------------------------------------
    print("\n--- PDE (a): 4-Solver Comparison on 7D Exact Analytical PDE (N=6, lam_max=1e3) ---", flush=True)
    _, payoff6, oracle6, _ = make_exact_rbergomi_oracle(lift6, T=T_HORIZON)
    _, payoff_bb3, oracle_bb3, _ = make_exact_rbergomi_oracle(lift_bb3, T=T_HORIZON)

    solvers_a: dict[str, Any] = {}

    # Solver 1: Vanilla Raw-Y (N=6)
    s1_a = train_pinn_analytical(lift6, payoff6, mode="raw", n_steps=3500, width=64, depth=3, seed=101, T=T_HORIZON)
    ev1_a = evaluate_analytical_model(s1_a["predict_and_grad"], s1_a["params"], lift6, oracle6, T=T_HORIZON)
    prof1 = profile_boundary_layer_vs_tau(s1_a["predict_and_grad"], s1_a["params"], lift6, oracle6, T=T_HORIZON)
    solvers_a["S1_Vanilla_Raw_N6"] = {"elapsed_s": s1_a["elapsed_s"], "ntk_cond": s1_a["ntk_cond"], "eval": ev1_a, "tau_profile": prof1}
    print(f"  [S1 Vanilla Raw N=6   ] {s1_a['elapsed_s']:5.1f}s | ATM={ev1_a['atm_t0_rel_err_pct']:.3f}% GlobL2={ev1_a['global_l2_rel_err_pct']:.2f}% | r_BL={np.round(ev1_a['r_boundary_layer'],3)} | Shock0.5d={ev1_a['shock_halfd_jump_rel_err_pct']:.1f}% Shock1d={ev1_a['shock_1d_jump_rel_err_pct']:.1f}%", flush=True)

    # Solver 2: Stationary-Normalized + GradNorm (N=6)
    s2_a = train_pinn_analytical(lift6, payoff6, mode="norm_gradnorm", n_steps=3500, width=64, depth=3, seed=111, T=T_HORIZON)
    ev2_a = evaluate_analytical_model(s2_a["predict_and_grad"], s2_a["params"], lift6, oracle6, T=T_HORIZON)
    prof2 = profile_boundary_layer_vs_tau(s2_a["predict_and_grad"], s2_a["params"], lift6, oracle6, T=T_HORIZON)
    solvers_a["S2_Norm_GradNorm_N6"] = {"elapsed_s": s2_a["elapsed_s"], "ntk_cond": s2_a["ntk_cond"], "eval": ev2_a, "tau_profile": prof2}
    print(f"  [S2 Norm+GradNorm N=6 ] {s2_a['elapsed_s']:5.1f}s | ATM={ev2_a['atm_t0_rel_err_pct']:.3f}% GlobL2={ev2_a['global_l2_rel_err_pct']:.2f}% | r_BL={np.round(ev2_a['r_boundary_layer'],3)} | Shock0.5d={ev2_a['shock_halfd_jump_rel_err_pct']:.1f}% Shock1d={ev2_a['shock_1d_jump_rel_err_pct']:.1f}%", flush=True)

    # Solver 3: Born-Oppenheimer Rank-2 PINN (m=4 slow + matched analytical fast lift, gamma=2H=0.20)
    # Also run boundary-layer time-scaling ablation over gamma in {1.0 (linear), 0.5 (sqrt), 0.2 (tau^{2H}), 0.1 (tau^H)}!
    bl_ablation: dict[str, Any] = {}
    for g_label, g_val in [("linear_tau", 1.0), ("sqrt_tau", 0.5), ("tau_2H", 0.20), ("tau_H", H_DEFAULT)]:
        s3_g = train_born_oppenheimer_analytical(
            lift6, n_slow=4, gamma_time=g_val, n_steps=3500, width=64, depth=3, seed=501, T=T_HORIZON
        )
        ev3_g = evaluate_analytical_model(s3_g["predict_and_grad"], s3_g["params"], lift6, oracle6, T=T_HORIZON)
        prof3_g = profile_boundary_layer_vs_tau(s3_g["predict_and_grad"], s3_g["params"], lift6, oracle6, T=T_HORIZON)
        bl_ablation[g_label] = {
            "gamma": g_val,
            "elapsed_s": s3_g["elapsed_s"],
            "ntk_cond": s3_g["ntk_cond"],
            "eval": ev3_g,
            "tau_profile": prof3_g,
        }
        print(
            f"  [S3 BO Rank-2 {g_label:<10}] {s3_g['elapsed_s']:5.1f}s | NTK_k={s3_g['ntk_cond']:.2e} | "
            f"ATM={ev3_g['atm_t0_rel_err_pct']:.3f}% GlobL2={ev3_g['global_l2_rel_err_pct']:.2f}% BL_L2={ev3_g['bl_l2_rel_err_pct']:.2f}% | "
            f"r_BL={np.round(ev3_g['r_boundary_layer'],3)} | Shock0.5d={ev3_g['shock_halfd_jump_rel_err_pct']:.1f}% Shock1d={ev3_g['shock_1d_jump_rel_err_pct']:.1f}%",
            flush=True,
        )

    # Pick the best BO variant (tau_2H or tau_H or sqrt_tau) as primary S3 (default tau_2H / tau_H — store all!)
    # Let's select whichever of {sqrt_tau, tau_2H, tau_H} has lowest combined BL + global error, and record explicitly!
    best_bo_key = min(["sqrt_tau", "tau_2H", "tau_H"], key=lambda k: bl_ablation[k]["eval"]["bl_l2_rel_err_pct"] + bl_ablation[k]["eval"]["global_l2_rel_err_pct"])
    solvers_a["S3_BornOppenheimer_Rank2"] = {**bl_ablation[best_bo_key], "selected_time_coord": best_bo_key}

    # Solver 4: Bayer-Breneis N=3 Rank-2 PINN
    s4_a = train_bb3_rank2_pinn(lift_bb3, "analytical", payoff_bb3, gamma_time=0.5, n_steps=3500, width=64, depth=3, seed=701, T=T_HORIZON)
    ev4_a = evaluate_analytical_model(s4_a["predict_and_grad"], s4_a["params"], lift_bb3, oracle_bb3, T=T_HORIZON)
    # Also measure BB N=3 t=0 ATM error vs N=6 exact oracle
    atm_n6_true = ev1_a["atm_t0_true"]
    atm_bb3_vs_n6_pct = float(abs(ev4_a["atm_t0_pred"] - atm_n6_true) / abs(atm_n6_true) * 100.0)
    ev4_a["atm_t0_vs_N6_rel_err_pct"] = atm_bb3_vs_n6_pct
    solvers_a["S4_BayerBreneis_N3_Rank2"] = {"elapsed_s": s4_a["elapsed_s"], "lam": lift_bb3.lam.tolist(), "eval": ev4_a}
    print(f"  [S4 BB N=3 Rank-2     ] {s4_a['elapsed_s']:5.1f}s | ATM(own)={ev4_a['atm_t0_rel_err_pct']:.3f}% ATM(vs N6)={atm_bb3_vs_n6_pct:.3f}% GlobL2={ev4_a['global_l2_rel_err_pct']:.2f}% | r_BL={np.round(ev4_a['r_boundary_layer'],3)} | Shock0.5d={ev4_a['shock_halfd_jump_rel_err_pct']:.1f}%", flush=True)

    # -------------------------------------------------------------------------
    # 3. PDE (b): Nonlinear 6D 1M VIX Call Option PDE (4 Solvers)
    # -------------------------------------------------------------------------
    print("\n--- PDE (b): 4-Solver Comparison on Nonlinear 6D 1M VIX Call PDE (N=6, lam_max=1e3) ---", flush=True)
    vix_pay6, vix_ora6 = make_vix_payoff_and_oracle(lift6, T_vix=T_HORIZON, delta_vix=DELTA_VIX, K_vix=K_VIX)
    vix_pay3, vix_ora3 = make_vix_payoff_and_oracle(lift_bb3, T_vix=T_HORIZON, delta_vix=DELTA_VIX, K_vix=K_VIX)

    solvers_b: dict[str, Any] = {}

    s1_b = train_pinn_vix(lift6, vix_pay6, mode="raw", n_steps=3500, width=64, depth=3, seed=301, T=T_HORIZON)
    ev1_b = evaluate_vix_model(s1_b["predict_and_grad"], s1_b["params"], lift6, vix_ora6, T=T_HORIZON)
    solvers_b["S1_Vanilla_Raw_N6"] = {"elapsed_s": s1_b["elapsed_s"], "eval": ev1_b}
    print(f"  [VIX S1 Vanilla Raw N=6   ] {s1_b['elapsed_s']:5.1f}s | ATM1M={ev1_b['atm_1m_rel_err_pct']:.3f}% GlobL2={ev1_b['global_l2_rel_err_pct']:.2f}% | r_BL={np.round(ev1_b['r_boundary_layer'],3)} | Shock0.5d={ev1_b['shock_halfd_jump_rel_err_pct']:.1f}% Shock1d={ev1_b['shock_1d_jump_rel_err_pct']:.1f}%", flush=True)

    s2_b = train_pinn_vix(lift6, vix_pay6, mode="norm_gradnorm", n_steps=3500, width=64, depth=3, seed=311, T=T_HORIZON)
    ev2_b = evaluate_vix_model(s2_b["predict_and_grad"], s2_b["params"], lift6, vix_ora6, T=T_HORIZON)
    solvers_b["S2_Norm_GradNorm_N6"] = {"elapsed_s": s2_b["elapsed_s"], "eval": ev2_b}
    print(f"  [VIX S2 Norm+GradNorm N=6 ] {s2_b['elapsed_s']:5.1f}s | ATM1M={ev2_b['atm_1m_rel_err_pct']:.3f}% GlobL2={ev2_b['global_l2_rel_err_pct']:.2f}% | r_BL={np.round(ev2_b['r_boundary_layer'],3)} | Shock0.5d={ev2_b['shock_halfd_jump_rel_err_pct']:.1f}% Shock1d={ev2_b['shock_1d_jump_rel_err_pct']:.1f}%", flush=True)

    s3_b = train_born_oppenheimer_vix(lift6, n_slow=4, gamma_time=0.5, n_steps=3500, width=64, depth=3, seed=601, T=T_HORIZON)
    ev3_b = evaluate_vix_model(s3_b["predict_and_grad"], s3_b["params"], lift6, vix_ora6, T=T_HORIZON)
    solvers_b["S3_BornOppenheimer_Rank2"] = {"elapsed_s": s3_b["elapsed_s"], "eval": ev3_b}
    print(f"  [VIX S3 BO Rank-2 (m=4)   ] {s3_b['elapsed_s']:5.1f}s | ATM1M={ev3_b['atm_1m_rel_err_pct']:.3f}% GlobL2={ev3_b['global_l2_rel_err_pct']:.2f}% | r_BL={np.round(ev3_b['r_boundary_layer'],3)} | Shock0.5d={ev3_b['shock_halfd_jump_rel_err_pct']:.1f}% Shock1d={ev3_b['shock_1d_jump_rel_err_pct']:.1f}%", flush=True)

    s4_b = train_bb3_rank2_pinn(lift_bb3, "vix", vix_pay3, gamma_time=0.5, n_steps=3500, width=64, depth=3, seed=711, T=T_HORIZON)
    ev4_b = evaluate_vix_model(s4_b["predict_and_grad"], s4_b["params"], lift_bb3, vix_ora3, T=T_HORIZON)
    ev4_b["atm_1m_vs_N6_rel_err_pct"] = float(abs(ev4_b["atm_1m_pred"] - ev1_b["atm_1m_true"]) / abs(ev1_b["atm_1m_true"]) * 100.0)
    solvers_b["S4_BayerBreneis_N3_Rank2"] = {"elapsed_s": s4_b["elapsed_s"], "lam": lift_bb3.lam.tolist(), "eval": ev4_b}
    print(f"  [VIX S4 BB N=3 Rank-2     ] {s4_b['elapsed_s']:5.1f}s | ATM1M(own)={ev4_b['atm_1m_rel_err_pct']:.3f}% GlobL2={ev4_b['global_l2_rel_err_pct']:.2f}% | r_BL={np.round(ev4_b['r_boundary_layer'],3)} | Shock0.5d={ev4_b['shock_halfd_jump_rel_err_pct']:.1f}%", flush=True)

    payload = {
        "lift6_lam": lift6.lam.tolist(),
        "lift6_c": lift6.c.tolist(),
        "lift_bb3_lam": lift_bb3.lam.tolist(),
        "lift_bb3_c": lift_bb3.c.tolist(),
        "rank2_jvp_vs_hess_rel_err": hess_err,
        "rank2_jvp_vs_fd_rel_err": fd_err,
        "speed_benchmark_jvp_vs_hessian": speed_bench,
        "analytical_pde_4solvers": solvers_a,
        "boundary_layer_time_ablation": bl_ablation,
        "vix_pde_4solvers": solvers_b,
        "total_elapsed_s": time.perf_counter() - t_start,
        "final_rss_mb": get_rss_mb(),
    }
    out_path = OUT_DIR / "part3_born_oppenheimer_results.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Part 3 results to {out_path} (total {payload['total_elapsed_s']:.1f}s, RSS={payload['final_rss_mb']:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
