#!/usr/bin/env python
"""Independent unit tests of every residual R_theta used by the certificates.

A certificate is only as rigorous as its residual: we recompute (d_t + L - r) u for each candidate
type with brute-force JAX autodiff (full Hessian in ORIGINAL price coordinates S, generator
L = sum (r-q_i) S_i d_i + 1/2 sum rho_ij sig_i sig_j S_i S_j d_ij) and compare with the fast
production formulas (forward-Laplacian PINN, polynomial generator matrix, closed-form proxy).
"""
import os, sys
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import configure_cpu, get_rss_mb, WelfordAccumulator, setup_style
configure_cpu(threads=1, enable_x64=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import jax
import jax.numpy as jnp
import numpy as np

import xva_model as xm
import certificate as ce
from pinn import PINN, init_params


def gen_S(mkt, u_fn, t, S):
    """(d_t + L - r) u at (t, S) by autodiff in S-coordinates (u_fn(t, S_vec) -> scalar, jnp)."""
    r, q, sig, rho = mkt.r, jnp.asarray(mkt.q), jnp.asarray(mkt.sigma), jnp.asarray(mkt.rho)

    def one(tt, s):
        du_dt = jax.grad(u_fn, argnums=0)(tt, s)
        g = jax.grad(u_fn, argnums=1)(tt, s)
        H = jax.hessian(u_fn, argnums=1)(tt, s)
        cov = rho * jnp.outer(sig * s, sig * s)
        return du_dt + jnp.sum((r - q) * s * g) + 0.5 * jnp.sum(cov * H) - r * u_fn(tt, s)

    return np.asarray(jax.vmap(one)(jnp.asarray(t), jnp.asarray(S)))


def main():
    out = {}
    rng = np.random.default_rng(0)
    for (reg, d, pay_name) in [("B", 5, "g1"), ("C", 10, "g2"), ("B", 5, "g2")]:
        mkt, xva, pay = xm.build(reg, d, pay_name)
        T = mkt.T
        n = 64
        t = rng.uniform(0.0, 0.95 * T, n)
        S = mkt.sample_marginal(mkt.S0, t, rng, 1.2)
        key = f"{reg}_d{d}_{pay_name}"
        res = {}
        # ---------------- 1. linear price m solves the linear PDE: (d_t + L - r) m = 0 (FD check, closed form)
        h_t, h_s = 1e-5, 1e-3
        m0 = pay.m(t, S)
        dmdt = (pay.m(t + h_t, S) - pay.m(t - h_t, S)) / (2 * h_t)
        Lm = np.zeros(n)
        for i in range(d):
            for j in range(d):
                ei = np.zeros(d); ei[i] = 1
                ej = np.zeros(d); ej[j] = 1
                Si, Sj = S[:, i], S[:, j]
                if i == j:
                    hp = h_s * Si
                    d2 = (pay.m(t, S + hp[:, None] * ei) - 2 * m0 + pay.m(t, S - hp[:, None] * ei)) / hp**2
                else:
                    hi, hj = h_s * Si, h_s * Sj
                    d2 = (pay.m(t, S + hi[:, None] * ei + hj[:, None] * ej) - pay.m(t, S + hi[:, None] * ei - hj[:, None] * ej)
                          - pay.m(t, S - hi[:, None] * ei + hj[:, None] * ej) + pay.m(t, S - hi[:, None] * ei - hj[:, None] * ej)) / (4 * hi * hj)
                Lm += 0.5 * mkt.rho[i, j] * mkt.sigma[i] * mkt.sigma[j] * Si * Sj * d2
            hp = h_s * S[:, i]
            ei = np.zeros(d); ei[i] = 1
            Lm += (mkt.r - mkt.q[i]) * S[:, i] * (pay.m(t, S + hp[:, None] * ei) - pay.m(t, S - hp[:, None] * ei)) / (2 * hp)
        res["linear_price_pde_maxabs"] = float(np.max(np.abs(dmdt + Lm - mkt.r * m0)))
        # ---------------- 2. PINN residual (forward-Laplacian) vs brute-force Hessian
        c = 0.02
        p = PINN(mkt, xva, pay, c, width=48, depth=3, seed=3)
        # random NON-zero last layer so the network part is non-trivial
        p.params = init_params(jax.random.PRNGKey(7), d + 1, 48, 3)
        p.params[-1] = (jax.random.normal(jax.random.PRNGKey(9), p.params[-1][0].shape) * 0.3, p.params[-1][1] + 0.1)
        cand = p.candidate()
        u_fast, R_fast = [], []
        for k in range(n):
            u_, R_ = cand.eval(float(t[k]), S[k:k + 1])
            u_fast.append(u_[0]); R_fast.append(R_[0])
        u_fast, R_fast = np.array(u_fast), np.array(R_fast)
        params = p.params
        sT = jnp.asarray(mkt.sigma * np.sqrt(T))
        S0v = jnp.asarray(mkt.S0)

        def w_fn(tt, s):
            z = jnp.log(s / S0v) / sT
            xin = jnp.concatenate([jnp.array([2 * tt / T - 1.0]), z])[None, :]
            h = xin
            for (W, b) in params[:-1]:
                h = jnp.tanh(h @ W + b)
            N = (h @ params[-1][0] + params[-1][1])[0, 0]
            return (T - tt) * mkt.S0_scalar * N

        gen_w = gen_S(mkt, w_fn, t, S)
        Vc = np.exp(-c * (T - t)) * m0
        u_slow = Vc + np.array([float(w_fn(float(t[k]), jnp.asarray(S[k]))) for k in range(n)])
        R_slow = c * Vc + gen_w + xva.f(S, u_slow)
        res["pinn_u_maxabs"] = float(np.max(np.abs(u_fast - u_slow)))
        res["pinn_R_maxabs"] = float(np.max(np.abs(R_fast - R_slow)))
        res["pinn_R_scale"] = float(np.max(np.abs(R_slow)))
        # ---------------- 3. polynomial generator matrix vs autodiff
        basis = ce.PolyBasis(d, 3)
        b = mkt.mu / (mkt.sigma * np.sqrt(T))
        A = basis.generator(b, mkt.rho / T)
        coef_t0 = rng.normal(size=basis.K) * 0.3
        coef_t1 = rng.normal(size=basis.K) * 0.3
        exps = jnp.asarray(basis.exps)

        def poly_fn(tt, s):
            y = jnp.log(s / S0v) / sT
            M = jnp.prod(y[None, :] ** exps, axis=1)
            return jnp.dot(M, coef_t0 + (tt / T) * (coef_t1 - coef_t0))

        g_auto = gen_S(mkt, poly_fn, t, S)
        y = np.log(S / mkt.S0) / (mkt.sigma * np.sqrt(T))
        M = basis.eval(y)
        cc = coef_t0[None, :] + (t / T)[:, None] * (coef_t1 - coef_t0)[None, :]
        g_fast = M @ ((coef_t1 - coef_t0) / T) + np.einsum("nk,nk->n", M, cc @ A.T) - mkt.r * np.einsum("nk,nk->n", M, cc)
        res["poly_generator_maxabs"] = float(np.max(np.abs(g_auto - g_fast)))
        res["poly_generator_scale"] = float(np.max(np.abs(g_auto)))
        # ---------------- 4. LSMCCandidate exact residual vs autodiff (control-variated (T-t) ansatz)
        q_deg = 4
        a_lsmc = rng.normal(size=(basis.K, q_deg + 1)) * 0.05
        b_lsmc = rng.normal(size=(q_deg + 1,)) * 0.02
        cand_lsmc = ce.LSMCCandidate(mkt, xva, pay, 3, q_deg, a_lsmc, b_lsmc, c, "test-lsmc")
        u_lf, R_lf = [], []
        for k in range(n):
            u_, R_ = cand_lsmc.eval(float(t[k]), S[k:k + 1])
            u_lf.append(u_[0]); R_lf.append(R_[0])
        u_lf, R_lf = np.array(u_lf), np.array(R_lf)
        a_j, b_j = jnp.asarray(a_lsmc), jnp.asarray(b_lsmc)

        def leg_jnp(x_sc):
            Ps = [jnp.ones_like(x_sc), x_sc]
            for kk in range(1, q_deg):
                Ps.append(((2 * kk + 1) * x_sc * Ps[kk] - kk * Ps[kk - 1]) / (kk + 1))
            return jnp.stack(Ps[:q_deg + 1])

        def lsmc_w_fn(tt, s):
            y_ = jnp.log(s / S0v) / sT
            M_ = jnp.prod(y_[None, :] ** exps, axis=1)
            P_ = leg_jnp(2.0 * tt / T - 1.0)
            return (T - tt) * jnp.dot(M_, a_j @ P_)

        gen_lw = gen_S(mkt, lsmc_w_fn, t, S)
        Pt_np, dPt_np = ce.legendre(2.0 * t / T - 1.0, q_deg)
        bta_np = Pt_np @ b_lsmc
        dbta_np = (dPt_np @ b_lsmc) * (2.0 / T)
        gen_lm = (-bta_np + (T - t) * dbta_np) * m0
        R_lslow = c * Vc + gen_lw + gen_lm + xva.f(S, u_lf)
        res["lsmc_R_maxabs"] = float(np.max(np.abs(R_lf - R_lslow)))
        res["lsmc_R_scale"] = float(np.max(np.abs(R_lslow)))
        out[key] = res
        print(key, res, flush=True)
    ok = all(v["pinn_R_maxabs"] < 1e-8 * max(1, v["pinn_R_scale"])
             and v["poly_generator_maxabs"] < 1e-8 * max(1, v["poly_generator_scale"])
             and v["lsmc_R_maxabs"] < 1e-8 * max(1, v["lsmc_R_scale"])
             and v["linear_price_pde_maxabs"] < 1e-3 for v in out.values())
    out["ALL_PASS"] = bool(ok)
    print("ALL_PASS", ok)
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache"), exist_ok=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "generator_tests.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
