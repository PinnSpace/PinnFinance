#!/usr/bin/env python
"""Unit tests for the Part-2 kill-test additions.

1. RichCandidate (rich smooth basis: monomials + log-sum-exp order statistics + exact price features,
   anchored on V^c or free) -- exact residual vs brute-force JAX autodiff (full Hessian in S-coordinates).
2. Generalised-band engine sanity: Lgb <= Ugb pathwise, and gb == raw when no node is sign-certified.
3. Nested Picard-1 root value == single-level Picard-1 value of certificate.picard (same quantity, two
   independent estimators).
4. The random-time inner estimator (unbiased, used in the kill test) == fine-grid (160-step) trapezoid inner
   paths at the root and at an interior node; per-row-time RichCandidate.value == scalar-time evaluation.
"""
import os, sys, gc
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import configure_cpu, get_rss_mb, WelfordAccumulator, setup_style
configure_cpu(threads=2, enable_x64=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import json
import jax
import jax.numpy as jnp
from jax.scipy.special import ndtr as jndtr
import numpy as np

import xva_model as xm
import certificate as ce
from lsmc_rich import RichBasis, RichCandidate, KAPPA
from picard_nested import certify_picard, VcSource, nested_values
from test_generators import gen_S


def jax_m(mkt, pay):
    T, r = mkt.T, mkt.r
    q = jnp.asarray(mkt.q)
    if isinstance(pay, xm.BasketSwap):
        w = jnp.asarray(pay.w)

        def m(t, s):
            tau = T - t
            return pay.omega * (jnp.sum(w * s * jnp.exp(-q * tau)) - pay.K * jnp.exp(-r * tau))
        return m

    def m(t, s):
        tau = T - t
        a = s[0] * jnp.exp(-q[0] * tau)
        b = s[1] * jnp.exp(-q[1] * tau)
        vs = pay.sx * jnp.sqrt(tau)
        d1 = (jnp.log(a / b) + 0.5 * vs * vs) / vs
        mx = b + a * jndtr(d1) - b * jndtr(d1 - vs)
        rest = jnp.mean(s[2:] * jnp.exp(-q[2:] * tau))
        return pay.omega * (mx - rest - pay.K0 * jnp.exp(-r * tau))
    return m


def jax_features(rb, mkt):
    exps = jnp.asarray(rb.poly.exps)
    sT = jnp.asarray(rb.sT)
    S0 = jnp.asarray(mkt.S0)

    def lse(v, sign):
        return sign * jax.scipy.special.logsumexp(sign * KAPPA * v) / KAPPA

    def phi(s):
        y = jnp.log(s / S0) / sT
        M = jnp.prod(y[None, :] ** exps, axis=1)
        smax, smin, s12 = lse(y, 1.0), lse(y, -1.0), lse(y[:2], 1.0)
        os_ = jnp.stack([smax, smin, smax**2, smin**2, smax * smin, s12, s12**2])
        return jnp.concatenate([M, os_])
    return phi


def test_rich(reg, d, pay_name, anchored, deg, rng):
    mkt, xva, pay = xm.build(reg, d, pay_name)
    T = mkt.T
    c = 0.02
    q = 4
    rb = RichBasis(mkt, deg)
    L = d + (1 if anchored else 0)
    a = rng.normal(size=(rb.K, q + 1)) * 0.05
    b = rng.normal(size=(L, q + 1)) * 0.05
    cand = RichCandidate(mkt, xva, pay, rb, q, a, b, c, anchored, "test")
    n = 48
    t = rng.uniform(0.0, 0.95 * T, n)
    S = mkt.sample_marginal(mkt.S0, t, rng, 1.2)
    u_f, R_f = [], []
    for k in range(n):
        u_, R_ = cand.eval(float(t[k]), S[k:k + 1])
        u_f.append(u_[0]); R_f.append(R_[0])
    u_f, R_f = np.array(u_f), np.array(R_f)
    phi = jax_features(rb, mkt)
    mj = jax_m(mkt, pay)
    qv = jnp.asarray(mkt.q)
    aj, bj = jnp.asarray(a), jnp.asarray(b)

    def leg(x):
        Ps = [jnp.ones_like(x), x]
        for kk in range(1, q):
            Ps.append(((2 * kk + 1) * x * Ps[kk] - kk * Ps[kk - 1]) / (kk + 1))
        return jnp.stack(Ps[:q + 1])

    def u_fn(tt, s):
        tau = T - tt
        P = leg(2.0 * tt / T - 1.0)
        H = s * jnp.exp(-qv * tau) / mkt.S0_scalar
        if anchored:
            H = jnp.concatenate([H, jnp.array([mj(tt, s) / mkt.S0_scalar])])
        w = tau if anchored else 1.0
        val = w * (jnp.dot(phi(s), aj @ P) + jnp.dot(H, bj @ P))
        if anchored:
            val = val + jnp.exp(-c * tau) * mj(tt, s)
        return val

    gen = gen_S(mkt, u_fn, t, S)
    u_s = np.array([float(u_fn(float(t[k]), jnp.asarray(S[k]))) for k in range(n)])
    R_s = gen + xva.f(S, u_s)
    return dict(u_maxabs=float(np.max(np.abs(u_f - u_s))), R_maxabs=float(np.max(np.abs(R_f - R_s))),
                R_scale=float(np.max(np.abs(R_s))))


def test_free_pinn(reg, d, pay_name, rng):
    """Free (no clean-price anchor) PINN u = S0 N: forward-Laplacian residual vs brute-force autodiff."""
    from pinn import PINN, init_params
    mkt, xva, pay = xm.build(reg, d, pay_name)
    T = mkt.T
    p = PINN(mkt, xva, pay, 0.02, width=48, depth=3, seed=3, anchored=False)
    p.params = init_params(jax.random.PRNGKey(7), d + 1, 48, 3)
    p.params[-1] = (jax.random.normal(jax.random.PRNGKey(9), p.params[-1][0].shape) * 0.3, p.params[-1][1] + 0.1)
    cand = p.candidate(chunk=1)
    n = 40
    t = rng.uniform(0.0, T, n)
    S = mkt.sample_marginal(mkt.S0, t, rng, 1.2)
    u_f, R_f = [], []
    for k in range(n):
        u_, R_ = cand.eval(float(t[k]), S[k:k + 1])
        u_f.append(u_[0]); R_f.append(R_[0])
    u_f, R_f = np.array(u_f), np.array(R_f)
    params = p.params
    sT = jnp.asarray(mkt.sigma * np.sqrt(T))
    S0v = jnp.asarray(mkt.S0)

    def u_fn(tt, s):
        z = jnp.log(s / S0v) / sT
        h = jnp.concatenate([jnp.array([2 * tt / T - 1.0]), z])[None, :]
        for (W, b) in params[:-1]:
            h = jnp.tanh(h @ W + b)
        return mkt.S0_scalar * (h @ params[-1][0] + params[-1][1])[0, 0]

    gen = gen_S(mkt, u_fn, t, S)
    u_s = np.array([float(u_fn(float(t[k]), jnp.asarray(S[k]))) for k in range(n)])
    R_s = gen + xva.f(S, u_s)
    return dict(u_maxabs=float(np.max(np.abs(u_f - u_s))), R_maxabs=float(np.max(np.abs(R_f - R_s))),
                R_scale=float(np.max(np.abs(R_s))))


def main():
    rng = np.random.default_rng(11)
    out = {"rich": {}, "gb": {}, "picard": {}, "free_pinn": {}, "random_time": {}}
    ok = True
    for (reg, d, pay_name) in [("B", 5, "g2"), ("C", 10, "g1")]:
        res = test_free_pinn(reg, d, pay_name, rng)
        good = res["R_maxabs"] < 1e-8 * max(1.0, res["R_scale"])
        ok &= good
        out["free_pinn"][f"{reg}_d{d}_{pay_name}"] = res
        print("free_pinn", reg, d, pay_name, res, "PASS" if good else "FAIL", flush=True)
    for (reg, d, pay_name) in [("B", 5, "g1"), ("C", 10, "g2"), ("B", 5, "g2")]:
        for anchored in (True, False):
            for deg in (2, 3):
                if d == 10 and deg == 3:
                    continue
                key = f"{reg}_d{d}_{pay_name}_{'anch' if anchored else 'free'}_deg{deg}"
                res = test_rich(reg, d, pay_name, anchored, deg, rng)
                out["rich"][key] = res
                good = res["R_maxabs"] < 1e-8 * max(1.0, res["R_scale"]) and res["u_maxabs"] < 1e-9 * max(1.0, res["R_scale"])
                ok &= good
                print("rich", key, res, "PASS" if good else "FAIL", flush=True)
    # ---- 2. gb engine sanity on a proxy (B_d5_g1)
    mkt, xva, pay = xm.build("B", 5, "g1")
    c = 0.02
    r1 = ce.certify(ce.ProxyCandidate(xva, pay, c), mkt, xva, pay, 4000, 40, np.random.default_rng(1), batch=2000)
    r2 = ce.certify(ce.ProxyCandidate(xva, pay, c), mkt, xva, pay, 4000, 40, np.random.default_rng(1), batch=2000,
                    with_band=False)
    out["gb"] = dict(viol_gb=r1["pathwise_order_violations_gb"], viol=r1["pathwise_order_violations"],
                     cert_gb=r1["cert_gb"], cert_band_F=r1["cert_band_F"], cert_raw=r1["cert_raw"],
                     nob_Lgb_eq_L=abs(r2["Lgb"]["mean"] - r2["L"]["mean"]) < 1e-12,
                     nob_Fgb_eq_F=abs(r2["Fgb"]["mean"] - r2["F"]["mean"]) < 1e-12,
                     VR_gb=r1["var_ratio_Fgbdir_over_Fgb"])
    good = out["gb"]["viol_gb"] == 0 and out["gb"]["nob_Lgb_eq_L"] and out["gb"]["nob_Fgb_eq_F"]
    ok &= good
    print("gb", out["gb"], "PASS" if good else "FAIL", flush=True)
    # ---- 3. nested Picard-1 root vs single-level Picard-1
    rngp = np.random.default_rng(5)
    pc = ce.picard(mkt, xva, pay, c, rngp, n_single=40_000, n_steps=40, n_out=16, m_in=4, n_out_steps=4, n_in_steps=2)
    rp = certify_picard(VcSource(pay, c), mkt, xva, pay, c, rngp, time_budget=0.0, n_steps=40, m_in=8, n_in=40,
                        m_root=40_000, min_out=250, batch_out=250)
    diff = rp["u0"] - pc["picard1"]["mean"]
    se = np.hypot(rp["u0_se"], pc["picard1"]["se"])
    out["picard"] = dict(nested_root=rp["u0"], nested_root_se=rp["u0_se"], single_level=pc["picard1"]["mean"],
                         single_level_se=pc["picard1"]["se"], z=float(diff / se), cert=rp["cert_gb"],
                         proxy_cert_gb=r1["cert_gb"])
    good = abs(diff / se) < 4.0
    ok &= good
    print("picard", out["picard"], "PASS" if good else "FAIL", flush=True)
    # ---- 4. random-time (unbiased) inner estimator vs fine-grid trapezoid inner paths, at the root and at an
    #         interior node; and per-row-time RichCandidate.value == scalar-time evaluation
    from picard_nested import inner_draws, inner_draws_trapezoid
    rngq = np.random.default_rng(9)
    out["random_time"] = {}
    for (tq, Xq) in [(0.0, mkt.S0), (0.4 * mkt.T, mkt.S0 * 1.1)]:
        Xn = np.repeat(Xq[None, :], 20, axis=0)
        a_rt = inner_draws(VcSource(pay, c), mkt, xva, pay, c, tq, Xn, 10_000, 0, rngq, True).ravel()
        b_tr = np.concatenate([inner_draws_trapezoid(VcSource(pay, c), mkt, xva, pay, c, tq, Xq[None, :], 10_000,
                                                     160, rngq, True).ravel() for _ in range(6)])
        z = (a_rt.mean() - b_tr.mean()) / np.hypot(a_rt.std() / np.sqrt(a_rt.size), b_tr.std() / np.sqrt(b_tr.size))
        out["random_time"][f"t={tq:.2f}"] = dict(rt=float(a_rt.mean()), rt_se=float(a_rt.std() / np.sqrt(a_rt.size)),
                                                trap160=float(b_tr.mean()), trap160_se=float(b_tr.std() / np.sqrt(b_tr.size)),
                                                z=float(z))
        good = abs(z) < 4.0
        ok &= good
        print("random_time", tq, out["random_time"][f"t={tq:.2f}"], "PASS" if good else "FAIL", flush=True)
    from lsmc_rich import RichBasis, RichCandidate
    for anchored in (True, False):
        rb = RichBasis(mkt, 2)
        L_ = mkt.d + (1 if anchored else 0)
        rq = np.random.default_rng(3)
        cand = RichCandidate(mkt, xva, pay, rb, 4, rq.normal(size=(rb.K, 5)) * 0.01, rq.normal(size=(L_, 5)) * 0.01,
                             c, anchored, "t")
        tv = rq.uniform(0, mkt.T, 300)
        Sv = mkt.sample_marginal(mkt.S0, tv, rq)
        vv = cand.value(tv, Sv)
        vs = np.array([cand.value(float(tv[k]), Sv[k:k + 1])[0] for k in range(300)])
        err = float(np.max(np.abs(vv - vs)))
        good = err < 1e-10 * max(1.0, float(np.max(np.abs(vs))))
        ok &= good
        out["random_time"][f"vector_t_value_{'anch' if anchored else 'free'}_maxabs"] = err
        print("vector-t RichCandidate.value", anchored, err, "PASS" if good else "FAIL", flush=True)
    out["ALL_PASS"] = bool(ok)
    print("ALL_PASS", ok, "rss", get_rss_mb())
    with open(os.path.join(HERE, "cache", "test_rich_and_picard.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
