"""Equal-wall-clock kill-test core: every method gets the SAME single-process CPU budget B (seconds,
2 BLAS / XLA threads), measured from method start and including pilots, JIT compilation, fitting /
training and certification. Every method ends with the SAME certificate engine and reports the SAME
primary interval
        [L^gb, U^Fenchel_gb]   (generalised-band Ito lower bound, certified-policy Fenchel upper bound)
plus secondary intervals (raw Ito [L, U], Part-1 switching band [L^band, U^F]).
Certification is "anytime": after the method's construction phase, fresh exact-GBM paths are streamed
(<= 4_000 per batch, Welford) until the budget is exhausted (min 2_000 paths). Overruns are reported
honestly (total_time_s is the measured time, never the nominal budget).

Methods (closed-form clean price m available; "free" variants for the no-formula protocol):
  proxy    linear proxy V^c (3 shifts c in {alpha_-, mid, alpha_+(x0)}; shift picked on a 2_000-path
           pilot, final CI on fresh paths -> no selection bias)
  picard1  nested Picard-1 iterate Phi(V^c) in the generalised-band envelope + Fenchel (picard_nested.py)
  picard2  regression-Picard-2 Phi(u~^1) (u~^1 = rich deg-2 ridge surrogate of nested Picard-1 values)
  lsmc2/3  rich-basis MDP regression LSMC (deg 2 / 3 monomials + smooth order statistics + price
           features), ridge on held-out PDE residual, global smooth surrogate -> certificate
  lsq3     classical least-squares collocation (Gauss-Newton / active set) of the same deg-3 surrogate on
           the exact PDE residual (the PINN loss, minimised by linear algebra instead of a network)
  pinn     sloppy JAX PINN u = V^c + (T-t) S0 N_theta (64x3 tanh, Adam, cosine LR), 70% of B training
"""
from __future__ import annotations

import gc
import time

import numpy as np

import xva_model as xm
import certificate as ce
from lsmc_rich import lsmc_rich_fit, lsq_fit
from picard_nested import certify_picard, fit_picard_source, VcSource

NOTIONAL = 100.0
BPS = 1e4 / NOTIONAL
CERT_BATCH = 4_000
MIN_CERT = 2_000
METHODS = ["proxy", "picard1", "picard2", "lsmc2", "lsmc3", "lsq3", "pinn"]
LABEL = {"proxy": "Linear proxy V^c", "picard1": "Picard-1 (nested)", "picard2": "Picard-2 (regr.-nested)",
         "lsmc2": "LSMC deg-2 (rich)", "lsmc3": "LSMC deg-3 (rich)", "lsq3": "Poly-LSQ colloc. deg-3",
         "pinn": "Sloppy PINN", "zero": "Zero anchor"}


def shifts(xva, mkt, x0=None):
    x0 = mkt.S0 if x0 is None else x0
    ap0 = float(xva.alpha_plus(np.asarray(x0)[None, :])[0])
    return dict(c_minus=xva.am, c_mid=0.5 * (xva.am + ap0), c_plus=ap0), ap0


class NoFormula:
    """Payoff wrapper for the no-closed-form protocol: the clean price m(t, x) is forbidden."""

    def __init__(self, pay):
        self._p = pay
        self.mkt, self.name = pay.mkt, pay.name + "[no-formula]"

    def g(self, S):
        return self._p.g(S)

    def m(self, t, S):
        raise RuntimeError("clean price formula is not available in the no-formula protocol")

    def neg_upper(self, t, S):
        raise RuntimeError("clean price formula is not available in the no-formula protocol")


def summarize(r, primary="cert_gb"):
    """Compact JSON view of a ce.certify() output (smooth candidates)."""
    out = dict(u0=r["u0"], n_paths=r["n_paths"], n_steps=r["n_steps"], Lambda=r["Lambda"],
               mean_abs_residual=r["mean_abs_residual"], gb_uncertified_occupation=r["gb_uncertified_occupation"],
               band_occupation=r["band_occupation"], viol=r["pathwise_order_violations"],
               viol_gb=r["pathwise_order_violations_gb"],
               var_reduction=r["var_ratio_Fgbdir_over_Fgb"], var_reduction_partI=r["var_ratio_Fdir_over_F"])
    for k in ["L", "U", "Lband", "F", "Lgb", "Ugb", "Fgb", "Fgb_dir"]:
        out[k] = dict(mean=r[k]["mean"], se=r[k]["se"], lo=r[k]["ci95_low"], hi=r[k]["ci95_high"])
    for k in ["cert_gb", "cert_gb_raw", "cert_band_F", "cert_raw"]:
        out[k] = r[k]
        out["w_" + k + "_bps"] = (r[k][1] - r[k][0]) * BPS
    out["cert"] = r[primary]
    out["width_bps"] = (r[primary][1] - r[primary][0]) * BPS
    out["half_ci_bps"] = Z_half(out["Lgb"]["se"], out["Fgb"]["se"])
    return out


def Z_half(se_lo, se_hi):
    return 1.959963984540054 * (se_lo + se_hi) * BPS


def summarize_picard(r):
    out = dict(u0=r["u0"], u0_se=r["u0_se"], n_paths=r["n_paths"], n_steps=r["n_steps"], m_in=r["m_in"],
               n_in=r["n_in"], m_root=r.get("m_root"), inner="random-time (unbiased)", picard_version="rt-v3", Lambda=r["Lambda"], gb_uncertified_occupation=r["gb_uncertified_occupation"],
               mean_inner_se_time_avg=r["mean_inner_se_time_avg"], var_reduction=r["var_ratio_Fdir_over_F"])
    for k in ["L", "U", "F", "F_dir"] + (["F_Vc"] if "F_Vc" in r else []):
        out[k] = dict(mean=r[k]["mean"], se=r[k]["se"], lo=r[k]["lo"], hi=r[k]["hi"])
    out["cert_gb"] = r["cert_gb"]
    out["cert_gb_raw"] = r["cert_gb_raw"]
    out["cert"] = r["cert_gb"]
    out["width_bps"] = (r["cert_gb"][1] - r["cert_gb"][0]) * BPS
    out["w_cert_gb_raw_bps"] = (r["cert_gb_raw"][1] - r["cert_gb_raw"][0]) * BPS
    out["half_ci_bps"] = Z_half(r["L"]["se"], r["F"]["se"])
    return out


def _cert(cand, mkt, xva, pay, rng, B, t0, x0, with_band, crn=None):
    tc = time.perf_counter()
    r = ce.certify(cand, mkt, xva, pay, 10**8, xm.N_STEPS[mkt.T], rng, batch=CERT_BATCH, x0=x0,
                   with_band=with_band, time_budget=B, min_paths=MIN_CERT, t_start=t0, crn=crn)
    r["cert_only_s"] = time.perf_counter() - tc
    return r


def picard_inner(B, n_steps):
    """Inner sample size (random-time draws, unbiased; n_in unused). Pilot (B_d5_g1 / C_d10_g2, 20 s):
    m_in = 16 is best in the mild case (outer variance dominates), larger m_in shrinks the Jensen gap in
    the strong case; 24 is the compromise used everywhere except the smallest budget."""
    m_in = 16 if B <= 6 else 24
    return m_in, n_steps


SINGLE_THREAD = ("proxy", "picard1", "picard2", "zero")   # elementwise numpy MC: 1 busy thread
# Thread policy of the kill test: the final runs use ONE thread per process for every method
# (OMP/OPENBLAS/MKL = 1, XLA intra_op = 1), so B seconds of wall clock = B CPU-seconds for every method and
# no thread-scaling assumption is needed. With >= 2 threads, MC methods get the 2B credit described below.
import os as _os
THREADS = int(_os.environ.get("OMP_NUM_THREADS", "2"))


def run_method(method, mkt, xva, pay, B, seed, x0=None, closed_form=True, keep=None, pinn_cfg=None):
    """Run one method under a budget of B seconds of 2-thread wall clock (= ~2B CPU-seconds).
    Single-threaded MC methods (elementwise numpy) are granted 2B wall seconds, i.e. the SAME ~2B
    CPU-seconds, which is exactly what a trivially parallel 2-process MC would achieve in B seconds
    (credit of perfect 2-thread scaling to the MC baselines). Returns a JSON-able dict."""
    B_nominal = B
    if method in SINGLE_THREAD and THREADS >= 2:
        B = 2.0 * B
    import jax
    import jax.numpy as jnp
    from pinn import PINN
    # per-process constants excluded from every budget (like importing numpy): module imports and the
    # JAX CPU backend start-up. Model-specific JIT compilation IS inside the PINN budget.
    jnp.ones(3).sum().block_until_ready()
    jax.random.PRNGKey(0)
    rng = np.random.default_rng(seed)
    x0 = mkt.S0 if x0 is None else np.asarray(x0, float)
    n_steps = xm.N_STEPS[mkt.T]
    cs, ap0 = shifts(xva, mkt, x0)
    c = cs["c_mid"]
    wb = closed_form
    gc.collect()
    t0 = time.perf_counter()
    c0 = time.process_time()
    info = dict(method=method, label=LABEL.get(method, method), budget_s=B_nominal, wall_budget_s=B,
                closed_form=closed_form, c=c)
    if method == "zero":
        r = _cert(ZeroCandidate(), mkt, xva, pay, rng, B, t0, x0, with_band=False)
        out = summarize(r)
    elif method == "proxy":
        pil = {}
        for nm, cv in cs.items():
            rp = ce.certify(ce.ProxyCandidate(xva, pay, cv), mkt, xva, pay, 2_000, n_steps, rng, batch=2_000, x0=x0)
            pil[nm] = (rp["cert_gb"][1] - rp["cert_gb"][0]) * BPS
        best = min(pil, key=pil.get)
        info.update(pilot_widths_bps=pil, shift=best, c=cs[best], pilot_s=time.perf_counter() - t0)
        r = _cert(ce.ProxyCandidate(xva, pay, cs[best]), mkt, xva, pay, rng, B, t0, x0, wb)
        out = summarize(r)
    elif method in ("picard1", "picard2"):
        m_in, n_in = picard_inner(B, n_steps)
        if method == "picard1":
            src = VcSource(pay, c) if closed_form else None
            info.update(source="V^c (closed form)" if closed_form else "0 (u^1 = nested clean price)")
        else:
            n_train = int(np.clip(1_500 * B, 5_000, 200_000))     # capped by memory inside the fit
            src, finfo = fit_picard_source(mkt, xva, pay, c, rng, n_train, m_train=m_in, n_in=n_in,
                                           closed_form=closed_form, x0=x0)
            info.update(source="ridge surrogate of nested Picard-1", source_fit=finfo)
        r = certify_picard(src, mkt, xva, pay, c, rng, B, n_steps, m_in, n_in, closed_form=closed_form, x0=x0,
                           t_start=t0, min_out=200, batch_out=500, m_root=20_000, name=method)
        out = summarize_picard(r)
    elif method in ("lsmc2", "lsmc3"):
        deg = int(method[-1])
        cap_paths = int(150e6 / ((n_steps + 1) * mkt.d * 8))
        # pilot (counted): measures the cost per path of this (d, deg, T) to size the main fit to ~45% of B
        tp = time.perf_counter()
        cand, finfo = lsmc_rich_fit(mkt, xva, pay, deg, c, rng, 1_000, n_steps, 8_000, anchored=closed_form, x0=x0)
        t_pil = time.perf_counter() - tp
        scale = (0.45 * B - (time.perf_counter() - t0)) / max(t_pil, 1e-3)
        if scale > 1.5:
            n_paths = int(min(1_000 * scale, cap_paths))
            del cand
            gc.collect()
            cand, finfo = lsmc_rich_fit(mkt, xva, pay, deg, c, rng, n_paths, n_steps, min(8 * n_paths, 400_000),
                                        anchored=closed_form, x0=x0)
        info.update(fit=finfo, pilot_s=t_pil)
        r = _cert(cand, mkt, xva, pay, rng, B, t0, x0, wb)
        out = summarize(r)
        out["point_estimate"] = finfo["point_estimate"]
        out["point_se"] = finfo["point_se"]
        if keep is not None:
            keep["cand"] = cand
    elif method == "lsq3":
        deg = 3
        # size: ~ n_col rows x nf^2 per Gauss-Newton iteration; nf from the basis size
        from lsmc_rich import RichBasis
        K = RichBasis(mkt, deg).K
        nf = (K + mkt.d + (1 if closed_form else 0)) * 5
        # measured ~5e9 flop/s per thread for the normal-equation build: ~2 nf^2 flop per row per iteration
        n_col = int(np.clip((0.5 * B / 4) / (2.0 * nf * nf / (5e9 * min(THREADS, 2))), 6 * nf, 100 * nf))
        cand, finfo = lsq_fit(mkt, xva, pay, deg, c, rng, n_col, anchored=closed_form, x0=x0, iters=4,
                              deadline=t0 + 0.6 * B)
        info.update(fit=finfo)
        r = _cert(cand, mkt, xva, pay, rng, B, t0, x0, wb)
        out = summarize(r)
        if keep is not None:
            keep["cand"] = cand
    elif method == "pinn":
        cfg = dict(width=64, depth=3, frac=0.7, f32=True)
        cfg.update(pinn_cfg or {})
        lr0 = 5e-4 if (ap0 - xva.am) < 0.01 else 3e-3
        p = PINN(mkt, xva, pay, c, width=cfg["width"], depth=cfg["depth"], seed=seed % 1000, anchored=closed_form)
        tinfo, _ = p.train(max(cfg["frac"] * B - (time.perf_counter() - t0), 0.5), rng, lr0=lr0, lr_min=lr0 / 60,
                           x0=x0, dtype=jnp.float32 if cfg["f32"] else None)
        tinfo.pop("history", None)
        info.update(pinn_version="v3-npinit-weaklr", train=tinfo, arch=f"{cfg['width']}x{cfg['depth']} tanh, ansatz "
                                             f"{'V^c + (T-t) S0 N' if closed_form else 'S0 N (free, terminal loss)'}, "
                                             f"{'f32' if cfg['f32'] else 'f64'} training, f64 certificate")
        r = _cert(p.candidate(chunk=1000), mkt, xva, pay, rng, B, t0, x0, wb)
        out = summarize(r)
        if keep is not None:
            keep["pinn"] = p
    else:
        raise ValueError(method)
    out.update(info)
    out["total_time_s"] = time.perf_counter() - t0
    out["process_cpu_s"] = time.process_time() - c0          # ~2x wall if both threads were busy (contention check)
    out["overrun"] = bool(out["total_time_s"] > 1.15 * B + 1.0)
    out["threads"] = THREADS
    out["equiv_2thread_s"] = out["process_cpu_s"] / 2.0
    out["cpu_s"] = out["process_cpu_s"]                       # x-axis of the Pareto plots (CPU-seconds)
    return out


class ZeroCandidate:
    name = "zero_anchor"

    def eval(self, t, S):
        z = np.zeros(S.shape[0])
        return z, z
