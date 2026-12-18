#!/usr/bin/env python
"""Ablation: NO closed-form clean (XVA-free) price u_clean = m(t, x) -- honest equal-wall-clock protocol.

In the main grid every method may call the clean-price formula m (basket forward for g1; Margrabe exchange
formula for the 2-asset max spread g2). Here the formula is FORBIDDEN (payoff wrapped in NoFormula: any call
to m raises), exactly as for a payoff whose clean price has no closed form. Consequences, identical for all:
  * no V^c anchor, no coarse analytic sign bounds -> certificate = raw Ito envelope [L, U^Fenchel]
    (Delta_T = g - u(T) != 0 is handled exactly by the terminal term);
  * zero    : zero-anchor certificate (u = 0, R = 0, Delta_T = g)
  * picard1 : u^1 = Phi(0) = clean price by NESTED inner MC at every node (exact one-step GBM to T)
  * picard2 : regression-Picard Phi(u~^1), u~^1 = ridge surrogate of nested clean prices
  * lsmc2/3 : rich-basis LSMC with free (non-anchored) surrogate, Y-targets from g
  * lsq3    : least-squares collocation with terminal penalty
  * pinn    : free PINN u = S0 N_theta with terminal loss (u_theta(T) != g)
Cases:
  B_d5_g2nf   Regime B, d=5,  g2 under the no-formula protocol  (main-grid reference available -> cross-check)
  C_d10_g2nf  Regime C, d=10, g2 under the no-formula protocol  (main-grid reference available -> cross-check)
  B_d5_g3     Regime B, d=5,  g3 = -(max(S1,S2,S3) - mean(S4,S5) - K0): no elementary closed form at all
Usage:
  python no_closed_form_ablation.py --jobs B_d5_g2nf:15,B_d5_g2nf:45,...
  python no_closed_form_ablation.py --summary
"""
import os, sys, gc
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import configure_cpu, get_rss_mb, WelfordAccumulator
configure_cpu(threads=2, enable_x64=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import argparse
import json
import time

import numpy as np

import xva_model as xm
from killtest_core import run_method, NoFormula, BPS

CACHE = os.path.join(HERE, "cache")
NCF = os.path.join(CACHE, "ncf")
os.makedirs(NCF, exist_ok=True)
METHODS_NCF = ["zero", "picard1", "picard2", "lsmc2", "lsmc3", "lsq3", "pinn"]
CASES_NCF = {"B_d5_g2nf": ("B", 5, "g2", "B_d5_g2"), "C_d10_g2nf": ("C", 10, "g2", "C_d10_g2"),
             "B_d5_g3": ("B", 5, "g3", None)}
Z999 = 3.2905267314919255


class Max3Spread:
    """g3 = -(max(S1, S2, S3) - mean(S4..Sd) - K0), K0 calibrated by MC so that E[e^{-rT} g3] ~ 0.
    The clean price needs the 3-asset rainbow max: no elementary closed form (method m is absent)."""

    def __init__(self, mkt, rng, n_cal=200_000):
        assert mkt.d >= 4
        self.mkt = mkt
        self.name = "max3_spread(omega=-1)"
        acc = WelfordAccumulator()
        done = 0
        while done < n_cal:
            nb = min(20_000, n_cal - done)
            done += nb
            ST = mkt.sample_marginal(mkt.S0, np.full(nb, mkt.T), rng)
            acc.update(np.max(ST[:, :3], axis=1) - ST[:, 3:].mean(axis=1))
        self.K0 = float(acc.mean)
        self.K0_se = float(acc.se)

    def g(self, S):
        return -(np.max(S[:, :3], axis=1) - S[:, 3:].mean(axis=1) - self.K0)


def build_case(case):
    reg, d, payn, _ = CASES_NCF[case]
    if payn == "g3":
        mkt, xva, _ = xm.build(reg, d, "g1")
        pay = Max3Spread(mkt, np.random.default_rng(777))
    else:
        mkt, xva, pay0 = xm.build(reg, d, payn)
        pay = NoFormula(pay0)
    return mkt, xva, pay


def seed_of(*parts):
    s = 0
    for p in parts:
        for ch in str(p):
            s = (s * 131 + ord(ch)) % 2_147_483_647
    return s


def run_jobs(jobs, methods):
    for job in jobs:
        case, B = job.split(":")
        B = float(B)
        mkt, xva, pay = build_case(case)
        for m in methods:
            fn = os.path.join(NCF, f"{case}_B{int(B)}_{m}.json")
            if os.path.exists(fn):
                continue
            out = run_method(m, mkt, xva, pay, B, seed_of("ncf", case, B, m), closed_form=False)
            out.update(case=case, peak_rss_mb=get_rss_mb())
            if hasattr(pay, "K0"):
                out["K0"], out["K0_se"] = pay.K0, pay.K0_se
            with open(fn, "w") as fh:
                json.dump(out, fh, indent=1, default=float)
            print(f"[{time.strftime('%H:%M:%S')}] ncf {case} B={B:.0f} {m:8s} cert=[{out['cert'][0]:.4f},"
                  f"{out['cert'][1]:.4f}] w={out['width_bps']:.1f}bp (ci {out['half_ci_bps']:.1f}) "
                  f"t={out['total_time_s']:.1f}s cpu={out['process_cpu_s']:.1f}s rss={get_rss_mb():.0f}", flush=True)
            gc.collect()


def robust(o):
    lo_k = "Lgb" if "Lgb" in o else "L"
    hi_k = "Fgb" if "Fgb" in o else "F"
    return [o[lo_k]["mean"] - Z999 * o[lo_k]["se"], o[hi_k]["mean"] + Z999 * o[hi_k]["se"]]


def summary():
    out = dict(protocol="clean-price formula forbidden for every method; raw Ito envelope + Fenchel",
               cases={})
    for case, (reg, d, payn, main_key) in CASES_NCF.items():
        runs = []
        for fn in sorted(os.listdir(NCF)):
            if fn.startswith(case + "_B"):
                with open(os.path.join(NCF, fn)) as fh:
                    runs.append(json.load(fh))
        if not runs:
            continue
        ints = [robust(o) for o in runs]
        own = dict(lo=max(i[0] for i in ints), hi=min(i[1] for i in ints))
        ext = None
        if main_key is not None:
            import benchmark_5d_10d as bm
            mr = bm.all_runs(main_key)
            if mr:
                ext = bm.reference(mr)
        rows = []
        for o in runs:
            row = dict(method=o["method"], budget_s=o["budget_s"], cert=o["cert"], width_bps=o["width_bps"],
                       half_ci_bps=o["half_ci_bps"], u0=o["u0"], total_time_s=o["total_time_s"],
                       process_cpu_s=o["process_cpu_s"], equiv_2thread_s=o["equiv_2thread_s"],
                       n_paths=o["n_paths"], var_reduction=o.get("var_reduction"))
            if ext is not None:
                row["overlaps_main_reference"] = bool(o["cert"][0] <= ext["hi"] and o["cert"][1] >= ext["lo"])
            rows.append(row)
        out["cases"][case] = dict(regime=reg, d=d, payoff=payn, own_reference=own, main_grid_reference=ext,
                                  runs=rows)
        if runs and "K0" in runs[0]:
            out["cases"][case]["K0"] = runs[0]["K0"]
    with open(os.path.join(CACHE, "part2_no_closed_form.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps({c: {"main_ref": v["main_grid_reference"], "n": len(v["runs"])} for c, v in out["cases"].items()},
                     indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="")
    ap.add_argument("--methods", default=",".join(METHODS_NCF))
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
    else:
        run_jobs([j for j in a.jobs.split(",") if j], a.methods.split(","))
