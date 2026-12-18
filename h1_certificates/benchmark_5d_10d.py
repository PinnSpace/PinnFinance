#!/usr/bin/env python
"""Part 2 of Hypothesis 1 -- EQUAL-WALL-CLOCK kill test of the exact non-nested Ito-Fenchel certificates on
5D / 10D correlated multi-asset XVA (+ wrong-way risk) PDEs, against strengthened classical baselines.

PDE (value to the bank):  d_t u + L u - r u + f(x, u) = 0,  u(T) = g,
    f(x, u) = -alpha_+(x) u^+ + alpha_- u^-,  alpha_+(x) = Delta_s + (1-R_C) lambda_0 exp(-gamma (Sbar/S0-1)),
    alpha_- = (1-R_B) lambda_B    (concave:  f = min_{a in [alpha_-, alpha_+(x)]} (-a u)).
Model / payoffs: xva_model.py.  Certificate engine: certificate.py.  Methods: killtest_core.py
(proxy, nested Picard-1/2, rich LSMC deg 2/3, Poly-LSQ collocation deg 3, sloppy JAX PINN), all under the
SAME CPU budget B and the SAME primary certificate [L^gb, U^Fenchel_gb].

Stages (one process each, 2 threads, MC batches <= 4_000 paths, peak RSS << 1.5 GB):
    --stage budget  --jobs KEY:B[,KEY:B..] [--methods m1,m2]  main grid -> cache/kt/{KEY}_B{B}_{m}.json
    --stage phase   --points i,j,..                           (T, Lambda, d) points at B = 15 s
    --stage ood     --part a|b                                SR 11-7 failure injection (needs budget runs)
    --stage dtcheck --cases KEY[,KEY]                         CRN time-step refinement of the certificates
    --stage merge                                             results_h1.json + figures 2-4
The previous (unequal-budget, 1-thread) version is kept as dev/benchmark_5d_10d_v1_backup.py.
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

import argparse
import json
import pickle
import time

import numpy as np

import xva_model as xm
import certificate as ce
from killtest_core import run_method, METHODS, LABEL, BPS, shifts

CACHE = os.path.join(HERE, "cache")
KT = os.path.join(CACHE, "kt")
PRM = os.path.join(CACHE, "params")
FIG = os.path.join(HERE, "figures")
for _d in (CACHE, KT, PRM, FIG):
    os.makedirs(_d, exist_ok=True)

CASES = {
    "A_d5_g1": ("A", 5, "g1"), "A_d5_g2": ("A", 5, "g2"),
    "B_d5_g1": ("B", 5, "g1"), "B_d5_g2": ("B", 5, "g2"),
    "B_d10_g1": ("B", 10, "g1"), "B_d10_g2": ("B", 10, "g2"),
    "C_d5_g1": ("C", 5, "g1"), "C_d5_g2": ("C", 5, "g2"),
    "C_d10_g1": ("C", 10, "g1"), "C_d10_g2": ("C", 10, "g2"),
}
BUDGETS = {"A": [5.0, 15.0, 45.0], "B": [5.0, 15.0, 45.0, 90.0], "C": [5.0, 15.0, 45.0, 90.0]}

# phase diagram: payoff g1, Regime-B intensities scaled by s (Delta_s = 250 bp * s, lambda_0 = 300 bp * s, gamma = 3)
PHASE_D, PHASE_T, PHASE_S = [5, 10], [1.0, 3.0, 10.0], [0.25, 1.0, 3.0]
PHASE_POINTS = [(d, T, s) for d in PHASE_D for T in PHASE_T for s in PHASE_S]
PHASE_BASE = dict(dS=0.025, lam0=0.03, gamma=3.0)
PHASE_B = 15.0
Z999 = 3.2905267314919255


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}] rss={get_rss_mb():.0f}MB", *a, flush=True)


def jdump(obj, path):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)


def jload(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def seed_of(*parts):
    s = 0
    for p in parts:
        for ch in str(p):
            s = (s * 131 + ord(ch)) % 2_147_483_647
    return s


def save_obj(obj, name):
    with open(os.path.join(PRM, name), "wb") as fh:
        pickle.dump(obj, fh)


def load_obj(name):
    p = os.path.join(PRM, name)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as fh:
        return pickle.load(fh)


def keep_artifacts(method, keep, tag):
    if method == "pinn" and "pinn" in keep:
        p = keep["pinn"]
        save_obj(dict(params=[(np.asarray(W), np.asarray(b)) for (W, b) in p.params], c=p.c, width=p.width,
                      depth=p.depth), f"pinn_{tag}.pkl")
    if method in ("lsq3", "lsmc2", "lsmc3") and "cand" in keep:
        cnd = keep["cand"]
        save_obj(dict(a=cnd.a, b=cnd.b, q=cnd.q, c=cnd.c, deg=cnd.rb.deg, anchored=cnd.anchored, name=cnd.name),
                 f"{method}_{tag}.pkl")


def rebuild_candidate(method, tag, mkt, xva, pay):
    o = load_obj(f"{method}_{tag}.pkl")
    if o is None:
        return None
    if method == "pinn":
        import jax.numpy as jnp
        from pinn import PINN
        p = PINN(mkt, xva, pay, o["c"], width=o["width"], depth=o["depth"])
        p.params = [(jnp.asarray(W), jnp.asarray(b)) for (W, b) in o["params"]]
        return p
    from lsmc_rich import RichBasis, RichCandidate
    return RichCandidate(mkt, xva, pay, RichBasis(mkt, o["deg"]), o["q"], o["a"], o["b"], o["c"], o["anchored"],
                         o["name"])


# ============================================================================= stage: budget grid
def stage_budget(jobs, methods):
    for job in jobs:
        key, B = job.split(":")
        B = float(B)
        reg, d, payn = CASES[key]
        mkt, xva, pay = xm.build(reg, d, payn)
        for m in methods:
            fn = os.path.join(KT, f"{key}_B{int(B)}_{m}.json")
            if os.path.exists(fn):
                continue
            keep = {}
            out = run_method(m, mkt, xva, pay, B, seed_of(key, B, m), keep=keep)
            out.update(case=key, regime=reg, d=d, payoff=payn, peak_rss_mb=get_rss_mb())
            keep_artifacts(m, keep, f"{key}_B{int(B)}")
            jdump(out, fn)
            log(f"{key} B={B:.0f} {m:8s} cert=[{out['cert'][0]:.4f},{out['cert'][1]:.4f}] w={out['width_bps']:.2f}bp "
                f"(ci {out['half_ci_bps']:.2f}) n={out['n_paths']} t={out['total_time_s']:.1f}s cpu={out['process_cpu_s']:.1f}s")
            del keep, out
            gc.collect()


# ============================================================================= stage: phase diagram
def phase_model(i):
    d, T, s = PHASE_POINTS[i]
    reg = dict(T=T, dS=PHASE_BASE["dS"] * s, lam0=PHASE_BASE["lam0"] * s, gamma=PHASE_BASE["gamma"])
    return (d, T, s), xm.build(reg, d, "g1")


def stage_phase(idx, methods):
    for i in idx:
        (d, T, s), (mkt, xva, pay) = phase_model(i)
        for m in methods:
            fn = os.path.join(KT, f"phase{i}_{m}.json")
            if os.path.exists(fn):
                continue
            out = run_method(m, mkt, xva, pay, PHASE_B, seed_of("phase", i, m))
            out.update(point=dict(i=i, d=d, T=T, scale=s), peak_rss_mb=get_rss_mb())
            jdump(out, fn)
            log(f"phase{i} (d={d},T={T},s={s}) {m:8s} w={out['width_bps']:.2f}bp Lam={out['Lambda']:.3f} "
                f"t={out['total_time_s']:.1f}s")
            gc.collect()


# ============================================================================= reference value
def all_runs(key):
    runs = []
    for B in BUDGETS[CASES[key][0]]:
        for m in METHODS:
            o = jload(os.path.join(KT, f"{key}_B{int(B)}_{m}.json"))
            if o is not None:
                runs.append(o)
    return runs


def robust_interval(o):
    """99.9% version (z = 3.29) of a run's primary certificate, from the stored means and SEs."""
    lo_k = "Lgb" if "Lgb" in o else "L"
    hi_k = "Fgb" if "Fgb" in o else "F"
    return [o[lo_k]["mean"] - Z999 * o[lo_k]["se"], o[hi_k]["mean"] + Z999 * o[hi_k]["se"]]


def reference(runs):
    """Reference band for u*(0, x0): intersection of the 99.9% versions of ALL valid certificates."""
    ints = [robust_interval(o) for o in runs]
    lo = max(i[0] for i in ints)
    hi = min(i[1] for i in ints)
    return dict(lo=lo, hi=hi, mid=0.5 * (lo + hi), width_bps=(hi - lo) * BPS, consistent=bool(lo <= hi),
                n_sources=len(ints))


# ============================================================================= stage: SR 11-7 OOD
OOD_CASES = {"a": "B_d5_g1", "b": "C_d10_g2"}


def stage_ood(part):
    import jax
    from pinn import PINN, perturb_params
    key = OOD_CASES[part]
    reg, d, payn = CASES[key]
    mkt, xva, pay = xm.build(reg, d, payn)
    n_steps = xm.N_STEPS[mkt.T]
    # reference band from the CLASSICAL certificates only (no PINN run enters the band the PINNs are judged by)
    ref = reference([o for o in all_runs(key) if o["method"] != "pinn"])
    log(key, "reference", ref)
    out = dict(case=key, part=part, reference=ref, reference_sources="all classical main-grid certificates (99.9%)",
               tests=[])
    base = rebuild_candidate("pinn", f"{key}_B90", mkt, xva, pay)
    rng = np.random.default_rng(seed_of("ood", part))
    ncert = 20_000

    def run(name, kind, level, cand, rlo, rhi, x0=None, train_s=None):
        r = ce.certify(cand, mkt, xva, pay, ncert, n_steps, rng, batch=4000, x0=x0)
        lo, hi = r["cert_gb"]
        u0 = r["u0"]
        mid = 0.5 * (rlo + rhi)
        row = dict(name=name, kind=kind, level=level, u0=u0, cert=[lo, hi], cert_raw=r["cert_raw"],
                   cert_band_F=r["cert_band_F"], width_bps=(hi - lo) * BPS,
                   width_raw_bps=(r["cert_raw"][1] - r["cert_raw"][0]) * BPS, ref=[rlo, rhi],
                   raw_err_bps=abs(u0 - mid) * BPS,
                   claimed_err_bps=max(u0 - lo, hi - u0, 0.0) * BPS,
                   true_err_lower_bps=max(0.0, rlo - u0, u0 - rhi) * BPS,
                   contains_ref_mid=bool(lo <= mid <= hi), overlaps_ref=bool(lo <= rhi and hi >= rlo),
                   mean_abs_residual=r["mean_abs_residual"], viol=r["pathwise_order_violations"],
                   viol_gb=r["pathwise_order_violations_gb"], cert_time_s=r["cert_time_s"], train_s=train_s,
                   x0_scale=None if x0 is None else float(x0[0] / mkt.S0[0]))
        row["never_understates"] = bool(row["claimed_err_bps"] >= row["true_err_lower_bps"] - 1e-9)
        out["tests"].append(row)
        log(key, f"{name}: u0={u0:.4f} cert=[{lo:.4f},{hi:.4f}] w={row['width_bps']:.1f}bp raw_err={row['raw_err_bps']:.1f}bp "
                 f"claimed={row['claimed_err_bps']:.1f}bp overlap={row['overlaps_ref']} ok={row['never_understates']}")

    # (0) well-trained reference PINN (90 s budget) and (1) weight corruption
    for eta in [0.0, 0.1, 0.3, 1.0, 3.0]:
        prm = base.params if eta == 0 else perturb_params(base.params, eta, jax.random.PRNGKey(11))
        run("PINN 90s" if eta == 0 else f"corrupt eta={eta}", "corrupt", eta, base.candidate(params=prm, chunk=1000),
            ref["lo"], ref["hi"])
    # (2) under-training: the 5 s and 15 s budget PINNs of the main grid
    for Bu in [5, 15]:
        pu = rebuild_candidate("pinn", f"{key}_B{Bu}", mkt, xva, pay)
        if pu is not None:
            run(f"undertrained ({Bu}s budget)", "undertrain", Bu, pu.candidate(chunk=1000), ref["lo"], ref["hi"])
    # (3) misspecified training market (vol x0.6) and narrow training box; certificate ALWAYS uses the true market
    cs, ap0 = shifts(xva, mkt)
    import jax.numpy as jnp
    for nm, kw in [("trained on vol x0.6", dict(sigma_scale=0.6)), ("trained on box |z|<0.3", dict(box=0.3))]:
        trmkt = xm.Market(d, mkt.T, sigma_scale=kw.get("sigma_scale", 1.0))
        q = PINN(mkt, xva, pay, cs["c_mid"], width=64, depth=3, seed=5, train_mkt=trmkt)
        q.train(30.0, rng, box=kw.get("box"), lr0=3e-3, lr_min=5e-5, dtype=jnp.float32)
        run(nm, "misspec" if "vol" in nm else "box", kw.get("sigma_scale", kw.get("box")), q.candidate(chunk=1000),
            ref["lo"], ref["hi"], train_s=30.0)
        del q
        gc.collect()
    # (4) spot shift far from the training distribution. Reference at the shifted spot = intersection of the
    #     99.9% certificates of LSQ-3, Picard-1 and the proxy re-run AT that spot (30 s each).
    for sh in [0.6, 1.6]:
        x0 = mkt.S0 * sh
        refs = []
        for m in ["lsq3", "picard1", "proxy"]:
            o = run_method(m, mkt, xva, pay, 30.0, seed_of("oodref", part, sh, m), x0=x0)
            refs.append(o)
            log(key, f"  shift x{sh} reference {m}: [{o['cert'][0]:.4f},{o['cert'][1]:.4f}] w={o['width_bps']:.1f}bp")
        rr = reference(refs)
        out.setdefault("shift_refs", {})[str(sh)] = dict(rr, sources={o["method"]: o["cert"] for o in refs})
        run(f"spot shift x{sh}", "shift", sh, base.candidate(chunk=1000), rr["lo"], rr["hi"], x0=x0)
    out["all_never_understate"] = bool(all(t["never_understates"] for t in out["tests"]))
    out["all_overlap"] = bool(all(t["overlaps_ref"] for t in out["tests"]))
    out["containment_violations"] = int(sum(not t["overlaps_ref"] for t in out["tests"]))
    out["peak_rss_mb"] = get_rss_mb()
    jdump(out, os.path.join(CACHE, f"part2_ood_{part}.json"))


# ============================================================================= stage: time-step refinement
def stage_dtcheck(keys, n_paths=10_000):
    """Common-random-number refinement N/2, N, 2N, 4N of the certificate estimators for fixed candidates
    (90 s PINN, 90 s LSQ-3, proxy). Paired per-path differences -> exact SE of the discretisation shift."""
    res = jload(os.path.join(CACHE, "part2_dtcheck.json")) or {}
    for key in keys:
        reg, d, payn = CASES[key]
        mkt, xva, pay = xm.build(reg, d, payn)
        N = xm.N_STEPS[mkt.T]
        grids = [N // 2, N, 2 * N, 4 * N]
        cs, _ = shifts(xva, mkt)
        cands = {"proxy": ce.ProxyCandidate(xva, pay, cs["c_mid"])}
        p = rebuild_candidate("pinn", f"{key}_B90", mkt, xva, pay)
        if p is not None:
            cands["pinn"] = p.candidate(chunk=1000)
        l = rebuild_candidate("lsq3", f"{key}_B90", mkt, xva, pay)
        if l is not None:
            cands["lsq3"] = l
        out = {}
        for nm, cand in cands.items():
            per = {}
            for n in grids:
                r = ce.certify(cand, mkt, xva, pay, n_paths, n, np.random.default_rng(0), batch=4000,
                               crn=(seed_of("dt", key), 4 * N), return_paths=True)
                per[n] = r
                log(key, nm, f"n_steps={n}: Lgb={r['Lgb']['mean']:.5f} Fgb={r['Fgb']['mean']:.5f} "
                             f"L={r['L']['mean']:.5f} U={r['U']['mean']:.5f} t={r['cert_time_s']:.1f}s")
            fine = per[4 * N]["paths"]
            rows = []
            for n in grids:
                row = dict(n_steps=n, dt=mkt.T / n)
                for k in ["Lgb", "Fgb", "L", "U", "Fgb_dir"]:
                    dlt = per[n]["paths"][k] - fine[k]
                    row[k] = per[n][k]["mean"]
                    row[k + "_se"] = per[n][k]["se"]
                    row["d" + k + "_vs_4N_bps"] = float(dlt.mean() * BPS)
                    row["d" + k + "_vs_4N_se_bps"] = float(dlt.std(ddof=1) / np.sqrt(len(dlt)) * BPS)
                row["width_gb_bps"] = (per[n]["cert_gb"][1] - per[n]["cert_gb"][0]) * BPS
                rows.append(row)
            out[nm] = rows
            del per
            gc.collect()
        res[key] = dict(N_production=N, grids=grids, n_paths=n_paths, candidates=out)
        jdump(res, os.path.join(CACHE, "part2_dtcheck.json"))


# ============================================================================= merge
def stage_merge():
    import merge_h1
    merge_h1.merge()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["budget", "phase", "ood", "dtcheck", "merge"])
    ap.add_argument("--jobs", default="")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--points", default="0")
    ap.add_argument("--part", default="a")
    ap.add_argument("--cases", default="")
    a = ap.parse_args()
    t0 = time.perf_counter()
    methods = a.methods.split(",")
    if a.stage == "budget":
        stage_budget([j for j in a.jobs.split(",") if j], methods)
    elif a.stage == "phase":
        stage_phase([int(i) for i in a.points.split(",")], methods)
    elif a.stage == "ood":
        stage_ood(a.part)
    elif a.stage == "dtcheck":
        stage_dtcheck([k for k in a.cases.split(",") if k])
    else:
        stage_merge()
    log(f"stage {a.stage} elapsed {time.perf_counter() - t0:.1f}s peak_rss={get_rss_mb():.0f}MB")
