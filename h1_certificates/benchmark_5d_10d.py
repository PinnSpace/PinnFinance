#!/usr/bin/env python
"""Part 2 of Hypothesis 1: 5D / 10D correlated multi-asset XVA benchmark of the exact non-nested
Ito-Fenchel certificates against honest baselines, on measured single-thread CPU wall-clock.

PDE (value to the bank):  d_t u + L u - r u + f(x, u) = 0,  u(T) = g,
    f(x, u) = -alpha_+(x) u^+ + alpha_- u^-,  alpha_+(x) = Delta_s + (1-R_C) lambda_0 exp(-gamma (Sbar/S0-1)),
    alpha_- = (1-R_B) lambda_B   (concave, f = min_{a in [alpha_-, alpha_+(x)]} (-a u)).
Model / payoffs / generator: xva_model.py.  Certificate engine and baselines: certificate.py.
PINN: pinn.py.  All three are reused unchanged from Part 1 (verified by test_generators.py).

Stages (each one process, <= ~2.5 min CPU, <= 650 MB RSS, MC strictly in batches of 10_000 paths):
    --stage base  --case KEY     proxy (3 shifts), Picard-1/2 (+ policy upper bounds), LSMC deg 2/3
    --stage pinn  --case KEY     sloppy PINN (30-90 s), raw Ito / Fenchel / switching-band certificates
    --stage ood   --part P       SR 11-7 failure injection on a trained PINN (corrupt / undertrain / shift)
    --stage phase --points I,J   (T, Lambda, d) phase-diagram points (proxy, Picard, LSMC-2, PINN 20 s)
    --stage merge                results_h1.json (Part 1 + Part 2) and figures 2-4
"""
import os, sys, gc
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import configure_cpu, get_rss_mb, WelfordAccumulator, setup_style
configure_cpu(threads=1, enable_x64=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import argparse
import json
import pickle
import time

import numpy as np

import xva_model as xm
import certificate as ce

CACHE = os.path.join(HERE, "cache")
FIG = os.path.join(HERE, "figures")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
BATCH = 10_000                 # hard MC batch cap (memory contract)
NOTIONAL = 100.0               # basket notional: 1 bp = 0.01 price units
BPS = 1e4 / NOTIONAL

CASES = {
    "A_d5_g1": ("A", 5, "g1"), "A_d5_g2": ("A", 5, "g2"),
    "B_d5_g1": ("B", 5, "g1"), "B_d5_g2": ("B", 5, "g2"),
    "B_d10_g1": ("B", 10, "g1"), "B_d10_g2": ("B", 10, "g2"),
    "C_d5_g1": ("C", 5, "g1"), "C_d5_g2": ("C", 5, "g2"),
    "C_d10_g1": ("C", 10, "g1"), "C_d10_g2": ("C", 10, "g2"),
}
PINN_BUDGET = {"A": 30.0, "B": 60.0, "C": 80.0}
N_CERT = {"A": 20_000, "B": 20_000, "C": 20_000}

# phase-diagram grid (payoff g1): (d, T, intensity scale applied to Delta_s and lambda_0, WWR gamma = 3)
PHASE_POINTS = [
    (5, 1.0, 1.0), (5, 1.0, 6.0), (5, 3.0, 0.5), (5, 3.0, 3.0), (5, 10.0, 0.25), (5, 10.0, 2.0),
    (10, 1.0, 1.0), (10, 1.0, 6.0), (10, 3.0, 0.5), (10, 3.0, 3.0), (10, 10.0, 0.25), (10, 10.0, 2.0),
]
PHASE_BASE = dict(dS=0.025, lam0=0.03, gamma=3.0)   # Regime-B intensities, scaled


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}] rss={get_rss_mb():.0f}MB", *a, flush=True)


def jdump(obj, name):
    with open(os.path.join(CACHE, name), "w") as fh:
        json.dump(obj, fh, indent=1, default=float)


def jload(name):
    p = os.path.join(CACHE, name)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def shifts(xva, mkt):
    ap0 = float(xva.alpha_plus(mkt.S0[None, :])[0])
    return dict(c_minus=xva.am, c_mid=0.5 * (xva.am + ap0), c_plus=ap0), ap0


def summarize_cert(r):
    """Compact view of a certify() output."""
    keep = {k: r[k] for k in ["u0", "pathwise_order_violations", "Lambda", "band_occupation", "mean_abs_residual",
                              "var_ratio_Fdir_over_F", "cert_raw", "cert_band_F", "cert_raw_F", "n_paths", "n_steps",
                              "cert_time_s"]}
    for k in ["L", "U", "Lband", "Uband", "F", "F_dir"]:
        keep[k] = dict(mean=r[k]["mean"], se=r[k]["se"], lo=r[k]["ci95_low"], hi=r[k]["ci95_high"])
    keep["width_raw_bps"] = (r["cert_raw"][1] - r["cert_raw"][0]) * BPS
    keep["width_band_F_bps"] = (r["cert_band_F"][1] - r["cert_band_F"][0]) * BPS
    keep["width_raw_F_bps"] = (r["cert_raw_F"][1] - r["cert_raw_F"][0]) * BPS
    return keep


# ============================================================================= stage: baselines
def run_baselines(mkt, xva, pay, rng, n_cert, lsmc_cfg, picard_cfg, tag):
    res = {"market": mkt.describe(), "xva": xva.describe(), "payoff": pay.name}
    n_steps = xm.N_STEPS[mkt.T]
    cs, ap0 = shifts(xva, mkt)
    res["shifts"] = cs
    res["linear_price_0"] = float(pay.m(0.0, mkt.S0[None, :])[0])
    lo0, hi0 = xm.coarse_bounds(xva, pay, 0.0, mkt.S0[None, :])
    res["coarse_bounds_0"] = [float(lo0[0]), float(hi0[0])]
    # ---------------------------------------------------------------- 1. linear proxy V^c, three shifts
    prox = {}
    for nm, c in cs.items():
        r = ce.certify(ce.ProxyCandidate(xva, pay, c), mkt, xva, pay, n_cert, n_steps, rng, batch=BATCH)
        prox[nm] = summarize_cert(r)
        log(tag, f"proxy {nm} c={c:.4f}: raw={r['cert_raw']} bandF={r['cert_band_F']} t={r['cert_time_s']:.1f}s")
    best = min(prox, key=lambda k: prox[k]["width_band_F_bps"])
    res["proxy"] = dict(all=prox, best=best, **prox[best],
                        total_time_s=float(sum(v["cert_time_s"] for v in prox.values())))
    gc.collect()
    # ---------------------------------------------------------------- 2. Picard-1 / Picard-2 (nested)
    t0 = time.perf_counter()
    pc = ce.picard(mkt, xva, pay, cs["c_mid"], rng, n_steps=n_steps, batch=BATCH, **picard_cfg)
    t_pic = time.perf_counter() - t0
    # certified interval available to a Picard user: Picard iterates are not smooth candidates with
    # computable residuals; their adapted sign policies give VALID Fenchel upper bounds, the lower bound has
    # to come from the Ito certificate of the (best) closed-form proxy.
    up1 = min(pc["proxy_policy_upper"]["ci95_high"], prox[best]["cert_band_F"][1])
    up2 = min(up1, pc["picard1_policy_upper"]["ci95_high"])
    lo_ = prox[best]["cert_band_F"][0]
    res["picard"] = dict(raw=pc, time_s=t_pic,
                         picard1_cert=[lo_, up1], picard1_width_bps=(up1 - lo_) * BPS,
                         picard1_time_s=pc["picard1"]["time_s"] + prox[best]["cert_time_s"],
                         picard2_cert=[lo_, up2], picard2_width_bps=(up2 - lo_) * BPS,
                         picard2_time_s=pc["picard2"]["time_s"] + prox[best]["cert_time_s"])
    log(tag, f"picard: P1={pc['picard1']['mean']:.5f} P2={pc['picard2']['mean']:.5f} "
             f"P1pol_up={pc['picard1_policy_upper']['mean']:.5f} t={t_pic:.1f}s")
    gc.collect()
    # ---------------------------------------------------------------- 3. LSMC deg 2/3 -> certificate
    res["lsmc"] = {}
    for deg, (npaths, nglob) in lsmc_cfg.items():
        cand, info = ce.lsmc_fit(mkt, xva, pay, deg, cs["c_mid"], npaths, n_steps, rng, max_global=nglob)
        gc.collect()
        r = ce.certify(cand, mkt, xva, pay, n_cert, n_steps, rng, batch=BATCH)
        s = summarize_cert(r)
        s.update(fit=info, total_time_s=info["fit_time_s"] + r["cert_time_s"])
        res["lsmc"][f"deg{deg}"] = s
        log(tag, f"LSMC deg{deg}: pt={info['point_estimate']:.5f}+-{info['point_se']:.1e} u0={r['u0']:.5f} "
                 f"raw={r['cert_raw']} bandF={r['cert_band_F']} fit={info['fit_time_s']:.1f}s cert={r['cert_time_s']:.1f}s")
        if deg == max(lsmc_cfg):
            res["_lsmc_cand_coef"] = dict(deg=deg, a=cand.a.tolist(), b=cand.b.tolist(), q=cand.q)
        del cand
        gc.collect()
    return res


def stage_base(key):
    reg, d, payn = CASES[key]
    mkt, xva, pay = xm.build(reg, d, payn)
    rng = np.random.default_rng(1000 + list(CASES).index(key))
    t0 = time.perf_counter()
    lsmc_cfg = {2: (20_000, 120_000), 3: (12_000, 60_000)} if d == 5 else {2: (16_000, 80_000), 3: (6_000, 30_000)}
    res = run_baselines(mkt, xva, pay, rng, N_CERT[reg], lsmc_cfg, dict(n_single=20_000), key)
    res["stage_time_s"] = time.perf_counter() - t0
    res["peak_rss_mb"] = get_rss_mb()
    jdump(res, f"part2_base_{key}.json")
    log(key, f"base done {res['stage_time_s']:.1f}s")


# ============================================================================= stage: PINN
def save_params(params, name):
    with open(os.path.join(CACHE, name), "wb") as fh:
        pickle.dump([(np.asarray(W), np.asarray(b)) for (W, b) in params], fh)


def load_params(name):
    import jax.numpy as jnp
    with open(os.path.join(CACHE, name), "rb") as fh:
        return [(jnp.asarray(W), jnp.asarray(b)) for (W, b) in pickle.load(fh)]


def stage_pinn(key, budget=None, n_cert=None):
    from pinn import PINN
    reg, d, payn = CASES[key]
    mkt, xva, pay = xm.build(reg, d, payn)
    rng = np.random.default_rng(2000 + list(CASES).index(key))
    cs, _ = shifts(xva, mkt)
    budget = PINN_BUDGET[reg] if budget is None else budget
    n_cert = N_CERT[reg] if n_cert is None else n_cert
    p = PINN(mkt, xva, pay, cs["c_mid"], width=64, depth=3, seed=list(CASES).index(key))
    info, ck = p.train(budget, rng, checkpoints=(2.0, 8.0))
    log(key, f"PINN trained {info['steps']} steps in {info['train_time_s']:.1f}s loss={info['final_loss']:.3e}")
    save_params(p.params, f"pinn_{key}.pkl")
    for tck, (prm, it, el) in ck.items():
        save_params(prm, f"pinn_{key}_ck{int(tck)}.pkl")
    r = ce.certify(p.candidate(), mkt, xva, pay, n_cert, xm.N_STEPS[mkt.T], rng, batch=BATCH)
    s = summarize_cert(r)
    info.pop("history", None)
    s.update(train=info, total_time_s=info["train_time_s"] + r["cert_time_s"], c=cs["c_mid"],
             arch=dict(width=64, depth=3, ansatz="V^c + (T-t) S0 N_theta"))
    log(key, f"PINN u0={r['u0']:.5f} raw={r['cert_raw']} F_hi={r['F']['ci95_high']:.5f} bandF={r['cert_band_F']} "
             f"viol={r['pathwise_order_violations']} cert={r['cert_time_s']:.1f}s")
    s["peak_rss_mb"] = get_rss_mb()
    jdump(s, f"part2_pinn_{key}.json")


# ============================================================================= reference value
def reference(key):
    """Intersection of every VALID certified interval computed for this case (95% each)."""
    b, p = jload(f"part2_base_{key}.json"), jload(f"part2_pinn_{key}.json")
    ints = {}
    if b:
        for nm, v in b["proxy"]["all"].items():
            ints[f"proxy_{nm}"] = v["cert_band_F"]
        ints["picard2"] = b["picard"]["picard2_cert"]
        for nm, v in b["lsmc"].items():
            ints[f"lsmc_{nm}"] = v["cert_band_F"]
    if p:
        ints["pinn"] = p["cert_band_F"]
    lo = max(v[0] for v in ints.values())
    hi = min(v[1] for v in ints.values())
    return dict(lo=lo, hi=hi, mid=0.5 * (lo + hi), half=0.5 * (hi - lo), consistent=bool(lo <= hi), sources=ints)


# ============================================================================= stage: SR 11-7 OOD
def stage_ood(part):
    """Failure injection on the Regime-B 5D basket swap (part a) and Regime-C 10D spread (part b)."""
    import jax
    from pinn import PINN, perturb_params
    key = {"a": "B_d5_g1", "b": "C_d10_g2"}[part]
    reg, d, payn = CASES[key]
    mkt, xva, pay = xm.build(reg, d, payn)
    rng = np.random.default_rng(3000 + ord(part))
    cs, _ = shifts(xva, mkt)
    ref = reference(key)
    n_steps = xm.N_STEPS[mkt.T]
    ncert = 10_000
    p = PINN(mkt, xva, pay, cs["c_mid"], width=64, depth=3)
    base = load_params(f"pinn_{key}.pkl")
    out = dict(case=key, reference=ref, tests=[])

    def run(name, kind, level, cand, ref_lo, ref_hi, x0=None):
        r = ce.certify(cand, mkt, xva, pay, ncert, n_steps, rng, batch=BATCH, x0=x0)
        lo, hi = r["cert_band_F"]
        rlo, rhi = r["cert_raw"]
        u0 = r["u0"]
        mid = 0.5 * (ref_lo + ref_hi)
        row = dict(name=name, kind=kind, level=level, u0=u0, cert_band_F=[lo, hi], cert_raw=[rlo, rhi],
                   width_bps=(hi - lo) * BPS, width_raw_bps=(rhi - rlo) * BPS, ref=[ref_lo, ref_hi],
                   raw_err_bps=abs(u0 - mid) * BPS,
                   # claimed max error of u_theta(0) and the worst error consistent with the reference
                   claimed_err_bps=max(u0 - lo, hi - u0) * BPS,
                   true_err_upper_bps=max(abs(u0 - ref_lo), abs(u0 - ref_hi)) * BPS,
                   true_err_lower_bps=(max(0.0, ref_lo - u0, u0 - ref_hi)) * BPS,
                   contains_ref_mid=bool(lo <= mid <= hi), overlaps_ref=bool(lo <= ref_hi and hi >= ref_lo),
                   mean_abs_residual=r["mean_abs_residual"], viol=r["pathwise_order_violations"],
                   cert_time_s=r["cert_time_s"])
        row["never_understates"] = bool(row["claimed_err_bps"] >= row["true_err_lower_bps"] - 1e-9)
        out["tests"].append(row)
        log(key, f"{name}: u0={u0:.4f} band=[{lo:.4f},{hi:.4f}] w={row['width_bps']:.1f}bp raw_err={row['raw_err_bps']:.1f}bp "
                 f"contains={row['contains_ref_mid']} ok={row['never_understates']}")

    # (1) weight corruption
    for eta in [0.0, 0.1, 0.3, 1.0]:
        prm = base if eta == 0 else perturb_params(base, eta, jax.random.PRNGKey(11))
        run(f"corrupt eta={eta}", "corrupt", eta, p.candidate(params=prm), ref["lo"], ref["hi"])
    # (2) under-training (checkpoints of the same run)
    for tck in [2, 8]:
        run(f"undertrained {tck}s", "undertrain", tck, p.candidate(params=load_params(f"pinn_{key}_ck{tck}.pkl")),
            ref["lo"], ref["hi"])
    # (3) misspecified training market (vol x0.6) -- certificate always uses the TRUE market
    budget = 12.0 if d == 5 else 10.0
    for nm, kw in [("trained on vol x0.6", dict(sigma_scale=0.6)), ("trained on narrow box |z|<0.3", dict(box=0.3))]:
        trmkt = xm.Market(d, mkt.T, sigma_scale=kw.get("sigma_scale", 1.0))
        q = PINN(mkt, xva, pay, cs["c_mid"], width=64, depth=3, seed=5, train_mkt=trmkt)
        q.params = base           # warm start from the good model, then fine-tune on the wrong data
        q.train(budget, rng, box=kw.get("box"), lr0=3e-3)
        run(nm, "misspec" if "vol" in nm else "box", kw.get("sigma_scale", kw.get("box")), q.candidate(),
            ref["lo"], ref["hi"])
        del q
        gc.collect()
    # (4) spot shift far outside the training distribution: reference = intersection of proxy certificates
    for sh in [0.6, 1.6]:
        x0 = mkt.S0 * sh
        ints = []
        for c in cs.values():
            rp = ce.certify(ce.ProxyCandidate(xva, pay, c), mkt, xva, pay, ncert, n_steps, rng, batch=BATCH, x0=x0)
            ints.append(rp["cert_band_F"])
        rlo, rhi = max(i[0] for i in ints), min(i[1] for i in ints)
        run(f"spot shift x{sh}", "shift", sh, p.candidate(), rlo, rhi, x0=x0)
    out["all_never_understate"] = bool(all(t["never_understates"] for t in out["tests"]))
    out["all_overlap"] = bool(all(t["overlaps_ref"] for t in out["tests"]))
    out["peak_rss_mb"] = get_rss_mb()
    jdump(out, f"part2_ood_{part}.json")


# ============================================================================= stage: phase diagram
def stage_phase(idx):
    from pinn import PINN
    for i in idx:
        d, T, s = PHASE_POINTS[i]
        tag = f"phase{i}(d={d},T={T},s={s})"
        reg = dict(T=T, dS=PHASE_BASE["dS"] * s, lam0=PHASE_BASE["lam0"] * s, gamma=PHASE_BASE["gamma"])
        mkt, xva, pay = xm.build(reg, d, "g1")
        rng = np.random.default_rng(4000 + i)
        t0 = time.perf_counter()
        lsmc_cfg = {2: (8_000, 40_000)}
        res = run_baselines(mkt, xva, pay, rng, 10_000, lsmc_cfg, dict(n_single=10_000, n_out=1024, m_in=24), tag)
        res.pop("_lsmc_cand_coef", None)
        cs, _ = shifts(xva, mkt)
        p = PINN(mkt, xva, pay, cs["c_mid"], width=64, depth=3, seed=i)
        info, _ = p.train(20.0, rng)
        r = ce.certify(p.candidate(), mkt, xva, pay, 10_000, xm.N_STEPS[mkt.T], rng, batch=BATCH)
        sp = summarize_cert(r)
        info.pop("history", None)
        sp.update(train=info, total_time_s=info["train_time_s"] + r["cert_time_s"])
        res["pinn"] = sp
        res["point"] = dict(d=d, T=T, scale=s, Lambda=r["Lambda"])
        res["stage_time_s"] = time.perf_counter() - t0
        log(tag, f"Lambda={r['Lambda']:.3f} PINN bandF={r['cert_band_F']} w={sp['width_band_F_bps']:.1f}bp "
                 f"proxy w={res['proxy']['width_band_F_bps']:.1f} pic2 w={res['picard']['picard2_width_bps']:.1f} "
                 f"lsmc2 w={res['lsmc']['deg2']['width_band_F_bps']:.1f} total={res['stage_time_s']:.1f}s")
        jdump(res, f"part2_phase_{i}.json")
        del p
        gc.collect()


# ============================================================================= merge + figures
def methods_of(b, p):
    """(name, certified interval, width bps, CPU s) for every method of a case."""
    rows = [("Linear proxy + Ito", b["proxy"]["cert_band_F"], b["proxy"]["width_band_F_bps"], b["proxy"]["total_time_s"]),
            ("Picard-1 (+proxy L)", b["picard"]["picard1_cert"], b["picard"]["picard1_width_bps"], b["picard"]["picard1_time_s"]),
            ("Picard-2 nested (+proxy L)", b["picard"]["picard2_cert"], b["picard"]["picard2_width_bps"], b["picard"]["picard2_time_s"])]
    for nm, v in b["lsmc"].items():
        rows.append((f"LSMC-{nm} + Ito-Fenchel", v["cert_band_F"], v["width_band_F_bps"], v["total_time_s"]))
    if p:
        rows.append(("PINN raw Ito [L,U]", p["cert_raw"], p["width_raw_bps"], p["total_time_s"]))
        rows.append(("PINN [L, U^Fenchel]", p["cert_raw_F"], p["width_raw_F_bps"], p["total_time_s"]))
        rows.append(("PINN band [L^band, U^Fenchel]", p["cert_band_F"], p["width_band_F_bps"], p["total_time_s"]))
    return rows


def classify(rows_base, pinn_row):
    """Phase label from measured (width, CPU) pairs:
    2 = PINN+Ito-Fenchel Pareto-dominates every baseline (no baseline is both narrower and not slower)
    0 = some baseline is narrower AND not slower (baseline wins)
    1 = trade-off (a baseline is narrower but needs more CPU)."""
    pw, pt = pinn_row
    narrower = [(w, t) for (w, t) in rows_base if w <= pw]
    if not narrower:
        return 2
    if any(t <= pt for (w, t) in narrower):
        return 0
    return 1


def stage_merge():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_style()
    part1 = jload("part1_merged.json")
    gen = jload("generator_tests.json")
    part2 = dict(cases={}, ood={}, phase=[], conventions=dict(
        notional=NOTIONAL, bps="width / notional * 1e4", ci="95% normal (lower CI of lower bound, upper CI of upper bound)",
        mc_batch=BATCH, threads=1, reference="intersection of all valid certified intervals of the case"))
    table = []
    for key in CASES:
        b, p = jload(f"part2_base_{key}.json"), jload(f"part2_pinn_{key}.json")
        if b is None:
            continue
        b.pop("_lsmc_cand_coef", None)
        ref = reference(key)
        rows = methods_of(b, p)
        meth = []
        for nm, iv, w, t in rows:
            meth.append(dict(method=nm, interval=iv, width_bps=w, cpu_s=t,
                             contains_ref_mid=bool(iv[0] <= ref["mid"] <= iv[1])))
        pts = dict(picard1=b["picard"]["raw"]["picard1"]["mean"], picard2=b["picard"]["raw"]["picard2"]["mean"])
        for nm, v in b["lsmc"].items():
            pts[f"lsmc_{nm}"] = v["fit"]["point_estimate"]
        if p:
            pts["pinn_u0"] = p["u0"]
        pt_err = {k: dict(value=v, err_vs_ref_mid_bps=(v - ref["mid"]) * BPS,
                          outside_ref=bool(v < ref["lo"] or v > ref["hi"]),
                          rel_err_pct=100 * abs(v - ref["mid"]) / max(abs(ref["mid"]), 1e-12)) for k, v in pts.items()}
        part2["cases"][key] = dict(baselines=b, pinn=p, reference=ref, methods=meth, point_estimates=pt_err)
        table.append((key, ref, meth, pt_err, b, p))
    for part in ["a", "b"]:
        o = jload(f"part2_ood_{part}.json")
        if o:
            part2["ood"][part] = o
    for i in range(len(PHASE_POINTS)):
        ph = jload(f"part2_phase_{i}.json")
        if ph:
            part2["phase"].append(ph)
    # --------------------------------------------------------------- phase classification
    phase_rows = []
    for ph in part2["phase"]:
        base_rows = [(ph["proxy"]["width_band_F_bps"], ph["proxy"]["total_time_s"]),
                     (ph["picard"]["picard1_width_bps"], ph["picard"]["picard1_time_s"]),
                     (ph["picard"]["picard2_width_bps"], ph["picard"]["picard2_time_s"]),
                     (ph["lsmc"]["deg2"]["width_band_F_bps"], ph["lsmc"]["deg2"]["total_time_s"])]
        lab = classify(base_rows, (ph["pinn"]["width_band_F_bps"], ph["pinn"]["total_time_s"]))
        bw = min(w for w, _ in base_rows)
        phase_rows.append(dict(src="phase", d=ph["point"]["d"], T=ph["point"]["T"], Lambda=ph["point"]["Lambda"],
                               label=lab, pinn_w=ph["pinn"]["width_band_F_bps"], pinn_t=ph["pinn"]["total_time_s"],
                               best_base_w=bw, ratio=bw / ph["pinn"]["width_band_F_bps"]))
    for key, ref, meth, pt_err, b, p in table:
        if p is None or not key.endswith("g1"):
            continue
        base_rows = [(m["width_bps"], m["cpu_s"]) for m in meth if not m["method"].startswith("PINN")]
        lab = classify(base_rows, (p["width_band_F_bps"], p["total_time_s"]))
        bw = min(w for w, _ in base_rows)
        phase_rows.append(dict(src=key, d=b["market"]["d"], T=b["market"]["T"], Lambda=p["Lambda"], label=lab,
                               pinn_w=p["width_band_F_bps"], pinn_t=p["total_time_s"], best_base_w=bw,
                               ratio=bw / p["width_band_F_bps"]))
    part2["phase_classification"] = phase_rows
    merged = dict(hypothesis="H1: exact non-nested Ito-Fenchel error certificates for nonlinear financial PDEs",
                  part1_1d_verification=part1, generator_unit_tests=gen, part2_5d_10d=part2)
    with open(os.path.join(HERE, "results_h1.json"), "w") as fh:
        json.dump(merged, fh, indent=1, default=float)
    log("results_h1.json written")

    # --------------------------------------------------------------- fig 2: Pareto frontier
    col = {"Linear proxy + Ito": "#999999", "Picard-1 (+proxy L)": "#E69F00", "Picard-2 nested (+proxy L)": "#D55E00",
           "LSMC-deg2 + Ito-Fenchel": "#56B4E9", "LSMC-deg3 + Ito-Fenchel": "#0072B2", "PINN raw Ito [L,U]": "#CC79A7",
           "PINN [L, U^Fenchel]": "#F0E442", "PINN band [L^band, U^Fenchel]": "#009E73"}
    mk = {"A": "o", "B": "s", "C": "^"}
    keys = [k for k in CASES if part2["cases"].get(k)]
    fig, axs = plt.subplots(2, 5, figsize=(22, 8.5), sharex=False)
    for ax, key in zip(axs.T.flatten(), keys):
        c = part2["cases"][key]
        for m in c["methods"]:
            ax.scatter(m["cpu_s"], max(m["width_bps"], 1e-2), color=col[m["method"]], marker=mk[key[0]], s=60,
                       edgecolor="k", lw=0.5, label=m["method"], zorder=3)
        pts = sorted((m["cpu_s"], m["width_bps"]) for m in c["methods"])
        fr, best = [], np.inf
        for t, w in pts:
            if w < best:
                best = w
                fr.append((t, w))
        ax.step([f[0] for f in fr], [f[1] for f in fr], where="post", color="k", lw=0.8, ls="--", zorder=2)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"{key}  (Lambda={c['pinn']['Lambda'] if c['pinn'] else float('nan'):.2f})", fontsize=10)
        ax.set_xlabel("CPU wall-clock [s] (1 thread)")
        ax.set_ylabel("certified 95% width [bps]")
        ax.grid(True, which="both", alpha=0.3)
    h, l = axs[0, 0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    fig.legend(uniq.values(), uniq.keys(), loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("Fig. 2  Certified interval width vs CPU time, 5D/10D XVA (A: mild, B: strong XVA+WWR, C: stress)."
                 " Dashed: Pareto frontier.", fontsize=12)
    fig.tight_layout(rect=[0, 0.07, 1, 0.96])
    fig.savefig(os.path.join(FIG, "fig2_pareto_frontier_5d_10d.png"), dpi=130)
    plt.close(fig)

    # --------------------------------------------------------------- fig 3: phase diagram
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
    cmap = {0: "#D55E00", 1: "#E69F00", 2: "#009E73"}
    lname = {0: "baseline (Picard/LSMC/proxy) dominates", 1: "trade-off (baseline narrower but slower)",
             2: "sloppy PINN + Ito-Fenchel dominates"}
    for j, d in enumerate([5, 10]):
        ax = axs[j]
        for r in phase_rows:
            if r["d"] != d:
                continue
            ax.scatter(r["T"], r["Lambda"], s=120 + 60 * np.log10(max(r["ratio"], 0.1) + 1), color=cmap[r["label"]],
                       marker="*" if r["src"] != "phase" else "o", edgecolor="k", zorder=3)
            ax.annotate(f"{r['ratio']:.1f}x", (r["T"], r["Lambda"]), textcoords="offset points", xytext=(7, 5), fontsize=8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("maturity T [y]"); ax.set_ylabel("Lambda = E[int alpha_+ dt]")
        ax.set_title(f"d = {d}   (label: best-baseline width / PINN band width)")
        ax.grid(True, which="both", alpha=0.3)
    for k, v in lname.items():
        axs[0].scatter([], [], color=cmap[k], label=v, edgecolor="k")
    axs[0].scatter([], [], marker="*", color="w", edgecolor="k", label="main regimes A/B/C (g1)")
    axs[0].legend(fontsize=8, loc="lower right")
    ax = axs[2]
    for d, m_ in [(5, "o"), (10, "s")]:
        rr = [r for r in phase_rows if r["d"] == d]
        ax.scatter([r["Lambda"] for r in rr], [r["ratio"] for r in rr], marker=m_, color=[cmap[r["label"]] for r in rr],
                   edgecolor="k", s=70, label=f"d={d}")
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Lambda"); ax.set_ylabel("best baseline width / PINN band width")
    ax.set_title("width advantage of PINN + Ito-Fenchel (>1: PINN tighter)")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=0.3)
    fig.suptitle("Fig. 3  Regime phase diagram in (T, Lambda, d): where Picard / LSMC win vs sloppy PINN + Ito-Fenchel",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG, "fig3_regime_phase_diagram.png"), dpi=130)
    plt.close(fig)

    # --------------------------------------------------------------- fig 4: SR 11-7
    oods = [part2["ood"][p_] for p_ in ["a", "b"] if p_ in part2["ood"]]
    fig, axs = plt.subplots(len(oods), 2, figsize=(16, 5.2 * len(oods)), squeeze=False)
    for i, o in enumerate(oods):
        ax = axs[i, 0]
        tests = o["tests"]
        x = np.arange(len(tests))
        for j, t in enumerate(tests):
            r0, r1 = t["ref"]
            ax.fill_between([j - 0.4, j + 0.4], [r0 * BPS] * 2, [r1 * BPS] * 2, color="k", alpha=0.25, lw=0)
            ax.plot([j, j], [t["cert_raw"][0] * BPS, t["cert_raw"][1] * BPS], color="#CC79A7", lw=7, alpha=0.35,
                    solid_capstyle="butt")
            ax.plot([j, j], [t["cert_band_F"][0] * BPS, t["cert_band_F"][1] * BPS], color="#009E73", lw=3)
            ax.scatter(j, t["u0"] * BPS, color="#D55E00", zorder=4, s=30, marker="x")
        ax.set_xticks(x)
        ax.set_xticklabels([t["name"] for t in tests], rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("value [bps of notional]")
        ax.set_yscale("symlog", linthresh=10.0)
        ax.set_title(f"{o['case']}: raw Ito (pink), band-Fenchel (green), u_theta(0) (x), reference u* (grey)")
        ax.grid(True, alpha=0.3)
        ax = axs[i, 1]
        ax.scatter([max(t["true_err_lower_bps"], 1e-2) for t in tests], [t["claimed_err_bps"] for t in tests],
                   c=["#009E73" if t["never_understates"] else "#D55E00" for t in tests], edgecolor="k", s=60, zorder=3)
        for t in tests:
            ax.annotate(t["name"], (max(t["true_err_lower_bps"], 1e-2), t["claimed_err_bps"]), fontsize=7,
                        textcoords="offset points", xytext=(4, 3))
        lim = [1e-2, max(1e1, 3 * max(t["claimed_err_bps"] for t in tests))]
        ax.plot(lim, lim, "k--", lw=0.8, label="claimed = true (below: understated)")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("certified-lower-bound on true error |u_theta(0) - u*| [bps] (0 -> 1e-2)")
        ax.set_ylabel("error claimed by certificate max(u0-L, U-u0) [bps]")
        ax.set_title(f"never understates: {o['all_never_understate']}  (all overlap reference: {o['all_overlap']})")
        ax.legend(fontsize=8); ax.grid(True, which="both", alpha=0.3)
    fig.suptitle("Fig. 4  SR 11-7 failure detection: corrupted / under-trained / misspecified / OOD PINNs -> "
                 "certificate widens honestly", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig4_sr11_7_ood_failure_detection.png"), dpi=130)
    plt.close(fig)
    log("figures written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["base", "pinn", "ood", "phase", "merge"])
    ap.add_argument("--case", default=None)
    ap.add_argument("--part", default="a")
    ap.add_argument("--points", default="0")
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.stage == "base":
        stage_base(a.case)
    elif a.stage == "pinn":
        stage_pinn(a.case)
    elif a.stage == "ood":
        stage_ood(a.part)
    elif a.stage == "phase":
        stage_phase([int(i) for i in a.points.split(",")])
    else:
        stage_merge()
    log(f"stage {a.stage} elapsed {time.perf_counter() - t0:.1f}s")
