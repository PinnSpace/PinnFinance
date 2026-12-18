"""H6 Part 1 -- matched-scale kill test: TWAP / AC / matched 1-factor OW / LQ 4-mode Fredholm /
nonlinear direct-transcription optimum, all evaluated inside the TRUE 4-mode concave capped market.

Stages (each run <= 2.5 min CPU, single thread):
    python kill_test_execution.py --stage det     # kernel, LQ/Fredholm verification, deterministic kill test, delta sweep
    python kill_test_execution.py --stage mc      # stochastic-liquidity Monte Carlo (CRN, chunked Welford)
    python kill_test_execution.py --stage figs    # figures (reads results_h6.json + schedules_h6.npz [+ PINN results])
"""
from __future__ import annotations

import os
import sys
import gc

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import configure_cpu, get_rss_mb, WelfordAccumulator, setup_style  # noqa: E402

configure_cpu(threads=1, enable_x64=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import propagator_models as pm  # noqa: E402
from propagator_models import (  # noqa: E402
    DT, N_STEPS, Q0, ETA_TEMP_BPS, RISK_BPS, UNCAPPED_VMAX, XI_STOCH, MIN_PER_DAY,
    K2_exp, K2_power, K1_exp, K1_power, G_power, G_exp, kernel_matrix, lq_quadratic, solve_lq_kkt, solve_lq_box,
    lq_cost, make_market, default_kernel, solve_nl_schedule, solve_nl_global, random_burst_starts, project_box_sum,
    ScheduleTracker, simulate, burstiness, schedule_cost_np,
)

H6 = os.path.dirname(os.path.abspath(__file__))
RES_PATH = os.path.join(H6, "results_h6.json")
SCHED_PATH = os.path.join(H6, "schedules_h6.npz")
DELTAS = (1.0, 0.75, 0.5)
CAPS = (UNCAPPED_VMAX, 3.0, 2.0, 1.5)
POLICY_ORDER = ["TWAP", "AC", "OW_naive", "OW_capaware", "OW_fastroot_naive", "LQ4_naive", "LQ4_capaware",
                "OW_burst_overlay", "NL_direct_opt"]


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def load_results():
    if os.path.exists(RES_PATH):
        with open(RES_PATH) as f:
            return json.load(f)
    return {}


def save_results(upd: dict):
    res = load_results()
    res.update(jsonable(upd))
    tmp = RES_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, RES_PATH)


def cfg_key(delta, cap):
    return f"d{delta:.2f}_cap{'inf' if cap >= UNCAPPED_VMAX else f'{cap:.1f}'}"


# --------------------------------------------------------------------------------------
# Baseline (belief-model) schedules -- they never see the concavity; caps only if "capaware"
# --------------------------------------------------------------------------------------
def baseline_schedules(cap: float):
    c, rho, alpha, _, ow = default_kernel()
    h = DT
    A4 = kernel_matrix(lambda x: K2_exp(x, rho, alpha), N_STEPS, h)
    P4, b4, _ = lq_quadratic(A4, ETA_TEMP_BPS, RISK_BPS, h)
    out = {"TWAP": np.ones(N_STEPS)}
    # Almgren-Chriss: temporary impact matched to the TWAP total impact cost of the linear model
    eta_ac = float(K2_exp(np.array([1.0]), rho, alpha)[0]) + ETA_TEMP_BPS
    kap = np.sqrt(RISK_BPS / eta_ac)
    tg = np.linspace(0, 1, N_STEPS + 1)
    q_ac = np.sinh(kap * (1 - tg)) / np.sinh(kap)
    out["AC"] = -np.diff(q_ac) / h
    for root, tag in (("slow", "OW"), ("fast", "OW_fastroot")):
        r, kap_ow = ow[root]["rho"], ow[root]["kappa"]
        Aow = kernel_matrix(lambda x: K2_exp(x, np.array([r]), np.array([kap_ow])), N_STEPS, h)
        Pow, bow, _ = lq_quadratic(Aow, ETA_TEMP_BPS, RISK_BPS, h)
        out[f"{tag}_naive"] = solve_lq_kkt(Pow, bow, h)[0]
        if tag == "OW":
            out["OW_capaware"] = solve_lq_box(Pow, bow, h, cap)
    out["LQ4_naive"] = solve_lq_kkt(P4, b4, h)[0]
    out["LQ4_capaware"] = solve_lq_box(P4, b4, h, cap)
    return out, eta_ac


def burst_overlay(v_plan, p, cap, h=DT):
    """Execute each p-bin block's planned quantity as fast as the cap allows from the block start."""
    v = np.zeros_like(v_plan)
    for s in range(0, len(v_plan), p):
        qty = h * v_plan[s:s + p].sum()
        for k in range(s, min(s + p, len(v_plan))):
            take = min(cap * h, qty)
            v[k] = take / h
            qty -= take
    return v


def det_cost(mk, v_plan):
    r = simulate(mk, {"p": ScheduleTracker(v_plan)}, n_paths=1, chunk=1)["p"]
    return r


# --------------------------------------------------------------------------------------
# Stage: deterministic
# --------------------------------------------------------------------------------------
def stage_det():
    t0 = time.time()
    c, rho, alpha, diag, ow = default_kernel()
    h = DT
    out = {"meta": {
        "T_day": 1.0, "N_bins": N_STEPS, "bin_minutes": 5.0, "Q0": Q0, "gamma": pm.GAMMA, "tau0_min": pm.TAU0 * MIN_PER_DAY,
        "c_bps_per_day^gamma": c, "eta_temp_bps": ETA_TEMP_BPS, "risk_lambda_sigma2_bps": RISK_BPS,
        "uncapped_vmax": UNCAPPED_VMAX, "liquidity_OU": {"kappa": 5.0, "xi": XI_STOCH, "stationary_std": 0.3},
        "eps_g": 1e-4, "K_term": 2e4, "units": "costs in bps of initial notional; v in Q0/day (TWAP=1)"}}
    out["kernel"] = {"rho": rho, "alpha": alpha, "lift_diag": diag, "ow_match": ow}

    # ---------------- (A) LQ / Fredholm verification, delta = 1, uncapped ----------------
    ver = {}
    A4 = kernel_matrix(lambda x: K2_exp(x, rho, alpha), N_STEPS, h)
    P4, b4, k4 = lq_quadratic(A4, ETA_TEMP_BPS, RISK_BPS, h)
    v_kkt, nu = solve_lq_kkt(P4, b4, h)
    mk1 = make_market(delta=1.0)
    ver["J_kkt_quadform"] = lq_cost(P4, b4, k4, v_kkt)
    ver["J_kkt_statespace"] = schedule_cost_np(mk1, v_kkt)
    ver["abs_diff_quadform_vs_statespace"] = abs(ver["J_kkt_quadform"] - ver["J_kkt_statespace"])
    v_nl, f_nl, _ = solve_nl_schedule(mk1, [np.ones(N_STEPS)])
    ver["J_nl_slsqp_delta1"] = f_nl
    ver["max_abs_v_diff_nl_vs_kkt"] = float(np.max(np.abs(v_nl - v_kkt)))
    # continuous Fredholm limit: refine bins, check Euler-Lagrange constancy at bin midpoints
    conv = []
    for N in (78, 156, 390, 780, 1170):
        hh = 1.0 / N
        A = kernel_matrix(lambda x: K2_exp(x, rho, alpha), N, hh)
        P, b, k = lq_quadratic(A, ETA_TEMP_BPS, RISK_BPS, hh)
        v, nu_N = solve_lq_kkt(P, b, hh)
        J = lq_cost(P, b, k, v)
        # E(t) = int_0^T G(|t-s|)v(s)ds + 2 eta v(t) - 2 risk int_t^T q(u) du  (exact for p.w.-const v)
        tm = (np.arange(N) + 0.5) * hh
        edges = np.arange(N + 1) * hh
        conv_int = np.zeros(N)
        for j in range(N):
            d = tm[j] - edges
            conv_int[j] = np.sum(v * np.abs(np.sign(d[:-1]) * K1_exp(np.abs(d[:-1]), rho, alpha) - np.sign(d[1:]) * K1_exp(np.abs(d[1:]), rho, alpha)))
        qe = Q0 - hh * np.concatenate([[0.0], np.cumsum(v)])
        # int_t^T q(u) du at midpoints (q piecewise linear)
        seg = hh * 0.5 * (qe[:-1] + qe[1:])
        tail = np.concatenate([np.cumsum(seg[::-1])[::-1][1:], [0.0]])
        q_mid = 0.5 * (qe[:-1] + qe[1:])
        half = 0.5 * hh * 0.5 * (q_mid + qe[1:])
        E = conv_int + 2 * ETA_TEMP_BPS * v - 2 * RISK_BPS * (tail + half)
        dev = np.abs(E - nu_N) / abs(nu_N)
        conv.append({"N": N, "J_opt": J, "nu": nu_N, "EL_maxreldev": float(dev.max()), "EL_medreldev": float(np.median(dev)),
                     "v_first": float(v[0]), "v_mid": float(v[N // 2])})
        del A, P
        gc.collect()
    ver["fredholm_convergence"] = conv
    # policy-level lifting error: LQ optimum under the exact power-law kernel vs the 4-mode lift
    Ap = kernel_matrix(lambda x: K2_power(x, c), N_STEPS, h)
    Pp, bp, kp = lq_quadratic(Ap, ETA_TEMP_BPS, RISK_BPS, h)
    v_pow = solve_lq_kkt(Pp, bp, h)[0]
    ver["J_opt_powerlaw_kernel"] = lq_cost(Pp, bp, kp, v_pow)
    ver["J_opt_4mode_kernel"] = ver["J_kkt_quadform"]
    ver["J_powopt_schedule_in_4mode_market"] = lq_cost(P4, b4, k4, v_pow)
    ver["J_twap_powerlaw"] = lq_cost(Pp, bp, kp, np.ones(N_STEPS))
    ver["J_twap_4mode"] = lq_cost(P4, b4, k4, np.ones(N_STEPS))
    out["lq_verification"] = ver
    print(f"[A] LQ verification done {time.time() - t0:.1f}s  quad/ss diff {ver['abs_diff_quadform_vs_statespace']:.2e}")

    # ---------------- (B) deterministic kill test grid ----------------
    rng = np.random.default_rng(7)
    det = {}
    sched = {}
    prev_opt = {}
    for cap in CAPS:
        base, eta_ac = baseline_schedules(cap)
        for delta in DELTAS:
            key = cfg_key(delta, cap)
            mk = make_market(delta=delta, v_max=cap)
            plans = dict(base)
            # OW + tuned burst overlay (steelman heuristic: concavity-agnostic plan, bursty execution)
            best_p, best_c = 1, det_cost(mk, plans["OW_capaware"])["cost_mean"]
            for p in (2, 3, 4, 5, 6):
                cc = det_cost(mk, burst_overlay(plans["OW_capaware"], p, cap))["cost_mean"]
                if cc < best_c:
                    best_p, best_c = p, cc
            plans["OW_burst_overlay"] = burst_overlay(plans["OW_capaware"], best_p, cap) if best_p > 1 else plans["OW_capaware"]
            starts = [np.ones(N_STEPS), plans["LQ4_capaware"], plans["OW_capaware"], plans["OW_burst_overlay"]]
            starts += [v for v in prev_opt.values()]
            if delta < 0.99:
                starts += random_burst_starts(rng, 6, N_STEPS, cap, h)
                v_opt, f_opt, gdiag = solve_nl_global(mk, starts, rng, n_hops=45, periods=(2, 3, 4, 5, 6))
                vals = gdiag["top5"]
            else:
                v_opt, f_opt, vals = solve_nl_schedule(mk, starts[:4])
                gdiag = {"n_multistart": len(vals), "hops": 0, "hops_accepted": 0, "top5": sorted(vals)[:5]}
            prev_opt[delta] = v_opt
            plans["NL_direct_opt"] = v_opt
            costs, parts, executed = {}, {}, {}
            for name in POLICY_ORDER:
                r = det_cost(mk, plans[name])
                costs[name] = r["cost_mean"]
                parts[name] = r["parts_mean"]
                executed[name] = np.asarray(r["mean_v"])
            J = costs["NL_direct_opt"]
            det[key] = {
                "delta": delta, "cap": cap, "costs_bps": costs, "parts_bps": parts,
                "gap_pct_vs_opt": {k: 100 * (v / J - 1) for k, v in costs.items()},
                "IS_bps_excl_risk": {k: sum(v for kk, v in parts[k].items() if kk != "risk") for k in parts},
                "burst_overlay_p": best_p, "n_starts": gdiag["n_multistart"],
                "hops": gdiag["hops"], "hops_accepted": gdiag["hops_accepted"],
                "multistart_best5": gdiag["top5"],
                "burstiness_opt": burstiness(v_opt), "burstiness_OW": burstiness(executed["OW_capaware"]),
            }
            for name in POLICY_ORDER:
                sched[f"det__{key}__{name}"] = executed[name]
            print(f"[B] {key}: opt {J:.3f}  OW_cap {costs['OW_capaware']:.3f} ({det[key]['gap_pct_vs_opt']['OW_capaware']:+.2f}%)"
                  f"  LQ4 {det[key]['gap_pct_vs_opt']['LQ4_naive']:+.2f}%  burstOW {det[key]['gap_pct_vs_opt']['OW_burst_overlay']:+.2f}%"
                  f"  idle {det[key]['burstiness_opt']['idle_frac']:.2f}  t={time.time() - t0:.0f}s")
        out["eta_AC"] = eta_ac
    out["deterministic"] = det

    # ---------------- (C) fine delta sweep (phase diagram) ----------------
    sweep = {}
    for cap in (UNCAPPED_VMAX, 2.0):
        base, _ = baseline_schedules(cap)
        prev = None
        rows = []
        for delta in np.round(np.arange(1.0, 0.4999, -0.05), 3):
            mk = make_market(delta=float(delta), v_max=cap)
            c_ow = det_cost(mk, base["OW_capaware"])["cost_mean"]
            c_lq = det_cost(mk, base["LQ4_capaware"])["cost_mean"]
            c_tw = det_cost(mk, base["TWAP"])["cost_mean"]
            bo_best_v, bo = base["OW_capaware"], c_ow
            for p in (2, 3, 4, 5, 6):
                vp = burst_overlay(base["OW_capaware"], p, cap)
                cp = det_cost(mk, vp)["cost_mean"]
                if cp < bo:
                    bo, bo_best_v = cp, vp
            starts = [np.ones(N_STEPS), base["OW_capaware"], base["LQ4_capaware"], bo_best_v]
            if prev is not None:
                starts.append(prev)
            dk = cfg_key(float(delta), cap)
            if f"det__{dk}__NL_direct_opt" in sched:
                starts.append(sched[f"det__{dk}__NL_direct_opt"])
            if float(delta) <= 0.65:
                starts += random_burst_starts(rng, 4, N_STEPS, cap, h)
                v_opt, f_opt, _ = solve_nl_global(mk, starts, rng, n_hops=25, periods=(2, 3, 4, 5, 6))
            elif float(delta) < 0.99:
                v_opt, f_opt, _ = solve_nl_global(mk, starts, rng, n_hops=6, periods=(2, 3))
            else:
                v_opt, f_opt, _ = solve_nl_schedule(mk, starts[:3])
            prev = v_opt
            rows.append({"delta": float(delta), "J_opt": f_opt, "gap_OW_pct": 100 * (c_ow / f_opt - 1),
                         "gap_LQ4_pct": 100 * (c_lq / f_opt - 1), "gap_TWAP_pct": 100 * (c_tw / f_opt - 1),
                         "gap_OW_burst_overlay_pct": 100 * (bo / f_opt - 1), **burstiness(v_opt)})
            sched[f"sweep__cap{'inf' if cap >= UNCAPPED_VMAX else cap}__d{delta:.2f}"] = v_opt
        sweep["capinf" if cap >= UNCAPPED_VMAX else f"cap{cap:.1f}"] = rows
        print(f"[C] sweep cap={cap} done t={time.time() - t0:.0f}s")
    out["delta_sweep_det"] = sweep
    np.savez_compressed(SCHED_PATH, **sched)
    save_results(out)
    print(f"stage det done in {time.time() - t0:.1f}s  RSS {get_rss_mb():.0f} MB")


# --------------------------------------------------------------------------------------
# Stage: stochastic liquidity Monte Carlo
# --------------------------------------------------------------------------------------
def stage_mc(n_paths=20000, seed=2024):
    t0 = time.time()
    h = DT
    rng = np.random.default_rng(11)
    sched = dict(np.load(SCHED_PATH))
    mc = {}
    # simulator check: MC mean of an open-loop feasible schedule == exact expectation formula
    for cap in CAPS:
        base, _ = baseline_schedules(cap)
        for delta in DELTAS:
            key = cfg_key(delta, cap)
            mk = make_market(delta=delta, v_max=cap, xi_y=XI_STOCH)
            em, es2 = mk.mean_multipliers()
            plans = {k: v for k, v in base.items()}
            plans["OW_burst_overlay"] = sched[f"det__{key}__OW_burst_overlay"]
            # open-loop optimum of the stochastic market (exact: expected cost linear in E[m_k], E[e^{2y_k}])
            starts = [sched[f"det__{key}__NL_direct_opt"], np.ones(N_STEPS), base["OW_capaware"], plans["OW_burst_overlay"]]
            if delta < 0.99:
                starts += random_burst_starts(rng, 4, N_STEPS, cap, h)
                v_ol, f_ol, _ = solve_nl_global(mk, starts, rng, em, es2, n_hops=25, periods=(2, 3, 4, 5, 6))
            else:
                v_ol, f_ol, _ = solve_nl_schedule(mk, starts[:3], em, es2)
            plans["NL_direct_opt"] = v_ol
            pols = {name: ScheduleTracker(plans[name]) for name in POLICY_ORDER}
            # reference for paired differences = NL_direct_opt (first in dict)
            pols = {"NL_direct_opt": pols.pop("NL_direct_opt"), **pols}
            r = simulate(mk, pols, n_paths=n_paths, seed=seed)
            J = r["NL_direct_opt"]["cost_mean"]
            mc[key] = {
                "delta": delta, "cap": cap, "n_paths": n_paths, "seed": seed,
                "exact_openloop_opt_expected_cost": f_ol,
                "costs_bps": {k: v["cost_mean"] for k, v in r.items()},
                "cost_se": {k: v["cost_se"] for k, v in r.items()},
                "paired_diff_vs_NLopt": {k: v["diff_vs_ref_mean"] for k, v in r.items()},
                "paired_diff_se": {k: v["diff_vs_ref_se"] for k, v in r.items()},
                "gap_pct_vs_NLopt": {k: 100 * v["diff_vs_ref_mean"] / J for k, v in r.items()},
                "gap_pct_ci95_halfwidth": {k: 100 * 1.96 * v["diff_vs_ref_se"] / J for k, v in r.items()},
                "parts_bps": {k: v["parts_mean"] for k, v in r.items()},
                "idle_frac": {k: v["idle_frac"] for k, v in r.items()},
                "leftover_mean": {k: v["leftover_mean"] for k, v in r.items()},
            }
            sched[f"mc__{key}__NL_direct_opt"] = v_ol
            print(f"[MC] {key}: NLopt {J:.3f} (exact {f_ol:.3f})  OW_cap gap {mc[key]['gap_pct_vs_NLopt']['OW_capaware']:+.2f}%"
                  f" +- {mc[key]['gap_pct_ci95_halfwidth']['OW_capaware']:.2f}  t={time.time() - t0:.0f}s RSS {get_rss_mb():.0f}MB")
            gc.collect()
    np.savez_compressed(SCHED_PATH, **sched)
    save_results({"stochastic_mc": mc})
    print(f"stage mc done in {time.time() - t0:.1f}s")


# --------------------------------------------------------------------------------------
# Stage: figures
# --------------------------------------------------------------------------------------
def stage_figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shared import OKABE_ITO as OI
    setup_style(dpi=200)
    res = load_results()
    sched = dict(np.load(SCHED_PATH))
    c, rho, alpha, diag, ow = default_kernel()
    os.makedirs(pm.FIG_DIR, exist_ok=True)

    # ---------------- Fig 1: kernel matching ----------------
    tau = np.logspace(-4, 0, 500)
    tmin = tau * MIN_PER_DAY
    Gp = G_power(tau, c)
    G4 = G_exp(tau, rho, alpha)
    Gs = ow["slow"]["kappa"] * np.exp(-ow["slow"]["rho"] * tau)
    Gf = ow["fast"]["kappa"] * np.exp(-ow["fast"]["rho"] * tau)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axs[0]
    ax.loglog(tmin, Gp, color=OI["black"], lw=2.6, label=r"power law $c(\tau+\tau_0)^{-1/2}$")
    ax.loglog(tmin, G4, color=OI["blue"], ls="--", lw=2, label="4-mode Markov lift (true market)")
    for m in range(len(rho)):
        ax.loglog(tmin, alpha[m] * np.exp(-rho[m] * tau), color=OI["sky_blue"], lw=0.9, alpha=0.8,
                  label="individual modes" if m == 0 else None)
    ax.loglog(tmin, Gs, color=OI["vermillion"], lw=2, label=f"matched 1-factor OW (slow root, $t_{{1/2}}$={ow['slow']['half_life_min']:.0f} min)")
    ax.loglog(tmin, Gf, color=OI["orange"], lw=1.4, ls=":", label=f"OW fast root ($t_{{1/2}}$={ow['fast']['half_life_min']:.1f} min)")
    ax.axvline(5, color=OI["gray"], lw=0.8, ls="--")
    ax.set_ylim(1e-1, 2e3)
    ax.set_xlabel(r"lag $\tau$ (minutes)")
    ax.set_ylabel(r"$G(\tau)$  (bps per $Q_0$/day)")
    ax.set_title("Propagator kernels")
    ax.legend(fontsize=7.2, loc="lower left")
    ax = axs[1]
    ax.semilogx(tmin, K1_power(tau, c), color=OI["black"], lw=2.6, label="power law")
    ax.semilogx(tmin, K1_exp(tau, rho, alpha), color=OI["blue"], ls="--", label="4-mode lift")
    ax.semilogx(tmin, ow["slow"]["kappa"] * (-np.expm1(-ow["slow"]["rho"] * tau)) / ow["slow"]["rho"], color=OI["vermillion"], label="OW slow root")
    ax.semilogx(tmin, ow["fast"]["kappa"] * (-np.expm1(-ow["fast"]["rho"] * tau)) / ow["fast"]["rho"], color=OI["orange"], ls=":", label="OW fast root")
    ax.scatter([MIN_PER_DAY], [ow["targets"]["int_0T"]], color="k", zorder=5, s=30, label=r"matched $\int_0^T G$")
    ax.set_xlabel(r"$\tau$ (minutes)")
    ax.set_ylabel(r"$\int_0^\tau G(s)ds$")
    ax.set_title("Cumulative impact (matched at 1 day)")
    ax.legend(fontsize=7.5)
    ax = axs[2]
    ax.semilogx(tmin, 100 * (G4 / Gp - 1), color=OI["blue"], label="4-mode lift vs power law")
    ax.semilogx(tmin, 100 * (Gs / G4 - 1), color=OI["vermillion"], label="OW slow vs 4-mode")
    ax.axhline(0, color="k", lw=0.7)
    ax.axvline(5, color=OI["gray"], lw=0.8, ls="--")
    ax.set_ylim(-100, 150)
    ax.set_xlabel(r"$\tau$ (minutes)")
    ax.set_ylabel("relative error (%)")
    ax.set_title(f"Lift max err {100 * diag['max_rel_err_0_to_T']:.1f}%; OW matched at 5 min & 1 day")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(pm.FIG_DIR, "fig1_kernel_matching_1f_vs_4mode.png"))
    plt.close(fig)

    # ---------------- Fig 2: shortfall gap vs concavity ----------------
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.5))
    sw = res["delta_sweep_det"]
    for ax, (skey, title) in zip(axs[:2], (("capinf", "Deterministic market, no cap"), ("cap2.0", "Deterministic market, cap $v_{max}$=2 (20% part.)"))):
        rows = sw[skey]
        d = np.array([r["delta"] for r in rows])
        ax.plot(d, [r["gap_TWAP_pct"] for r in rows], "o-", color=OI["gray"], label="TWAP")
        ax.plot(d, [r["gap_OW_pct"] for r in rows], "s-", color=OI["vermillion"], label="matched 1-factor OW (cap-aware)")
        ax.plot(d, [r["gap_LQ4_pct"] for r in rows], "^-", color=OI["blue"], label="LQ 4-mode Fredholm")
        ax.plot(d, [r["gap_OW_burst_overlay_pct"] for r in rows], "d--", color=OI["bluish_green"], label="OW + tuned burst overlay")
        ax2 = ax.twinx()
        ax2.bar(d, [r["idle_frac"] for r in rows], width=0.035, color=OI["reddish_purple"], alpha=0.18, label="idle-bin fraction of optimum")
        ax2.set_ylim(0, 1.6)
        ax2.set_ylabel("optimal idle-bin fraction", color=OI["reddish_purple"])
        ax2.grid(False)
        ax.axhspan(0, 3, color=OI["yellow"], alpha=0.25, lw=0, label="KILL band (<=3%)")
        ax.axhline(15, color="k", ls=":", lw=1)
        ax.text(0.52, 15.4, "PASS threshold 15%", fontsize=7.5)
        ax.set_xlabel(r"impact concavity $\delta$")
        ax.set_ylabel("shortfall gap vs optimum (%)")
        ax.set_title(title, fontsize=10.5)
        ax.set_ylim(-0.5, 18)
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        if skey == "capinf":
            ax.legend(fontsize=7.3, loc="upper right")
    ax = axs[2]
    mc = res.get("stochastic_mc", {})
    pinn = res.get("pinn", {})
    caps_lbl = [("inf", "no cap"), ("3.0", "cap 3"), ("2.0", "cap 2"), ("1.5", "cap 1.5")]
    width = 0.2
    xs = np.arange(len(DELTAS))
    for i, (cl, lab) in enumerate(caps_lbl):
        vals, errs = [], []
        for d in DELTAS:
            k = f"d{d:.2f}_cap{cl}"
            if k in mc:
                vals.append(mc[k]["gap_pct_vs_NLopt"]["OW_capaware"])
                errs.append(mc[k]["gap_pct_ci95_halfwidth"]["OW_capaware"])
            else:
                vals.append(np.nan)
                errs.append(0)
        ax.bar(xs + (i - 1.5) * width, vals, width, yerr=errs, capsize=2, label=f"OW vs open-loop opt, {lab}",
               color=[OI["vermillion"], OI["orange"], OI["blue"], OI["bluish_green"]][i], alpha=0.85)
    # overlay PINN results (OW gap vs best policy incl. PINN feedback), if present
    for pk, pv in pinn.items():
        if not pv.get("stochastic"):
            continue
        if "gap_OW_vs_best_pct" in pv:
            xi = list(DELTAS).index(pv["delta"]) if pv["delta"] in DELTAS else None
            if xi is not None:
                capi = [c_[0] for c_ in caps_lbl].index("inf" if pv["cap"] >= UNCAPPED_VMAX else f"{pv['cap']:.1f}")
                ax.scatter([xs[xi] + (capi - 1.5) * width], [pv["gap_OW_vs_best_pct"]], marker="*", s=110, color="k", zorder=6,
                           label="OW vs best incl. HJB-PINN feedback" if "pinn_lbl" not in locals() else None)
                pinn_lbl = True  # noqa: F841
    ax.axhspan(0, 3, color=OI["yellow"], alpha=0.25, lw=0)
    ax.axhline(15, color="k", ls=":", lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([rf"$\delta$={d}" for d in DELTAS])
    ax.set_ylabel("matched-OW shortfall gap (%)")
    ax.set_title("Stochastic liquidity market (MC, 95% CI, CRN)", fontsize=10.5)
    ax.legend(fontsize=7.2, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(pm.FIG_DIR, "fig2_shortfall_gap_concavity_sweep.png"))
    plt.close(fig)

    # ---------------- Fig 3: schedules U-shape vs bursts ----------------
    fig = plt.figure(figsize=(15.5, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
    tmid = (np.arange(N_STEPS) + 0.5) * DT * 6.5   # hours
    for i, d in enumerate(DELTAS):
        ax = fig.add_subplot(gs[0, i])
        k = cfg_key(d, 2.0)
        ax.bar(tmid, sched[f"det__{k}__NL_direct_opt"], width=DT * 6.5 * 0.9, color=OI["blue"], alpha=0.55, label="optimal (direct NL KKT)")
        ax.step(tmid, sched[f"det__{k}__OW_capaware"], where="mid", color=OI["vermillion"], lw=1.8, label="matched OW (cap-aware)")
        ax.step(tmid, sched[f"det__{k}__LQ4_naive"], where="mid", color=OI["black"], lw=1.0, ls="--", label="LQ 4-mode Fredholm (executed)")
        g = res["deterministic"][k]["gap_pct_vs_opt"]["OW_capaware"]
        ax.set_title(rf"$\delta$={d}, cap 2: OW gap {g:+.2f}%", fontsize=10.5)
        ax.set_xlabel("time of day (h)")
        ax.set_ylabel(r"rate $v$ ($Q_0$/day)")
        ax.set_ylim(0, 2.45)
        if i == 0:
            ax.legend(fontsize=7.5, loc="upper center")
    # phase diagram heat map
    ax = fig.add_subplot(gs[1, 0:2])
    ds = [r["delta"] for r in res["delta_sweep_det"]["cap2.0"]]
    Mx = np.array([sched[f"sweep__cap2.0__d{d:.2f}"] for d in ds])
    im = ax.imshow(Mx, aspect="auto", cmap="viridis", origin="lower", extent=[0, 6.5, ds[0] + 0.025, ds[-1] - 0.025])
    ax.set_xlabel("time of day (h)")
    ax.set_ylabel(r"concavity $\delta$")
    ax.set_title(r"Optimal schedule vs $\delta$ (cap 2): smooth U/front-loaded $\rightarrow$ on/off burst clustering", fontsize=10.5)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label(r"$v^*(t)$")
    ax = fig.add_subplot(gs[1, 2])
    pinn_s = None
    for pk, pv in pinn.items():
        if pv.get("stochastic") and abs(pv.get("delta", 0) - 0.5) < 1e-9 and pv.get("sample_v_pinn"):
            pinn_s = pv
            break
    if pinn_s is not None:
        for j, vv in enumerate(pinn_s["sample_v_pinn"][:3]):
            ax.step(tmid, np.asarray(vv) + 2.4 * j, where="mid", lw=1.1, color=OI["blue"], label="HJB-PINN feedback paths (offset)" if j == 0 else None)
        ax.step(tmid, np.asarray(pinn_s["mean_v_pinn"]) + 7.2, where="mid", color=OI["black"], lw=1.5, label="PINN mean rate (+7.2)")
        ax.step(tmid, np.asarray(pinn_s["mean_v_OW"]) + 7.2, where="mid", color=OI["vermillion"], lw=1.3, label="OW rate (+7.2)")
        ax.set_title(rf"Stochastic market, $\delta$=0.5 cap {pinn_s['cap']:.0f}: feedback bursts", fontsize=10.5)
        ax.legend(fontsize=7, loc="upper right")
    else:
        ax.text(0.5, 0.5, "PINN results not yet available", ha="center", transform=ax.transAxes)
    ax.set_xlabel("time of day (h)")
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(pm.FIG_DIR, "fig3_optimal_trading_schedules_u_vs_burst.png"))
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="det", choices=["det", "mc", "figs"])
    ap.add_argument("--paths", type=int, default=20000)
    args = ap.parse_args()
    if args.stage == "det":
        stage_det()
    elif args.stage == "mc":
        stage_mc(n_paths=args.paths)
    else:
        stage_figs()
