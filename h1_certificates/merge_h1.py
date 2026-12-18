"""Merge Part 1 + Part 2 (equal-wall-clock kill test) + ablations into results_h1.json, produce figures 2-6 and
markdown tables (cache/report_tables.md) used by REPORT_H1.md.

Pre-registered verdict rule per case (fixed BEFORE looking at the grid results):
  width ranking uses the PRIMARY certificate [L^gb, U^Fenchel_gb] (95%) at equal CPU-seconds.
  PASS        : the PINN has the narrowest certified width at BOTH of the two largest budgets
  CONDITIONAL : the PINN is narrowest at exactly one of them, or is within x1.25 of the narrowest
                certified width at the largest budget
  KILL        : otherwise (some classical method is clearly narrower at the largest budgets)
"""
from __future__ import annotations

import json
import os

import numpy as np

import benchmark_5d_10d as bm
from killtest_core import METHODS, LABEL, BPS

HERE = bm.HERE
CACHE, KT, FIG = bm.CACHE, bm.KT, bm.FIG
# validated categorical palette (light surface), fixed order; markers are the secondary encoding
COL = {"pinn": "#257de0", "lsq3": "#f47230", "lsmc2": "#00b894", "lsmc3": "#f2a600", "picard1": "#ee7fac",
       "picard2": "#008a17", "proxy": "#6a4ce2", "zero": "#6a4ce2"}
MRK = {"pinn": "o", "lsq3": "s", "lsmc2": "^", "lsmc3": "v", "picard1": "D", "picard2": "P", "proxy": "X",
       "zero": "X"}
CASE_GRID = [["A_d5_g1", "B_d5_g1", "B_d10_g1", "C_d5_g1", "C_d10_g1"],
             ["A_d5_g2", "B_d5_g2", "B_d10_g2", "C_d5_g2", "C_d10_g2"]]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def jl(p):
    return bm.jload(p)


EXT_B = [300]          # extended-budget probe: plotted, reported, NOT used by the pre-registered verdict


def runs_of(key, extended=False):
    out = {}
    for B in list(bm.BUDGETS[bm.CASES[key][0]]) + (EXT_B if extended else []):
        for m in METHODS:
            o = jl(os.path.join(KT, f"{key}_B{int(B)}_{m}.json"))
            if o is not None:
                out.setdefault(m, {})[int(B)] = o
    return out


def verdict(per_budget, budgets):
    """per_budget: {B: {method: width}} -> (verdict, detail)."""
    bs = [b for b in budgets if b in per_budget and "pinn" in per_budget[b]]
    if len(bs) < 2:
        return "INCOMPLETE", {}
    top = bs[-2:]
    win = {b: min(per_budget[b], key=per_budget[b].get) for b in top}
    best_cl = {b: min(w for m, w in per_budget[b].items() if m != "pinn") for b in top}
    ratio_last = best_cl[top[-1]] / per_budget[top[-1]]["pinn"]
    n_win = sum(win[b] == "pinn" for b in top)
    if n_win == 2:
        v = "PASS"
    elif n_win == 1 or ratio_last >= 1 / 1.25:
        v = "CONDITIONAL"
    else:
        v = "KILL"
    return v, dict(winners={str(b): win[b] for b in top}, best_classical_over_pinn_at_max=ratio_last)


def style_ax(ax):
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.grid(True, which="minor", color=GRID, lw=0.3, alpha=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=INK2, labelsize=8.5)


def plain_log_ticks(ax, x=True, y=True):
    """Readable log axes: ticks at 1-2-5 (y) / budget-like values (x), printed as plain numbers."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, LogLocator
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    if x:
        lo, hi = ax.get_xlim()
        ticks = [t for t in [1, 2, 5, 10, 15, 20, 30, 45, 60, 90, 150, 300, 600] if lo <= t <= hi]
        if len(ticks) < 2:                       # narrow range: plain ticks at lo / mid / hi
            ticks = [float(f"{v:.2g}") for v in np.geomspace(lo * 1.02, hi / 1.02, 3)]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(fmt)
        ax.xaxis.set_minor_formatter(NullFormatter())
    if y:
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.set_minor_formatter(NullFormatter())


def pareto(points):
    fr, best = [], np.inf
    for t, w in sorted(points):
        if w < best:
            best = w
            fr.append((t, w))
    return fr


def merge():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shared import setup_style
    setup_style()
    plt.rcParams.update({"axes.titlesize": 10.5, "axes.labelsize": 9.5, "font.size": 9.5})
    res = dict(hypothesis="H1: exact non-nested Ito-Fenchel error certificates for high-dimensional semilinear "
                          "financial PDEs (XVA + WWR)",
               protocol=dict(
                   budget="equal CPU-seconds: every method runs in ONE single-threaded process (OMP/OPENBLAS/XLA = 1); "
                          "budget B wall seconds = B CPU-seconds, measured from method start incl. pilots, fitting, "
                          "training, JIT compilation and certification",
                   certificate="primary [L^gb, U^Fenchel_gb] (95%: lower CI of lower bound, upper CI of upper bound); "
                               "identical engine for every method",
                   reference="intersection of the 99.9% versions of all certificates of a case",
                   notional=bm.CASES and 100.0, bps="1 bp = 0.01 price units on notional 100",
                   mc_batch="<= 4000 paths per batch (Welford streaming)"),
               )
    res["part1_1d_verification"] = jl(os.path.join(CACHE, "part1_merged.json"))
    res["unit_tests"] = dict(generator_tests=jl(os.path.join(CACHE, "generator_tests.json")),
                             rich_free_pinn_picard=jl(os.path.join(CACHE, "test_rich_and_picard.json")))
    cases = {}
    md = []
    for key in bm.CASES:
        R = runs_of(key)
        if not R:
            continue
        reg, d, payn = bm.CASES[key]
        allr = [o for m in R.values() for o in m.values()]
        ref = bm.reference(allr)
        budgets = [int(b) for b in bm.BUDGETS[reg]]
        per_b = {}
        rows = []
        for m, rb in R.items():
            for B, o in rb.items():
                per_b.setdefault(B, {})[m] = o["width_bps"]
                ov = bool(o["cert"][0] <= ref["hi"] and o["cert"][1] >= ref["lo"])
                rows.append(dict(method=m, label=LABEL[m], budget_s=B, cert=o["cert"], width_bps=o["width_bps"],
                                 half_ci_bps=o["half_ci_bps"], bias_part_bps=max(o["width_bps"] - o["half_ci_bps"], 0.0),
                                 u0=o["u0"], cpu_s=o["process_cpu_s"], wall_s=o["total_time_s"], n_paths=o["n_paths"],
                                 var_reduction=o.get("var_reduction"), overlaps_reference=ov,
                                 raw_width_bps=o.get("w_cert_gb_raw_bps"), partI_band_width_bps=o.get("w_cert_band_F_bps"),
                                 raw_ito_width_bps=o.get("w_cert_raw_bps"), viol_gb=o.get("viol_gb"), viol=o.get("viol"),
                                 Lambda=o.get("Lambda"), mean_abs_residual=o.get("mean_abs_residual"),
                                 gb_uncertified_occupation=o.get("gb_uncertified_occupation"),
                                 point_estimate=o.get("point_estimate"), overrun=o.get("overrun"),
                                 train_steps=(o.get("train") or {}).get("steps")))
        lam = np.mean([o["Lambda"] for o in allr if o.get("Lambda")])
        v, det = verdict(per_b, budgets)
        win = {str(B): min(per_b[B], key=per_b[B].get) for B in sorted(per_b)}
        cases[key] = dict(regime=reg, d=d, payoff=payn, Lambda=float(lam), reference=ref, verdict=v, verdict_detail=det,
                          winners=win, n_no_overlap=int(sum(not r["overlaps_reference"] for r in rows)), runs=rows,
                          width_table={str(B): per_b[B] for B in sorted(per_b)})
    res["part2_5d_10d"] = dict(cases=cases)
    ext = {}
    for key in bm.CASES:
        for m, rb in runs_of(key, extended=True).items():
            for B, o in rb.items():
                if B in EXT_B:
                    ext.setdefault(key, {}).setdefault(str(B), {})[m] = dict(
                        cert=o["cert"], width_bps=o["width_bps"], half_ci_bps=o["half_ci_bps"], cpu_s=o["process_cpu_s"],
                        wall_s=o["total_time_s"], n_paths=o["n_paths"], u0=o["u0"],
                        train_steps=(o.get("train") or {}).get("steps"))
    res["part2_5d_10d"]["extended_budget_probe"] = ext

    # ---------------------------------------------------------------- phase diagram data
    phase = []
    for i, (d, T, s) in enumerate(bm.PHASE_POINTS):
        ws, lam, rr = {}, [], {}
        for m in METHODS:
            o = jl(os.path.join(KT, f"phase{i}_{m}.json"))
            if o is not None:
                ws[m] = o["width_bps"]
                rr[m] = dict(cert=o["cert"], width_bps=o["width_bps"], half_ci_bps=o["half_ci_bps"],
                             cpu_s=o["process_cpu_s"])
                if o.get("Lambda"):
                    lam.append(o["Lambda"])
        if "pinn" not in ws or len(ws) < 2:
            continue
        best_cl = min((w, m) for m, w in ws.items() if m != "pinn")
        phase.append(dict(i=i, d=d, T=T, scale=s, Lambda=float(np.mean(lam)), winner=min(ws, key=ws.get),
                          best_classical=best_cl[1], ratio=best_cl[0] / ws["pinn"], widths=ws, runs=rr,
                          reference=bm.reference([jl(os.path.join(KT, f"phase{i}_{m}.json")) for m in ws])))
    res["part2_5d_10d"]["phase"] = phase
    res["part2_5d_10d"]["ood"] = {p: jl(os.path.join(CACHE, f"part2_ood_{p}.json")) for p in ("a", "b")}
    res["part2_5d_10d"]["dtcheck"] = jl(os.path.join(CACHE, "part2_dtcheck.json"))
    res["no_closed_form_ablation"] = jl(os.path.join(CACHE, "part2_no_closed_form.json"))
    res["legacy_part2_quick_baselines_1thread"] = "cache/part2_base_*.json (superseded by the equal-budget grid)"
    with open(os.path.join(HERE, "results_h1.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)

    # ================================================================ FIG 2: Pareto frontiers
    fig, axs = plt.subplots(2, 5, figsize=(21, 8.6))
    for r_, row in enumerate(CASE_GRID):
        for c_, key in enumerate(row):
            ax = axs[r_, c_]
            style_ax(ax)
            if key not in cases:
                ax.set_visible(False)
                continue
            R = runs_of(key, extended=True)
            pts = []
            for m in METHODS:
                if m not in R:
                    continue
                xs = [R[m][B]["process_cpu_s"] for B in sorted(R[m])]
                ys = [max(R[m][B]["width_bps"], 1e-3) for B in sorted(R[m])]
                pts += list(zip(xs, ys))
                ax.plot(xs, ys, color=COL[m], lw=2.0, marker=MRK[m], ms=7, mec="white", mew=1.0,
                        label=LABEL[m], zorder=3 if m == "pinn" else 2)
            fr = pareto(pts)
            ax.step([f[0] for f in fr], [f[1] for f in fr], where="post", color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1,
                    label="Pareto frontier")
            cs = cases[key]
            ax.axhline(max(cs["reference"]["width_bps"], 1e-3), color=INK2, lw=0.8, ls=":", zorder=1,
                       label="reference band (99.9% intersection)")
            ax.set_xscale("log"); ax.set_yscale("log")
            plain_log_ticks(ax)
            ax.set_title(f"{key}   $\\Lambda$={cs['Lambda']:.2f}   verdict: {cs['verdict']}", color=INK)
            if c_ == 0:
                ax.set_ylabel("certified 95% width [bp of notional]")
            if r_ == 1:
                ax.set_xlabel("CPU-seconds (1 thread, all-inclusive)")
    h, l = axs[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=9, fontsize=9, frameon=False)
    fig.suptitle("Fig. 2  Equal-CPU Pareto frontiers: certified [L$^{gb}$, U$^{Fenchel}_{gb}$] width vs CPU-seconds "
                 "(row 1: basket swap g1, row 2: max-spread g2; A mild, B strong XVA+WWR, C stress)",
                 fontsize=12, color=INK)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig2_pareto_frontier_5d_10d.png"), dpi=170)
    plt.close(fig)

    # ================================================================ FIG 3: phase diagram
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.9))
    cat = {"pinn": "pinn", "lsq3": "lsq3", "lsmc2": "lsmc2", "lsmc3": "lsmc3", "picard1": "picard1",
           "picard2": "picard2", "proxy": "proxy"}
    main_pts = []
    for key, cs in cases.items():
        for B in ("15", "90"):
            wt = cs["width_table"].get(B)
            if wt and "pinn" in wt and len(wt) > 2:
                bc = min(w for m, w in wt.items() if m != "pinn")
                main_pts.append(dict(key=key, d=cs["d"], T=bm.CASES and {"A": 1.0, "B": 5.0, "C": 10.0}[cs["regime"]],
                                     Lambda=cs["Lambda"], winner=min(wt, key=wt.get), ratio=bc / wt["pinn"], B=int(B),
                                     payoff=cs["payoff"]))
    for j, d in enumerate([5, 10]):
        ax = axs[j]
        style_ax(ax)
        for p in phase:
            if p["d"] != d:
                continue
            ax.scatter(p["T"], p["Lambda"], s=150, color=COL[cat[p["winner"]]], marker=MRK[cat[p["winner"]]],
                       edgecolor="white", lw=1.2, zorder=3)
            ax.annotate(f"{p['ratio']:.2g}x", (p["T"], p["Lambda"]), textcoords="offset points", xytext=(9, -3),
                        fontsize=8, color=INK)
        for p in main_pts:
            if p["d"] != d or p["B"] != 15:
                continue
            ax.scatter(p["T"] * (1.08 if p["payoff"] == "g2" else 0.93), p["Lambda"], s=210, color=COL[p["winner"]],
                       marker="*", edgecolor=INK, lw=0.6, zorder=4)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("maturity T [years]"); ax.set_ylabel(r"$\Lambda = E\int_0^T \alpha_+(X_t)\,dt$")
        ax.set_title(f"d = {d}: winner at equal 15 CPU-s (label: best classical width / PINN width)")
    for m in METHODS:
        axs[0].scatter([], [], color=COL[m], marker=MRK[m], s=70, label=LABEL[m] + " wins")
    axs[0].scatter([], [], color="white", edgecolor=INK, marker="*", s=120, label="main-grid case (g1 / g2), 15 s")
    axs[0].legend(fontsize=8, loc="upper left", frameon=False)
    ax = axs[2]
    style_ax(ax)
    for d, mk in [(5, "o"), (10, "s")]:
        pp = [p for p in phase if p["d"] == d]
        ax.scatter([p["Lambda"] for p in pp], [p["ratio"] for p in pp], marker=mk, s=60, color=COL["pinn"],
                   edgecolor="white", lw=1, label=f"phase grid d={d} (15 s)")
        mp = [p for p in main_pts if p["d"] == d and p["B"] == 90]
        ax.scatter([p["Lambda"] for p in mp], [p["ratio"] for p in mp], marker=mk, s=70, facecolor="none",
                   edgecolor=INK, lw=1.2, label=f"main grid d={d} (90 s)")
        mp = [p for p in main_pts if p["d"] == d and p["B"] == 15]
        ax.scatter([p["Lambda"] for p in mp], [p["ratio"] for p in mp], marker=mk, s=60, color=COL["lsq3"],
                   edgecolor="white", lw=1, label=f"main grid d={d} (15 s)")
    ax.axhline(1.0, color=INK, lw=0.9, ls=(0, (4, 3)))
    ax.text(ax.get_xlim()[0] if False else 0.02, 1.04, "PINN tighter above", transform=ax.get_yaxis_transform(),
            fontsize=8, color=INK2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\Lambda$"); ax.set_ylabel("best classical width / PINN width")
    ax.set_title("PINN + Ito-Fenchel advantage vs nonlinearity strength")
    ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Fig. 3  Regime phase diagram in (T, $\\Lambda$, d) at equal CPU budget: which method certifies "
                 "the tightest interval", fontsize=12, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(FIG, "fig3_regime_phase_diagram.png"), dpi=170)
    plt.close(fig)

    # ================================================================ FIG 4: SR 11-7
    oods = [res["part2_5d_10d"]["ood"][p] for p in ("a", "b") if res["part2_5d_10d"]["ood"].get(p)]
    if oods:
        fig, axs = plt.subplots(len(oods), 2, figsize=(17, 5.6 * len(oods)), squeeze=False,
                                gridspec_kw=dict(width_ratios=[1.45, 1]))
        for i, o in enumerate(oods):
            ax = axs[i, 0]
            style_ax(ax)
            tests = o["tests"]
            for j, t in enumerate(tests):
                r0, r1 = t["ref"]
                ax.fill_between([j - 0.42, j + 0.42], [r0 * BPS] * 2, [r1 * BPS] * 2, color="#bdbdbd", lw=0, zorder=1)
                ax.plot([j, j], [t["cert_raw"][0] * BPS, t["cert_raw"][1] * BPS], color="#ee7fac", lw=8, alpha=0.45,
                        solid_capstyle="butt", zorder=2)
                ax.plot([j, j], [t["cert"][0] * BPS, t["cert"][1] * BPS], color=COL["pinn"], lw=3, zorder=3)
                ax.scatter(j, t["u0"] * BPS, color=INK, marker="x", s=36, zorder=4)
            ax.set_xticks(range(len(tests)))
            ax.set_xticklabels([t["name"] for t in tests], rotation=30, ha="right", fontsize=8.3)
            ax.set_yscale("symlog", linthresh=50.0)
            ax.set_ylabel("value [bp of notional]")
            ax.set_title(f"{o['case']}: raw Ito [L,U] (pink), primary certificate (blue), "
                         f"$u_\\theta(0)$ (x), reference band (grey)")
            ax = axs[i, 1]
            style_ax(ax)
            xs = [max(t["true_err_lower_bps"], 0.03) for t in tests]
            ys = [max(t["claimed_err_bps"], 0.03) for t in tests]
            ax.scatter(xs, ys, color=[COL["pinn"] if t["overlaps_ref"] else "#ec4647" for t in tests], s=60,
                       edgecolor="white", lw=1, zorder=3)
            for j, t in enumerate(tests):
                ax.annotate(t["name"], (xs[j], ys[j]), fontsize=7.4, textcoords="offset points",
                            xytext=(5, 4 if j % 2 == 0 else -9), color=INK2)
            lim = [0.03, max(30.0, 3 * max(ys))]
            ax.plot(lim, lim, color=INK, lw=0.9, ls=(0, (4, 3)), label="claimed = true (below: understated)")
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel(r"certified lower bound on $|u_\theta(0)-u^*|$ [bp] (0 shown at 0.03)")
            ax.set_ylabel(r"error claimed by certificate  max$(u_0-L,\;U-u_0)$ [bp]")
            ax.set_title(f"containment violations: {o['containment_violations']} / {len(tests)}   "
                         f"never understates: {o['all_never_understate']}")
            ax.legend(fontsize=8.5, loc="upper left", frameon=False)
        fig.suptitle("Fig. 4  SR 11-7 failure detection: corrupted / under-trained / misspecified / out-of-distribution "
                     "PINNs -> the certificate widens honestly, never excludes u*", fontsize=12, color=INK)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(os.path.join(FIG, "fig4_sr11_7_ood_failure_detection.png"), dpi=170)
        plt.close(fig)

    # ================================================================ FIG 5: no closed form
    ncf = res["no_closed_form_ablation"]
    if ncf and ncf.get("cases"):
        cl = list(ncf["cases"])
        fig, axs = plt.subplots(1, len(cl), figsize=(6.2 * len(cl), 5.2), squeeze=False)
        for ax, case in zip(axs[0], cl):
            style_ax(ax)
            cs = ncf["cases"][case]
            byM = {}
            for r in cs["runs"]:
                byM.setdefault(r["method"], []).append(r)
            for m, rr in byM.items():
                rr = sorted(rr, key=lambda z: z["budget_s"])
                ax.plot([z["process_cpu_s"] for z in rr], [z["width_bps"] for z in rr], color=COL[m], marker=MRK[m],
                        lw=2, ms=7, mec="white", label=LABEL[m] + (" (free)" if m in ("pinn", "lsq3", "lsmc2", "lsmc3") else ""))
            mk = {"B_d5_g2nf": "B_d5_g2", "C_d10_g2nf": "C_d10_g2"}.get(case)
            if mk and mk in cases:
                pw = [(r["cpu_s"], r["width_bps"]) for r in cases[mk]["runs"] if r["method"] == "pinn"]
                pw.sort()
                ax.plot([p[0] for p in pw], [p[1] for p in pw], color=COL["pinn"], lw=1.2, ls=(0, (3, 2)), alpha=0.8,
                        label="PINN with closed-form anchor (main grid)")
            ax.set_xscale("log"); ax.set_yscale("log")
            plain_log_ticks(ax)
            ttl = case + ("" if not cs.get("main_grid_reference") else
                          f"  (cross-check vs main-grid ref: {sum(r.get('overlaps_main_reference', True) for r in cs['runs'])}"
                          f"/{len(cs['runs'])} overlap)")
            ax.set_title(ttl, fontsize=9.5)
            ax.set_xlabel("CPU-seconds (1 thread)"); ax.set_ylabel("certified 95% width [bp]")
        axs[0, 0].legend(fontsize=7.8, frameon=False)
        fig.suptitle("Fig. 5  No closed-form clean price (formula forbidden for every method): raw Ito envelope + Fenchel",
                     fontsize=12, color=INK)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(os.path.join(FIG, "fig5_no_closed_form_ablation.png"), dpi=170)
        plt.close(fig)

    # ================================================================ FIG 6: time-step refinement
    dtc = res["part2_5d_10d"]["dtcheck"]
    if dtc:
        keys = list(dtc)
        fig, axs = plt.subplots(1, len(keys), figsize=(6.0 * len(keys), 4.8), squeeze=False)
        for ax, key in zip(axs[0], keys):
            style_ax(ax)
            for nm, rows in dtc[key]["candidates"].items():
                rows = [r for r in rows if r["n_steps"] != 4 * dtc[key]["N_production"]]
                dts = [r["dt"] for r in rows]
                for k, ls in [("Lgb", "-"), ("Fgb", (0, (3, 2)))]:
                    ax.errorbar(dts, [abs(r[f"d{k}_vs_4N_bps"]) + 1e-4 for r in rows],
                                yerr=[2 * r[f"d{k}_vs_4N_se_bps"] for r in rows], color=COL.get(nm, INK), ls=ls,
                                marker=MRK.get(nm, "o"), ms=6, lw=1.6, capsize=2,
                                label=f"{LABEL.get(nm, nm)}: |shift of {'L^gb' if k == 'Lgb' else 'U^F_gb'}|")
            ax.axvline(bm.xm.REGIMES[key[0]]["T"] / dtc[key]["N_production"], color=INK2, lw=0.8, ls=":")
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel("time step dt [years] (dotted: production grid)")
            ax.set_ylabel("|bound(dt) - bound(dt/4N grid)| [bp]  (+-2 SE, CRN)")
            ax.set_title(key)
        axs[0, 0].legend(fontsize=7.4, frameon=False)
        fig.suptitle("Fig. 6  Time-discretisation bias of the certificate estimators (common random numbers, paired)",
                     fontsize=12, color=INK)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(os.path.join(FIG, "fig6_time_step_refinement.png"), dpi=170)
        plt.close(fig)

    # ================================================================ markdown tables
    md.append("| case | Lambda | B (s) | method | certified [L, U] | width (bp) | of which 95% CI (bp) | CPU-s | "
              "paths | VR factor | overlaps ref |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for key, cs in cases.items():
        for r in sorted(cs["runs"], key=lambda z: (z["budget_s"], METHODS.index(z["method"]))):
            vr = r["var_reduction"]
            md.append(f"| {key} | {cs['Lambda']:.2f} | {r['budget_s']} | {r['label']} | "
                      f"[{r['cert'][0]:.4f}, {r['cert'][1]:.4f}] | {r['width_bps']:.2f} | {r['half_ci_bps']:.2f} | "
                      f"{r['cpu_s']:.1f} | {r['n_paths']} | {'' if vr is None else f'{vr:.0f}'} | "
                      f"{'yes' if r['overlaps_reference'] else 'NO'} |")
    # compact verdict table: per case and budget, PINN vs best classical
    md2 = ["| case | d | regime | payoff | Lambda | B (s) | PINN width (bp) | best classical (bp) | best classical method | "
           "classical / PINN | winner | verdict |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, cs in cases.items():
        for B, wt in cs["width_table"].items():
            if "pinn" not in wt:
                continue
            bm_, bw = min(((m, w) for m, w in wt.items() if m != "pinn"), key=lambda z: z[1])
            md2.append(f"| {key} | {cs['d']} | {cs['regime']} | {cs['payoff']} | {cs['Lambda']:.2f} | {B} | "
                       f"{wt['pinn']:.2f} | {bw:.2f} | {LABEL[bm_]} | {bw / wt['pinn']:.2f} | "
                       f"{LABEL[min(wt, key=wt.get)]} | {cs['verdict']} |")
    # CPU accounting: process CPU-seconds actually consumed per nominal budget second, per method
    acc = {}
    for cs in cases.values():
        for r in cs["runs"]:
            acc.setdefault(r["method"], []).append(r["cpu_s"] / r["budget_s"])
    cpu_acc = {m: dict(mean_cpu_over_budget=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v)), n=len(v))
               for m, v in acc.items()}
    res["part2_5d_10d"]["cpu_accounting"] = cpu_acc
    res["part2_5d_10d"]["pathwise_order_violations_gb_total"] = int(sum((r.get("viol_gb") or 0) for cs in cases.values()
                                                                        for r in cs["runs"]))
    res["part2_5d_10d"]["n_runs_total"] = int(sum(len(cs["runs"]) for cs in cases.values()))
    res["part2_5d_10d"]["n_runs_missing_reference"] = int(sum(cs["n_no_overlap"] for cs in cases.values()))
    with open(os.path.join(HERE, "results_h1.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    md3 = ["| method | mean CPU-s / budget-s | min | max | runs |", "|---|---|---|---|---|"]
    for m in METHODS:
        if m in cpu_acc:
            a = cpu_acc[m]
            md3.append(f"| {LABEL[m]} | {a['mean_cpu_over_budget']:.2f} | {a['min']:.2f} | {a['max']:.2f} | {a['n']} |")
    md5 = ["| case | B (s) | train steps | u_theta(0) | raw Ito [L, U] (bp) | raw gen.-band Ito [L^gb, U^gb] (bp) | "
           "switching band + Fenchel [L^band, U^F] (bp) | PRIMARY [L^gb, U^F_gb] (bp) | VR factor | path. viol. |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for key, cs in cases.items():
        for r in sorted([r for r in cs["runs"] if r["method"] == "pinn"], key=lambda z: z["budget_s"]):
            md5.append(f"| {key} | {r['budget_s']} | {r['train_steps']} | {r['u0']:.4f} | {r['raw_ito_width_bps']:.2f} | "
                       f"{r['raw_width_bps']:.2f} | {r['partI_band_width_bps']:.2f} | {r['width_bps']:.2f} | "
                       f"{r['var_reduction']:.0f} | {r['viol_gb']} |")
    md4 = ["| case | B (s) | method | certified [L, U] | width (bp) | of which 95% CI (bp) | CPU-s |", "|---|---|---|---|---|---|---|"]
    for key, eb in ext.items():
        for B, mm in eb.items():
            for m in METHODS:
                if m in mm:
                    o = mm[m]
                    md4.append(f"| {key} | {B} | {LABEL[m]} | [{o['cert'][0]:.4f}, {o['cert'][1]:.4f}] | {o['width_bps']:.2f} | "
                               f"{o['half_ci_bps']:.2f} | {o['cpu_s']:.1f} |")
    with open(os.path.join(CACHE, "report_tables.md"), "w") as fh:
        fh.write("## Extended-budget probe (not in verdict)\n\n" + "\n".join(md4) + "\n\n")
    with open(os.path.join(CACHE, "report_tables.md"), "a") as fh:
        fh.write("## PINN certificate variants\n\n" + "\n".join(md5) + "\n\n")
        fh.write("## Verdict table\n\n" + "\n".join(md2) + "\n\n## CPU accounting\n\n" + "\n".join(md3)
                 + "\n\n## Full run table\n\n" + "\n".join(md) + "\n")
    print("merged:", {k: (v["verdict"], v["winners"]) for k, v in cases.items()})
    print("phase:", [(p["d"], p["T"], p["scale"], round(p["Lambda"], 3), p["winner"], round(p["ratio"], 2)) for p in phase])
