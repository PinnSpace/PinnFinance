#!/usr/bin/env python
"""Aggregate Part A (5D/10D Bermudan max-call, rho in {0, 0.3}) and Part B (1D/5D UVM-BSB) results
into results_h7.json and generate the 3 publication figures.

Equal-budget convention (Part A): the zero-nested PINN pipeline cost per S0 is
    B_PINN = (CPU-s of training + CPU-s of evaluation at all 3 S0) / 3   (training is shared by the 3 S0)
and the LSMC + nested Andersen-Broadie baseline receives the SAME CPU-seconds per S0 (regression +
pilots + lower bound + nested dual).  Matching CPU-seconds == equal wall-clock under ideal 2-thread
parallelisation of the (embarrassingly parallel) MC baseline; wall-clock seconds are reported as well.
Primary metric: 95% bracket width  W95 = (U + 1.96 se_U) - (L - 1.96 se_L).
"""
import os
import sys
import json

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import setup_style, OKABE_ITO  # noqa: E402

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402


def plain_log_ticks(ax, which="both"):
    fmt_ = FuncFormatter(lambda v, _: f"{v:g}")
    axes_ = [ax.xaxis, ax.yaxis] if which == "both" else ([ax.xaxis] if which == "x" else [ax.yaxis])
    for a in axes_:
        a.set_major_formatter(fmt_)
        a.set_minor_formatter(NullFormatter())

H7 = "/home/stoch/Desktop/PINNS/h7_nonlinear_duals"
FIG = os.path.join(H7, "figures")
os.makedirs(FIG, exist_ok=True)

CFGS = ["d5_rho0", "d5_rho03", "d10_rho0", "d10_rho03"]
CFG_LABEL = {"d5_rho0": "5D, ρ=0", "d5_rho03": "5D, ρ=0.3", "d10_rho0": "10D, ρ=0", "d10_rho03": "10D, ρ=0.3"}
S0S = ["90", "100", "110"]
# Literature point estimates (rho = 0 only): Becker-Cheridito-Jentzen (2019) / Andersen-Broadie (2004) consensus
REFERENCE = {
    "d5_rho0": {"90": 16.64, "100": 26.16, "110": 36.77},
    "d10_rho0": {"90": 26.24, "100": 38.34, "110": 50.89},
}
C_PINN = OKABE_ITO["blue"]
C_PINN1 = OKABE_ITO["sky_blue"]
C_LSMC = OKABE_ITO["vermillion"]
C_GREEN = OKABE_ITO["bluish_green"]
C_ORANGE = OKABE_ITO["orange"]
C_PURPLE = OKABE_ITO["reddish_purple"]
C_GRAY = OKABE_ITO["gray"]
Z95 = 1.959963984540054


def load_json(name):
    p = os.path.join(H7, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def strip_samples(ev):
    return {s0: {k: v for k, v in d.items() if k != "samples"} for s0, d in ev.items()}


# ----------------------------------------------------------------------------- Part A aggregation
def pinn_variant(cfg, tag, eval_tag, order):
    """One PINN pipeline variant: training `tag` + evaluation file `eval_tag`; order 1 or 2 martingale."""
    tr = load_json(f"partial_A_{cfg}{tag}_train.json")
    ev = load_json(f"partial_A_{cfg}{tag}_eval{eval_tag}.json")
    if not tr or not ev or any(s not in ev for s in S0S):
        return None
    if order == 2 and "U_gbm2_itm" not in ev["100"]:
        return None
    ukey = "U_gbm2_itm" if order == 2 else "U_gbm_itm"
    gkey = "gap_gbm2" if order == 2 else "gap_gbm"
    t_tr_c = tr.get("train_cpu_seconds", np.nan)
    t_tr_w = tr["train_seconds"]
    out = {"tag": tag or "std", "eval_tag": eval_tag, "order": order, "n_sub": ev["100"]["n_sub"],
           "n_paths": ev["100"]["n_paths"], "steps_first": tr["steps_first"], "steps_rest": tr["steps_rest"],
           "t_train_cpu": t_tr_c, "t_train_wall": t_tr_w, "by_S0": {}}
    tot_c = t_tr_c + sum(ev[s].get("cpu_seconds", np.nan) for s in S0S)
    tot_w = t_tr_w + sum(ev[s]["seconds"] for s in S0S)
    out["budget_cpu_per_S0"] = tot_c / 3.0
    out["budget_wall_per_S0"] = tot_w / 3.0
    for s in S0S:
        e = ev[s]
        L, seL = e["L_cv_gbm"]["mean"], e["L_cv_gbm"]["se"]
        U, seU = e[ukey]["mean"], e[ukey]["se"]
        raw = e["raw"]
        var_raw = raw["L"]["std"] ** 2
        vr_L = var_raw / max(raw["L_cv_gbm"]["std"] ** 2, 1e-16)
        vr_L_ito = var_raw / max(raw["L_cv_ito"]["std"] ** 2, 1e-16)
        uraw = "U_gbm2_itm" if order == 2 else "U_gbm_itm"
        vr_U = var_raw / max(raw[uraw]["std"] ** 2, 1e-16)
        out["by_S0"][s] = {
            "L_raw": e["L"]["mean"], "L_raw_se": e["L"]["se"],
            "L": L, "L_se": seL, "U": U, "U_se": seU,
            "U_first_order": e["U_gbm_itm"]["mean"], "U_first_order_se": e["U_gbm_itm"]["se"],
            "U_ito_first_order": e["U_ito_itm"]["mean"],
            "gap": U - L, "gap_se": e[gkey]["se"],
            "W95": (U + Z95 * seU) - (L - Z95 * seL),
            "VRF_L_cv_gbm": vr_L, "VRF_L_cv_ito": vr_L_ito, "VRF_U_vs_raw_payoff": vr_U,
            "eval_cpu": e.get("cpu_seconds", np.nan), "eval_wall": e["seconds"],
        }
    return out


def lsmc_rows(cfg):
    """All LSMC+AB runs at S0=100 (allocation scan + Pareto budgets) as flat rows."""
    rows = []
    sc = load_json(f"partial_A_{cfg}_lsmc_scan.json")
    if sc:
        for r in sc["rows"]:
            rows.append(dict(r, source="scan", budget_cpu=sc["budget_cpu"]))
    pa = load_json(f"partial_A_{cfg}_pareto_lsmc.json")
    if pa:
        for b, o in pa.items():
            if b.endswith("_amort"):
                continue
            for r in o["rows"]:
                rows.append(dict(r, source="pareto", budget_cpu=o["budget_cpu"]))
    hl = load_json(f"partial_A_{cfg}_lsmc.json")
    if hl and "100" in hl:
        rows.append(dict(hl["100"]["best"], source="headline", budget_cpu=hl["100"]["budget_cpu"]))
    return rows


def verdict(pinn, lsmc, ref):
    """PASS: PINN 95% bracket strictly narrower than LSMC+AB at equal CPU budget for all 3 S0 (and no
    reference violation); KILL: LSMC narrower for all 3 S0; CONDITIONAL otherwise."""
    if pinn is None or lsmc is None:
        return "INCOMPLETE", {}
    wins = {}
    for s in S0S:
        if s not in lsmc:
            return "INCOMPLETE", {}
        wins[s] = pinn["by_S0"][s]["W95"] < lsmc[s]["best"]["width95"]
    valid = True
    if ref:
        for s in S0S:
            b = pinn["by_S0"][s]
            # reference must lie inside the 99.7% bracket (references themselves carry ~0.01-0.02 MC error)
            if not (b["L"] - 3 * b["L_se"] - 0.02 <= ref[s] <= b["U"] + 3 * b["U_se"] + 0.02):
                valid = False
    if not valid:
        return "KILL (reference outside bracket)", wins
    if all(wins.values()):
        return "PASS", wins
    if not any(wins.values()):
        return "KILL", wins
    return "CONDITIONAL", wins


def build_part_a():
    part = {}
    table = []
    for cfg in CFGS:
        variants = {}
        for name, tag, etag, order in [("o2_std", "", "", 2), ("o1_std", "", "_o1", 1), ("o1_std_n32", "", "", 1),
                                       ("o2_fast", "_fast", "", 2), ("o1_fast", "_fast", "_o1", 1)]:
            v = pinn_variant(cfg, tag, etag, order)
            if v:
                variants[name] = v
        main = variants.get("o2_std")
        lsmc = load_json(f"partial_A_{cfg}_lsmc.json")
        lsmc_o1 = load_json(f"partial_A_{cfg}_lsmc_o1budget.json")
        ref = REFERENCE.get(cfg)
        vd, wins = verdict(main, lsmc, ref)
        vd1, wins1 = verdict(variants.get("o1_std"), lsmc_o1, ref)
        # amortised regime: PINN eval-only cost vs LSMC+AB with free regression, same marginal CPU budget
        amort = {}
        pa = load_json(f"partial_A_{cfg}_pareto_lsmc.json") or {}
        for vname, etag in (("o1_std", "_o1"), ("o2_std", "")):
            v = variants.get(vname)
            ev = load_json(f"partial_A_{cfg}_eval{etag}.json")
            if not v or not ev:
                continue
            b_eval = sum(ev[s]["cpu_seconds"] for s in S0S) / 3.0
            key = f"{b_eval:.1f}_amort"
            lsm = pa.get(key)
            amort[vname] = {"budget_cpu_eval_only": b_eval, "pinn_W95_S100": v["by_S0"]["100"]["W95"],
                            "pinn_L": v["by_S0"]["100"]["L"], "pinn_U": v["by_S0"]["100"]["U"],
                            "lsmc_best": lsm["best"] if lsm else None,
                            "lsmc_rows": lsm["rows"] if lsm else None,
                            "pinn_narrower": (v["by_S0"]["100"]["W95"] < lsm["best"]["width95"]) if lsm else None}
        part[cfg] = {
            "amortised_S100": amort,
            "pinn_variants": variants,
            "lsmc_equal_budget": {s: {k: v for k, v in o.items() if k not in ("rows",)} for s, o in lsmc.items()} if lsmc else None,
            "lsmc_equal_budget_o1": {s: {k: v for k, v in o.items() if k not in ("rows",)} for s, o in lsmc_o1.items()} if lsmc_o1 else None,
            "lsmc_scan": load_json(f"partial_A_{cfg}_lsmc_scan.json"),
            "lsmc_pareto": load_json(f"partial_A_{cfg}_pareto_lsmc.json"),
            "lsmc_pilot": load_json(f"partial_A_{cfg}_lsmc_pilot.json"),
            "reference": ref,
            "verdict_main_o2": vd, "pinn_wins_main_o2": wins,
            "verdict_o1": vd1, "pinn_wins_o1": wins1,
        }
        for s in S0S:
            if main:
                b = main["by_S0"][s]
                table.append({"config": cfg, "d": int(cfg[1:].split("_")[0]), "rho": 0.3 if cfg.endswith("03") else 0.0,
                              "S0": int(s), "method": "zero-nested PINN dual (2nd-order Ito, n_sub=32)",
                              "L": b["L"], "L_se": b["L_se"], "U": b["U"], "U_se": b["U_se"], "gap": b["gap"],
                              "W95": b["W95"], "cpu_s_per_S0": main["budget_cpu_per_S0"],
                              "wall_s_per_S0": main["budget_wall_per_S0"], "VRF_L": b["VRF_L_cv_gbm"],
                              "VRF_U": b["VRF_U_vs_raw_payoff"], "reference": ref[s] if ref else None,
                              "verdict": vd})
            if lsmc and s in lsmc:
                o = lsmc[s]
                bb = o["best"]
                table.append({"config": cfg, "d": int(cfg[1:].split("_")[0]), "rho": 0.3 if cfg.endswith("03") else 0.0,
                              "S0": int(s), "method": f"LSMC + nested AB dual (N_out={bb['n_outer']}, N_in={bb['n_inner']})",
                              "L": bb["L"], "L_se": bb["L_se"], "U": bb["U"], "U_se": bb["U_se"], "gap": bb["gap"],
                              "W95": bb["width95"], "cpu_s_per_S0": bb["t_total_cpu"], "wall_s_per_S0": bb["t_total_wall"],
                              "VRF_L": o.get("lower_cv_vrf"), "VRF_U": None,
                              "reference": ref[s] if ref else None, "verdict": vd})
    return part, table


def build_results():
    part_a, table = build_part_a()
    sub = load_json("partial_A_substeps.json")
    sub_hvp = load_json("partial_A_substeps_hvp.json")
    b1d = load_json("partial_B_1d.json")
    b5d = load_json("partial_B_5d.json")
    res = {
        "hypothesis": "H7: Zero-Nested Sloppy-PINN Exact Dual Bounds for Fully Nonlinear Financial PDEs",
        "budget_convention": "CPU-seconds per S0 (process_time, 2 pinned logical CPUs per process); PINN training "
                             "amortised over the 3 S0; LSMC+AB gets the identical CPU budget per S0",
        "part_A_bermudan": part_a,
        "part_A_equal_budget_table": table,
        "part_A_substeps_d5_S100_hess": sub,
        "part_A_substeps_d5_S100_hvp": sub_hvp,
        "part_B_uvm_1d": {k: v for k, v in b1d.items() if k != "curve"} if b1d else None,
        "part_B_uvm_5d": b5d,
    }
    with open(os.path.join(H7, "results_h7.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    print("Wrote results_h7.json", flush=True)
    return res, b1d, b5d


# ----------------------------------------------------------------------------- Figure 1
def _ref_value(cfg, res, s="100"):
    ref = REFERENCE.get(cfg)
    if ref:
        return ref[s]
    v = res["part_A_bermudan"][cfg]["pinn_variants"].get("o2_std")
    return 0.5 * (v["by_S0"][s]["L"] + v["by_S0"][s]["U"]) if v else 1.0


def make_fig1(res):
    setup_style(dpi=200)
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.6))
    pan = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]
    letters = "abcd"
    for ax, cfg, let in zip(pan, CFGS, letters):
        A = res["part_A_bermudan"][cfg]
        val = _ref_value(cfg, res)
        rows = lsmc_rows(cfg)
        if rows:
            t = np.array([r["t_total_cpu"] for r in rows])
            w = np.array([100 * r["width95"] / val for r in rows])
            ax.scatter(t, w, s=34, facecolors="none", edgecolors=C_LSMC, lw=1.2, zorder=3,
                       label="LSMC + nested AB (all (N$_{out}$, N$_{in}$) allocations)")
            # lower envelope over budgets (best allocation per budget)
            budgets = sorted(set(round(r["budget_cpu"], 1) for r in rows))
            env_t, env_w = [], []
            for b in budgets:
                cand = [r for r in rows if round(r["budget_cpu"], 1) == b]
                bst = min(cand, key=lambda r: r["width95"])
                env_t.append(bst["t_total_cpu"])
                env_w.append(100 * bst["width95"] / val)
            o = np.argsort(env_t)
            ax.plot(np.array(env_t)[o], np.array(env_w)[o], "-", color=C_LSMC, lw=1.8, zorder=2,
                    label="LSMC + AB, best allocation per budget")
            for r in rows:
                if r["source"] == "scan":
                    ax.annotate(f"{r['n_inner']}", (r["t_total_cpu"], 100 * r["width95"] / val), textcoords="offset points",
                                xytext=(4, 2), fontsize=6.8, color="#444444")
        V = A["pinn_variants"]
        for name, mk, col, lab in [("o1_fast", "v", C_PINN1, "PINN dual, 1st-order, fast train"),
                                   ("o1_std", "^", C_PINN1, "PINN dual, 1st-order (n$_{sub}$=16)"),
                                   ("o2_fast", "D", C_PINN, "PINN dual, 2nd-order, fast train"),
                                   ("o2_std", "o", C_PINN, "PINN dual, 2nd-order (n$_{sub}$=32)")]:
            if name in V:
                v = V[name]
                ax.scatter([v["budget_cpu_per_S0"]], [100 * v["by_S0"]["100"]["W95"] / val], marker=mk, s=70,
                           color=col, edgecolors="#222222", lw=0.7, zorder=5, label=lab)
        am = A.get("amortised_S100", {})
        first = True
        for vname, mk in (("o1_std", "^"), ("o2_std", "o")):
            a_ = am.get(vname)
            if not a_:
                continue
            ax.scatter([a_["budget_cpu_eval_only"]], [100 * a_["pinn_W95_S100"] / val], marker=mk, s=70,
                       facecolors="white", edgecolors=C_PINN, lw=1.6, zorder=5,
                       label="PINN, amortised (eval-only cost)" if first else None)
            if a_["lsmc_best"]:
                ax.scatter([a_["lsmc_best"]["t_total_cpu"]], [100 * a_["lsmc_best"]["width95"] / val], marker="X", s=70,
                           color=C_LSMC, edgecolors="white", lw=0.8, zorder=5,
                           label="LSMC+AB, amortised (free regression)" if first else None)
            first = False
        ax.set_xscale("log")
        ax.set_yscale("log")
        plain_log_ticks(ax)
        ax.set_xlabel("CPU-seconds per $S_0$ (2 pinned threads)")
        ax.set_ylabel("95% bracket width, % of value")
        ref_txt = "ref. BCJ 2019" if cfg in REFERENCE else "no published ref."
        ax.set_title(f"({let}) {CFG_LABEL[cfg]}, $S_0$=100  [{ref_txt}]")
        if let == "a":
            ax.legend(loc="upper right", fontsize=7.0)

    # (e) relative W95 at equal CPU budget, all 12 cases
    ax = axes[0, 2]
    labels, wp, wl = [], [], []
    for cfg in CFGS:
        A = res["part_A_bermudan"][cfg]
        v = A["pinn_variants"].get("o2_std")
        ls = A["lsmc_equal_budget"]
        for s in S0S:
            labels.append(f"{CFG_LABEL[cfg].replace(', ', chr(10))}\n{s}")
            val = REFERENCE.get(cfg, {}).get(s) or (0.5 * (v["by_S0"][s]["L"] + v["by_S0"][s]["U"]) if v else 1.0)
            wp.append(100 * v["by_S0"][s]["W95"] / val if v else np.nan)
            wl.append(100 * ls[s]["best"]["width95"] / val if ls and s in ls else np.nan)
    x = np.arange(len(labels))
    wdt = 0.38
    ax.bar(x - wdt / 2 - 0.01, wp, wdt, color=C_PINN, label="Zero-nested PINN dual (2nd-order)")
    ax.bar(x + wdt / 2 + 0.01, wl, wdt, color=C_LSMC, label="LSMC + nested AB (same CPU-s)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.6)
    ax.set_ylabel("95% bracket width, % of value")
    ax.set_title("(e) Equal-CPU-budget bracket width, all 12 cases")
    ax.legend(loc="upper left", fontsize=7.5)

    # (f) brackets at S0=100
    ax = axes[1, 2]
    yy = 0
    yt, ytl = [], []
    for cfg in CFGS:
        A = res["part_A_bermudan"][cfg]
        v = A["pinn_variants"].get("o2_std")
        ls = A["lsmc_equal_budget"]
        val = _ref_value(cfg, res)
        for meth, col in (("PINN", C_PINN), ("LSMC+AB", C_LSMC)):
            if meth == "PINN" and v:
                b = v["by_S0"]["100"]
                lo, hi = b["L"] - Z95 * b["L_se"], b["U"] + Z95 * b["U_se"]
                pL, pU = b["L"], b["U"]
            elif meth == "LSMC+AB" and ls and "100" in ls:
                b = ls["100"]["best"]
                lo, hi = b["L"] - Z95 * b["L_se"], b["U"] + Z95 * b["U_se"]
                pL, pU = b["L"], b["U"]
            else:
                yy += 1
                continue
            ax.plot([100 * (lo / val - 1), 100 * (hi / val - 1)], [yy, yy], "-", color=col, lw=5, alpha=0.35,
                    solid_capstyle="butt")
            ax.plot([100 * (pL / val - 1), 100 * (pU / val - 1)], [yy, yy], "|", color=col, ms=12, mew=2.2)
            yt.append(yy)
            ytl.append(f"{CFG_LABEL[cfg]} · {meth}")
            yy += 1
        yy += 0.6
    ax.axvline(0.0, color="#333333", lw=1.0, ls="--")
    ax.set_yticks(yt)
    ax.set_yticklabels(ytl, fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlabel("deviation from reference (ρ=0) / bracket midpoint (ρ=0.3), %")
    ax.set_title("(f) $S_0$=100 brackets: point [L,U] ticks, 95% CI band")
    fig.suptitle("Bermudan max-call (Andersen–Broadie): zero-nested PINN Itô dual vs. LSMC + nested AB dual "
                 "at equal CPU budget", fontsize=12.5, fontweight="bold", y=1.0)
    plt.tight_layout()
    p = os.path.join(FIG, "fig1_bermudan_5d_10d_pareto.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}", flush=True)


# ----------------------------------------------------------------------------- Figure 2
def make_fig2(res):
    setup_style(dpi=200)
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.9))
    ev = load_json("partial_A_d5_rho0_eval.json")
    ref_v = REFERENCE["d5_rho0"]["100"]
    ax = axes[0]
    if ev and "samples" in ev["100"]:
        sm = ev["100"]["samples"]
        L_raw = np.asarray(sm["L"])
        series = [(L_raw, C_GRAY, "raw primal $Z_\\tau$"),
                  (np.asarray(sm["L_cv_gbm"]), C_PINN1, "Itô-CV primal $Z_\\tau - M^{(1)}_\\tau$"),
                  (np.asarray(sm["U_gbm_itm"]), C_ORANGE, "dual, 1st-order $\\max_k(Z_k-M^{(1)}_k)$")]
        if "U_gbm2_itm" in sm:
            series.append((np.asarray(sm["U_gbm2_itm"]), C_PINN, "dual, 2nd-order $\\max_k(Z_k-M^{(2)}_k)$"))
        bins_raw = np.linspace(0.0, 95.0, 48)
        bins_t = np.linspace(14.0, 40.0, 79)
        for arr, col, lab in series:
            bins = bins_raw if arr is L_raw else bins_t
            ax.hist(arr, bins=bins, density=True, histtype="stepfilled", alpha=0.35 if arr is L_raw else 0.45,
                    color=col, edgecolor=col, lw=1.0, label=f"{lab} (sd {np.std(arr):.2f})")
        ax.axvline(ref_v, color="#222222", ls="--", lw=1.3, label=f"BCJ (2019) ref. {ref_v:.2f}")
        ax.set_xlim(-2, 70)
    ax.set_xlabel("pathwise discounted value ($)")
    ax.set_ylabel("density")
    ax.set_title("(a) 5D, ρ=0, $S_0$=100: pathwise distributions\n(first 4,000 paths of the main evaluation)")
    ax.legend(loc="upper right", fontsize=7.2)

    ax = axes[1]
    sub = res.get("part_A_substeps_d5_S100_hess")
    subh = res.get("part_A_substeps_d5_S100_hvp")
    if sub:
        ns = sorted(int(k) for k in sub)
        for key, col, mk, lab in [("U_ito_itm", C_ORANGE, "^", "dual, 1st-order Euler  $\\sigma\\nabla u\\cdot\\Delta W$"),
                                  ("U_gbm_itm", C_LSMC, "s", "dual, 1st-order exact-GBM increment"),
                                  ("U_gbm2_itm", C_PINN, "o", "dual, 2nd-order (full Hessian)"),
                                  ("L_cv_gbm", C_GREEN, "D", "primal $L$ (Itô-CV)")]:
            m = [sub[str(n)][key]["mean"] for n in ns]
            e = [Z95 * sub[str(n)][key]["se"] for n in ns]
            ax.errorbar(ns, m, yerr=e, fmt=mk + "-", color=col, capsize=3, ms=5.5, lw=1.6, label=lab)
    if subh:
        nh = sorted(int(k) for k in subh)
        m = [subh[str(n)]["U_gbm2_itm"]["mean"] for n in nh]
        e = [Z95 * subh[str(n)]["U_gbm2_itm"]["se"] for n in nh]
        ax.errorbar(np.array(nh) * 1.06, m, yerr=e, fmt="o--", color=C_PURPLE, mfc="white", capsize=3, ms=5.5, lw=1.4,
                    label="dual, 2nd-order (HVP + Rademacher trace)")
    ax.axhline(ref_v, color="#222222", ls=":", lw=1.3, label=f"ref. {ref_v:.2f}")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("graded Itô sub-steps per exercise interval  $n_{sub}$")
    ax.set_ylabel("bound ($)")
    ax.set_ylim(25.6, 28.4)
    ax.set_title("(b) 5D, ρ=0, $S_0$=100: sub-step refinement\n(every point is a valid bound)")
    ax.legend(loc="upper right", fontsize=7.0)

    ax = axes[2]
    labs, vl, vu, vls = [], [], [], []
    for cfg in CFGS:
        A = res["part_A_bermudan"][cfg]
        v = A["pinn_variants"].get("o2_std")
        ls = A["lsmc_equal_budget"]
        if not v:
            continue
        labs.append(CFG_LABEL[cfg].replace(", ", "\n"))
        vl.append(np.mean([v["by_S0"][s]["VRF_L_cv_gbm"] for s in S0S]))
        vu.append(np.mean([v["by_S0"][s]["VRF_U_vs_raw_payoff"] for s in S0S]))
        vls.append(np.mean([ls[s]["lower_cv_vrf"] for s in S0S]) if ls else np.nan)
    x = np.arange(len(labs))
    w = 0.27
    b1 = ax.bar(x - w - 0.01, vl, w, color=C_PINN1, label="PINN Itô-CV primal: Var(raw)/Var($Z_\\tau-M_\\tau$)")
    b2 = ax.bar(x, vu, w, color=C_PINN, label="PINN dual estimator: Var(raw)/Var($\\max_k(Z_k-M_k)$)")
    b3 = ax.bar(x + w + 0.01, vls, w, color=C_LSMC, label="LSMC lower, optional-stopping CV")
    for bars in (b1, b2, b3):
        for bb in bars:
            hgt = bb.get_height()
            if np.isfinite(hgt):
                ax.text(bb.get_x() + bb.get_width() / 2, hgt * 1.08, f"{hgt:.0f}×" if hgt >= 10 else f"{hgt:.1f}×",
                        ha="center", va="bottom", fontsize=7.2, color="#222222")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel("variance-reduction factor (mean of 3 $S_0$)")
    ax.set_ylim(0.8, max([v for v in vl + vu if np.isfinite(v)] + [10]) * 40)
    plain_log_ticks(ax, "y")
    ax.set_title("(c) per-path variance reduction vs raw payoff\n(main 2nd-order evaluation, $n_{sub}$=32)")
    ax.legend(loc="upper left", fontsize=7.0)
    fig.suptitle("Zero-nested martingale diagnostics: sub-step refinement & Itô control-variate variance reduction",
                 fontsize=12.3, fontweight="bold", y=1.03)
    plt.tight_layout()
    p = os.path.join(FIG, "fig2_martingale_variance_reduction.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}", flush=True)


# ----------------------------------------------------------------------------- Figure 3
def make_fig3(b1d, b5d):
    setup_style(dpi=200)
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0))
    ax = axes[0]
    if b1d:
        c = b1d["curve"]
        S = np.asarray(c["S"])
        ax.plot(S, c["BS_lo"], ":", color=C_GRAY, lw=1.5, label="static BS σ=0.15")
        ax.plot(S, c["BS_hi"], "--", color=C_ORANGE, lw=1.5, label="static BS σ=0.45")
        if "static_max" in c:
            ax.plot(S, c["static_max"], "-", color=C_GRAY, lw=1.2, alpha=0.8, label="max over static σ")
        if "U_analytic_base" in c:
            ax.plot(S, c["U_analytic_base"], "-.", color=C_PURPLE, lw=1.4, label="analytic supersol. (σ$_{hi}$ / σ$_{lo}$ legs)")
        if "U_orig_super" in c:
            ax.plot(S, c["U_orig_super"], "-", color=C_ORANGE, lw=1.3, alpha=0.9, label="orig. supersol. PINN upper")
        ax.plot(S, c["V_FD"], "-", color="#111111", lw=2.2, label="CN-FD BSB  $V^*$")
        ax.plot(S, c["U_cert"], "-", color=C_LSMC, lw=1.8, label="certificate-trained upper $U_\\theta$")
        S0s = sorted(float(k) for k in b1d["by_S0"])
        Ls = [b1d["by_S0"][str(int(s))]["L_cv"] for s in S0s]
        Le = [Z95 * b1d["by_S0"][str(int(s))]["L_cv_se"] for s in S0s]
        ax.errorbar(S0s, Ls, yerr=Le, fmt="o", color=C_PINN, capsize=3, ms=5.5, zorder=5,
                    label="PINN-policy lower $L_\\theta$ (Itô-CV)")
    ax.set_xlabel("initial spot $S_0$")
    ax.set_ylabel("value ($)")
    ax.set_title("(a) 1D call spread 90/110, σ∈[0.15,0.45]: FD verification")
    ax.legend(loc="upper left", fontsize=6.9)

    ax = axes[1]
    if b1d:
        S0s = sorted(float(k) for k in b1d["by_S0"])
        keys = [str(int(s)) for s in S0s]
        ex_new = [b1d["by_S0"][k]["U_cert"] - b1d["by_S0"][k]["V_FD_fine"] for k in keys]
        ex_old = [b1d["by_S0"][k].get("U_orig_super_midsampled", np.nan) - b1d["by_S0"][k]["V_FD_fine"] for k in keys]
        sh_L = [b1d["by_S0"][k]["L_shortfall_vs_FD"] if "L_shortfall_vs_FD" in b1d["by_S0"][k]
                else b1d["by_S0"][k]["V_FD_fine"] - b1d["by_S0"][k]["L_cv"] for k in keys]
        st = [b1d["by_S0"][k]["V_FD_fine"] - b1d["by_S0"][k]["static"]["max_const_vol"] for k in keys]
        x = np.arange(len(keys))
        w = 0.2
        ax.bar(x - 1.5 * w, ex_old, w, color=C_ORANGE, label="orig. supersol.: $U - V^*$ (mid-τ sampled)")
        ax.bar(x - 0.5 * w, ex_new, w, color=C_LSMC, label="cert.-trained: $U - V^*$ (Lipschitz-corrected)")
        ax.bar(x + 0.5 * w, sh_L, w, color=C_PINN, label="PINN policy: $V^* - L$")
        ax.bar(x + 1.5 * w, st, w, color=C_GRAY, label="best static σ: $V^* - \\max_\\sigma V_{BS}$")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(s)}" for s in S0s])
        ax.set_xlabel("$S_0$")
        ax.set_ylabel("distance to FD truth ($, log scale)")
        ax.set_yscale("log")
        ax.set_ylim(0.02, 40)
        plain_log_ticks(ax, "y")
        ax.set_title("(b) 1D: distance of each bound to the FD value")
        ax.legend(loc="upper center", fontsize=6.9, ncol=2)

    ax = axes[2]
    if b5d:
        si = b5d["static_iso"]
        keys = sorted(si.keys(), key=float)
        labs = [f"iso σ={float(k):.2f}" for k in keys] + ["basket σ_lo / disp. σ_hi", "basket σ_hi / disp. σ_lo"]
        vals = [si[k]["mean"] for k in keys] + [b5d["static_aniso_lo_par_hi_perp"]["mean"],
                                                b5d["static_aniso_hi_par_lo_perp"]["mean"]]
        errs = [Z95 * si[k]["se"] for k in keys] + [Z95 * b5d["static_aniso_lo_par_hi_perp"]["se"],
                                                    Z95 * b5d["static_aniso_hi_par_lo_perp"]["se"]]
        sm = b5d["summary"]
        labs += ["PINN lower $L_\\theta$", "PINN supersol. $U$ (sampled)", "decomposition $U$ (rigorous)"]
        vals += [sm["L_cv"], sm["U_sup_pgd"], sm["U_decomp_rigorous"]]
        errs += [Z95 * sm["L_cv_se"], 0.0, Z95 * sm["U_decomp_se"]]
        cols = [C_GRAY] * len(keys) + [C_ORANGE, C_ORANGE, C_PINN, C_LSMC, C_PURPLE]
        xp = np.arange(len(labs))
        bars = ax.bar(xp, vals, yerr=errs, capsize=2.5, color=cols, edgecolor="#333333", lw=0.5, zorder=3)
        ax.axhspan(sm["static_min"], sm["static_max"], color=C_GRAY, alpha=0.12, label="static [min, max]", zorder=0)
        U_best = min(sm["U_sup_pgd"], sm["U_decomp_rigorous"])
        ax.axhspan(sm["L_cv"], U_best, color=C_PINN1, alpha=0.22,
                   label="bracket $[L_\\theta$, min U$]$ (V* lies here)", zorder=0)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8)
        ax.set_xticks(xp)
        ax.set_xticklabels(labs, fontsize=6.6, rotation=35, ha="right")
        ax.set_ylabel("portfolio value ($)")
        ax.set_ylim(0, max(vals) * 1.15)
        ax.set_title("(c) 5D mixed-gamma portfolio, Σ∈[0.15²I, 0.45²I], $S_0$=100·1")
        ax.legend(loc="upper left", fontsize=7.2)
        ax.text(0.99, 0.985, "PINN supersol. U: residual sup from probes+ascent\n(numerically verified, not certified)",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.3, color="#333333")
    fig.suptitle("Fully nonlinear Black–Scholes–Barenblatt (uncertain volatility): 1D FD verification & 5D bounds",
                 fontsize=12.3, fontweight="bold", y=1.03)
    plt.tight_layout()
    p = os.path.join(FIG, "fig3_uvm_1d_fd_and_5d_bsb.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}", flush=True)


# ----------------------------------------------------------------------------- Markdown tables
def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}"


def write_tables_md(res, b1d, b5d):
    L = []
    L.append("### Table A1 — Equal-CPU-budget comparison (per S0; PINN training amortised over the 3 S0)\n")
    L.append("| d | ρ | S0 | method | L ± se | U ± se | U−L | W95 | W95 % | CPU-s/S0 | wall-s/S0 | VRF(L) | VRF(U) | ref. |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in res["part_A_equal_budget_table"]:
        val = r["reference"] or 0.5 * (r["L"] + r["U"])
        L.append(f"| {r['d']} | {r['rho']} | {r['S0']} | {r['method']} | {fmt(r['L'])} ± {fmt(r['L_se'])} | "
                 f"{fmt(r['U'])} ± {fmt(r['U_se'])} | {fmt(r['gap'])} | {fmt(r['W95'])} | {fmt(100 * r['W95'] / val, 2)} | "
                 f"{fmt(r['cpu_s_per_S0'], 1)} | {fmt(r['wall_s_per_S0'], 1)} | {fmt(r['VRF_L'], 1)} | {fmt(r['VRF_U'], 1)} | "
                 f"{fmt(r['reference'], 2) if r['reference'] else '–'} |")
    L.append("")
    L.append("### Table A2 — Verdicts per configuration (2nd-order PINN dual vs LSMC+AB at the same CPU budget; "
             "1st-order PINN dual vs LSMC+AB at the 1st-order budget)\n")
    L.append("| config | B2 CPU-s/S0 | verdict (2nd-order) | PINN narrower at S0=90/100/110 | B1 CPU-s/S0 | verdict (1st-order) | PINN narrower |")
    L.append("|---|---|---|---|---|---|---|")
    for cfg in CFGS:
        A = res["part_A_bermudan"][cfg]
        v2 = A["pinn_variants"].get("o2_std")
        v1 = A["pinn_variants"].get("o1_std")
        w2 = "/".join("yes" if A["pinn_wins_main_o2"].get(s) else "no" for s in S0S) if A["pinn_wins_main_o2"] else "–"
        w1 = "/".join("yes" if A["pinn_wins_o1"].get(s) else "no" for s in S0S) if A["pinn_wins_o1"] else "–"
        L.append(f"| {CFG_LABEL[cfg]} | {fmt(v2['budget_cpu_per_S0'], 1) if v2 else '–'} | **{A['verdict_main_o2']}** | {w2} | "
                 f"{fmt(v1['budget_cpu_per_S0'], 1) if v1 else '–'} | **{A['verdict_o1']}** | {w1} |")
    L.append("")
    L.append("### Table A3 — 1st-order PINN dual vs LSMC+AB at the (smaller) 1st-order budget\n")
    L.append("| config | S0 | PINN-1st L | PINN-1st U | PINN W95 | LSMC L | LSMC U | LSMC W95 | (N_out, N_in) | CPU-s/S0 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for cfg in CFGS:
        A = res["part_A_bermudan"][cfg]
        v1 = A["pinn_variants"].get("o1_std")
        lo = A["lsmc_equal_budget_o1"]
        for s in S0S:
            if not v1:
                continue
            b = v1["by_S0"][s]
            if lo and s in lo:
                bb = lo[s]["best"]
                ls = (f"{fmt(bb['L'])} ± {fmt(bb['L_se'])} | {fmt(bb['U'])} ± {fmt(bb['U_se'])} | {fmt(bb['width95'])} | "
                      f"({bb['n_outer']}, {bb['n_inner']}) | {fmt(bb['t_total_cpu'], 1)}")
            else:
                ls = "– | – | – | – | –"
            L.append(f"| {CFG_LABEL[cfg]} | {s} | {fmt(b['L'])} ± {fmt(b['L_se'])} | {fmt(b['U'])} ± {fmt(b['U_se'])} | "
                     f"{fmt(b['W95'])} | {ls} |")
    L.append("")
    L.append("### Table A4 — LSMC+AB allocation scan at the PINN budget (S0=100)\n")
    L.append("| config | budget CPU-s | N_in | N_out | lower frac | L ± se | U ± se | E[D] ± se | W95 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for cfg in CFGS:
        sc = res["part_A_bermudan"][cfg]["lsmc_scan"]
        if not sc:
            continue
        for r in sc["rows"]:
            L.append(f"| {CFG_LABEL[cfg]} | {fmt(sc['budget_cpu'], 1)} | {r['n_inner']} | {r['n_outer']} | {fmt(sc['frac_lower'], 2)} | "
                     f"{fmt(r['L'])} ± {fmt(r['L_se'])} | {fmt(r['U'])} ± {fmt(r['U_se'])} | {fmt(r['gap'])} ± {fmt(r['gap_se'])} | "
                     f"{fmt(r['width95'])} |")
    L.append("")
    L.append("### Table A6 — Amortised regime (S0=100): PINN evaluation-only cost vs LSMC+AB with free regression\n")
    L.append("| config | PINN variant | marginal CPU-s/S0 | PINN [L, U] | PINN W95 | LSMC+AB [L, U] | (N_out, N_in) | LSMC W95 | PINN narrower? |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for cfg in CFGS:
        am = res["part_A_bermudan"][cfg].get("amortised_S100", {})
        for vname, a_ in am.items():
            lb = a_["lsmc_best"]
            L.append(f"| {CFG_LABEL[cfg]} | {vname} | {fmt(a_['budget_cpu_eval_only'], 1)} | [{fmt(a_['pinn_L'])}, {fmt(a_['pinn_U'])}] | "
                     f"{fmt(a_['pinn_W95_S100'])} | " + (f"[{fmt(lb['L'])}, {fmt(lb['U'])}] | ({lb['n_outer']}, {lb['n_inner']}) | "
                     f"{fmt(lb['width95'])} | {'yes' if a_['pinn_narrower'] else 'no'} |" if lb else "– | – | – | – |"))
    L.append("")
    sub = res.get("part_A_substeps_d5_S100_hess")
    subh = res.get("part_A_substeps_d5_S100_hvp")
    if sub:
        L.append("### Table A5 — Sub-step refinement, 5D ρ=0 S0=100 (10,000 paths each; every row is a valid bound)\n")
        L.append("| n_sub | U_ito (1st) | U_gbm (1st) | U 2nd-order Hessian | U 2nd-order HVP | L_cv | wall-s (Hessian run) |")
        L.append("|---|---|---|---|---|---|---|")
        for n in sorted(int(k) for k in sub):
            r = sub[str(n)]
            h = subh.get(str(n)) if subh else None
            L.append(f"| {n} | {fmt(r['U_ito_itm']['mean'])} ± {fmt(r['U_ito_itm']['se'])} | {fmt(r['U_gbm_itm']['mean'])} ± "
                     f"{fmt(r['U_gbm_itm']['se'])} | {fmt(r['U_gbm2_itm']['mean'])} ± {fmt(r['U_gbm2_itm']['se'])} | "
                     f"{(fmt(h['U_gbm2_itm']['mean']) + ' ± ' + fmt(h['U_gbm2_itm']['se'])) if h else '–'} | "
                     f"{fmt(r['L_cv_gbm']['mean'])} ± {fmt(r['L_cv_gbm']['se'])} | {fmt(r['seconds'], 1)} |")
        L.append("")
    if b1d:
        L.append("### Table B1 — 1D call spread (K1=90, K2=110, T=1, r=5%, σ∈[0.15,0.45])\n")
        L.append("| S0 | static [min,max] | L_θ ± se | V_FD | U_cert (new) | U orig. | U analytic | U−L | (U−L)/V % | VRF |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for k in sorted(b1d["by_S0"], key=float):
            r = b1d["by_S0"][k]
            L.append(f"| {k} | [{fmt(r['static']['min_const_vol'])}, {fmt(r['static']['max_const_vol'])}] | {fmt(r['L_cv'])} ± "
                     f"{fmt(r['L_cv_se'])} | {fmt(r['V_FD_fine'])} | {fmt(r['U_cert'])} | {fmt(r.get('U_orig_super_midsampled'))} | "
                     f"{fmt(r.get('U_analytic_base'))} | {fmt(r['gap'])} | {fmt(r['rel_gap_pct'], 2)} | {fmt(r['var_reduction_ratio'], 1)} |")
        L.append("")
        if "certificates" in b1d:
            L.append("### Table B2 — 1D certificate penalties ∫e^{-r(T-τ)} sup_x (N w)^+ dτ by estimate type\n")
            L.append("| candidate | w(T,100) | pen (mid-τ sampled) | pen (3-level grid) | pen (Lipschitz-corrected) | far-field sup R+ | U_lip(100) |")
            L.append("|---|---|---|---|---|---|---|")
            for nm, c in b1d["certificates"].items():
                L.append(f"| {nm} | {fmt(c['by_S0']['100']['w_T'])} | {fmt(c['pen_mid'], 4)} | {fmt(c['pen_grid3'], 4)} | "
                         f"{fmt(c['pen_lip'], 4)} | {c['far_field_sup_R_plus']:.1e} | {fmt(c['by_S0']['100']['U_lip'])} |")
            cr = b1d["certificate_refined"]
            L.append(f"| {b1d['best_candidate']} (2× grids) | {fmt(cr['by_S0']['100']['w_T'])} | {fmt(cr['pen_mid'], 4)} | "
                     f"{fmt(cr['pen_grid3'], 4)} | {fmt(cr['pen_lip'], 4)} | {cr['far_field_sup_R_plus']:.1e} | {fmt(cr['by_S0']['100']['U_lip'])} |")
            L.append("")
    if b5d:
        sm = b5d["summary"]
        L.append("### Table B3 — 5D mixed-gamma BSB portfolio (S0 = 100·1)\n")
        L.append("| quantity | value | status |")
        L.append("|---|---|---|")
        for k in sorted(b5d["static_iso"], key=float):
            v = b5d["static_iso"][k]
            L.append(f"| static iso σ={float(k):.3f} | {fmt(v['mean'])} ± {fmt(v['se'])} | admissible ⇒ lower bound |")
        for nm, key in (("static aniso (basket σ_lo, dispersion σ_hi)", "static_aniso_lo_par_hi_perp"),
                        ("static aniso (basket σ_hi, dispersion σ_lo)", "static_aniso_hi_par_lo_perp")):
            v = b5d[key]
            L.append(f"| {nm} | {fmt(v['mean'])} ± {fmt(v['se'])} | admissible ⇒ lower bound |")
        L.append(f"| PINN-feedback lower L_θ (raw) | {fmt(sm['L_raw'])} ± {fmt(sm['L_raw_se'])} | statistical lower bound |")
        L.append(f"| PINN-feedback lower L_θ (Itô-CV) | {fmt(sm['L_cv'])} ± {fmt(sm['L_cv_se'])} | statistical lower bound, VRF {fmt(sm['ito_cv_vrf'], 1)} |")
        L.append(f"| PINN raw value u_θ(T, x0) | {fmt(sm['u_pinn_0'])} | not a bound |")
        L.append(f"| PINN supersolution U (probe+ascent sup) | {fmt(sm['U_sup_pgd'])} | numerically verified, NOT certified |")
        L.append(f"| PINN supersolution U (probe-only sup) | {fmt(sm['U_sup_probe'])} | sampled |")
        L.append(f"| sublinear decomposition U | {fmt(sm['U_decomp_rigorous'])} ± {fmt(sm['U_decomp_se'])} | rigorous (statistical) upper bound |")
        L.append("")
    with open(os.path.join(H7, "tables_h7.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("Wrote tables_h7.md", flush=True)


if __name__ == "__main__":
    res, b1d, b5d = build_results()
    make_fig1(res)
    make_fig2(res)
    make_fig3(b1d, b5d)
    write_tables_md(res, b1d, b5d)
    print("All figures generated.", flush=True)
