"""H5 report stage: merge 1D + 5D/10D parts -> results_h5.json, build fig2 and fig3 (fig1 is made by
verify_1d_wkb.py --figure).  Pure post-processing, no MC."""
import os, sys, gc
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import configure_cpu, get_rss_mb, WelfordAccumulator, setup_style
configure_cpu(threads=1, enable_x64=True)

import json
from pathlib import Path
import numpy as np
from shared import OKABE_ITO

OUT = Path(__file__).resolve().parent
PARTS = OUT / "parts"
FIG = OUT / "figures"
T, R, NSTEP = 0.25, 0.03, 50
DISC = float(np.exp(-R * T))
CASES = [(5, "basket"), (10, "basket"), (5, "worst"), (10, "worst")]
METHODS = [("vanilla_mc", "vanilla MC"),
           ("const_drift_is", "optimal const-drift IS (CE)"),
           ("fw_instanton_is", "FW instanton shift IS"),
           ("fw_ce_instanton_is", "FW instanton + CE IS"),
           ("mixture_instanton_is", "mixture-of-instantons IS"),
           ("vanilla_pinn_drift_is", "vanilla L2-PINN drift IS"),
           ("wkb_pinn_doob_is", "WKB log-PINN Doob IS")]


def load(p):
    return json.load(open(p)) if Path(p).exists() else None


def merge_case(d, pk):
    cl = load(PARTS / f"{d}d_{pk}_classical.json")
    if cl is None:
        return None
    pn = load(PARTS / f"{d}d_{pk}_pinn.json")
    vn = load(PARTS / f"{d}d_{pk}_vanilla.json")
    sv = cl["sv"]
    ests = dict(sv["estimators"])
    setup = dict(sv["setup_cpu"])
    if pn is not None:
        ests["wkb_pinn_doob_is"] = pn["estimator"]
        setup["wkb_pinn_doob_is"] = pn["train_cpu_s"] + setup["fw_ce_instanton_is"]   # tube pool uses FW/mixture
    if vn is not None and "estimator" in vn:
        ests["vanilla_pinn_drift_is"] = vn["estimator"]
        setup["vanilla_pinn_drift_is"] = vn["train_cpu_s"] + setup["fw_ce_instanton_is"]
    # --- reference = inverse-variance pooled mean of all well-behaved unbiased IS estimators
    good = {k: e for k, e in ests.items()
            if k != "vanilla_mc" and e["hits"] >= 500 and e["se"] > 0 and e["ess"] >= 100 and e["max_weight_share"] < 0.1}
    if not good:
        good = {k: e for k, e in ests.items() if k != "vanilla_mc" and e["hits"] >= 100 and e["se"] > 0}
    w = np.array([1 / e["se"] ** 2 for e in good.values()])
    m = np.array([e["mean"] for e in good.values()])
    ref = float(np.sum(w * m) / np.sum(w)); ref_se = float(1 / np.sqrt(np.sum(w)))
    we = np.array([1 / max(e["event_prob_se"], 1e-300) ** 2 for e in good.values()])
    me = np.array([e["event_prob"] for e in good.values()])
    pev = float(np.sum(we * me) / np.sum(we)); pev_se = float(1 / np.sqrt(np.sum(we)))
    if pk == "basket":
        var_mc = DISC ** 2 * pev * (1 - pev)        # Bernoulli payoff
        m2 = DISC ** 2 * pev
    else:
        m2 = sv["mc_second_moment"]["mean"]
        var_mc = m2 - ref ** 2
    mc_cpu = ests["vanilla_mc"]["cpu_per_path_us"]
    table = {}
    for k, e in ests.items():
        var = e["var_per_path"]
        # Leave-one-out independent reference for unbiasedness z-test whenever possible
        others = {ok: oe for ok, oe in good.items() if ok != k}
        if e["se"] > 0 and others:
            wo = np.array([1 / oe["se"] ** 2 for oe in others.values()])
            mo = np.array([oe["mean"] for oe in others.values()])
            ref_loo = float(np.sum(wo * mo) / np.sum(wo))
            ref_loo_se = float(1 / np.sqrt(np.sum(wo)))
            z_val = float((e["mean"] - ref_loo) / np.sqrt(e["se"] ** 2 + ref_loo_se ** 2))
        elif e["se"] > 0:
            z_val = float((e["mean"] - ref) / np.sqrt(e["se"] ** 2 + ref_se ** 2))
        else:
            z_val = None
        row = dict(mean=e["mean"], se=e["se"], rel_se=e["se"] / ref, n_paths=e["n_paths"], hits=e["hits"],
                   z_vs_reference=z_val,
                   rel_var=var / ref ** 2, ess_kish=e["ess"], ess_fraction=e["ess_fraction"],
                   max_weight_share=e["max_weight_share"], cpu_per_path_us=e["cpu_per_path_us"],
                   setup_cpu_s=setup.get(k, 0.0), event_prob=e["event_prob"], event_prob_se=e["event_prob_se"])
        if k == "vanilla_mc":
            row.update(vrf_vs_mc=1.0, work_vrf_vs_mc=1.0, theoretical_ess_per_1e5=1e5 / (1 + var_mc / ref ** 2))
        else:
            row["vrf_vs_mc"] = var_mc / var if var > 0 else None
            row["work_vrf_vs_mc"] = row["vrf_vs_mc"] * mc_cpu / e["cpu_per_path_us"] if var > 0 else None
        # CPU seconds to reach 1% relative SE  (setup + sampling)
        rv = var_mc / ref ** 2 if k == "vanilla_mc" else row["rel_var"]
        row["n_paths_for_1pct"] = rv / 1e-4
        row["cpu_s_to_1pct_incl_setup"] = row["setup_cpu_s"] + rv / 1e-4 * e["cpu_per_path_us"] * 1e-6
        table[k] = row
    cd = table["const_drift_is"]
    best_classical = min((k for k in table if k not in ("vanilla_mc", "wkb_pinn_doob_is", "vanilla_pinn_drift_is")),
                         key=lambda k: table[k]["rel_var"])
    kill = {}
    if "wkb_pinn_doob_is" in table and table["wkb_pinn_doob_is"]["rel_var"] > 0:
        wk = table["wkb_pinn_doob_is"]
        kill = dict(
            vrf_wkb_over_const_drift=cd["rel_var"] / wk["rel_var"],
            ess_wkb_over_const_drift=(wk["ess_fraction"] / cd["ess_fraction"]) if cd["ess_fraction"] > 0 else float("inf"),
            work_vrf_wkb_over_const_drift=(cd["rel_var"] * cd["cpu_per_path_us"]) / (wk["rel_var"] * wk["cpu_per_path_us"]),
            best_classical=best_classical,
            vrf_wkb_over_best_classical=table[best_classical]["rel_var"] / wk["rel_var"],
            ess_wkb_over_best_classical=(wk["ess_fraction"] / table[best_classical]["ess_fraction"])
            if table[best_classical]["ess_fraction"] > 0 else float("inf"),
            work_vrf_wkb_over_best_classical=(table[best_classical]["rel_var"] * table[best_classical]["cpu_per_path_us"])
            / (wk["rel_var"] * wk["cpu_per_path_us"]),
            cpu_to_1pct_wkb_incl_training=wk["cpu_s_to_1pct_incl_setup"],
            cpu_to_1pct_const_drift=cd["cpu_s_to_1pct_incl_setup"],
            cpu_to_1pct_best_classical=table[best_classical]["cpu_s_to_1pct_incl_setup"])
    cv = cl["cv"]
    cvk = "mixture_instanton_is" if "mixture_instanton_is" in cv["estimators"] else "fw_ce_instanton_is"
    proxy = cv["estimators"][cvk]
    out = dict(dim=d, payoff=pk, K=cl["K"], model=cl["model"], reference_price=ref, reference_price_se=ref_se,
               crash_event_prob=pev, crash_event_prob_se=pev_se, mc_var_per_path=var_mc, mc_second_moment=m2,
               mc_expected_hits_per_1e5=1e5 * pev, estimators=table, kill_test=kill,
               instanton=dict(sv=sv["instanton"], cv=cv["instanton"]),
               constant_vol_gaussian_copula_proxy=dict(
                   price=proxy["mean"], price_se=proxy["se"], event_prob=proxy["event_prob"],
                   price_ratio_sv_over_cv=ref / proxy["mean"], event_ratio_sv_over_cv=pev / proxy["event_prob"],
                   log10_underestimation=float(np.log10(ref / proxy["mean"]))),
               classical_cpu_total=cl["cpu_total"])
    if "mixture" in sv:
        out["mixture"] = sv["mixture"]
    if pn is not None:
        out["wkb_pinn"] = dict(train_cpu_s=pn["train_cpu_s"], train_steps=pn["train_steps"], batch=pn["batch"],
                               final_loss=pn["loss_hist"][-1][2], price_exp_v0=pn["price_exp_v0"],
                               log_err_vs_ref=float(np.log(pn["price_exp_v0"] / ref)), tau0=pn["tau0"],
                               loss_hist=pn["loss_hist"])
    if vn is not None:
        out["vanilla_pinn"] = dict(train_cpu_s=vn["train_cpu_s"], train_steps=vn["train_steps"],
                                   final_loss=vn["loss_hist"][-1][2], price_u0=vn["price_u0"],
                                   rel_err_vs_ref=vn["price_u0"] / ref - 1,
                                   frac_u_nonpositive_on_diag=vn.get("frac_u_nonpositive_on_diag"))
    return out


def fig2(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = OKABE_ITO
    cols = {"vanilla_mc": C["gray"], "const_drift_is": C["orange"], "fw_instanton_is": C["yellow"],
            "fw_ce_instanton_is": C["sky_blue"], "mixture_instanton_is": C["bluish_green"],
            "vanilla_pinn_drift_is": C["vermillion"], "wkb_pinn_doob_is": C["blue"]}
    names = [k for k in res["multi_d"]]
    fig, ax = plt.subplots(2, 2, figsize=(16, 10.5))
    w = 0.12
    x = np.arange(len(names))
    for panel, (key, ylab, ttl) in enumerate([
            ("vrf_vs_mc", "VRF vs vanilla MC (per path)", "(a) variance-reduction factor (per path)"),
            ("work_vrf_vs_mc", "work-normalised VRF vs vanilla MC", "(b) work-normalised VRF (CPU/path, excl. setup)")]):
        a = ax[0, panel]
        for j, (mk, lab) in enumerate(METHODS[1:]):
            vals = [res["multi_d"][n]["estimators"].get(mk, {}).get(key) or np.nan for n in names]
            a.bar(x + (j - 2.5) * w, vals, w, color=cols[mk], label=lab)
        a.set_yscale("log"); a.set_xticks(x); a.set_xticklabels([n.replace("_", "\n") for n in names])
        a.set_ylabel(ylab); a.set_title(ttl)
        if panel == 0:
            a.legend(fontsize=7.5, loc="upper left", ncol=2)
    a = ax[1, 0]
    for j, (mk, lab) in enumerate(METHODS):
        if mk == "vanilla_mc":
            vals = [res["multi_d"][n]["estimators"]["vanilla_mc"]["theoretical_ess_per_1e5"] for n in names]
            lab = "vanilla MC (theory, per 1e5)"
        else:
            vals = [(res["multi_d"][n]["estimators"][mk]["ess_fraction"] * 1e5) if mk in res["multi_d"][n]["estimators"]
                    else np.nan for n in names]
        a.bar(x + (j - 3) * w, np.maximum(vals, 1e-3), w, color=cols[mk], label=lab)
    a.set_yscale("log"); a.set_xticks(x); a.set_xticklabels([n.replace("_", "\n") for n in names])
    a.set_ylabel("payoff-weighted Kish ESS per 1e5 paths"); a.set_title("(c) effective sample size")
    a.legend(fontsize=7, loc="lower right", ncol=2); a.set_ylim(1e-2, 2e5)
    a = ax[1, 1]
    ratio = [res["multi_d"][n]["constant_vol_gaussian_copula_proxy"]["event_ratio_sv_over_cv"] for n in names]
    pev = [res["multi_d"][n]["crash_event_prob"] for n in names]
    pcv = [res["multi_d"][n]["constant_vol_gaussian_copula_proxy"]["event_prob"] for n in names]
    a.bar(x - 0.18, pev, 0.36, color=C["blue"], label="SV (Bergomi) crash prob. (unbiased IS)")
    a.bar(x + 0.18, pcv, 0.36, color=C["gray"], label="const-vol Gaussian-copula proxy")
    for i, rt in enumerate(ratio):
        a.text(x[i], pev[i] * 4.0, f"×{rt:.1e}", ha="center", va="bottom", fontsize=8.5, weight="bold")
    a.set_yscale("log"); a.set_xticks(x); a.set_xticklabels([n.replace("_", "\n") for n in names])
    a.set_ylim(min(pcv) * 1e-2, max(pev) * 3e2)
    a.set_ylabel("P(crash event)"); a.set_title("(d) structural failure of the constant-vol / Gaussian-copula proxy")
    a.legend(fontsize=8, loc="lower left")
    fig.suptitle("H5 Part 2: 5D/10D Bergomi-SV crash tails (P≈1e-5…1e-7): every IS estimator exactly unbiased; "
                 "who wins ESS/VRF?", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_5d_10d_sv_tail_ess_vrf.png")
    plt.close(fig)


def fig3(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = OKABE_ITO
    tt = np.arange(NSTEP + 1) * T / NSTEP
    fig, ax = plt.subplots(2, 3, figsize=(17, 10))
    for row, (d, pk) in enumerate([(10, "basket"), (10, "worst")]):
        cz = PARTS / f"{d}d_{pk}_classical.npz"
        pz = PARTS / f"{d}d_{pk}_pinn.npz"
        if not cz.exists():
            continue
        c = np.load(cz)
        p = np.load(pz) if pz.exists() else None
        K = res["multi_d"][f"{d}d_{pk}"]["K"]
        # (a) spots along the SV instanton
        a = ax[row, 0]
        xs = c["sv_fw_x"]
        cmap = plt.get_cmap("viridis")
        for i in range(d):
            a.plot(tt, np.exp(xs[:, i]), color=cmap(i / max(d - 1, 1)), lw=1.4)
        if pk == "basket":
            a.plot(tt, np.exp(xs).mean(1), color=C["black"], lw=2.6, label="basket (SV instanton)")
        a.plot(tt, np.exp(c["cv_fw_x"]).mean(1) if pk == "basket" else np.exp(c["cv_fw_x"]).min(1),
               color=C["gray"], ls="--", lw=2, label="const-vol instanton (basket/worst)")
        if p is not None:
            fx = p["flow_x"]
            a.plot(tt, np.exp(fx).mean(1) if pk == "basket" else np.exp(fx).min(1), color=C["vermillion"],
                   ls="-.", lw=2, label="WKB-PINN noise-free Doob flow")
        a.axhline(K, color=C["black"], ls=":", lw=1, label=f"strike {K}")
        a.set_xlabel("t (years)"); a.set_ylabel("S_i(t)/S_i(0)")
        a.set_title(f"({'ad'[row]}) {d}D {pk}: FW instanton, spots (colour = asset β)")
        a.legend(fontsize=7.5, loc="lower left")
        # (b) instantaneous vol along instanton
        a = ax[row, 1]
        a.plot(tt, np.sqrt(c["sv_fw_V"]), color=C["blue"], lw=2.4, label="SV instanton  √V_t")
        a.plot(tt, np.sqrt(c["cv_fw_V"]) * np.ones_like(tt), color=C["gray"], ls="--", lw=2, label="const-vol (20%)")
        if p is not None:
            mcfg = res["multi_d"][f"{d}d_{pk}"]["model"]
            xi0, eta, kap = mcfg["xi0"], mcfg["eta"], mcfg["kappa"]
            a.plot(tt, np.sqrt(p["flow_V"]), color=C["vermillion"], ls="-.", lw=2, label="WKB-PINN Doob flow √V_t")
            wgt = p["cond_w"]
            if wgt.sum() > 0:
                wn = wgt / wgt.sum()
                Vc = xi0 * np.exp(eta * p["cond_y"] - 0.5 * eta ** 2 * (1 - np.exp(-2 * kap * tt))[:, None] / (2 * kap))
                mvol = (np.sqrt(Vc) * wn[None]).sum(1)
                q = []
                for k_ in range(NSTEP + 1):
                    o = np.argsort(np.sqrt(Vc[k_])); cw = np.cumsum(wn[o])
                    q.append([np.sqrt(Vc[k_])[o][min(np.searchsorted(cw, qq), len(o) - 1)] for qq in (0.1, 0.9)])
                q = np.array(q)
                a.fill_between(tt, q[:, 0], q[:, 1], color=C["sky_blue"], alpha=0.3,
                               label="P(·|crash) 10-90% band (IS-reweighted)")
                a.plot(tt, mvol, color=C["sky_blue"], lw=1.8, label="E[√V_t | crash] (IS-reweighted)")
        a.set_xlabel("t (years)"); a.set_ylabel("instantaneous vol √V_t")
        a.set_title(f"({'be'[row]}) {d}D {pk}: vol leg of the crash instanton"); a.legend(fontsize=7.5)
        # (c) conditional crash paths in (stat, vol) plane
        a = ax[row, 2]
        if p is not None and p["cond_w"].sum() > 0:
            mcfg = res["multi_d"][f"{d}d_{pk}"]["model"]
            xi0, eta, kap = mcfg["xi0"], mcfg["eta"], mcfg["kappa"]
            wgt = p["cond_w"]; wn = wgt / wgt.sum()
            Vc = xi0 * np.exp(eta * p["cond_y"] - 0.5 * eta ** 2 * (1 - np.exp(-2 * kap * tt))[:, None] / (2 * kap))
            idx = np.random.default_rng(0).choice(wn.size, 60, p=wn)
            for j in idx:
                a.plot(np.exp(p["cond_stat"][:, j]), np.sqrt(Vc[:, j]), color=C["sky_blue"], lw=0.5, alpha=0.5)
            a.plot([], [], color=C["sky_blue"], lw=1, label="60 crash paths resampled ∝ IS weight")
        st = np.log(np.exp(xs).mean(1)) if pk == "basket" else xs.min(1)
        a.plot(np.exp(st), np.sqrt(c["sv_fw_V"]), color=C["blue"], lw=3, label="FW instanton (SV)")
        if p is not None:
            fx = p["flow_x"]
            sf = np.log(np.exp(fx).mean(1)) if pk == "basket" else fx.min(1)
            a.plot(np.exp(sf), np.sqrt(p["flow_V"]), color=C["vermillion"], ls="-.", lw=2, label="WKB-PINN flow")
        a.axvline(K, color=C["black"], ls=":", lw=1)
        a.set_xlabel("basket / worst-of level"); a.set_ylabel("√V")
        a.set_title(f"({'cf'[row]}) {d}D {pk}: joint (spot, vol) crash trajectories"); a.legend(fontsize=7.5)
    fig.suptitle("H5: instanton (most-probable) crash trajectory in spot + vol space — vol spikes first, spots follow",
                 fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_instanton_crash_trajectory.png")
    plt.close(fig)


def main():
    setup_style()
    r1 = load(OUT / "results_1d.json")
    res = dict(hypothesis="H5: WKB/log-PINN + Doob h-transform unbiased MC for 1e-5..1e-8 crash tails",
               one_d=r1, multi_d={})
    for d, pk in CASES:
        m = merge_case(d, pk)
        if m is not None:
            res["multi_d"][f"{d}d_{pk}"] = m
    json.dump(res, open(OUT / "results_h5.json", "w"), indent=1, default=float)
    fig2(res)
    fig3(res)
    # console summary
    for n, m in res["multi_d"].items():
        print(f"\n== {n}  K={m['K']}  price {m['reference_price']:.4e} ± {m['reference_price_se']:.1e}  "
              f"P(event) {m['crash_event_prob']:.3e}  CV proxy ratio x{m['constant_vol_gaussian_copula_proxy']['event_ratio_sv_over_cv']:.2e}")
        for k, e in m["estimators"].items():
            print(f"  {k:24s} mean {e['mean']:.4e} relSE {e['rel_se']:.4f} z {e['z_vs_reference'] if e['z_vs_reference'] is not None else float('nan'):+.2f} "
                  f"relvar {e['rel_var']:.3e} ESS% {100 * e['ess_fraction']:6.2f} VRF {e['vrf_vs_mc'] or 0:.3e} "
                  f"workVRF {e['work_vrf_vs_mc'] or 0:.3e} us/path {e['cpu_per_path_us']:.1f} t1% {e['cpu_s_to_1pct_incl_setup']:.1f}s")
        print("  KILL:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m["kill_test"].items()})
    print("RSS", get_rss_mb())


if __name__ == "__main__":
    main()
