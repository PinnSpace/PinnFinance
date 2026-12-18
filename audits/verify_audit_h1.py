#!/usr/bin/env python
"""Brutal Independent Audit for H1 (Ito-Fenchel & Switching-Band Certificates).

Tests:
  1. 1D Verification (FD truth vs MC certificates):
     - 5 fresh RNG seeds (1001..1005) on collar_uni, fwd_bilat_concave, fwd_uni_stress (eps=0.05)
     - 0 pathwise ordering violations & 95% CI containment check
     - Time-step refinement n_mc in divisors of cached U snapshot grid (e.g. 10, 20, 25, 50, 100)
     - Fenchel identity residual-vs-direct check & variance reduction factor
  2. 5D C_d5_g1 (smooth) and C_d5_g2 (hard kink max(S1,S2)-K):
     - 5 fresh RNG seeds (2001..2005) on cached B90 LSQ-3 and PINN checkpoints
     - 0 pathwise ordering violations, seed-to-seed overlap, and containment vs results_h1.json ref
     - CRN paired time-step refinement n_steps in [25, 50, 100, 200, 400] on C_d5_g2
     - Kink-at-t=T Ito-identity verification comparing anchored=True (exact clean kink) vs
       anchored=False smooth C^{1,2} PINN (kink absorbed entirely by Delta_T = g - u_theta(T))
  3. H1 Grid & Classical Baseline Fairness Audit:
     - Verify zero stale Picard caches (m_root is None)
     - CPU wall-clock parity across proxy, picard1, picard2, lsmc2, lsmc3, lsq3, pinn
     - Reference containment rate across the entire H1 benchmark grid

Saves structured JSON results to /home/stoch/Desktop/PINNS/audits/audit_h1_results.json.
"""
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

sys.path.insert(0, "/home/stoch/Desktop/PINNS")
sys.path.insert(0, "/home/stoch/Desktop/PINNS/h1_certificates")

from shared import configure_cpu, get_rss_mb  # noqa: E402

configure_cpu(threads=1, enable_x64=True)

import glob  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import xva_model as xm  # noqa: E402
import certificate as ce  # noqa: E402
import verify_1d_fd as v1d  # noqa: E402
import benchmark_5d_10d as bm  # noqa: E402
from pinn import PINN  # noqa: E402

ROOT = "/home/stoch/Desktop/PINNS"
H1_DIR = os.path.join(ROOT, "h1_certificates")
AUDIT_DIR = os.path.join(ROOT, "audits")
BPS = 1e4 / 100.0  # S0 = 100.0 -> 1e-4 * 100 = 0.01 = 1 bp is 100 * val


def to_py(obj):
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def intervals_overlap(a, b, tol=0.0):
    return (a[0] <= b[1] + tol) and (b[0] <= a[1] + tol)


# ----------------------------------------------------------------------------- Test 1: 1D Multi-Seed & Refinement
def audit_1d():
    print("\n=== [H1 Audit Test 1] 1D Multi-Seed Containment & Time-Step Refinement ===", flush=True)
    cases = {c.name: c for c in v1d.make_cases()}
    target_names = ["collar_uni", "fwd_bilat_concave", "fwd_uni_stress"]
    eps = 0.05
    seeds = [1001, 1002, 1003, 1004, 1005]
    n_paths = 20_000
    out = {}

    for name in target_names:
        case = cases[name]
        with open(os.path.join(H1_DIR, "cache", f"part1_fd_{name}.json")) as fh:
            fdc = json.load(fh)
        with open(os.path.join(H1_DIR, "cache", f"stores_{name}.pkl"), "rb") as fh:
            stores = pickle.load(fh)
        Usub = np.load(os.path.join(H1_DIR, "cache", f"U_{name}.npy"))

        J, Nt = int(fdc["J"]), int(fdc["Nt"])
        n_sub = int(Usub.shape[0] - 1)
        u_stride = Nt // n_sub
        assert Nt % n_sub == 0, f"Unexpected snapshot grid Nt={Nt}, n_sub={n_sub}"
        fd = v1d.FD(case.T, J, Nt)
        Ufull = {n: Usub[n // u_stride] for n in range(0, Nt + 1, u_stride)}
        st = stores[eps] if eps in stores else stores[str(eps)]
        ustar = float(fdc["u_star_fd"])
        fd_ref = fdc["eps"][str(eps)]

        # 5 seeds at max snapshot resolution n_mc = n_sub (=100)
        seed_rows = []
        n_viol_total = 0
        n_contain_fail = 0
        for sd in seeds:
            rng = np.random.default_rng(sd)
            r = v1d.mc_certificates(fd, case, Ufull, eps, st, n_sub, n_paths, rng, batch=10_000)
            viol = int(r["pathwise_order_violations"])
            n_viol_total += viol
            if case.concave:
                lo_p, hi_p = r["Lband2"]["ci95_low"], r["F_res"]["ci95_high"]
                lo_r, hi_r = r["L"]["ci95_low"], r["U"]["ci95_high"]
                id_hi = r["F_res"]["ci95_high"] >= ustar
                c_prim = (lo_p <= ustar <= hi_p)
            else:
                lo_p, hi_p = r["F_res"]["ci95_low"], r["Uband2"]["ci95_high"]
                lo_r, hi_r = r["L"]["ci95_low"], r["U"]["ci95_high"]
                id_hi = r["F_res"]["ci95_low"] <= ustar
                c_prim = (lo_p <= ustar <= hi_p)
            c_raw = (lo_r <= ustar <= hi_r)
            if not (c_prim and c_raw):
                n_contain_fail += 1
            dd = r["F_minus_dir"]
            id_z = float(dd["mean"] / dd["se"]) if dd["se"] > 0 else 0.0
            row = {
                "seed": sd,
                "u_star_fd": ustar,
                "L_mean": r["L"]["mean"],
                "L_ci95_low": r["L"]["ci95_low"],
                "Lband2_mean": r["Lband2"]["mean"],
                "F_res_mean": r["F_res"]["mean"],
                "Uband2_mean": r["Uband2"]["mean"],
                "U_mean": r["U"]["mean"],
                "U_ci95_high": r["U"]["ci95_high"],
                "prim_cert": [lo_p, hi_p],
                "prim_width_bps": (hi_p - lo_p) * BPS,
                "contained_prim": bool(c_prim),
                "contained_raw": bool(c_raw),
                "fenchel_side_ok": bool(id_hi),
                "identity_diff_mean": dd["mean"],
                "identity_z": id_z,
                "vr_direct_over_residual": r["var_ratio_direct_over_residual"],
                "viol": viol,
            }
            seed_rows.append(row)
            print(f"  [1D {name}] seed={sd} u*={ustar:.4f} prim=[{lo_p:.4f},{hi_p:.4f}] "
                  f"w={row['prim_width_bps']:.2f}bp id_z={id_z:+.2f} VR={row['vr_direct_over_residual']:.0f}x "
                  f"viol={viol} ok={c_prim and c_raw}", flush=True)

        # Time-step refinement across exact divisors of n_sub (snapshot grid)
        grids = [k for k in [10, 20, 25, 50, 100] if n_sub % k == 0 and Nt % k == 0]
        dt_rows = []
        for n_mc in grids:
            r = v1d.mc_certificates(fd, case, Ufull, eps, st, n_mc, n_paths, np.random.default_rng(1001), batch=10_000)
            dd = r["F_minus_dir"]
            id_z = float(dd["mean"] / dd["se"]) if dd["se"] > 0 else 0.0
            lo_r, hi_r = r["L"]["ci95_low"], r["U"]["ci95_high"]
            dt_rows.append({
                "n_mc": n_mc,
                "dt": case.T / n_mc,
                "L_minus_ustar_bps": (r["L"]["mean"] - ustar) * BPS,
                "Lband2_minus_ustar_bps": (r["Lband2"]["mean"] - ustar) * BPS,
                "F_minus_ustar_bps": (r["F_res"]["mean"] - ustar) * BPS,
                "U_minus_ustar_bps": (r["U"]["mean"] - ustar) * BPS,
                "F_minus_fd_bps": (r["F_res"]["mean"] - fd_ref["F_res"]) * BPS,
                "identity_diff_bps": dd["mean"] * BPS,
                "identity_se_bps": dd["se"] * BPS,
                "identity_z": id_z,
                "contained_raw": bool(lo_r <= ustar <= hi_r),
                "viol": int(r["pathwise_order_violations"]),
            })
        out[name] = {
            "concave": bool(case.concave),
            "T": float(case.T),
            "u_star_fd": ustar,
            "fd_F_res": float(fd_ref["F_res"]),
            "n_paths_per_run": n_paths,
            "seeds": seed_rows,
            "n_violations_total": n_viol_total,
            "n_containment_failures": n_contain_fail,
            "dt_refinement": dt_rows,
        }
    return out


# ----------------------------------------------------------------------------- Test 2: 5D Seeds, dtcheck & Kink
def audit_5d():
    print("\n=== [H1 Audit Test 2] 5D Multi-Seed, CRN dt-Refinement & Kink at t=T ===", flush=True)
    h1_path = os.path.join(H1_DIR, "results_h1.json")
    h1_ref = {}
    if os.path.exists(h1_path):
        with open(h1_path) as fh:
            h1_data = json.load(fh)
        for key, cs in h1_data.get("part2_5d_10d", {}).get("cases", {}).items():
            if "reference" in cs:
                h1_ref[key] = [cs["reference"]["lo"], cs["reference"]["hi"]]

    seeds = [2001, 2002, 2003, 2004, 2005]
    seed_results = {}
    for key in ["C_d5_g1", "C_d5_g2"]:
        reg, d, payn = bm.CASES[key]
        mkt, xva, pay = xm.build(reg, d, payn)
        n_steps = xm.N_STEPS[mkt.T]
        ref_int = h1_ref.get(key)
        seed_results[key] = {"ref_interval": ref_int, "methods": {}}

        for method in ["lsq3", "pinn"]:
            obj = bm.rebuild_candidate(method, f"{key}_B90", mkt, xva, pay)
            if obj is None:
                print(f"  [WARN] Missing checkpoint {method}_{key}_B90.pkl", flush=True)
                continue
            cand = obj.candidate(chunk=1000) if method == "pinn" else obj
            rows = []
            viols = 0
            overlaps_ref = 0
            for sd in seeds:
                r = ce.certify(cand, mkt, xva, pay, 20_000, n_steps, np.random.default_rng(sd), batch=4000)
                v = int(r["pathwise_order_violations"]) + int(r["pathwise_order_violations_gb"])
                viols += v
                cert_gb = r["cert_gb"]
                ov = True if ref_int is None else intervals_overlap(cert_gb, ref_int)
                if ov:
                    overlaps_ref += 1
                w_bps = (cert_gb[1] - cert_gb[0]) * BPS
                rows.append({
                    "seed": sd,
                    "Lgb": r["Lgb"]["mean"],
                    "Lgb_se": r["Lgb"]["se"],
                    "Fgb": r["Fgb"]["mean"],
                    "Fgb_se": r["Fgb"]["se"],
                    "U": r["U"]["mean"],
                    "L": r["L"]["mean"],
                    "cert_gb": cert_gb,
                    "width_gb_bps": w_bps,
                    "vr_fgb": r["var_ratio_Fgbdir_over_Fgb"],
                    "viol_raw": r["pathwise_order_violations"],
                    "viol_gb": r["pathwise_order_violations_gb"],
                    "overlaps_ref": ov,
                    "runtime_s": r["cert_time_s"],
                })
                print(f"  [5D {key} {method}] seed={sd} gb=[{cert_gb[0]:.4f},{cert_gb[1]:.4f}] "
                      f"w={w_bps:.2f}bp VR={r['var_ratio_Fgbdir_over_Fgb']:.0f}x viol={v} ref_ok={ov}", flush=True)
            pairwise_overlap = all(
                intervals_overlap(rows[i]["cert_gb"], rows[j]["cert_gb"])
                for i in range(len(rows)) for j in range(i + 1, len(rows))
            )
            widths = [x["width_gb_bps"] for x in rows]
            seed_results[key]["methods"][method] = {
                "rows": rows,
                "n_violations_total": viols,
                "overlaps_ref_count": overlaps_ref,
                "pairwise_overlap_all": pairwise_overlap,
                "width_mean_bps": float(np.mean(widths)),
                "width_std_bps": float(np.std(widths, ddof=1)),
                "vr_mean": float(np.mean([x["vr_fgb"] for x in rows])),
            }

    # Part 2b: CRN time-step refinement on C_d5_g2 (hard kink, long T=10y -> N_prod=200)
    print("  [5D CRN dt-refinement on C_d5_g2]", flush=True)
    reg, d, payn = bm.CASES["C_d5_g2"]
    mkt, xva, pay = xm.build(reg, d, payn)
    dt_grids = [25, 50, 100, 200, 400]
    crn_dt = {}
    for method in ["lsq3", "pinn"]:
        obj = bm.rebuild_candidate(method, f"C_d5_g2_B90", mkt, xva, pay)
        if obj is None:
            continue
        cand = obj.candidate(chunk=1000) if method == "pinn" else obj
        per = {}
        for ns in dt_grids:
            per[ns] = ce.certify(cand, mkt, xva, pay, 10_000, ns, np.random.default_rng(0),
                                 batch=4000, crn=(7777, 400), return_paths=True)
        fine = per[400]["paths"]
        rows = []
        for ns in dt_grids:
            row = {"n_steps": ns, "dt": mkt.T / ns, "width_gb_bps": (per[ns]["cert_gb"][1] - per[ns]["cert_gb"][0]) * BPS,
                   "viol": per[ns]["pathwise_order_violations"] + per[ns]["pathwise_order_violations_gb"]}
            for k in ["Lgb", "Fgb", "F", "F_dir"]:
                diff = per[ns]["paths"][k] - fine[k]
                row[k] = per[ns][k]["mean"]
                row[f"d{k}_vs_400_bps"] = float(np.mean(diff) * BPS)
                row[f"d{k}_vs_400_se_bps"] = float(np.std(diff, ddof=1) / np.sqrt(len(diff)) * BPS)
            rows.append(row)
            print(f"    [{method}] Nt={ns:3d} dLgb={row['dLgb_vs_400_bps']:+.3f}+-{row['dLgb_vs_400_se_bps']:.3f}bp "
                  f"dFgb={row['dFgb_vs_400_bps']:+.3f}+-{row['dFgb_vs_400_se_bps']:.3f}bp w={row['width_gb_bps']:.2f}bp",
                  flush=True)
        crn_dt[method] = rows
        del per

    # Part 2c: Kink-at-t=T Ito identity audit on C_d5_g2 (anchored=True vs anchored=False)
    print("  [5D Kink-at-t=T Audit on C_d5_g2: anchored=True vs anchored=False smooth C^{1,2} PINN]", flush=True)
    c_mid = 0.5 * (xva.am + float(xva.alpha_plus(np.asarray(mkt.S0)[None, :])[0]))
    pinn_anch = bm.rebuild_candidate("pinn", "C_d5_g2_B90", mkt, xva, pay)
    cand_anch = pinn_anch.candidate(chunk=1000)

    # Train a fresh smooth C^{1,2} unanchored PINN briefly (10s) so Delta_T absorbs the entire kink at t=T
    pinn_free = PINN(mkt, xva, pay, c_mid, width=48, depth=2, seed=99, anchored=False)
    pinn_free.train(10.0, np.random.default_rng(99), batch=512, lr0=3e-3, lr_min=5e-5, dtype=jnp.float32)
    cand_free = pinn_free.candidate(chunk=1000)

    # Check Delta_T amplitude at T on 10_000 terminal paths
    S_T = mkt.sample_marginal(mkt.S0, np.full(10_000, mkt.T), np.random.default_rng(9901))
    g_T = pay.g(S_T)
    u_anch_T, _ = cand_anch.eval(mkt.T, S_T)
    u_free_T, _ = cand_free.eval(mkt.T, S_T)
    dt_anch_max = float(np.max(np.abs(g_T - u_anch_T)))
    dt_free_rmse = float(np.sqrt(np.mean((g_T - u_free_T) ** 2)))
    dt_free_max = float(np.max(np.abs(g_T - u_free_T)))

    kink_audit = {
        "delta_T_anchored_max_abs": dt_anch_max,
        "delta_T_free_rmse": dt_free_rmse,
        "delta_T_free_max_abs": dt_free_max,
        "runs": {},
    }
    for label, cand in [("anchored_exact_kink", cand_anch), ("unanchored_smooth_C12_DeltaT", cand_free)]:
        kink_audit["runs"][label] = []
        for ns in [50, 200]:
            r = ce.certify(cand, mkt, xva, pay, 12_000, ns, np.random.default_rng(0),
                           batch=4000, crn=(8888, 200), return_paths=True)
            diff_F = r["paths"]["F"] - r["paths"]["F_dir"]
            m_F = float(np.mean(diff_F))
            se_F = float(np.std(diff_F, ddof=1) / np.sqrt(len(diff_F)))
            diff_gb = r["paths"]["Fgb"] - r["paths"]["Fgb_dir"]
            m_gb = float(np.mean(diff_gb))
            se_gb = float(np.std(diff_gb, ddof=1) / np.sqrt(len(diff_gb)))
            entry = {
                "n_steps": ns,
                "F_mean": r["F"]["mean"],
                "F_dir_mean": r["F_dir"]["mean"],
                "F_minus_Fdir_bps": m_F * BPS,
                "F_minus_Fdir_se_bps": se_F * BPS,
                "F_identity_z": m_F / max(se_F, 1e-16),
                "Fgb_minus_Fgbdir_bps": m_gb * BPS,
                "Fgb_minus_Fgbdir_se_bps": se_gb * BPS,
                "Fgb_identity_z": m_gb / max(se_gb, 1e-16),
                "Lgb": r["Lgb"]["mean"],
                "Fgb": r["Fgb"]["mean"],
                "width_gb_bps": (r["cert_gb"][1] - r["cert_gb"][0]) * BPS,
                "viol_raw": r["pathwise_order_violations"],
                "viol_gb": r["pathwise_order_violations_gb"],
            }
            kink_audit["runs"][label].append(entry)
            print(f"    [{label}] Nt={ns:3d}: E[F-Fdir]={entry['F_minus_Fdir_bps']:+.3f}+-{entry['F_minus_Fdir_se_bps']:.3f}bp "
                  f"(z={entry['F_identity_z']:+.2f}) viol={entry['viol_raw']}+{entry['viol_gb']} w_gb={entry['width_gb_bps']:.2f}bp",
                  flush=True)

    return {"multi_seed": seed_results, "crn_dt_C_d5_g2": crn_dt, "kink_at_T": kink_audit}


# ----------------------------------------------------------------------------- Test 3: Fairness & Cache Integrity
def audit_grid_fairness():
    print("\n=== [H1 Audit Test 3] Cache Integrity & Equal-CPU Baseline Fairness ===", flush=True)
    kt_dir = os.path.join(H1_DIR, "cache", "kt")
    picard_files = sorted(glob.glob(os.path.join(kt_dir, "*_picard*.json")))
    stale_picard = []
    for pf in picard_files:
        try:
            d = json.load(open(pf))
            if d.get("m_root") is None:
                stale_picard.append(os.path.basename(pf))
        except Exception as exc:
            stale_picard.append(f"{os.path.basename(pf)}:{exc}")

    h1_path = os.path.join(H1_DIR, "results_h1.json")
    fairness = {"n_picard_files_checked": len(picard_files), "stale_picard_files": stale_picard}
    if os.path.exists(h1_path):
        data = json.load(open(h1_path))
        by_method = {}
        n_runs = 0
        n_overlap = 0
        n_viol = 0
        for key, cs in data.get("part2_5d_10d", {}).get("cases", {}).items():
            for r in cs.get("runs", []):
                n_runs += 1
                if r.get("overlaps_reference"):
                    n_overlap += 1
                n_viol += int(r.get("viol_gb") or 0)
                m = r["method"]
                by_method.setdefault(m, []).append(r["cpu_s"] / max(r["budget_s"], 1e-9))
        method_ratios = {
            m: {
                "count": len(v),
                "min_cpu_over_budget": float(min(v)),
                "median_cpu_over_budget": float(np.median(v)),
                "max_cpu_over_budget": float(max(v)),
            }
            for m, v in sorted(by_method.items())
        }
        fairness.update({
            "total_grid_runs": n_runs,
            "reference_overlap_count": n_overlap,
            "reference_overlap_rate": float(n_overlap / max(n_runs, 1)),
            "total_viol_gb": n_viol,
            "cpu_budget_ratios_by_method": method_ratios,
            "verdicts_summary": data.get("part2_5d_10d", {}).get("verdict_summary"),
        })
    print(f"  picard_files={len(picard_files)} stale={len(stale_picard)} "
          f"overlap={fairness.get('reference_overlap_count')}/{fairness.get('total_grid_runs')}", flush=True)
    return fairness


def main():
    t0 = time.time()
    out = {
        "audit": "H1 Independent Brutal Audit",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test1_1d": audit_1d(),
        "test2_5d": audit_5d(),
        "test3_fairness_integrity": audit_grid_fairness(),
        "elapsed_s": time.time() - t0,
        "peak_rss_mb": get_rss_mb(),
    }
    out_path = os.path.join(AUDIT_DIR, "audit_h1_results.json")
    with open(out_path, "w") as fh:
        json.dump(to_py(out), fh, indent=2)
    print(f"\n[H1 AUDIT DONE] saved {out_path} in {out['elapsed_s']:.1f}s (rss={out['peak_rss_mb']:.0f}MB)", flush=True)


if __name__ == "__main__":
    main()
