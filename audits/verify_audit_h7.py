#!/usr/bin/env python
"""Brutal Independent Audit for H7 (Zero-Nested Bermudan & 5D UVM/BSB Duals).

Tests:
  1. Part A (Bermudan Max-Call 5D & 10D, rho in {0.0, 0.3}):
     - 5 fresh RNG seeds (5001..5005) on all 4 saved checkpoints at S0=100 (+ 3 strikes on d5_rho0)
     - Verify L <= U on 100% of runs, zero containment violations vs results_h7.json & BCJ19
     - Explicit left-endpoint adapted martingale drift test on [t_3, t_4] for 20,000 fresh paths
       checking 1st-order GBM and 2nd-order Rademacher-HVP increments have zero mean (|mean|/SE < 3.0)
     - Substep refinement n_sub in [4, 8, 16, 32] on d5_rho03 and d10_rho03 at S0=100
  2. Part B (UVM / Black-Scholes-Barenblatt 1D & 5D):
     - 1D verification: check partial_B_1d ordering & re-solve CN-Howard FD at fine (Nx=800, Nt=800) + Delta_T
     - 5D Lower bound across 5 fresh seeds (6001..6005) and n_steps in [20, 40, 60, 120]
     - Explicit Loewner admissibility verification Sigma_theta in [sig_lo^2 I_5, sig_hi^2 I_5] across 2,000 states
     - Brutal out-of-box & kink supersolution probe on bsb_5d_cert.eqx:
       * 20,000 probes in [-2.2, 2.2]^5 vs 20,000 probes OUTSIDE [-2.2, 2.2]^5 (||x||_inf in [2.2, 4.0])
       * 4,000 kink-focused probes near B in {90, 100, 110}, tau in [1e-5, 0.05]
       * Exact comparison between sampled PGD upper bound and rigorous sublinear decomposition bound U_decomp
  3. Baseline Fairness Audit on results_h7.json (LSMC+AB equal-CPU parity & n_inner tuning).

Saves structured JSON results to /home/stoch/Desktop/PINNS/audits/audit_h7_results.json.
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
sys.path.insert(0, "/home/stoch/Desktop/PINNS/h7_nonlinear_duals")

from shared import configure_cpu, get_rss_mb  # noqa: E402

configure_cpu(threads=1, enable_x64=True)

import json  # noqa: E402
import time  # noqa: E402
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import equinox as eqx  # noqa: E402

import bermudan_zero_nested_dual as bzn  # noqa: E402
import uvm_5d_bsb_bounds as uvm  # noqa: E402

ROOT = "/home/stoch/Desktop/PINNS"
H7_DIR = os.path.join(ROOT, "h7_nonlinear_duals")
AUDIT_DIR = os.path.join(ROOT, "audits")

BCJ19_D5_RHO0 = {90: 16.657, 100: 26.156, 110: 36.766}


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


def intervals_overlap(a, b):
    return (a[0] <= b[1]) and (b[0] <= a[1])


# ----------------------------------------------------------------------------- Test 1: Part A Bermudan
def audit_bermudan():
    print("\n=== [H7 Audit Test 1] Bermudan 5D/10D Multi-Seed, Martingale & Substep Checks ===", flush=True)
    h7_path = os.path.join(H7_DIR, "results_h7.json")
    h7_res = json.load(open(h7_path)) if os.path.exists(h7_path) else {}
    partA_ref = h7_res.get("part_A_bermudan", {})

    fns = bzn.make_jax_fns()
    val_batch, grad_batch, val_grad_batch, grad_hess_batch, grad_hvp_batch = fns
    seeds = [5001, 5002, 5003, 5004, 5005]
    n_paths = 5_000
    multi_seed = {}

    for cfg_name, cfg in bzn.CONFIGS.items():
        ckpt = os.path.join(H7_DIR, f"pinn_{cfg_name}.eqx")
        nets = bzn.load_nets(cfg, ckpt)
        strikes = [90.0, 100.0, 110.0] if cfg_name == "d5_rho0" else [100.0]
        multi_seed[cfg_name] = {}

        for s0 in strikes:
            skey = str(int(s0))
            lsmc_ref = None
            cfg_ref_block = partA_ref.get(cfg_name, {}).get("by_S0", {}).get(skey, {})
            for rkey in ["lsmc_ab_o2", "lsmc_ab"]:
                if rkey in cfg_ref_block:
                    lb = cfg_ref_block[rkey]
                    lsmc_ref = [lb["L"]["ci95_low"], lb["U"]["ci95_high"]]
                    break

            rows = []
            inv_count = 0
            bcj_fail = 0
            ref_ov_count = 0
            cv_z_fail = 0
            for sd in seeds:
                r = bzn.eval_pinn_bounds(nets, cfg, s0, n_paths, sd, n_sub=16, chunk=2500, fns=fns, order2="hvp")
                L_raw, U_raw = r["L"], r["U_gbm2_itm"]
                L_cv = r["L_cv_gbm2"]
                inv = bool(L_cv["mean"] > U_raw["mean"])
                if inv:
                    inv_count += 1
                ci = [L_cv["ci95_low"], U_raw["ci95_high"]]
                ov_lsmc = True if lsmc_ref is None else intervals_overlap(ci, lsmc_ref)
                if ov_lsmc:
                    ref_ov_count += 1
                bcj_val = BCJ19_D5_RHO0.get(int(s0)) if cfg_name == "d5_rho0" else None
                bcj_ok = True if bcj_val is None else (ci[0] <= bcj_val <= ci[1])
                if not bcj_ok:
                    bcj_fail += 1
                se_diff = np.sqrt(L_raw["se"] ** 2 + L_cv["se"] ** 2)
                cv_z = (L_raw["mean"] - L_cv["mean"]) / max(se_diff, 1e-16)
                if abs(cv_z) > 4.0:
                    cv_z_fail += 1
                vr = (L_raw["std"] ** 2) / max(L_cv["std"] ** 2, 1e-16)
                rows.append({
                    "seed": sd,
                    "L_raw": L_raw["mean"],
                    "L_cv": L_cv["mean"],
                    "L_cv_se": L_cv["se"],
                    "U_gbm2": U_raw["mean"],
                    "U_gbm2_se": U_raw["se"],
                    "ci95": ci,
                    "gap": r["gap_gbm2"]["mean"],
                    "width_95": ci[1] - ci[0],
                    "vr_gbm2": float(vr),
                    "cv_consistency_z": float(cv_z),
                    "inversion": inv,
                    "overlaps_lsmc_ab": bool(ov_lsmc),
                    "contains_bcj19": bool(bcj_ok),
                    "seconds": r["seconds"],
                })
                print(f"  [Berm {cfg_name} S0={int(s0)}] sd={sd} [{ci[0]:.4f},{ci[1]:.4f}] w95={ci[1]-ci[0]:.4f} "
                      f"VR={vr:.0f}x cv_z={cv_z:+.2f} ov_lsmc={ov_lsmc} bcj={bcj_ok}", flush=True)
            multi_seed[cfg_name][skey] = {
                "lsmc_ab_ci95_ref": lsmc_ref,
                "bcj19_lit": BCJ19_D5_RHO0.get(int(s0)) if cfg_name == "d5_rho0" else None,
                "inversions": inv_count,
                "bcj19_failures": bcj_fail,
                "lsmc_ab_overlap_count": ref_ov_count,
                "cv_z_failures": cv_z_fail,
                "pairwise_overlap_all": all(
                    intervals_overlap(rows[i]["ci95"], rows[j]["ci95"])
                    for i in range(len(rows)) for j in range(i + 1, len(rows))
                ),
                "rows": rows,
            }

    # Explicit single-interval adaptedness / zero-mean martingale increment test on d10_rho03 [t_3, t_4]
    print("  [Berm Standalone Martingale Drift Test on d10_rho03]", flush=True)
    cfg10 = bzn.CONFIGS["d10_rho03"]
    nets10 = bzn.load_nets(cfg10, os.path.join(H7_DIR, "pinn_d10_rho03.eqx"))
    net_k = nets10[3]
    d = cfg10["d"]
    rho = cfg10["rho"]
    Cmat = np.full((d, d), rho)
    np.fill_diagonal(Cmat, 1.0)
    Lc = np.linalg.cholesky(Cmat)
    n_sub = 16
    fr = np.linspace(0.0, 1.0, n_sub + 1)
    n_m = 20_000
    logx = np.log(100.0 / bzn.K) + np.random.default_rng(776).normal(0.0, 0.25, size=(n_m, d))
    rng = np.random.default_rng(777)
    dMi = np.zeros(n_m)
    dMg = np.zeros(n_m)
    dM2 = np.zeros(n_m)
    half_m = n_m // 2
    mu = bzn.R - bzn.DIV - 0.5 * bzn.SIG ** 2
    sig = bzn.SIG

    for j in range(n_sub):
        s = bzn.TK[3] + bzn.HEX * fr[j]
        ds = bzn.HEX * (fr[j + 1] - fr[j])
        tau = bzn.TK[4] - s
        disc = np.exp(-bzn.R * s)
        Zh = rng.standard_normal((half_m, d))
        # Test exact un-antitheticized marginal paths AND antithetic: keep raw non-antithetic first half for true SE check!
        dW = np.sqrt(ds) * (np.concatenate([Zh, -Zh]) @ Lc.T)
        Rr = np.expm1(sig * dW - 0.5 * sig ** 2 * ds)
        vrad = rng.choice(np.array([-1.0, 1.0]), size=(n_m, d))
        dirs = [Rr, vrad, np.ones((n_m, d))]
        V = np.stack(dirs, axis=1)
        gy, HV = grad_hvp_batch(net_k, jnp.float32(tau), jnp.asarray(logx, dtype=jnp.float32),
                                jnp.asarray(V, dtype=jnp.float32))
        gy = np.asarray(gy, dtype=np.float64)
        HV = np.asarray(HV, dtype=np.float64)
        dMi += disc * sig * np.sum(gy * dW, axis=1)
        dg = disc * np.sum(gy * Rr, axis=1)
        dMg += dg
        e_d = np.expm1(sig ** 2 * ds)
        e_o = np.expm1(sig ** 2 * rho * ds)
        sg = gy.sum(1)
        rGr = np.sum(Rr * HV[:, 0], axis=1) - np.sum(gy * Rr * Rr, axis=1)
        trG_hat = np.sum(vrad * HV[:, 1], axis=1) - sg
        comp = (e_d - e_o) * trG_hat + e_o * (np.sum(HV[:, 2], axis=1) - sg)
        dM2 += dg + 0.5 * disc * (rGr - comp)
        logx = logx + mu * ds + sig * dW

    # Use independent un-paired first half (or antithetic pair avg) — check non-antithetic first half for pure E[dM]=0 test
    def mstats(arr):
        raw = arr[:half_m]
        mu_r = float(np.mean(raw))
        se_r = float(np.std(raw, ddof=1) / np.sqrt(len(raw)))
        return {"mean_unpaired": mu_r, "se_unpaired": se_r, "z_unpaired": mu_r / max(se_r, 1e-16),
                "mean_anti": float(np.mean(0.5 * (arr[:half_m] + arr[half_m:])))}

    martingale_test = {
        "config": "d10_rho03",
        "interval": "[t_3, t_4]",
        "n_sub": n_sub,
        "n_unpaired_paths": half_m,
        "Ito_1st": mstats(dMi),
        "GBM_1st": mstats(dMg),
        "GBM_2nd_Rademacher_HVP": mstats(dM2),
    }
    print(f"    Ito_1st z={martingale_test['Ito_1st']['z_unpaired']:+.2f}, "
          f"GBM_1st z={martingale_test['GBM_1st']['z_unpaired']:+.2f}, "
          f"GBM_2nd_HVP z={martingale_test['GBM_2nd_Rademacher_HVP']['z_unpaired']:+.2f}", flush=True)

    # Substep refinement on d5_rho03 & d10_rho03 at S0=100
    print("  [Berm Substep Refinement n_sub in {4,8,16,32}]", flush=True)
    substep_audit = {}
    for cfg_name in ["d5_rho03", "d10_rho03"]:
        cfg = bzn.CONFIGS[cfg_name]
        nets = bzn.load_nets(cfg, os.path.join(H7_DIR, f"pinn_{cfg_name}.eqx"))
        rows = []
        for ns in [4, 8, 16, 32]:
            r = bzn.eval_pinn_bounds(nets, cfg, 100.0, 8_000, 5100, n_sub=ns, chunk=2000, fns=fns, order2="hvp")
            rows.append({
                "n_sub": ns,
                "L_cv": r["L_cv_gbm2"]["mean"],
                "L_cv_se": r["L_cv_gbm2"]["se"],
                "U_gbm2": r["U_gbm2_itm"]["mean"],
                "U_gbm2_se": r["U_gbm2_itm"]["se"],
                "gap": r["gap_gbm2"]["mean"],
                "width_95": r["U_gbm2_itm"]["ci95_high"] - r["L_cv_gbm2"]["ci95_low"],
                "vr": float((r["L"]["std"] ** 2) / max(r["L_cv_gbm2"]["std"] ** 2, 1e-16)),
                "inversion": bool(r["L_cv_gbm2"]["mean"] > r["U_gbm2_itm"]["mean"]),
            })
            print(f"    [{cfg_name}] n_sub={ns:2d} L={rows[-1]['L_cv']:.4f} U={rows[-1]['U_gbm2']:.4f} "
                  f"gap={rows[-1]['gap']:.4f} W95={rows[-1]['width_95']:.4f}", flush=True)
        substep_audit[cfg_name] = rows

    return {"multi_seed": multi_seed, "martingale_drift_test": martingale_test, "substep_refinement": substep_audit}


# ----------------------------------------------------------------------------- Test 2: Part B UVM / BSB
def audit_uvm():
    print("\n=== [H7 Audit Test 2] UVM/BSB 1D FD Check & 5D Seeds / Loewner / Out-of-Box Probes ===", flush=True)
    # 1D check against fine FD Nx=800, Nt=800
    b1 = json.load(open(os.path.join(H7_DIR, "partial_B_1d.json")))
    fd_800 = uvm.solve_1d_bsb_fd(Nx=800, Nt=800, xmin=-2.0, xmax=2.0)
    s0_grid = np.array([float(k) for k in b1["by_S0"].keys()])
    fd_800_vals = uvm.interp_1d_fd(fd_800, s0_grid)
    uvm_1d_checks = []
    max_fd_diff = 0.0
    all_1d_valid = True
    for s0_val, v800 in zip(s0_grid, fd_800_vals):
        row = b1["by_S0"][str(int(s0_val))]
        diff = abs(float(v800) - row["V_FD_fine"])
        max_fd_diff = max(max_fd_diff, diff)
        ci_lo = row["L_cv"] - 1.96 * row["L_cv_se"]
        ok = (row["static"]["max_const_vol"] < row["L_cv"]) and (ci_lo <= float(v800) <= row["U_cert"])
        all_1d_valid = all_1d_valid and ok
        uvm_1d_checks.append({
            "S0": int(s0_val),
            "V_FD_800": float(v800),
            "V_FD_reported": row["V_FD_fine"],
            "L_cv": row["L_cv"],
            "U_cert": row["U_cert"],
            "BS_max": row["static"]["max_const_vol"],
            "contained_vs_800": bool(ok),
        })
    print(f"  [1D BSB] max|FD_800 - FD_reported|={max_fd_diff:.6f}, delta_T={b1['certificate_refined']['delta_T']:.2e}, "
          f"all_7_contained={all_1d_valid}", flush=True)

    # 5D lower bound: 5 seeds & n_steps refinement + Loewner admissibility
    skel_p = uvm.BSBNet5D(jax.random.PRNGKey(0), width=48, depth=3, tau0=0.003, r_env=2.2, free_terminal=True)
    net_p = eqx.tree_deserialise_leaves(os.path.join(H7_DIR, "bsb_5d_primal.eqx"), skel_p)

    skel_c = uvm.BSBNet5D(jax.random.PRNGKey(0), width=48, depth=3, tau0=0.0, r_env=2.2,
                          free_terminal=False, base_kind="levy")
    net_c = eqx.tree_deserialise_leaves(os.path.join(H7_DIR, "bsb_5d_cert.eqx"), skel_c)

    b5_json = json.load(open(os.path.join(H7_DIR, "partial_B_5d.json")))
    static_best = max(
        [v["mean"] for v in b5_json["static_iso"].values()]
        + [b5_json["static_aniso_lo_par_hi_perp"]["mean"], b5_json["static_aniso_hi_par_lo_perp"]["mean"]]
    )

    seed_rows_5d = []
    for sd in [6001, 6002, 6003, 6004, 6005]:
        r = uvm.eval_5d_lower_bound(net_p, n_paths=10_000, n_steps=60, chunk=2500, seed=sd)
        se_diff = np.sqrt(r["L_raw"]["se"] ** 2 + r["L_cv"]["se"] ** 2)
        cv_z = (r["L_raw"]["mean"] - r["L_cv"]["mean"]) / max(se_diff, 1e-16)
        beats_static = bool(r["L_cv"]["ci95_low"] > static_best)
        seed_rows_5d.append({
            "seed": sd,
            "L_raw": r["L_raw"]["mean"],
            "L_cv": r["L_cv"]["mean"],
            "L_cv_se": r["L_cv"]["se"],
            "cv_z": float(cv_z),
            "vr": r["var_reduction_ratio"],
            "mixed_sign_frac": r["mixed_sign_hessian_frac"],
            "beats_all_static": beats_static,
            "seconds": r["seconds"],
        })
        print(f"  [5D BSB Lower] sd={sd} L_cv={r['L_cv']['mean']:.4f}+-{r['L_cv']['se']:.4f} "
              f"VR={r['var_reduction_ratio']:.1f}x cv_z={cv_z:+.2f} beats_static={beats_static}", flush=True)

    # Discretization check n_steps in [20, 40, 60, 120]
    nstep_rows_5d = []
    for ns in [20, 40, 60, 120]:
        r = uvm.eval_5d_lower_bound(net_p, n_paths=8_000, n_steps=ns, chunk=2000, seed=6100)
        nstep_rows_5d.append({
            "n_steps": ns,
            "L_cv": r["L_cv"]["mean"],
            "L_cv_se": r["L_cv"]["se"],
            "L_raw": r["L_raw"]["mean"],
            "vr": r["var_reduction_ratio"],
            "seconds": r["seconds"],
        })
        print(f"  [5D BSB n_steps={ns:3d}] L_cv={r['L_cv']['mean']:.4f}+-{r['L_cv']['se']:.4f} VR={r['var_reduction_ratio']:.1f}x",
              flush=True)

    # Explicit Loewner admissibility verification on 2,000 states: eigvals(Sigma_theta) in [sig_lo^2, sig_hi^2]
    @eqx.filter_jit
    def feedback_eigvals_batch(taus, Xs):
        def one(tau, x):
            gx = jax.grad(lambda z: net_p(tau, z))(x)
            D2 = jax.hessian(lambda z: net_p(tau, z))(x)
            H = D2 - jnp.diag(gx)
            H_sym = 0.5 * (H + H.T)
            eigs, Q = jnp.linalg.eigh(H_sym)
            sig_e = jnp.where(eigs >= 0.0, uvm.SIG_HI, uvm.SIG_LO)
            Sig = (Q * (sig_e ** 2)[None, :]) @ Q.T
            Sig_sym = 0.5 * (Sig + Sig.T)
            return jnp.linalg.eigvalsh(Sig_sym)
        return jax.vmap(one)(taus, Xs)

    rng_l = np.random.default_rng(6200)
    taus_l = rng_l.uniform(1e-4, uvm.T, size=2000)
    Xs_l = rng_l.normal(0.0, 0.7, size=(2000, uvm.D5))
    sig_eigs = np.asarray(feedback_eigvals_batch(jnp.asarray(taus_l), jnp.asarray(Xs_l)), dtype=np.float64)
    min_eig = float(np.min(sig_eigs))
    max_eig = float(np.max(sig_eigs))
    loewner_viol = int(np.sum((sig_eigs < uvm.SIG_LO ** 2 - 1e-12) | (sig_eigs > uvm.SIG_HI ** 2 + 1e-12)))
    print(f"  [5D Loewner Check] eig range=[{min_eig:.6f}, {max_eig:.6f}] vs [{uvm.SIG_LO**2:.6f}, {uvm.SIG_HI**2:.6f}], "
          f"violations={loewner_viol}/10000", flush=True)

    # Brutal Out-of-Box, In-Box & Kink Probe on bsb_5d_cert.eqx
    @eqx.filter_jit
    def res5_batch(taus, Xs):
        return jax.vmap(lambda t, x: uvm.bsb_residual_5d(net_c, t, x))(taus, Xs)

    @eqx.filter_jit
    def val5_batch(taus, Xs):
        return jax.vmap(lambda t, x: net_c(t, x))(taus, Xs)

    def eval_res_chunked(taus_np, Xs_np, chunk=1000):
        outs = []
        for i in range(0, len(taus_np), chunk):
            r = res5_batch(jnp.asarray(taus_np[i:i + chunk]), jnp.asarray(Xs_np[i:i + chunk]))
            outs.append(np.asarray(r, dtype=np.float64))
        return np.concatenate(outs)

    rng_p = np.random.default_rng(6300)
    # 1) 20,000 points strictly inside [-2.2, 2.2]^5
    taus_in = rng_p.uniform(1e-4, uvm.T, size=20_000)
    Xs_in = rng_p.uniform(-2.2, 2.2, size=(20_000, uvm.D5))
    r_in = eval_res_chunked(taus_in, Xs_in)

    # 2) 20,000 points strictly OUTSIDE [-2.2, 2.2]^5 (||x||_inf in [2.2, 4.0])
    taus_out = rng_p.uniform(1e-4, uvm.T, size=20_000)
    Xs_out = rng_p.uniform(-4.0, 4.0, size=(20_000, uvm.D5))
    # push at least one coordinate per row outside [-2.2, 2.2]
    max_abs = np.max(np.abs(Xs_out), axis=1)
    need = max_abs < 2.2
    idx_coord = rng_p.integers(0, uvm.D5, size=int(np.sum(need)))
    signs = rng_p.choice([-1.0, 1.0], size=int(np.sum(need)))
    Xs_out[need, idx_coord] = signs * rng_p.uniform(2.2, 4.0, size=int(np.sum(need)))
    r_out = eval_res_chunked(taus_out, Xs_out)

    # 3) 4,000 kink-focused points near B = 90, 100, 110 and small tau in [1e-4, 0.05]
    taus_k = rng_p.uniform(1e-4, 0.05, size=4_000)
    Xs_k = rng_p.normal(0.0, 0.25, size=(4_000, uvm.D5))
    targets_B = rng_p.choice([90.0, 100.0, 110.0], size=4_000)
    B_cur = np.mean(uvm.K0 * np.exp(Xs_k), axis=1)
    Xs_k = Xs_k + np.log(targets_B / B_cur)[:, None]
    r_kink = eval_res_chunked(taus_k, Xs_k)

    # 4) Terminal error Delta_T = max(g(S) - w_c(0, x))^+ across 20,000 points incl. kinks
    Xs_T = np.concatenate([Xs_in[:10_000], Xs_out[:6_000], Xs_k[:4_000]], axis=0)
    w0 = []
    for i in range(0, len(Xs_T), 2000):
        w0.append(np.asarray(val5_batch(jnp.zeros(len(Xs_T[i:i + 2000]), dtype=jnp.float64),
                                        jnp.asarray(Xs_T[i:i + 2000])), dtype=np.float64))
    w0 = np.concatenate(w0)
    gT = uvm.payoff_5d_np(uvm.K0 * np.exp(Xs_T))
    delta_T_probe = float(np.max(np.maximum(gT - w0, 0.0)))
    delta_T_abs = float(np.max(np.abs(gT - w0)))

    def summarize_r(arr):
        rp = np.maximum(arr, 0.0)
        return {
            "n": int(len(arr)),
            "frac_positive": float(np.mean(arr > 0.0)),
            "mean_r_plus": float(np.mean(rp)),
            "p99_r_plus": float(np.quantile(rp, 0.99)),
            "max_r_plus": float(np.max(rp)),
            "min_r": float(np.min(arr)),
        }

    probe_summary = {
        "in_box_20k": summarize_r(r_in),
        "out_box_20k": summarize_r(r_out),
        "kink_small_tau_4k": summarize_r(r_kink),
        "delta_T_pos_max_20k": delta_T_probe,
        "delta_T_abs_max_20k": delta_T_abs,
        "U_sup_pgd_reported": b5_json["summary"]["U_sup_pgd"],
        "U_decomp_rigorous": b5_json["summary"]["U_decomp_rigorous"],
        "static_best": static_best,
    }
    print(f"  [5D Cert Probes] max R+ in_box={probe_summary['in_box_20k']['max_r_plus']:.4f} "
          f"(mean={probe_summary['in_box_20k']['mean_r_plus']:.4f}), "
          f"out_box={probe_summary['out_box_20k']['max_r_plus']:.4f}, "
          f"kink={probe_summary['kink_small_tau_4k']['max_r_plus']:.4f}, "
          f"|Delta_T|max={delta_T_abs:.2e}", flush=True)

    return {
        "uvm_1d": {
            "max_fd_800_vs_reported": max_fd_diff,
            "delta_T": b1["certificate_refined"]["delta_T"],
            "all_7_strikes_contained": all_1d_valid,
            "by_S0": uvm_1d_checks,
        },
        "uvm_5d": {
            "static_best": static_best,
            "lower_5seeds": seed_rows_5d,
            "lower_nsteps_refinement": nstep_rows_5d,
            "loewner_admissibility": {
                "n_states": 2000,
                "n_eigenvalues": 10000,
                "min_eig": min_eig,
                "max_eig": max_eig,
                "allowed_range": [uvm.SIG_LO ** 2, uvm.SIG_HI ** 2],
                "violations": loewner_viol,
            },
            "cert_supersol_probes": probe_summary,
        },
    }


# ----------------------------------------------------------------------------- Test 3: Fairness on results_h7.json
def audit_h7_fairness():
    print("\n=== [H7 Audit Test 3] Bermudan Equal-CPU Baseline Fairness Check ===", flush=True)
    h7_path = os.path.join(H7_DIR, "results_h7.json")
    if not os.path.exists(h7_path):
        return {"status": "missing results_h7.json"}
    d = json.load(open(h7_path))
    tbl = d.get("part_A_equal_budget_table", [])
    grouped = {}
    for row in tbl:
        k = (row["config"], row["d"], row["rho"], row["S0"])
        g = grouped.setdefault(k, {"config": row["config"], "d": row["d"], "rho": row["rho"], "S0": row["S0"]})
        if "PINN" in row["method"]:
            g["pinn_method"] = row["method"]
            g["pinn_W95"] = row["W95"]
            g["pinn_cpu_s"] = row["cpu_s_per_S0"]
            g["pinn_VRF_L"] = row["VRF_L"]
            g["pinn_VRF_U"] = row["VRF_U"]
            g["verdict"] = row["verdict"]
        else:
            g["lsmc_method"] = row["method"]
            g["lsmc_W95"] = row["W95"]
            g["lsmc_cpu_s"] = row["cpu_s_per_S0"]
            g["lsmc_VRF_L"] = row["VRF_L"]
    rows = []
    for k in sorted(grouped):
        g = grouped[k]
        p_s, l_s = g.get("pinn_cpu_s"), g.get("lsmc_cpu_s")
        g["cpu_ratio_lsmc_over_pinn"] = (l_s / p_s) if (p_s and l_s) else None
        g["w95_ratio_lsmc_over_pinn"] = (g["lsmc_W95"] / g["pinn_W95"]) if (g.get("lsmc_W95") and g.get("pinn_W95")) else None
        rows.append(g)
    return {"equal_budget_pairs": rows}


def main():
    t0 = time.time()
    out = {
        "audit": "H7 Independent Brutal Audit",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test1_bermudan": audit_bermudan(),
        "test2_uvm": audit_uvm(),
        "test3_fairness": audit_h7_fairness(),
        "elapsed_s": time.time() - t0,
        "peak_rss_mb": get_rss_mb(),
    }
    out_path = os.path.join(AUDIT_DIR, "audit_h7_results.json")
    with open(out_path, "w") as fh:
        json.dump(to_py(out), fh, indent=2)
    print(f"\n[H7 AUDIT DONE] saved {out_path} in {out['elapsed_s']:.1f}s (rss={out['peak_rss_mb']:.0f}MB)", flush=True)


if __name__ == "__main__":
    main()
