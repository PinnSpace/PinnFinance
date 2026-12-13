"""Part 1: Exact Hybrid-Scheme rBergomi vs Markovian Lifts Kill-Test.

Verifies exact Hybrid Scheme (BLP 2017, kappa=1) moments, constructs naive geometric
([0.1, 1e3], [0.1, 1e4]) and Bayer-Breneis weak-optimal Markovian lifts (N = 2, 3, 5, 8)
at H = 0.1 and H = 0.05 (plus a stiff Geo1e5_N10 reference), and compares all lifts on
4 financial targets using high-resolution grids (steps_per_year = 2496 for 1W/1M targets
and 1248 for 3M targets) to eliminate coarse left-point Euler bias on rough paths:
  1. 1M & 3M Vanilla SPX IV smiles (K/S0 in [0.80, 1.15]; put/ATM vs OTM call wing breakdown)
  2. 1W-into-1W Forward ATM Skew
  3. 1W VIX Call & 1M VIX Call (exact closed-form conditional forward variance)
  4. 1M American Put (out-of-sample LSMC price, early-exercise premium & boundary)
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2",
)
if "/home/stoch/Desktop/PINNS" not in sys.path:
    sys.path.insert(0, "/home/stoch/Desktop/PINNS")
if "/home/stoch/Desktop/PINNS/h4_rough_mode_collapse" not in sys.path:
    sys.path.insert(0, "/home/stoch/Desktop/PINNS/h4_rough_mode_collapse")

from shared import configure_cpu, get_rss_mb, WelfordAccumulator, bs_price, implied_vol, setup_style

configure_cpu(threads=2, enable_x64=True)

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from rough_vol_utils import (
    HybridRBergomiEngine,
    MarkovLift,
    MarkovLiftEngine,
    build_bayer_breneis_lift,
    build_geometric_lift,
    lsmc_american_put,
)

OUT_DIR = Path("/home/stoch/Desktop/PINNS/h4_rough_mode_collapse")

# Model & market configuration
XI0 = 0.04
ETA = 1.9
RHO = -0.9
S0 = 1.0
T_FIT = 0.25

# Fine grid for 1W/2W/1M targets: 2496 steps/yr -> dt = 1/2496
# 1W = 1/52 = 48 steps, 2W = 96 steps, 1M = 1/12 = 208 steps
SPY_1M = 2496
I1M_1W = 48
I1M_2W = 96
I1M_1M = 208

# Fine grid for 3M target: 1248 steps/yr -> 3M = 0.25 = 312 steps
SPY_3M = 1248
I3M_1W = 24
I3M_1M = 104
I3M_3M = 312

STRIKES_VANILLA = np.array(
    [0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 0.975, 1.00, 1.025, 1.05, 1.08, 1.10, 1.12, 1.15],
    dtype=np.float64,
)
PUT_ATM_MASK = STRIKES_VANILLA <= 1.025
CALL_WING_MASK = STRIKES_VANILLA >= 1.05

FWD_LOG_K = np.array([-0.015, -0.005, 0.0, 0.005, 0.015], dtype=np.float64)
FWD_STRIKES = np.exp(FWD_LOG_K)
VIX_STRIKES = np.array([0.18, 0.20, 0.22, 0.25], dtype=np.float64)
AM_RATE = 0.05
AM_STRIKES = [1.00, 1.05]


def romano_touzi_otm(
    v: np.ndarray,
    dW: np.ndarray,
    rho: float,
    dt: float,
    i_start: int,
    i_end: int,
    strikes: np.ndarray,
) -> np.ndarray:
    """Pathwise Romano-Touzi conditional OTM option prices (puts for K < 1, calls for K >= 1)."""
    v_seg = v[:, i_start:i_end]
    dW_seg = dW[:, i_start:i_end]
    int_v = np.sum(v_seg, axis=1) * dt
    int_sqrt_v_dW = np.sum(np.sqrt(v_seg) * dW_seg, axis=1)

    T_seg = (i_end - i_start) * dt
    S_eff = np.exp(rho * int_sqrt_v_dW - 0.5 * (rho ** 2) * int_v)
    sig_eff = np.sqrt(np.maximum((1.0 - rho ** 2) * int_v / T_seg, 1e-16))

    out = np.empty((v.shape[0], len(strikes)), dtype=np.float64)
    put_mask = strikes < 1.0
    call_mask = ~put_mask
    if np.any(put_mask):
        out[:, put_mask] = bs_price(
            S_eff[:, None], strikes[None, put_mask], T_seg, 0.0, sig_eff[:, None], option_type="put"
        )
    if np.any(call_mask):
        out[:, call_mask] = bs_price(
            S_eff[:, None], strikes[None, call_mask], T_seg, 0.0, sig_eff[:, None], option_type="call"
        )
    return out


def prices_to_ivs(prices: np.ndarray, strikes: np.ndarray, T: float) -> np.ndarray:
    ivs = np.empty(len(strikes), dtype=np.float64)
    for idx, (p, K) in enumerate(zip(prices, strikes)):
        opt = "put" if K < 1.0 else "call"
        ivs[idx] = implied_vol(float(p), S0, float(K), T, r=0.0, option_type=opt)
    return ivs


def antithetic_pair_avg(arr: np.ndarray) -> np.ndarray:
    half = arr.shape[0] // 2
    return 0.5 * (arr[:half] + arr[half:])


def verify_hybrid_exactness(H: float, n_batches: int = 8, batch_size: int = 16_000, seed: int = 1234) -> dict[str, Any]:
    """Verify exact Hybrid Scheme moments across t in [1/52, 0.25]:
    E[S_T] = S0 (<1e-3), E[v_t] = xi0 (<1e-3), Var(log v_t) = eta^2 t^{2H}, E[VIX_t^2] = xi0.
    """
    engine = HybridRBergomiEngine(H=H, xi0=XI0, eta=ETA, rho=RHO, T_max=T_FIT, steps_per_year=SPY_3M)
    rng = np.random.default_rng(seed)
    half = batch_size // 2
    check_indices = np.array([I3M_1W, 2 * I3M_1W, I3M_1M, I3M_3M], dtype=int)
    check_times = check_indices * engine.dt

    acc_ST = WelfordAccumulator(())
    acc_v = WelfordAccumulator((len(check_indices),))
    acc_logv = WelfordAccumulator((len(check_indices),))
    acc_logv2 = WelfordAccumulator((len(check_indices),))
    acc_vix1w_sq = WelfordAccumulator(())
    acc_vix1m_sq = WelfordAccumulator(())

    sqrt_dt = np.sqrt(engine.dt)
    sqrt_1mrho2 = np.sqrt(1.0 - RHO ** 2)

    for _ in range(n_batches):
        z0_h = rng.standard_normal((half, engine.n_steps))
        z1_h = rng.standard_normal((half, engine.n_steps))
        zp_h = rng.standard_normal((half, engine.n_steps))
        z0 = np.concatenate([z0_h, -z0_h], axis=0)
        z1 = np.concatenate([z1_h, -z1_h], axis=0)
        dWp = np.concatenate([zp_h, -zp_h], axis=0) * sqrt_dt

        dW, W1, _, v = engine.generate_volterra_batch(z0, z1)
        dZ = RHO * dW + sqrt_1mrho2 * dWp
        log_ST = np.sum(-0.5 * v[:, :-1] * engine.dt + np.sqrt(v[:, :-1]) * dZ, axis=1)
        ST = S0 * np.exp(log_ST)

        v_chk = v[:, check_indices]
        logv_chk = np.log(v_chk)
        vix1w_sq = engine.compute_vix_squared(dW, W1, I3M_1W, delta_vix=1.0 / 12.0)
        vix1m_sq = engine.compute_vix_squared(dW, W1, I3M_1M, delta_vix=1.0 / 12.0)

        acc_ST.update(antithetic_pair_avg(ST))
        acc_v.update(antithetic_pair_avg(v_chk))
        acc_logv.update(logv_chk)
        acc_logv2.update(logv_chk ** 2)
        acc_vix1w_sq.update(antithetic_pair_avg(vix1w_sq))
        acc_vix1m_sq.update(antithetic_pair_avg(vix1m_sq))

    var_logv_mc = acc_logv2.mean - (acc_logv.mean ** 2)
    var_logv_exact = (ETA ** 2) * (check_times ** (2.0 * H))
    var_rel_err = np.abs(var_logv_mc - var_logv_exact) / var_logv_exact

    res = {
        "H": H,
        "n_paths": n_batches * batch_size,
        "steps_per_year": SPY_3M,
        "E_ST": float(acc_ST.mean),
        "E_ST_err": float(abs(acc_ST.mean - S0)),
        "E_ST_se": float(acc_ST.se),
        "check_times": check_times.tolist(),
        "E_v_mc": acc_v.mean.tolist(),
        "E_v_max_abs_err": float(np.max(np.abs(acc_v.mean - XI0))),
        "Var_logv_mc": var_logv_mc.tolist(),
        "Var_logv_exact": var_logv_exact.tolist(),
        "Var_logv_max_rel_err": float(np.max(var_rel_err)),
        "E_VIX1w_sq_mc": float(acc_vix1w_sq.mean),
        "E_VIX1w_sq_err": float(abs(acc_vix1w_sq.mean - XI0)),
        "E_VIX1m_sq_mc": float(acc_vix1m_sq.mean),
        "E_VIX1m_sq_err": float(abs(acc_vix1m_sq.mean - XI0)),
    }
    print(
        f"[Verify Hybrid H={H}] E[S_T]={res['E_ST']:.6f} (err={res['E_ST_err']:.2e}, se={res['E_ST_se']:.2e}) | "
        f"max|E[v_t]-xi0|={res['E_v_max_abs_err']:.2e} | max rel Var(log v)={res['Var_logv_max_rel_err']:.4f} | "
        f"E[VIX1W^2]={res['E_VIX1w_sq_mc']:.6f} E[VIX1M^2]={res['E_VIX1m_sq_mc']:.6f}"
    )
    return res


def run_kill_test_for_H(
    H: float,
    n_batches_1m: int = 5,
    batch_size_1m: int = 16_000,
    n_batches_3m: int = 4,
    batch_size_3m: int = 16_000,
    n_paths_am: int = 48_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run full 4-target kill-test at H on high-resolution grids."""
    t0 = time.perf_counter()

    # Construct 12 core Markovian lifts + 1 ultra-stiff reference (Geo1e5_N10)
    lifts: list[MarkovLift] = []
    for N in [2, 3, 5, 8]:
        lifts.append(build_geometric_lift(H, N, 0.1, 1e3, T_fit=T_FIT, name=f"Geo1e3_N{N}"))
    for N in [2, 3, 5, 8]:
        lifts.append(build_geometric_lift(H, N, 0.1, 1e4, T_fit=T_FIT, name=f"Geo1e4_N{N}"))
    for N in [2, 3, 5, 8]:
        lifts.append(build_bayer_breneis_lift(H, N, T_fit=T_FIT, name=f"BB_N{N}"))
    lifts.append(build_geometric_lift(H, 10, 0.1, 1e5, T_fit=T_FIT, name="Geo1e5_N10"))

    model_names = ["Hybrid"] + [lf.name for lf in lifts]
    accs: dict[str, dict[str, WelfordAccumulator]] = {}
    for m in model_names:
        accs[m] = {
            "p_1m": WelfordAccumulator((len(STRIKES_VANILLA),)),
            "p_3m": WelfordAccumulator((len(STRIKES_VANILLA),)),
            "p_fwd": WelfordAccumulator((len(FWD_STRIKES),)),
            "vix1w_calls": WelfordAccumulator((len(VIX_STRIKES),)),
            "vix1m_calls": WelfordAccumulator((len(VIX_STRIKES),)),
            "vix1w_fwd": WelfordAccumulator(()),
            "vix1m_fwd": WelfordAccumulator(()),
            "vix1w_sq": WelfordAccumulator(()),
            "vix1m_sq": WelfordAccumulator(()),
        }
    batch_skews: dict[str, list[float]] = {m: [] for m in model_names}

    # --- Pass A: 1M grid (spy=2496, 208 steps): 1M Vanilla, 1W->1W Fwd Skew, 1W & 1M VIX ---
    hyb_1m = HybridRBergomiEngine(H=H, xi0=XI0, eta=ETA, rho=RHO, T_max=1.0 / 12.0, steps_per_year=SPY_1M)
    engs_1m = {
        lf.name: MarkovLiftEngine(lf, xi0=XI0, eta=ETA, rho=RHO, T_max=1.0 / 12.0, steps_per_year=SPY_1M)
        for lf in lifts
    }
    rng = np.random.default_rng(seed)
    half_1m = batch_size_1m // 2

    print(f"\n--- Pass A (1W/1M, spy={SPY_1M}): {n_batches_1m * batch_size_1m:,} CRN antithetic paths (H={H}) ---")
    for b_idx in range(n_batches_1m):
        z0_h = rng.standard_normal((half_1m, hyb_1m.n_steps))
        z1_h = rng.standard_normal((half_1m, hyb_1m.n_steps))
        z0 = np.concatenate([z0_h, -z0_h], axis=0)
        z1 = np.concatenate([z1_h, -z1_h], axis=0)

        dW, W1, _, v_hyb = hyb_1m.generate_volterra_batch(z0, z1)

        p1m_h = romano_touzi_otm(v_hyb, dW, RHO, hyb_1m.dt, 0, I1M_1M, STRIKES_VANILLA)
        pfwd_h = romano_touzi_otm(v_hyb, dW, RHO, hyb_1m.dt, I1M_1W, I1M_2W, FWD_STRIKES)
        vix1w_sq_h = hyb_1m.compute_vix_squared(dW, W1, I1M_1W, delta_vix=1.0 / 12.0)
        vix1m_sq_h = hyb_1m.compute_vix_squared(dW, W1, I1M_1M, delta_vix=1.0 / 12.0)
        vix1w_h = np.sqrt(np.maximum(vix1w_sq_h, 0.0))
        vix1m_h = np.sqrt(np.maximum(vix1m_sq_h, 0.0))

        accs["Hybrid"]["p_1m"].update(antithetic_pair_avg(p1m_h))
        accs["Hybrid"]["p_fwd"].update(antithetic_pair_avg(pfwd_h))
        accs["Hybrid"]["vix1w_calls"].update(antithetic_pair_avg(np.maximum(vix1w_h[:, None] - VIX_STRIKES[None, :], 0.0)))
        accs["Hybrid"]["vix1m_calls"].update(antithetic_pair_avg(np.maximum(vix1m_h[:, None] - VIX_STRIKES[None, :], 0.0)))
        accs["Hybrid"]["vix1w_fwd"].update(antithetic_pair_avg(vix1w_h))
        accs["Hybrid"]["vix1m_fwd"].update(antithetic_pair_avg(vix1m_h))
        accs["Hybrid"]["vix1w_sq"].update(antithetic_pair_avg(vix1w_sq_h))
        accs["Hybrid"]["vix1m_sq"].update(antithetic_pair_avg(vix1m_sq_h))

        ivs_fb = prices_to_ivs(np.mean(pfwd_h, axis=0), FWD_STRIKES, 1.0 / 52.0)
        batch_skews["Hybrid"].append(float((ivs_fb[3] - ivs_fb[1]) / (FWD_LOG_K[3] - FWD_LOG_K[1])))

        for lf_idx, lf in enumerate(lifts):
            eng = engs_1m[lf.name]
            rng_res = np.random.default_rng(seed + 10_000 * b_idx + 37 * (lf_idx + 1))
            v_lf, cap_Y = eng.generate_paths_batch(dW, rng_res, antithetic=True, capture_steps=(I1M_1W, I1M_1M))

            p1m = romano_touzi_otm(v_lf, dW, RHO, eng.dt, 0, I1M_1M, STRIKES_VANILLA)
            pfwd = romano_touzi_otm(v_lf, dW, RHO, eng.dt, I1M_1W, I1M_2W, FWD_STRIKES)
            vix1w_sq = eng.compute_vix_squared(cap_Y[I1M_1W], I1M_1W, delta_vix=1.0 / 12.0)
            vix1m_sq = eng.compute_vix_squared(cap_Y[I1M_1M], I1M_1M, delta_vix=1.0 / 12.0)
            vix1w = np.sqrt(np.maximum(vix1w_sq, 0.0))
            vix1m = np.sqrt(np.maximum(vix1m_sq, 0.0))

            accs[lf.name]["p_1m"].update(antithetic_pair_avg(p1m))
            accs[lf.name]["p_fwd"].update(antithetic_pair_avg(pfwd))
            accs[lf.name]["vix1w_calls"].update(antithetic_pair_avg(np.maximum(vix1w[:, None] - VIX_STRIKES[None, :], 0.0)))
            accs[lf.name]["vix1m_calls"].update(antithetic_pair_avg(np.maximum(vix1m[:, None] - VIX_STRIKES[None, :], 0.0)))
            accs[lf.name]["vix1w_fwd"].update(antithetic_pair_avg(vix1w))
            accs[lf.name]["vix1m_fwd"].update(antithetic_pair_avg(vix1m))
            accs[lf.name]["vix1w_sq"].update(antithetic_pair_avg(vix1w_sq))
            accs[lf.name]["vix1m_sq"].update(antithetic_pair_avg(vix1m_sq))

            ivs_f = prices_to_ivs(np.mean(pfwd, axis=0), FWD_STRIKES, 1.0 / 52.0)
            batch_skews[lf.name].append(float((ivs_f[3] - ivs_f[1]) / (FWD_LOG_K[3] - FWD_LOG_K[1])))

        del dW, W1, v_hyb

    # --- Pass B: 3M grid (spy=1248, 312 steps): 3M Vanilla smile ---
    hyb_3m = HybridRBergomiEngine(H=H, xi0=XI0, eta=ETA, rho=RHO, T_max=T_FIT, steps_per_year=SPY_3M)
    engs_3m = {
        lf.name: MarkovLiftEngine(lf, xi0=XI0, eta=ETA, rho=RHO, T_max=T_FIT, steps_per_year=SPY_3M)
        for lf in lifts
    }
    rng3 = np.random.default_rng(seed + 99_999)
    half_3m = batch_size_3m // 2

    print(f"--- Pass B (3M, spy={SPY_3M}): {n_batches_3m * batch_size_3m:,} CRN antithetic paths (H={H}) ---")
    for b_idx in range(n_batches_3m):
        z0_h = rng3.standard_normal((half_3m, hyb_3m.n_steps))
        z1_h = rng3.standard_normal((half_3m, hyb_3m.n_steps))
        z0 = np.concatenate([z0_h, -z0_h], axis=0)
        z1 = np.concatenate([z1_h, -z1_h], axis=0)

        dW, _, _, v_hyb = hyb_3m.generate_volterra_batch(z0, z1)
        p3m_h = romano_touzi_otm(v_hyb, dW, RHO, hyb_3m.dt, 0, I3M_3M, STRIKES_VANILLA)
        accs["Hybrid"]["p_3m"].update(antithetic_pair_avg(p3m_h))

        for lf_idx, lf in enumerate(lifts):
            eng = engs_3m[lf.name]
            rng_res = np.random.default_rng(seed + 200_000 + 10_000 * b_idx + 37 * (lf_idx + 1))
            v_lf, _ = eng.generate_paths_batch(dW, rng_res, antithetic=True)
            p3m = romano_touzi_otm(v_lf, dW, RHO, eng.dt, 0, I3M_3M, STRIKES_VANILLA)
            accs[lf.name]["p_3m"].update(antithetic_pair_avg(p3m))
        del dW, v_hyb

    # --- Pass C: 1M American Put (out-of-sample LSMC, 27 exercise dates on spy=1248, 104 steps) ---
    print(f"--- Pass C (1M American Put LSMC, {n_paths_am:,} paths, r={AM_RATE}, spy={SPY_3M}, H={H}) ---")
    hyb_am = HybridRBergomiEngine(H=H, xi0=XI0, eta=ETA, rho=RHO, T_max=1.0 / 12.0, steps_per_year=SPY_3M)
    engs_am = {
        lf.name: MarkovLiftEngine(lf, xi0=XI0, eta=ETA, rho=RHO, T_max=1.0 / 12.0, steps_per_year=SPY_3M)
        for lf in lifts
    }
    ex_idx = np.arange(0, hyb_am.n_steps + 1, 4, dtype=int)  # 27 daily-like exercise dates
    n_ex = len(ex_idx)
    am_chunk = 16_000
    n_am_chunks = n_paths_am // am_chunk
    n_am_total = n_am_chunks * am_chunk

    am_results: dict[str, dict[str, Any]] = {}
    sqrt_dt = np.sqrt(hyb_am.dt)
    sqrt_1mrho2 = np.sqrt(1.0 - RHO ** 2)

    for m_idx, m_name in enumerate(model_names):
        S_sub = np.empty((n_am_total, n_ex), dtype=np.float64)
        v_sub = np.empty((n_am_total, n_ex), dtype=np.float64)
        for c_idx in range(n_am_chunks):
            rng_c = np.random.default_rng(seed + 500_000 + c_idx)
            half_c = am_chunk // 2
            z0_h = rng_c.standard_normal((half_c, hyb_am.n_steps))
            z1_h = rng_c.standard_normal((half_c, hyb_am.n_steps))
            zp_h = rng_c.standard_normal((half_c, hyb_am.n_steps))
            z0 = np.concatenate([z0_h, -z0_h], axis=0)
            z1 = np.concatenate([z1_h, -z1_h], axis=0)
            dWp = np.concatenate([zp_h, -zp_h], axis=0) * sqrt_dt

            dW, _, _, v_hyb_c = hyb_am.generate_volterra_batch(z0, z1)
            if m_name == "Hybrid":
                v_use = v_hyb_c
            else:
                rng_res = np.random.default_rng(seed + 700_000 + 100 * c_idx + m_idx)
                v_use, _ = engs_am[m_name].generate_paths_batch(dW, rng_res, antithetic=True)

            dZ = RHO * dW + sqrt_1mrho2 * dWp
            log_inc = (AM_RATE - 0.5 * v_use[:, :-1]) * hyb_am.dt + np.sqrt(v_use[:, :-1]) * dZ
            log_S = np.zeros((am_chunk, hyb_am.n_steps + 1), dtype=np.float64)
            log_S[:, 1:] = np.cumsum(log_inc, axis=1)
            S_full = S0 * np.exp(log_S)

            sl = slice(c_idx * am_chunk, (c_idx + 1) * am_chunk)
            S_sub[sl] = S_full[:, ex_idx]
            v_sub[sl] = v_use[:, ex_idx]

        perm = np.arange(n_am_total).reshape(n_am_chunks, 2, am_chunk // 2).transpose(0, 2, 1).reshape(-1)
        S_sub = S_sub[perm]
        v_sub = v_sub[perm]

        m_am: dict[str, Any] = {}
        for K_am in AM_STRIKES:
            p_am, se_am, b_t, b_S = lsmc_american_put(S_sub, v_sub, K=K_am, r=AM_RATE, T=1.0 / 12.0)
            ev_S_T = S_sub[n_am_total // 2 :, -1]
            eu_pay = np.exp(-AM_RATE * (1.0 / 12.0)) * np.maximum(K_am - ev_S_T, 0.0)
            p_eu = float(np.mean(eu_pay))
            se_eu = float(np.std(eu_pay, ddof=1) / np.sqrt(len(eu_pay)))
            m_am[f"K_{K_am:.2f}"] = {
                "american_price": p_am,
                "american_se": se_am,
                "european_price": p_eu,
                "european_se": se_eu,
                "early_exercise_premium": float(p_am - p_eu),
                "boundary_t": b_t.tolist(),
                "boundary_S": b_S.tolist(),
            }
        am_results[m_name] = m_am

    # Assemble metrics & comparison tables
    models_out: dict[str, Any] = {}
    for m in model_names:
        iv_1m = prices_to_ivs(accs[m]["p_1m"].mean, STRIKES_VANILLA, 1.0 / 12.0)
        iv_3m = prices_to_ivs(accs[m]["p_3m"].mean, STRIKES_VANILLA, 0.25)
        iv_fwd = prices_to_ivs(accs[m]["p_fwd"].mean, FWD_STRIKES, 1.0 / 52.0)
        skew_fwd = float((iv_fwd[3] - iv_fwd[1]) / (FWD_LOG_K[3] - FWD_LOG_K[1]))
        skew_fwd_wide = float((iv_fwd[4] - iv_fwd[0]) / (FWD_LOG_K[4] - FWD_LOG_K[0]))
        skew_fwd_se = float(np.std(batch_skews[m], ddof=1) / np.sqrt(len(batch_skews[m])))

        vix1w_calls = accs[m]["vix1w_calls"].mean
        vix1m_calls = accs[m]["vix1m_calls"].mean
        vix1w_fwd = float(accs[m]["vix1w_fwd"].mean)
        vix1m_fwd = float(accs[m]["vix1m_fwd"].mean)
        vix1w_iv_atm = implied_vol(float(vix1w_calls[1]), vix1w_fwd, 0.20, 1.0 / 52.0, r=0.0, option_type="call")
        vix1m_iv_atm = implied_vol(float(vix1m_calls[1]), vix1m_fwd, 0.20, 1.0 / 12.0, r=0.0, option_type="call")

        entry: dict[str, Any] = {
            "iv_1m": iv_1m.tolist(),
            "iv_3m": iv_3m.tolist(),
            "iv_fwd_1w1w": iv_fwd.tolist(),
            "fwd_1w1w_atm_iv": float(iv_fwd[2]),
            "fwd_1w1w_atm_skew": skew_fwd,
            "fwd_1w1w_atm_skew_wide": skew_fwd_wide,
            "fwd_1w1w_atm_skew_se": skew_fwd_se,
            "vix1w_fwd": vix1w_fwd,
            "vix1m_fwd": vix1m_fwd,
            "vix1w_sq_mean": float(accs[m]["vix1w_sq"].mean),
            "vix1m_sq_mean": float(accs[m]["vix1m_sq"].mean),
            "vix1w_calls": vix1w_calls.tolist(),
            "vix1w_calls_se": accs[m]["vix1w_calls"].se.tolist(),
            "vix1m_calls": vix1m_calls.tolist(),
            "vix1m_calls_se": accs[m]["vix1m_calls"].se.tolist(),
            "vix1w_iv_K020": float(vix1w_iv_atm),
            "vix1m_iv_K020": float(vix1m_iv_atm),
            "american_1m": am_results[m],
        }
        if m != "Hybrid":
            lf = next(x for x in lifts if x.name == m)
            entry["lift_info"] = {
                "family": lf.family,
                "N": lf.N,
                "lam": lf.lam.tolist(),
                "c": lf.c.tolist(),
                "l1_rel_error": lf.l1_rel_error,
                "l2_rel_error": lf.l2_rel_error,
            }
        models_out[m] = entry

    ref = models_out["Hybrid"]
    ref_iv1m = np.asarray(ref["iv_1m"])
    ref_iv3m = np.asarray(ref["iv_3m"])
    ref_vix1w = np.asarray(ref["vix1w_calls"])
    ref_vix1m = np.asarray(ref["vix1m_calls"])

    print(f"\n========================== KILL-TEST SUMMARY (H = {H}) ==========================")
    print(
        f"{'Model':<11} {'L1%':>5} {'L2%':>5} {'1M_Put%':>7} {'1M_Call%':>8} {'3M_Put%':>7} {'3M_Call%':>8} "
        f"{'FwdSk%':>7} {'1WVIX%':>7} {'1MVIX%':>7} {'Am100%':>7} {'Am105%':>7} {'lam_max':>8}"
    )
    for m in model_names[1:]:
        cur = models_out[m]
        iv1m = np.asarray(cur["iv_1m"])
        iv3m = np.asarray(cur["iv_3m"])
        rel1m = np.abs(iv1m - ref_iv1m) / ref_iv1m * 100.0
        rel3m = np.abs(iv3m - ref_iv3m) / ref_iv3m * 100.0

        iv1m_all = float(np.max(rel1m))
        iv1m_put = float(np.max(rel1m[PUT_ATM_MASK]))
        iv1m_call = float(np.max(rel1m[CALL_WING_MASK]))
        iv1m_rmse_bps = float(np.sqrt(np.mean((iv1m - ref_iv1m) ** 2)) * 1e4)

        iv3m_all = float(np.max(rel3m))
        iv3m_put = float(np.max(rel3m[PUT_ATM_MASK]))
        iv3m_call = float(np.max(rel3m[CALL_WING_MASK]))
        iv3m_rmse_bps = float(np.sqrt(np.mean((iv3m - ref_iv3m) ** 2)) * 1e4)

        skew_rel = float(abs(cur["fwd_1w1w_atm_skew"] - ref["fwd_1w1w_atm_skew"]) / abs(ref["fwd_1w1w_atm_skew"]) * 100.0)
        skew_wide_rel = float(abs(cur["fwd_1w1w_atm_skew_wide"] - ref["fwd_1w1w_atm_skew_wide"]) / abs(ref["fwd_1w1w_atm_skew_wide"]) * 100.0)
        vix1w_atm_rel = float(abs(cur["vix1w_calls"][1] - ref_vix1w[1]) / ref_vix1w[1] * 100.0)
        vix1w_otm_rel = float(abs(cur["vix1w_calls"][2] - ref_vix1w[2]) / ref_vix1w[2] * 100.0)
        vix1m_atm_rel = float(abs(cur["vix1m_calls"][1] - ref_vix1m[1]) / ref_vix1m[1] * 100.0)
        vix1m_otm_rel = float(abs(cur["vix1m_calls"][2] - ref_vix1m[2]) / ref_vix1m[2] * 100.0)
        am100_rel = float(
            abs(cur["american_1m"]["K_1.00"]["american_price"] - ref["american_1m"]["K_1.00"]["american_price"])
            / ref["american_1m"]["K_1.00"]["american_price"]
            * 100.0
        )
        am105_rel = float(
            abs(cur["american_1m"]["K_1.05"]["american_price"] - ref["american_1m"]["K_1.05"]["american_price"])
            / ref["american_1m"]["K_1.05"]["american_price"]
            * 100.0
        )
        b_ref = np.asarray(ref["american_1m"]["K_1.05"]["boundary_S"])
        b_cur = np.asarray(cur["american_1m"]["K_1.05"]["boundary_S"])
        b_len = min(len(b_ref), len(b_cur))
        b_err_pct = float(np.mean(np.abs(b_cur[:b_len] - b_ref[:b_len])) / 1.05 * 100.0) if b_len > 0 else float("nan")

        cur["errors_vs_hybrid"] = {
            "iv_1m_max_rel_pct": iv1m_all,
            "iv_1m_put_atm_max_rel_pct": iv1m_put,
            "iv_1m_call_wing_max_rel_pct": iv1m_call,
            "iv_1m_rmse_bps": iv1m_rmse_bps,
            "iv_3m_max_rel_pct": iv3m_all,
            "iv_3m_put_atm_max_rel_pct": iv3m_put,
            "iv_3m_call_wing_max_rel_pct": iv3m_call,
            "iv_3m_rmse_bps": iv3m_rmse_bps,
            "fwd_1w1w_skew_rel_pct": skew_rel,
            "fwd_1w1w_skew_wide_rel_pct": skew_wide_rel,
            "vix_1w_atm_rel_pct": vix1w_atm_rel,
            "vix_1w_otm_rel_pct": vix1w_otm_rel,
            "vix_1m_atm_rel_pct": vix1m_atm_rel,
            "vix_1m_otm_rel_pct": vix1m_otm_rel,
            "am_1m_K100_rel_pct": am100_rel,
            "am_1m_K105_rel_pct": am105_rel,
            "am_1m_K105_boundary_mean_pct": b_err_pct,
            "max_across_4_targets_pct": max(iv1m_all, iv3m_all, skew_rel, vix1w_atm_rel, vix1m_atm_rel, am100_rel, am105_rel),
        }
        l1p = cur["lift_info"]["l1_rel_error"] * 100.0
        l2p = cur["lift_info"]["l2_rel_error"] * 100.0
        lmax = cur["lift_info"]["lam"][-1]
        print(
            f"{m:<11} {l1p:5.2f} {l2p:5.1f} {iv1m_put:7.2f} {iv1m_call:8.2f} {iv3m_put:7.2f} {iv3m_call:8.2f} "
            f"{skew_rel:7.2f} {vix1w_atm_rel:7.2f} {vix1m_atm_rel:7.2f} {am100_rel:7.2f} {am105_rel:7.2f} {lmax:8.0f}"
        )

    elapsed = time.perf_counter() - t0
    print(
        f"Hybrid Ref (H={H}): Fwd1W1W Skew={ref['fwd_1w1w_atm_skew']:.4f} +/- {ref['fwd_1w1w_atm_skew_se']:.4f} "
        f"(wide={ref['fwd_1w1w_atm_skew_wide']:.4f}), 1W VIX(0.20)={ref_vix1w[1]:.5f}, 1M VIX(0.20)={ref_vix1m[1]:.5f}, "
        f"Am1M(1.00)={ref['american_1m']['K_1.00']['american_price']:.5f} (EEP={ref['american_1m']['K_1.00']['early_exercise_premium']:.5f}), "
        f"Am1M(1.05)={ref['american_1m']['K_1.05']['american_price']:.5f} (EEP={ref['american_1m']['K_1.05']['early_exercise_premium']:.5f})"
    )
    print(f"Completed H={H} in {elapsed:.1f}s | RSS={get_rss_mb():.1f} MB")

    return {
        "H": H,
        "elapsed_s": elapsed,
        "peak_rss_mb": get_rss_mb(),
        "strikes_vanilla": STRIKES_VANILLA.tolist(),
        "fwd_log_k": FWD_LOG_K.tolist(),
        "vix_strikes": VIX_STRIKES.tolist(),
        "models": models_out,
    }


def main() -> None:
    t_start = time.perf_counter()
    print(f"=== Part 1: High-Resolution Hybrid rBergomi vs Markovian Lifts Kill-Test (RSS={get_rss_mb():.1f} MB) ===")
    verifications = {}
    results_by_H = {}
    for H in [0.1, 0.05]:
        verifications[f"H_{H}"] = verify_hybrid_exactness(H=H, n_batches=8, batch_size=16_000, seed=1000 + int(H * 1000))
        results_by_H[f"H_{H}"] = run_kill_test_for_H(
            H=H,
            n_batches_1m=5,
            batch_size_1m=16_000,
            n_batches_3m=4,
            batch_size_3m=16_000,
            n_paths_am=48_000,
            seed=2000 + int(H * 1000),
        )

    payload = {
        "params": {
            "xi0": XI0,
            "eta": ETA,
            "rho": RHO,
            "S0": S0,
            "spy_1m": SPY_1M,
            "spy_3m": SPY_3M,
            "T_fit": T_FIT,
            "am_rate": AM_RATE,
        },
        "hybrid_verification": verifications,
        "kill_test": results_by_H,
        "total_elapsed_s": time.perf_counter() - t_start,
        "final_rss_mb": get_rss_mb(),
    }
    out_path = OUT_DIR / "part1_kill_test_results.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Part 1 results to {out_path} (total {payload['total_elapsed_s']:.1f}s, RSS={payload['final_rss_mb']:.1f} MB)")


if __name__ == "__main__":
    main()
