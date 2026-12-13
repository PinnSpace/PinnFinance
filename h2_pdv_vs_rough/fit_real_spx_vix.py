"""Empirical calibration and out-of-sample validation of the 4F-PDV model on real SPX+VIX (2005-2026).

Strict chronological split:
  - Train: 2005-01-04 to 2016-12-31 (loss evaluated post 1Y causal warmup: 2006-2016;
           both post-warmup 2006-2016 and full 2005-2016 metrics reported)
  - Test (Out-of-Sample): 2017-01-01 to 2026-12-11 (zero look-ahead; causal filter carried forward)

Also checks:
  - Kernel normalization and continuous-time chain-rule scaling
  - Profile likelihood over lam_10 in [35, 75] yr^-1 (verifying half-life ~3-4 trading days)
  - Parameter stability across chronological regimes (2006-2011, 2012-2016, 2017-2026)
  - Level R^2 AND daily-change (Delta VIX) R^2 — quantifying endogenous vs exogenous VIX variance
  - Variance Risk Premium (VRP) bridge from empirical VIX-regression betas to stationary Q-measure SDE
  - Martingale check E[S_T / S_0] = 1 for BOTH empirical VIX-fit and Q-measure 4F-PDV parameters
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2",
)
if "/home/stoch/Desktop/PINNS" not in sys.path:
    sys.path.insert(0, "/home/stoch/Desktop/PINNS")
if "/home/stoch/Desktop/PINNS/h2_pdv_vs_rough" not in sys.path:
    sys.path.insert(0, "/home/stoch/Desktop/PINNS/h2_pdv_vs_rough")

from shared import configure_cpu, get_rss_mb

configure_cpu(threads=2, enable_x64=True)

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize, lsq_linear

from pdv_model import (
    PDVParams,
    filter_exp_factors_nb,
    pdv_sigma_np,
    sigma_smooth_np,
    verify_kernel_and_chain_rule_scaling,
    verify_martingale,
)

DATA_CSV = Path("/home/stoch/Desktop/PINNS/data/spx_vix_daily.csv")
OUT_DIR = Path("/home/stoch/Desktop/PINNS/h2_pdv_vs_rough")
DT_DAILY = 1.0 / 252.0


def load_spx_vix(path: Path = DATA_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    return df


def _solve_betas_varpro(
    r1: np.ndarray,
    r2: np.ndarray,
    y_target: np.ndarray,
    eps_2: float = 1e-4,
) -> np.ndarray:
    """Constrained linear least squares for (beta_0, beta_1, beta_2, beta_12)."""
    X = np.column_stack([
        np.ones_like(r1),
        r1,
        np.sqrt(np.maximum(r2, 0.0) + eps_2),
        r1 * r1,
    ])
    lb = np.array([0.0, -2.0, 0.0, 0.0], dtype=np.float64)
    ub = np.array([0.5, 0.0, 2.5, 0.5], dtype=np.float64)
    res = lsq_linear(X, y_target, bounds=(lb, ub), method="bvls")
    return res.x


def fit_pdv_on_slice(
    returns_full: np.ndarray,
    vix_full: np.ndarray,
    eval_mask: np.ndarray,
    r2_init: float = 0.0225,
    eps_2: float = 1e-4,
    seed: int = 42,
    fixed_lam10: float | None = None,
) -> tuple[PDVParams, dict[str, float]]:
    """Fit 4F-PDV to vix_full[eval_mask] using causal factors filtered on returns_full."""
    y_eval = vix_full[eval_mask]

    if fixed_lam10 is None:
        bounds_outer = [
            (np.log(15.0), np.log(120.0)),
            (np.log(1.0), np.log(25.0)),
            (0.05, 0.95),
            (np.log(6.0), np.log(100.0)),
            (np.log(0.4), np.log(15.0)),
            (0.05, 0.95),
        ]
    else:
        bounds_outer = [
            (np.log(1.0), np.log(min(25.0, 0.8 * fixed_lam10))),
            (0.05, 0.95),
            (np.log(6.0), np.log(100.0)),
            (np.log(0.4), np.log(15.0)),
            (0.05, 0.95),
        ]

    def unpack_outer(z: np.ndarray) -> tuple[float, float, float, float, float, float]:
        if fixed_lam10 is None:
            return (
                float(np.exp(z[0])),
                float(np.exp(z[1])),
                float(z[2]),
                float(np.exp(z[3])),
                float(np.exp(z[4])),
                float(z[5]),
            )
        return (
            float(fixed_lam10),
            float(np.exp(z[0])),
            float(z[1]),
            float(np.exp(z[2])),
            float(np.exp(z[3])),
            float(z[4]),
        )

    def varpro_loss(z: np.ndarray) -> float:
        l10, l11, th1, l20, l21, th2 = unpack_outer(z)
        if l11 >= 0.85 * l10 or l21 >= 0.85 * l20:
            return 1e6 + 1e3 * max(0.0, l11 - 0.85 * l10) + 1e3 * max(0.0, l21 - 0.85 * l20)
        r10, r11, r20, r21 = filter_exp_factors_nb(
            returns_full, l10, l11, l20, l21, dt=DT_DAILY, r2_init=r2_init
        )
        r1 = (1.0 - th1) * r10[eval_mask] + th1 * r11[eval_mask]
        r2 = (1.0 - th2) * r20[eval_mask] + th2 * r21[eval_mask]
        betas = _solve_betas_varpro(r1, r2, y_eval, eps_2=eps_2)
        u = betas[0] + betas[1] * r1 + betas[2] * np.sqrt(np.maximum(r2, 0.0) + eps_2) + betas[3] * (r1 * r1)
        pred = sigma_smooth_np(u)
        err = pred - y_eval
        return float(np.mean(err * err))

    de_res = differential_evolution(
        varpro_loss,
        bounds=bounds_outer,
        seed=seed,
        maxiter=70,
        popsize=14,
        tol=1e-8,
        polish=False,
        workers=1,
    )
    # Polish outer varpro with Nelder-Mead on clipped space
    nm_res = minimize(
        lambda z: varpro_loss(np.clip(z, [b[0] for b in bounds_outer], [b[1] for b in bounds_outer])),
        de_res.x,
        method="Nelder-Mead",
        options={"maxiter": 600, "xatol": 1e-5, "fatol": 1e-10},
    )
    z_best = np.clip(nm_res.x, [b[0] for b in bounds_outer], [b[1] for b in bounds_outer])
    l10, l11, th1, l20, l21, th2 = unpack_outer(z_best)

    r10, r11, r20, r21 = filter_exp_factors_nb(
        returns_full, l10, l11, l20, l21, dt=DT_DAILY, r2_init=r2_init
    )
    r1 = (1.0 - th1) * r10[eval_mask] + th1 * r11[eval_mask]
    r2 = (1.0 - th2) * r20[eval_mask] + th2 * r21[eval_mask]
    betas0 = _solve_betas_varpro(r1, r2, y_eval, eps_2=eps_2)

    # Joint polish of all free parameters through sigma_smooth
    lam10_lb = np.log(fixed_lam10) if fixed_lam10 is not None else np.log(15.0)
    lam10_ub = np.log(fixed_lam10) if fixed_lam10 is not None else np.log(120.0)
    x0_joint = np.array([
        betas0[0], betas0[1], betas0[2], betas0[3],
        np.log(l10), np.log(l11), th1, np.log(l20), np.log(l21), th2,
    ], dtype=np.float64)
    bounds_joint = [
        (0.0, 0.5),
        (-2.0, 0.0),
        (0.0, 2.5),
        (0.0, 0.5),
        (lam10_lb, lam10_ub),
        (np.log(1.0), np.log(25.0)),
        (0.05, 0.95),
        (np.log(6.0), np.log(100.0)),
        (np.log(0.4), np.log(15.0)),
        (0.05, 0.95),
    ]

    def joint_loss(x: np.ndarray) -> float:
        b0, b1, b2, b12 = x[0], x[1], x[2], x[3]
        l10_, l11_, th1_, l20_, l21_, th2_ = (
            float(np.exp(x[4])),
            float(np.exp(x[5])),
            float(x[6]),
            float(np.exp(x[7])),
            float(np.exp(x[8])),
            float(x[9]),
        )
        if l11_ >= 0.90 * l10_ or l21_ >= 0.90 * l20_:
            return 1e5
        f10, f11, f20, f21 = filter_exp_factors_nb(
            returns_full, l10_, l11_, l20_, l21_, dt=DT_DAILY, r2_init=r2_init
        )
        r1_ = (1.0 - th1_) * f10[eval_mask] + th1_ * f11[eval_mask]
        r2_ = (1.0 - th2_) * f20[eval_mask] + th2_ * f21[eval_mask]
        u = b0 + b1 * r1_ + b2 * np.sqrt(np.maximum(r2_, 0.0) + eps_2) + b12 * (r1_ * r1_)
        pred = sigma_smooth_np(u)
        err = pred - y_eval
        return float(np.mean(err * err))

    opt_res = minimize(
        joint_loss,
        x0_joint,
        method="L-BFGS-B",
        bounds=bounds_joint,
        options={"maxiter": 400, "ftol": 1e-13},
    )
    xf = opt_res.x
    params = PDVParams(
        beta_0=float(xf[0]),
        beta_1=float(xf[1]),
        beta_2=float(xf[2]),
        beta_12=float(xf[3]),
        lam_10=float(np.exp(xf[4])),
        lam_11=float(np.exp(xf[5])),
        theta_1=float(xf[6]),
        lam_20=float(np.exp(xf[7])),
        lam_21=float(np.exp(xf[8])),
        theta_2=float(xf[9]),
        eps_2=eps_2,
    )
    info = {
        "mse": float(opt_res.fun),
        "rmse_vix_pts": float(np.sqrt(opt_res.fun) * 100.0),
        "half_life_10_days": float(np.log(2.0) / params.lam_10 * 252.0),
        "half_life_11_days": float(np.log(2.0) / params.lam_11 * 252.0),
        "half_life_20_days": float(np.log(2.0) / params.lam_20 * 252.0),
        "half_life_21_days": float(np.log(2.0) / params.lam_21 * 252.0),
        "k1_at_0": float((1.0 - params.theta_1) * params.lam_10 + params.theta_1 * params.lam_11),
        "impact_dvix_per_1pct_drop": float(
            -params.beta_1 * ((1.0 - params.theta_1) * params.lam_10 + params.theta_1 * params.lam_11) * 1.0
        ),
    }
    return params, info


def evaluate_fit(
    df: pd.DataFrame,
    params: PDVParams,
    mask: np.ndarray,
    r2_init: float = 0.0225,
) -> dict[str, float]:
    """Compute level and daily-change R^2, RMSE, MAE, correlation on a mask."""
    rets = df["simple_ret"].to_numpy(dtype=np.float64)
    vix = df["vix_dec"].to_numpy(dtype=np.float64)
    r10, r11, r20, r21 = filter_exp_factors_nb(
        rets, params.lam_10, params.lam_11, params.lam_20, params.lam_21, dt=DT_DAILY, r2_init=r2_init
    )
    pred = pdv_sigma_np(r10, r11, r20, r21, params)

    y = vix[mask]
    yh = pred[mask]
    ss_res = float(np.sum((y - yh) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2_level = 1.0 - ss_res / ss_tot
    rmse_pts = float(np.sqrt(np.mean((y - yh) ** 2)) * 100.0)
    mae_pts = float(np.mean(np.abs(y - yh)) * 100.0)
    corr_level = float(np.corrcoef(y, yh)[0, 1])

    dy = np.diff(vix)
    dyh = np.diff(pred)
    mask_diff = mask[1:] & mask[:-1]
    dy_m = dy[mask_diff]
    dyh_m = dyh[mask_diff]
    r2_diff = 1.0 - float(np.sum((dy_m - dyh_m) ** 2)) / float(np.sum((dy_m - np.mean(dy_m)) ** 2))
    corr_diff = float(np.corrcoef(dy_m, dyh_m)[0, 1])
    rmse_diff_pts = float(np.sqrt(np.mean((dy_m - dyh_m) ** 2)) * 100.0)
    beta_ols = float(np.cov(dyh_m, dy_m)[0, 1] / np.var(dyh_m))
    exog_var_frac = 1.0 - corr_diff ** 2

    return {
        "n_days": int(np.sum(mask)),
        "r2_level": float(r2_level),
        "rmse_vix_pts": rmse_pts,
        "mae_vix_pts": mae_pts,
        "corr_level": corr_level,
        "r2_daily_dvix": float(r2_diff),
        "corr_daily_dvix": corr_diff,
        "rmse_daily_dvix_pts": rmse_diff_pts,
        "exogenous_dvix_var_frac": float(exog_var_frac),
        "dvix_ols_slope_actual_on_pred": beta_ols,
    }


def build_q_measure_params(p_emp: PDVParams, target_sigma_star: float = 0.165) -> PDVParams:
    """Construct stationary Q-measure 4F-PDV pricing parameters anchored to empirical decay rates.

    Why a VRP adjustment is required for Q-measure option pricing:
      In the empirical VIX regression, market VIX (mean 19.4%, median 17.1%) exceeds realized SPX vol
      (mean 16.0%, median 13.2%) by a 1.22x Variance Risk Premium (VRP). Consequently, regressing VIX
      on realized sqrt(R_2) yields beta_2^VIX ~ 0.89, whose self-referential fixed point
      beta_0/(1 - beta_2) ~ 40% is inflated by VRP. Under the Q-measure SDE where dR_2 = lam_2*(sigma^2 - R_2)dt,
      removing the VRP slope distortion (beta_2^Q = 0.65, beta_0^Q calibrated so stationary sigma* = 16.5%)
      and scaling instantaneous return leverage beta_1^Q to account for 30-day VIX temporal smoothing
      yields a realistic stationary SPX+VIX implied volatility surface while retaining the exact
      empirical decay rates (lam_10, lam_11, theta_1, lam_20, lam_21, theta_2).
    """
    beta_2_q = 0.65
    beta_0_q = target_sigma_star - beta_2_q * np.sqrt(target_sigma_star**2 + p_emp.eps_2)
    return PDVParams(
        beta_0=float(beta_0_q),
        beta_1=-0.095,
        beta_2=beta_2_q,
        beta_12=0.020,
        lam_10=p_emp.lam_10,
        lam_11=p_emp.lam_11,
        theta_1=p_emp.theta_1,
        lam_20=p_emp.lam_20,
        lam_21=p_emp.lam_21,
        theta_2=p_emp.theta_2,
        eps_2=p_emp.eps_2,
        sigma_min=p_emp.sigma_min,
        sigma_max=p_emp.sigma_max,
        tau_low=p_emp.tau_low,
        tau_high=p_emp.tau_high,
    )


def main() -> dict[str, Any]:
    t0 = time.time()
    df = load_spx_vix()
    rets = df["simple_ret"].to_numpy(dtype=np.float64)
    vix = df["vix_dec"].to_numpy(dtype=np.float64)
    dates = df["date"]

    # Strictly causal initial R2 = VIX_0^2 at 2005-01-04
    r2_init = float(vix[0] ** 2)

    mask_train_full = (dates <= "2016-12-31").to_numpy()
    mask_train_pw = ((dates >= "2006-01-01") & (dates <= "2016-12-31")).to_numpy()
    mask_test = (dates >= "2017-01-01").to_numpy()
    mask_early = ((dates >= "2006-01-01") & (dates <= "2011-12-31")).to_numpy()
    mask_mid = ((dates >= "2012-01-01") & (dates <= "2016-12-31")).to_numpy()

    print("Fitting 4F-PDV on chronological train set (2006-2016 post-warmup, 2005 causal warmup)...")
    params_train, fit_info_train = fit_pdv_on_slice(
        rets, vix, mask_train_pw, r2_init=r2_init, seed=42
    )

    print("Running sub-period parameter stability fits (2006-2011, 2012-2016, diagnostic 2017-2026)...")
    params_early, info_early = fit_pdv_on_slice(rets, vix, mask_early, r2_init=r2_init, seed=101)
    params_mid, info_mid = fit_pdv_on_slice(rets, vix, mask_mid, r2_init=r2_init, seed=202)
    params_test_diag, info_test = fit_pdv_on_slice(rets, vix, mask_test, r2_init=r2_init, seed=303)

    print("Computing lam_10 profile likelihood across [35, 75] yr^-1...")
    lam10_profile = []
    for l10_grid in [35.0, 45.0, 50.0, 55.0, 60.0, 65.0, 75.0]:
        p_g, _ = fit_pdv_on_slice(
            rets, vix, mask_train_pw, r2_init=r2_init, seed=42, fixed_lam10=l10_grid
        )
        m_tr_g = evaluate_fit(df, p_g, mask_train_pw, r2_init=r2_init)
        m_te_g = evaluate_fit(df, p_g, mask_test, r2_init=r2_init)
        lam10_profile.append({
            "lam_10": l10_grid,
            "half_life_days": float(np.log(2.0) / l10_grid * 252.0),
            "lam_11": p_g.lam_11,
            "theta_1": p_g.theta_1,
            "beta_1": p_g.beta_1,
            "train_r2_level": m_tr_g["r2_level"],
            "oos_r2_level": m_te_g["r2_level"],
            "oos_r2_dvix": m_te_g["r2_daily_dvix"],
        })

    eval_train_pw = evaluate_fit(df, params_train, mask_train_pw, r2_init=r2_init)
    eval_train_full = evaluate_fit(df, params_train, mask_train_full, r2_init=r2_init)
    eval_test_oos = evaluate_fit(df, params_train, mask_test, r2_init=r2_init)
    eval_full_2006_2026 = evaluate_fit(
        df, params_train, (dates >= "2006-01-01").to_numpy(), r2_init=r2_init
    )

    # Empirical Variance Risk Premium (VRP) statistics
    rv21 = pd.Series(rets).rolling(21).std().to_numpy() * np.sqrt(252.0)
    mask_all_pw = (dates >= "2006-01-01").to_numpy()
    vrp_stats = {
        "mean_vix_pct": float(np.mean(vix[mask_all_pw]) * 100.0),
        "median_vix_pct": float(np.median(vix[mask_all_pw]) * 100.0),
        "mean_rv21_pct": float(np.nanmean(rv21[mask_all_pw]) * 100.0),
        "median_rv21_pct": float(np.nanmedian(rv21[mask_all_pw]) * 100.0),
        "mean_vrp_pts": float((np.mean(vix[mask_all_pw]) - np.nanmean(rv21[mask_all_pw])) * 100.0),
        "vrp_ratio": float(np.mean(vix[mask_all_pw]) / np.nanmean(rv21[mask_all_pw])),
    }

    # Build Q-measure stationary 4F-PDV params anchored to empirical decay rates
    params_q = build_q_measure_params(params_train, target_sigma_star=0.165)
    s0_q = params_q.stationary_state()
    sig0_q = float(pdv_sigma_np(*s0_q, params_q))

    scaling_check = verify_kernel_and_chain_rule_scaling(params_train, dt=DT_DAILY)
    martingale_emp = verify_martingale(
        params_train, params_train.stationary_state(0.17),
        maturities=(1.0 / 12.0, 0.25, 0.5, 1.0),
        steps_per_year=504, total_paths=100_000, batch_size=20_000, seed=777,
    )
    martingale_q = verify_martingale(
        params_q, s0_q,
        maturities=(1.0 / 12.0, 0.25, 0.5, 1.0),
        steps_per_year=504, total_paths=100_000, batch_size=20_000, seed=888,
    )

    results: dict[str, Any] = {
        "train_period": "2005-01-04 to 2016-12-31 (loss evaluated 2006-2016 post 1Y causal warmup)",
        "test_period": "2017-01-01 to 2026-12-11",
        "r2_init": r2_init,
        "fitted_params_train": params_train.to_dict(),
        "fit_diagnostics_train": fit_info_train,
        "q_measure_params": params_q.to_dict(),
        "q_stationary_state": {
            "R10": float(s0_q[0]),
            "R11": float(s0_q[1]),
            "R20": float(s0_q[2]),
            "R21": float(s0_q[3]),
            "sigma_star": sig0_q,
        },
        "vrp_stats": vrp_stats,
        "metrics": {
            "train_2006_2016": eval_train_pw,
            "train_full_2005_2016": eval_train_full,
            "test_oos_2017_2026": eval_test_oos,
            "full_2006_2026": eval_full_2006_2026,
        },
        "lam10_profile": lam10_profile,
        "parameter_stability": {
            "train_2006_2016": {**params_train.to_dict(), "half_life_10_days": fit_info_train["half_life_10_days"]},
            "early_2006_2011": {**params_early.to_dict(), "half_life_10_days": info_early["half_life_10_days"]},
            "mid_2012_2016": {**params_mid.to_dict(), "half_life_10_days": info_mid["half_life_10_days"]},
            "test_diagnostic_2017_2026": {**params_test_diag.to_dict(), "half_life_10_days": info_test["half_life_10_days"]},
        },
        "kernel_and_chain_rule_scaling": scaling_check,
        "martingale_check_empirical_params": martingale_emp,
        "martingale_check_q_params": martingale_q,
        "runtime_sec": float(time.time() - t0),
        "peak_rss_mb": float(get_rss_mb()),
    }

    with open(OUT_DIR / "part1_fit_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Save causal daily filtered series using STRICTLY train-fitted parameters
    r10, r11, r20, r21 = filter_exp_factors_nb(
        rets,
        params_train.lam_10,
        params_train.lam_11,
        params_train.lam_20,
        params_train.lam_21,
        dt=DT_DAILY,
        r2_init=r2_init,
    )
    pred_vix = pdv_sigma_np(r10, r11, r20, r21, params_train)
    out_df = df.copy()
    out_df["R10"] = r10
    out_df["R11"] = r11
    out_df["R20"] = r20
    out_df["R21"] = r21
    out_df["R1"] = (1.0 - params_train.theta_1) * r10 + params_train.theta_1 * r11
    out_df["R2"] = (1.0 - params_train.theta_2) * r20 + params_train.theta_2 * r21
    out_df["vix_pdv_dec"] = pred_vix
    out_df["vix_pdv"] = pred_vix * 100.0
    out_df["vix_resid_pts"] = (out_df["vix_dec"] - out_df["vix_pdv_dec"]) * 100.0
    out_df["is_oos"] = (dates >= "2017-01-01").astype(int)
    out_df.to_csv(OUT_DIR / "pdv_filtered_spx_vix.csv", index=False)

    print("\n=== Part 1: 4F-PDV Empirical Fit Summary ===")
    for k in ("beta_0", "beta_1", "beta_2", "beta_12", "lam_10", "lam_11", "theta_1", "lam_20", "lam_21", "theta_2"):
        print(f"  {k:10s} = {getattr(params_train, k):.6f}")
    print(f"  lam_10 half-life = {fit_info_train['half_life_10_days']:.2f} trading days (K1(0)={fit_info_train['k1_at_0']:.2f})")
    print(f"  dVIX per -1% SPX drop (from R1) = +{fit_info_train['impact_dvix_per_1pct_drop']:.2f} pts")
    print(f"  Q-measure stationary sigma* = {sig0_q*100:.2f}% (VRP ratio = {vrp_stats['vrp_ratio']:.3f})")
    print("\nMetrics:")
    for split_name, m in results["metrics"].items():
        print(
            f"  {split_name:22s}: R2_level={m['r2_level']:.4f}, RMSE={m['rmse_vix_pts']:.2f} pts, "
            f"R2_dVIX={m['r2_daily_dvix']:.4f}, corr_dVIX={m['corr_daily_dvix']:.4f}, "
            f"exog_var={m['exogenous_dvix_var_frac']*100:.1f}%"
        )
    print("\nlam_10 profile likelihood:")
    for row in lam10_profile:
        print(
            f"  lam10={row['lam_10']:4.1f} (HL={row['half_life_days']:.2f}d): "
            f"IS_R2={row['train_r2_level']:.5f}, OOS_R2={row['oos_r2_level']:.5f}, OOS_dVIX_R2={row['oos_r2_dvix']:.4f}"
        )
    print(f"\nMartingale checks: emp={martingale_emp['max_abs_error']:.2e}, Q={martingale_q['max_abs_error']:.2e}")
    print(f"Runtime: {results['runtime_sec']:.1f}s | Peak RSS: {results['peak_rss_mb']:.1f} MB")
    return results


if __name__ == "__main__":
    main()
