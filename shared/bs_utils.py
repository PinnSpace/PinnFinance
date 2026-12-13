"""Vectorized Black-Scholes pricing, Greeks, implied volatility, and Dupire local vol."""

from __future__ import annotations

from typing import Callable, Literal

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

OptionType = Literal["call", "put"]

_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return _INV_SQRT_2PI * np.exp(-0.5 * x * x)


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    return ndtr(x)


def _validate_option_type(option_type: str) -> str:
    opt = option_type.lower().strip()
    if opt not in ("call", "put"):
        raise ValueError(f"Unsupported option_type={option_type!r}; expected 'call' or 'put'")
    return opt


def _d1_d2(
    S: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: np.ndarray,
    sigma: np.ndarray,
    q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sqrt_T = np.sqrt(np.maximum(T, 0.0))
    vol_sqrt_T = np.maximum(sigma * sqrt_T, 1e-16)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T
    return d1, d2, vol_sqrt_T


def bs_price(
    S: np.ndarray | float,
    K: np.ndarray | float,
    T: np.ndarray | float,
    r: np.ndarray | float,
    sigma: np.ndarray | float,
    option_type: OptionType = "call",
    q: np.ndarray | float = 0.0,
) -> np.ndarray | float:
    """Vectorized Black-Scholes European call/put price in float64."""
    opt = _validate_option_type(option_type)
    scalar = np.ndim(S) == 0 and np.ndim(K) == 0 and np.ndim(T) == 0 and np.ndim(r) == 0 and np.ndim(sigma) == 0 and np.ndim(q) == 0
    S_a, K_a, T_a, r_a, sig_a, q_a = np.broadcast_arrays(
        np.asarray(S, dtype=np.float64),
        np.asarray(K, dtype=np.float64),
        np.asarray(T, dtype=np.float64),
        np.asarray(r, dtype=np.float64),
        np.asarray(sigma, dtype=np.float64),
        np.asarray(q, dtype=np.float64),
    )
    disc_r = np.exp(-r_a * T_a)
    disc_q = np.exp(-q_a * T_a)
    d1, d2, _ = _d1_d2(S_a, K_a, T_a, r_a, sig_a, q_a)

    if opt == "call":
        bs = S_a * disc_q * _norm_cdf(d1) - K_a * disc_r * _norm_cdf(d2)
        intrinsic = np.maximum(S_a * disc_q - K_a * disc_r, 0.0)
    else:
        bs = K_a * disc_r * _norm_cdf(-d2) - S_a * disc_q * _norm_cdf(-d1)
        intrinsic = np.maximum(K_a * disc_r - S_a * disc_q, 0.0)

    degenerate = (T_a <= 1e-14) | (sig_a <= 1e-14)
    out = np.where(degenerate, intrinsic, bs)
    return float(out.item()) if scalar else out


def bs_delta(
    S: np.ndarray | float,
    K: np.ndarray | float,
    T: np.ndarray | float,
    r: np.ndarray | float,
    sigma: np.ndarray | float,
    option_type: OptionType = "call",
    q: np.ndarray | float = 0.0,
) -> np.ndarray | float:
    """Vectorized Black-Scholes spot delta (dV/dS)."""
    opt = _validate_option_type(option_type)
    scalar = np.ndim(S) == 0 and np.ndim(K) == 0 and np.ndim(T) == 0 and np.ndim(r) == 0 and np.ndim(sigma) == 0 and np.ndim(q) == 0
    S_a, K_a, T_a, r_a, sig_a, q_a = np.broadcast_arrays(
        np.asarray(S, dtype=np.float64),
        np.asarray(K, dtype=np.float64),
        np.asarray(T, dtype=np.float64),
        np.asarray(r, dtype=np.float64),
        np.asarray(sigma, dtype=np.float64),
        np.asarray(q, dtype=np.float64),
    )
    disc_q = np.exp(-q_a * T_a)
    d1, _, _ = _d1_d2(S_a, K_a, T_a, r_a, sig_a, q_a)
    if opt == "call":
        delta = disc_q * _norm_cdf(d1)
        deg = np.where(S_a * disc_q > K_a * np.exp(-r_a * T_a), disc_q, 0.0)
    else:
        delta = disc_q * (_norm_cdf(d1) - 1.0)
        deg = np.where(S_a * disc_q < K_a * np.exp(-r_a * T_a), -disc_q, 0.0)

    degenerate = (T_a <= 1e-14) | (sig_a <= 1e-14)
    out = np.where(degenerate, deg, delta)
    return float(out.item()) if scalar else out


def bs_gamma(
    S: np.ndarray | float,
    K: np.ndarray | float,
    T: np.ndarray | float,
    r: np.ndarray | float,
    sigma: np.ndarray | float,
    q: np.ndarray | float = 0.0,
) -> np.ndarray | float:
    """Vectorized Black-Scholes gamma (d^2 V / dS^2)."""
    scalar = np.ndim(S) == 0 and np.ndim(K) == 0 and np.ndim(T) == 0 and np.ndim(r) == 0 and np.ndim(sigma) == 0 and np.ndim(q) == 0
    S_a, K_a, T_a, r_a, sig_a, q_a = np.broadcast_arrays(
        np.asarray(S, dtype=np.float64),
        np.asarray(K, dtype=np.float64),
        np.asarray(T, dtype=np.float64),
        np.asarray(r, dtype=np.float64),
        np.asarray(sigma, dtype=np.float64),
        np.asarray(q, dtype=np.float64),
    )
    disc_q = np.exp(-q_a * T_a)
    d1, _, vol_sqrt_T = _d1_d2(S_a, K_a, T_a, r_a, sig_a, q_a)
    gamma = disc_q * _norm_pdf(d1) / (S_a * vol_sqrt_T)
    degenerate = (T_a <= 1e-14) | (sig_a <= 1e-14)
    out = np.where(degenerate, 0.0, gamma)
    return float(out.item()) if scalar else out


def bs_vega(
    S: np.ndarray | float,
    K: np.ndarray | float,
    T: np.ndarray | float,
    r: np.ndarray | float,
    sigma: np.ndarray | float,
    q: np.ndarray | float = 0.0,
) -> np.ndarray | float:
    """Vectorized Black-Scholes vega (dV/dsigma per unit volatility, i.e., 1.0 = 100%)."""
    scalar = np.ndim(S) == 0 and np.ndim(K) == 0 and np.ndim(T) == 0 and np.ndim(r) == 0 and np.ndim(sigma) == 0 and np.ndim(q) == 0
    S_a, K_a, T_a, r_a, sig_a, q_a = np.broadcast_arrays(
        np.asarray(S, dtype=np.float64),
        np.asarray(K, dtype=np.float64),
        np.asarray(T, dtype=np.float64),
        np.asarray(r, dtype=np.float64),
        np.asarray(sigma, dtype=np.float64),
        np.asarray(q, dtype=np.float64),
    )
    disc_q = np.exp(-q_a * T_a)
    d1, _, _ = _d1_d2(S_a, K_a, T_a, r_a, sig_a, q_a)
    vega = S_a * disc_q * _norm_pdf(d1) * np.sqrt(np.maximum(T_a, 0.0))
    degenerate = (T_a <= 1e-14) | (sig_a <= 1e-14)
    out = np.where(degenerate, 0.0, vega)
    return float(out.item()) if scalar else out


def _implied_vol_scalar(
    price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    opt: str,
    q: float,
    low: float = 1e-5,
    high: float = 5.0,
) -> float:
    if T <= 0.0 or S <= 0.0 or K <= 0.0 or not np.isfinite(price):
        return float("nan")

    disc_r = np.exp(-r * T)
    disc_q = np.exp(-q * T)
    if opt == "call":
        intrinsic = max(S * disc_q - K * disc_r, 0.0)
        upper = S * disc_q
    else:
        intrinsic = max(K * disc_r - S * disc_q, 0.0)
        upper = K * disc_r

    if price < intrinsic - 1e-10 or price > upper + 1e-10:
        return float("nan")
    if price <= intrinsic + 1e-12:
        return low

    p_low = float(bs_price(S, K, T, r, low, opt, q=q))
    if price <= p_low:
        return low
    p_high = float(bs_price(S, K, T, r, high, opt, q=q))
    if price >= p_high:
        return float("nan")

    return float(
        brentq(
            lambda sig: float(bs_price(S, K, T, r, sig, opt, q=q)) - price,
            low,
            high,
            xtol=1e-10,
            rtol=1e-10,
            maxiter=120,
        )
    )


def implied_vol(
    price: np.ndarray | float,
    S: np.ndarray | float,
    K: np.ndarray | float,
    T: np.ndarray | float,
    r: np.ndarray | float = 0.0,
    option_type: OptionType = "call",
    q: np.ndarray | float = 0.0,
) -> np.ndarray | float:
    """Compute Black-Scholes implied volatility via bracketed Brent's method on [1e-5, 5.0]."""
    opt = _validate_option_type(option_type)
    scalar = (
        np.ndim(price) == 0
        and np.ndim(S) == 0
        and np.ndim(K) == 0
        and np.ndim(T) == 0
        and np.ndim(r) == 0
        and np.ndim(q) == 0
    )
    p_a, S_a, K_a, T_a, r_a, q_a = np.broadcast_arrays(
        np.asarray(price, dtype=np.float64),
        np.asarray(S, dtype=np.float64),
        np.asarray(K, dtype=np.float64),
        np.asarray(T, dtype=np.float64),
        np.asarray(r, dtype=np.float64),
        np.asarray(q, dtype=np.float64),
    )
    out = np.empty(p_a.shape, dtype=np.float64)
    for idx in np.ndindex(p_a.shape):
        out[idx] = _implied_vol_scalar(
            float(p_a[idx]),
            float(S_a[idx]),
            float(K_a[idx]),
            float(T_a[idx]),
            float(r_a[idx]),
            opt,
            float(q_a[idx]),
        )
    return float(out.item()) if scalar else out


def dupire_local_vol_from_iv(
    K: np.ndarray | float,
    T: np.ndarray | float,
    S0: float,
    r: float,
    iv_fn: Callable[[np.ndarray | float, np.ndarray | float], np.ndarray | float],
    q: float = 0.0,
    eps_k: float = 1e-4,
    eps_T: float = 1e-4,
) -> np.ndarray | float:
    """Exact Gatheral/Dupire local volatility sigma_Dup(K, T) from smooth iv_fn(K, T).

    Uses forward log-moneyness k = log(K / (S0 * exp((r - q) * T))) and total implied
    variance w(k, T) = T * iv_fn(F_T * exp(k), T)^2 with central finite differences.
    """
    scalar = np.ndim(K) == 0 and np.ndim(T) == 0
    K_a, T_a = np.broadcast_arrays(
        np.asarray(K, dtype=np.float64),
        np.asarray(T, dtype=np.float64),
    )
    T_safe = np.maximum(T_a, 2.0 * eps_T + 1e-6)
    F_T = S0 * np.exp((r - q) * T_safe)
    k = np.log(K_a / F_T)

    def total_var(k_val: np.ndarray, t_val: np.ndarray) -> np.ndarray:
        F_t = S0 * np.exp((r - q) * t_val)
        K_t = F_t * np.exp(k_val)
        sig = np.asarray(iv_fn(K_t, t_val), dtype=np.float64)
        return t_val * sig * sig

    w = total_var(k, T_safe)
    dt = np.minimum(eps_T, 0.25 * T_safe)
    dw_dT = (total_var(k, T_safe + dt) - total_var(k, T_safe - dt)) / (2.0 * dt)
    w_plus = total_var(k + eps_k, T_safe)
    w_minus = total_var(k - eps_k, T_safe)
    dw_dk = (w_plus - w_minus) / (2.0 * eps_k)
    d2w_dk2 = (w_plus - 2.0 * w + w_minus) / (eps_k * eps_k)

    w_safe = np.maximum(w, 1e-12)
    denom = (
        1.0
        - (k / w_safe) * dw_dk
        + 0.25 * (-0.25 - 1.0 / w_safe + (k * k) / (w_safe * w_safe)) * (dw_dk * dw_dk)
        + 0.5 * d2w_dk2
    )
    if np.any(denom <= 1e-10) or np.any(dw_dT <= 0.0):
        # Guard against negative variance from extreme boundary approximations while preserving shape
        local_var = np.where((denom > 1e-10) & (dw_dT > 0.0), dw_dT / np.maximum(denom, 1e-10), np.nan)
    else:
        local_var = dw_dT / denom

    out = np.sqrt(np.maximum(local_var, 0.0))
    return float(out.item()) if scalar else out
