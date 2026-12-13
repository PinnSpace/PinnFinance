"""Smoke test and exact numerical verification for PINNs/shared utilities."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2",
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import numpy as np
import equinox  # noqa: F401
import optax  # noqa: F401
import scipy  # noqa: F401
import matplotlib  # noqa: F401
import pandas  # noqa: F401
import sklearn  # noqa: F401
import numba  # noqa: F401
import yfinance  # noqa: F401
import sympy  # noqa: F401
import psutil  # noqa: F401

from shared import (
    configure_cpu,
    get_rss_mb,
    WelfordAccumulator,
    bs_price,
    bs_delta,
    bs_gamma,
    bs_vega,
    implied_vol,
    dupire_local_vol_from_iv,
    setup_style,
)


def main() -> None:
    configure_cpu(threads=2, enable_x64=True)

    # 1. JAX x64 JVP verification
    f = jax.jit(lambda x: jnp.sum(x ** 2))
    val, tang = jax.jvp(f, (jnp.ones(5),), (jnp.ones(5),))
    print(f"JAX x64 JVP OK: {float(val)} {float(tang)} dtype: {val.dtype}")
    assert abs(float(val) - 5.0) < 1e-12
    assert abs(float(tang) - 10.0) < 1e-12

    # 2. WelfordAccumulator exactness test
    rng = np.random.default_rng(42)
    samples = rng.normal(loc=1.25, scale=0.75, size=(50_000,))
    acc = WelfordAccumulator()
    for i in range(0, len(samples), 7_500):
        acc.update(samples[i : i + 7_500])
    assert abs(acc.mean - np.mean(samples)) < 1e-12
    assert abs(acc.std - np.std(samples, ddof=1)) < 1e-12
    print(f"Welford OK: mean={acc.mean:.6f}, se={acc.se:.6f}")

    # 3. BS price / Greeks / IV / Dupire verification
    S0, K, T, r, q, sig = 100.0, 95.0, 0.75, 0.03, 0.01, 0.24
    c_p = bs_price(S0, K, T, r, sig, "call", q=q)
    p_p = bs_price(S0, K, T, r, sig, "put", q=q)
    parity_err = abs((c_p - p_p) - (S0 * np.exp(-q * T) - K * np.exp(-r * T)))
    assert parity_err < 1e-12
    iv_c = implied_vol(c_p, S0, K, T, r, "call", q=q)
    iv_p = implied_vol(p_p, S0, K, T, r, "put", q=q)
    assert abs(iv_c - sig) < 1e-9 and abs(iv_p - sig) < 1e-9

    # Finite-diff check for delta, gamma, vega
    eps = 1e-5
    eps_g = 1e-2
    fd_delta = (bs_price(S0 + eps, K, T, r, sig, "call", q=q) - bs_price(S0 - eps, K, T, r, sig, "call", q=q)) / (2 * eps)
    fd_gamma = (bs_price(S0 + eps_g, K, T, r, sig, "call", q=q) - 2 * c_p + bs_price(S0 - eps_g, K, T, r, sig, "call", q=q)) / (eps_g ** 2)
    fd_vega = (bs_price(S0, K, T, r, sig + eps, "call", q=q) - bs_price(S0, K, T, r, sig - eps, "call", q=q)) / (2 * eps)
    assert abs(bs_delta(S0, K, T, r, sig, "call", q=q) - fd_delta) < 1e-8
    assert abs(bs_gamma(S0, K, T, r, sig, q=q) - fd_gamma) < 1e-7
    assert abs(bs_vega(S0, K, T, r, sig, q=q) - fd_vega) < 1e-7

    # Dupire constant-vol check and non-trivial skew check vs direct Dupire PDE FD
    dup_flat = dupire_local_vol_from_iv(K, T, S0, r, lambda k_, t_: np.full_like(k_, sig, dtype=np.float64), q=q)
    assert abs(dup_flat - sig) < 1e-8

    # Non-trivial smooth SVI-like total variance surface check against raw Dupire PDE on C(K,T)
    def iv_skew(K_val, T_val):
        k_fwd = np.log(K_val / (S0 * np.exp((r - q) * T_val)))
        return 0.20 - 0.08 * np.tanh(k_fwd) + 0.03 * np.sqrt(T_val)

    dup_gatheral = dupire_local_vol_from_iv(88.0, 0.5, S0, r, iv_skew, q=q)
    # Direct Dupire formula in (K, T): sigma_loc^2 = 2*(dC/dT + (r-q)*K*dC/dK + q*C) / (K^2 * d2C/dK2)
    K0, T0 = 88.0, 0.5
    dK, dT = 1e-3, 1e-4
    C0 = bs_price(S0, K0, T0, r, iv_skew(K0, T0), "call", q=q)
    dC_dT = (bs_price(S0, K0, T0 + dT, r, iv_skew(K0, T0 + dT), "call", q=q) - bs_price(S0, K0, T0 - dT, r, iv_skew(K0, T0 - dT), "call", q=q)) / (2 * dT)
    Cp = bs_price(S0, K0 + dK, T0, r, iv_skew(K0 + dK, T0), "call", q=q)
    Cm = bs_price(S0, K0 - dK, T0, r, iv_skew(K0 - dK, T0), "call", q=q)
    dC_dK = (Cp - Cm) / (2 * dK)
    d2C_dK2 = (Cp - 2 * C0 + Cm) / (dK ** 2)
    dup_direct = np.sqrt(2.0 * (dC_dT + (r - q) * K0 * dC_dK + q * C0) / (K0 * K0 * d2C_dK2))
    print(f"Dupire skew check: gatheral={dup_gatheral:.8f}, direct={dup_direct:.8f}, diff={abs(dup_gatheral - dup_direct):.2e}")
    assert abs(dup_gatheral - dup_direct) < 1e-5

    setup_style()
    print(f"All shared checks passed! Current RSS: {get_rss_mb():.1f} MB")


if __name__ == "__main__":
    main()
