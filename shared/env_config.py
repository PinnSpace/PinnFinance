"""CPU/RAM guardrails, JAX configuration, and streaming Welford MC accumulators."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import psutil


def configure_cpu(threads: int = 2, enable_x64: bool = True) -> None:
    """Configure thread counts and JAX CPU backend before heavy computation.

    Should be called at the very top of every script before importing jax/numpy
    wherever possible; also updates JAX x64 config if JAX is already imported.
    """
    t_str = str(int(threads))
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("OMP_NUM_THREADS", t_str)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", t_str)
    os.environ.setdefault("MKL_NUM_THREADS", t_str)
    os.environ.setdefault("NUMEXPR_NUM_THREADS", t_str)
    os.environ.setdefault(
        "XLA_FLAGS",
        f"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={t_str}",
    )

    try:
        import jax

        jax.config.update("jax_platform_name", "cpu")
        jax.config.update("jax_enable_x64", bool(enable_x64))
    except ImportError:
        pass


def get_rss_mb() -> float:
    """Return current process resident set size (RSS) in megabytes."""
    proc = psutil.Process(os.getpid())
    return float(proc.memory_info().rss) / (1024.0 * 1024.0)


class WelfordAccumulator:
    """Exact streaming mean, variance, standard error, and 95% CI using Chan's batch algorithm.

    Supports scalar or vectorized (fixed-shape) Monte Carlo estimators without
    retaining path tensors in memory.
    """

    def __init__(self, shape: tuple[int, ...] = ()) -> None:
        self.shape = tuple(shape)
        self.count: int = 0
        self.mean: np.ndarray = np.zeros(self.shape, dtype=np.float64)
        self.m2: np.ndarray = np.zeros(self.shape, dtype=np.float64)

    def update(self, values: Any) -> None:
        """Merge a single sample or batch of samples along axis 0."""
        arr = np.asarray(values, dtype=np.float64)
        if self.shape == ():
            arr = arr.reshape(-1)
        elif arr.shape == self.shape:
            arr = arr[np.newaxis, ...]
        elif arr.shape[1:] != self.shape:
            raise ValueError(
                f"Expected trailing shape {self.shape}, got array shape {arr.shape}"
            )

        n_b = int(arr.shape[0])
        if n_b == 0:
            return

        mean_b = np.mean(arr, axis=0)
        if n_b > 1:
            m2_b = np.sum((arr - mean_b) ** 2, axis=0)
        else:
            m2_b = np.zeros(self.shape, dtype=np.float64)

        if self.count == 0:
            self.count = n_b
            self.mean = mean_b
            self.m2 = m2_b
            return

        n_a = self.count
        n_total = n_a + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (n_b / n_total)
        self.m2 = self.m2 + m2_b + (delta ** 2) * (n_a * n_b / n_total)
        self.count = n_total

    @property
    def variance(self) -> np.ndarray | float:
        """Unbiased sample variance."""
        if self.count < 2:
            val = np.full(self.shape, np.nan, dtype=np.float64)
            return float(val) if self.shape == () else val
        val = self.m2 / (self.count - 1)
        return float(val) if self.shape == () else val

    @property
    def std(self) -> np.ndarray | float:
        """Sample standard deviation."""
        v = self.variance
        val = np.sqrt(np.maximum(v, 0.0))
        return float(val) if self.shape == () else val

    @property
    def se(self) -> np.ndarray | float:
        """Standard error of the Monte Carlo mean."""
        if self.count < 2:
            val = np.full(self.shape, np.nan, dtype=np.float64)
            return float(val) if self.shape == () else val
        val = np.sqrt(np.maximum(self.variance, 0.0) / self.count)
        return float(val) if self.shape == () else val

    @property
    def ci95(self) -> tuple[np.ndarray | float, np.ndarray | float]:
        """Normal-approximation 95% confidence interval (low, high)."""
        m = float(self.mean) if self.shape == () else self.mean.copy()
        half = 1.959963984540054 * self.se
        return (m - half, m + half)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary dict (scalar-friendly)."""
        lo, hi = self.ci95
        if self.shape == ():
            return {
                "count": int(self.count),
                "mean": float(self.mean),
                "std": float(self.std),
                "se": float(self.se),
                "ci95_low": float(lo),
                "ci95_high": float(hi),
            }
        return {
            "count": int(self.count),
            "mean": self.mean.tolist(),
            "std": np.asarray(self.std).tolist(),
            "se": np.asarray(self.se).tolist(),
            "ci95_low": np.asarray(lo).tolist(),
            "ci95_high": np.asarray(hi).tolist(),
        }
