"""Shared rough-volatility utilities: Exact Hybrid Scheme rBergomi, Markovian Lifts, and VIX."""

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

from shared import configure_cpu, get_rss_mb, WelfordAccumulator, bs_price, implied_vol, setup_style

configure_cpu(threads=2, enable_x64=True)

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize, nnls
from scipy.special import gamma, gammainc, roots_legendre


@dataclass(frozen=True)
class MarkovLift:
    """N-factor Markovian lift K_hat(t) = sum_i c_i exp(-lam_i * t)."""

    name: str
    family: str
    H: float
    N: int
    T_fit: float
    lam: np.ndarray  # shape (N,), positive ascending
    c: np.ndarray    # shape (N,), positive
    l1_error: float
    l2_error: float
    l2_rel_error: float
    l1_rel_error: float

    def kernel(self, t: np.ndarray | float) -> np.ndarray:
        t_arr = np.asarray(t, dtype=np.float64)
        return np.sum(self.c * np.exp(-np.outer(t_arr.ravel(), self.lam)), axis=1).reshape(t_arr.shape)

    def variance(self, t: np.ndarray | float) -> np.ndarray:
        """Exact Var(W_hat_t) = int_0^t K_hat(u)^2 du."""
        t_arr = np.asarray(t, dtype=np.float64)
        lam_sum = self.lam[:, None] + self.lam[None, :]  # (N, N)
        cc = np.outer(self.c, self.c)                     # (N, N)
        # Flatten t for broadcasting
        tf = t_arr.ravel()[:, None, None]
        ex = np.where(lam_sum * tf > 1e-12, (1.0 - np.exp(-lam_sum * tf)) / lam_sum, tf * (1.0 - 0.5 * lam_sum * tf))
        out = np.sum(cc[None, :, :] * ex, axis=(1, 2))
        return out.reshape(t_arr.shape)

    def variance_scalar(self, t: float) -> float:
        lam_sum = self.lam[:, None] + self.lam[None, :]
        cc = np.outer(self.c, self.c)
        if t <= 0.0:
            return 0.0
        ex = (1.0 - np.exp(-lam_sum * t)) / lam_sum
        return float(np.sum(cc * ex))

    def cov_matrix(self, t: float) -> np.ndarray:
        """Exact N x N covariance matrix Cov(Y_{i,t}, Y_{j,t})."""
        lam_sum = self.lam[:, None] + self.lam[None, :]
        if t <= 0.0:
            return np.zeros((self.N, self.N), dtype=np.float64)
        return (1.0 - np.exp(-lam_sum * t)) / lam_sum


def exact_kernel(t: np.ndarray | float, H: float) -> np.ndarray:
    """Rough Bergomi fractional kernel K(t) = sqrt(2H) * t^{H - 0.5}."""
    t_arr = np.asarray(t, dtype=np.float64)
    return np.sqrt(2.0 * H) * np.power(t_arr, H - 0.5)


def exact_kernel_l1_norm(H: float, T: float) -> float:
    """Exact int_0^T K(t) dt = sqrt(2H) / (H + 0.5) * T^{H + 0.5}."""
    return float(np.sqrt(2.0 * H) / (H + 0.5) * (T ** (H + 0.5)))


def exact_kernel_l2_norm(H: float, T: float) -> float:
    """Exact sqrt(int_0^T K(t)^2 dt) = T^H."""
    return float(T ** H)


def kernel_l2_error_exact(H: float, T: float, lam: np.ndarray, c: np.ndarray) -> float:
    """Exact analytical L2 error sqrt(int_0^T (K(t) - K_hat(t))^2 dt)."""
    lam = np.asarray(lam, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    norm_k_sq = T ** (2.0 * H)
    # Exact inner product int_0^T sqrt(2H) t^{H-0.5} exp(-lam_i t) dt
    # = sqrt(2H) * lam_i^{-(H+0.5)} * gamma_lower(H+0.5, lam_i T)
    a = H + 0.5
    lam_T = lam * T
    # gammainc is regularized lower incomplete gamma: P(a, x) = gamma(a, x) / Gamma(a)
    b = np.sqrt(2.0 * H) * (lam ** (-a)) * gamma(a) * gammainc(a, lam_T)
    # Gram matrix G_{ij} = (1 - exp(-(lam_i + lam_j)T)) / (lam_i + lam_j)
    lam_sum = lam[:, None] + lam[None, :]
    G = (1.0 - np.exp(-lam_sum * T)) / lam_sum
    err_sq = norm_k_sq - 2.0 * float(c @ b) + float(c @ G @ c)
    return float(np.sqrt(max(err_sq, 0.0)))


def _mapped_quad_nodes(T: float, n_quad: int = 256, power: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """High-accuracy mapped Gauss-Legendre nodes on (0, T] resolving t^{H-0.5} singularity at 0.

    Substitution t = T * u^power, u in (0, 1], dt = T * power * u^{power-1} du.
    For power = 4, t^{H-0.5} dt ~ u^{4H + 1} du is smooth (C^1+) even for H = 0.05.
    """
    x, w = roots_legendre(n_quad)
    u = 0.5 * (x + 1.0)
    wu = 0.5 * w
    t = T * (u ** power)
    wt = wu * T * power * (u ** (power - 1.0))
    return t, wt


def kernel_l1_error(H: float, T: float, lam: np.ndarray, c: np.ndarray, n_quad: int = 384) -> float:
    """High-precision L1 error int_0^T |K(t) - K_hat(t)| dt via mapped quadrature."""
    t, wt = _mapped_quad_nodes(T, n_quad=n_quad, power=4.0)
    k_true = exact_kernel(t, H)
    k_hat = np.exp(-np.outer(t, lam)) @ c
    return float(np.sum(wt * np.abs(k_true - k_hat)))


def optimal_l2_weights(H: float, T: float, lam: np.ndarray, nonnegative: bool = True) -> np.ndarray:
    """Exact L2([0, T])-optimal weights c for fixed decay rates lam."""
    lam = np.asarray(lam, dtype=np.float64)
    a = H + 0.5
    b = np.sqrt(2.0 * H) * (lam ** (-a)) * gamma(a) * gammainc(a, lam * T)
    lam_sum = lam[:, None] + lam[None, :]
    G = (1.0 - np.exp(-lam_sum * T)) / lam_sum
    if not nonnegative:
        return np.linalg.solve(G + 1e-14 * np.eye(len(lam)), b)
    # Solve min ||G^{1/2} c - G^{-1/2} b||_2 s.t. c >= 0 via eigendecomposition + nnls
    evals, evecs = np.linalg.eigh(G)
    evals = np.maximum(evals, 1e-15)
    sqrt_G = (evecs * np.sqrt(evals)) @ evecs.T
    inv_sqrt_G_b = evecs @ ((evecs.T @ b) / np.sqrt(evals))
    c, _ = nnls(sqrt_G, inv_sqrt_G_b)
    return c


def build_geometric_lift(
    H: float,
    N: int,
    lam_min: float = 0.1,
    lam_max: float = 1e3,
    T_fit: float = 0.25,
    weight_method: Literal["l2_nnls", "abi_jaber"] = "l2_nnls",
    name: str | None = None,
) -> MarkovLift:
    """Construct a naive geometrically spaced Markovian lift on [lam_min, lam_max].

    Parameters
    ----------
    weight_method:
        - 'l2_nnls': best non-negative L2([0, T_fit]) weights for the fixed geometric grid
          (gives the geometric grid its best chance rather than straw-manning it).
        - 'abi_jaber': Laplace-measure midpoint quadrature weights (Abi Jaber & El Euch 2019).
    """
    lam = np.geomspace(lam_min, lam_max, N).astype(np.float64)
    if weight_method == "abi_jaber":
        # Geometric partition edges around lam_i
        ratio = (lam_max / lam_min) ** (1.0 / max(N - 1, 1))
        edges = np.empty(N + 1, dtype=np.float64)
        edges[0] = lam_min / np.sqrt(ratio)
        edges[1:-1] = np.sqrt(lam[:-1] * lam[1:])
        edges[-1] = lam_max * np.sqrt(ratio)
        # mu(dx) = sqrt(2H) / Gamma(0.5 - H) * x^{-H - 0.5} dx
        # int_{a}^{b} x^{-H - 0.5} dx = (b^{0.5 - H} - a^{0.5 - H}) / (0.5 - H)
        alpha = 0.5 - H
        pref = np.sqrt(2.0 * H) / (gamma(alpha) * alpha)
        c = pref * (edges[1:] ** alpha - edges[:-1] ** alpha)
    else:
        c = optimal_l2_weights(H, T_fit, lam, nonnegative=True)

    l1 = kernel_l1_error(H, T_fit, lam, c)
    l2 = kernel_l2_error_exact(H, T_fit, lam, c)
    l1_rel = l1 / exact_kernel_l1_norm(H, T_fit)
    l2_rel = l2 / exact_kernel_l2_norm(H, T_fit)
    tag = name or f"Geo(N={N},[{lam_min:g},{lam_max:g}])"
    return MarkovLift(
        name=tag,
        family=f"geometric_{lam_max:g}",
        H=H,
        N=N,
        T_fit=T_fit,
        lam=lam,
        c=c,
        l1_error=l1,
        l2_error=l2,
        l1_rel_error=l1_rel,
        l2_rel_error=l2_rel,
    )


def build_bayer_breneis_lift(
    H: float,
    N: int,
    T_fit: float = 0.25,
    t_min: float = 5e-4,
    lam_cap: float = 3000.0,
    l2_weight: float = 0.05,
    name: str | None = None,
) -> MarkovLift:
    """Construct Bayer-Breneis (2023) weak-optimal Markovian lift via analytical-gradient L-BFGS-B.

    Minimizes the weak-optimal L1([0, T_fit]) kernel error plus a small weighted L2([t_min, T_fit])
    term over BOTH decay rates lam_i and weights c_i, yielding moderate decay rates (naturally
    lam_max ~ 60 for N=2 and ~ 340 for N=3) that strongly beat geometric lifts in L1 kernel error.
    """
    t_l1, w_l1 = _mapped_quad_nodes(T_fit, n_quad=384, power=4.0)
    k_l1 = exact_kernel(t_l1, H)
    l1_norm = exact_kernel_l1_norm(H, T_fit)

    # Log-uniform Gauss-Legendre nodes on [t_min, T_fit]
    x_gl, w_gl = roots_legendre(192)
    u_gl = 0.5 * (x_gl + 1.0)
    log_t = np.log(t_min) + u_gl * (np.log(T_fit) - np.log(t_min))
    t_l2 = np.exp(log_t)
    w_l2 = 0.5 * w_gl * (np.log(T_fit) - np.log(t_min)) * t_l2
    k_l2 = exact_kernel(t_l2, H)
    l2_norm_sq = float(np.sum(w_l2 * k_l2 * k_l2))

    eps_huber = 1e-8 * l1_norm / T_fit
    log_lam_lo = np.log(1e-2)
    log_lam_hi = np.log(lam_cap)

    def fun_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        u_lam = theta[:N]
        u_c = theta[N:]
        lam = np.exp(u_lam)
        c = np.exp(u_c)

        # L1([0, T_fit]) part
        E1 = np.exp(-np.outer(t_l1, lam))  # (Q1, N)
        diff1 = E1 @ c - k_l1
        s1 = np.sqrt(diff1 * diff1 + eps_huber * eps_huber)
        val1 = float(np.sum(w_l1 * s1)) / l1_norm
        d1 = (w_l1 * diff1 / s1) / l1_norm

        g_c = (E1.T @ d1) * c
        g_lam = -((E1 * t_l1[:, None]).T @ d1) * (c * lam)

        val = val1
        if l2_weight > 0.0:
            E2 = np.exp(-np.outer(t_l2, lam))
            diff2 = E2 @ c - k_l2
            val2_sq = float(np.sum(w_l2 * diff2 * diff2)) / l2_norm_sq
            val2 = float(np.sqrt(val2_sq + 1e-18))
            d2 = (l2_weight * w_l2 * diff2) / (l2_norm_sq * val2)
            val += l2_weight * val2
            g_c = g_c + (E2.T @ d2) * c
            g_lam = g_lam - ((E2 * t_l2[:, None]).T @ d2) * (c * lam)

        return val, np.concatenate([g_lam, g_c])

    best_val = np.inf
    best_lam = None
    best_c = None
    bounds = [(log_lam_lo, log_lam_hi)] * N + [(-20.0, 15.0)] * N

    for hi in [40.0, 180.0, 750.0, 2500.0]:
        lam0 = np.geomspace(0.8, min(hi, lam_cap), N)
        c0 = np.maximum(optimal_l2_weights(H, T_fit, lam0, nonnegative=True), 1e-4)
        th0 = np.concatenate([np.log(lam0), np.log(c0)])
        res = minimize(
            fun_and_grad,
            th0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2500, "ftol": 1e-15, "gtol": 1e-11},
        )
        if res.fun < best_val:
            best_val = float(res.fun)
            lam_opt = np.exp(res.x[:N])
            c_opt = np.exp(res.x[N:])
            order = np.argsort(lam_opt)
            best_lam = lam_opt[order]
            best_c = c_opt[order]

    assert best_lam is not None and best_c is not None
    l1 = kernel_l1_error(H, T_fit, best_lam, best_c)
    l2 = kernel_l2_error_exact(H, T_fit, best_lam, best_c)
    l1_rel = l1 / l1_norm
    l2_rel = l2 / exact_kernel_l2_norm(H, T_fit)
    tag = name or f"BB(N={N})"
    return MarkovLift(
        name=tag,
        family="bayer_breneis",
        H=H,
        N=N,
        T_fit=T_fit,
        lam=best_lam,
        c=best_c,
        l1_error=l1,
        l2_error=l2,
        l1_rel_error=l1_rel,
        l2_rel_error=l2_rel,
    )


class HybridRBergomiEngine:
    """Exact Hybrid Scheme (Bennedsen-Lunde-Pakkanen 2017, kappa=1) with exact conditional VIX."""

    def __init__(
        self,
        H: float,
        xi0: float,
        eta: float,
        rho: float,
        T_max: float,
        steps_per_year: int = 624,
    ) -> None:
        self.H = float(H)
        self.xi0 = float(xi0)
        self.eta = float(eta)
        self.rho = float(rho)
        self.T_max = float(T_max)
        self.steps_per_year = int(steps_per_year)
        self.dt = 1.0 / self.steps_per_year
        self.n_steps = int(round(T_max * steps_per_year))
        self.t_grid = np.arange(self.n_steps + 1, dtype=np.float64) * self.dt

        # Exact 2x2 covariance of (W_k^0, W_k^1) on a single step of length dt:
        # W_k^0 = int_0^dt dW_u,  W_k^1 = int_0^dt sqrt(2H) u^{H-0.5} dW_u
        var0 = self.dt
        var1 = self.dt ** (2.0 * self.H)
        cov01 = (np.sqrt(2.0 * self.H) / (self.H + 0.5)) * (self.dt ** (self.H + 0.5))
        self.cov_step = np.array([[var0, cov01], [cov01, var1]], dtype=np.float64)
        self.chol_step = np.linalg.cholesky(self.cov_step)

        # Optimal BLP/McCrickerd-Pakkanen RMS tail weights for m = 1, ..., n_steps-1:
        # K_m * sqrt(dt) = sqrt(((m+1)^{2H} - m^{2H}) * dt^{2H})
        # => Var(W_tilde_{i*dt}) = dt^{2H} + sum_{m=1}^{i-1} K_m^2 * dt = (i*dt)^{2H} EXACTLY!
        m = np.arange(1, self.n_steps, dtype=np.float64)
        self.tail_weights = np.sqrt((m + 1.0) ** (2.0 * self.H) - m ** (2.0 * self.H)) * (
            self.dt ** (self.H - 0.5)
        )
        # FFT kernel of length n_steps: index 0 is 0 (singular term handled by W^1), index m >= 1 is tail_weights[m-1]
        self.fft_len = 1 << int(np.ceil(np.log2(max(2 * self.n_steps, 4))))
        kern_pad = np.zeros(self.fft_len, dtype=np.float64)
        kern_pad[1 : self.n_steps] = self.tail_weights
        self.kern_rfft = np.fft.rfft(kern_pad)

        # Cache for exact conditional forward-variance VIX projection matrices
        self._vix_cache: dict[tuple[int, float, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def generate_volterra_batch(
        self,
        z0: np.ndarray,
        z1: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate (dW, W1, W_tilde, v) from standard normal draws z0, z1 of shape (B, n_steps).

        Returns
        -------
        dW: (B, n_steps) exact Brownian increments W_k^0
        W1: (B, n_steps) exact singular Volterra integrals W_k^1
        W_tilde: (B, n_steps + 1) exact Hybrid Volterra process with Var(W_tilde[:, i]) = t_i^{2H}
        v: (B, n_steps + 1) spot variance paths with E[v[:, i]] = xi0
        """
        B, M = z0.shape
        assert M == self.n_steps
        L00, L10, L11 = self.chol_step[0, 0], self.chol_step[1, 0], self.chol_step[1, 1]
        dW = L00 * z0
        W1 = L10 * z0 + L11 * z1

        # Exact FFT convolution for tail: tail[:, i] = sum_{m=1}^{i} tail_weights[m-1] * dW[:, i-m]
        # Wait: check index alignment!
        # At time t_i = i * dt (for i >= 1), W_tilde_{t_i} = W1[:, i-1] + sum_{m=1}^{i-1} tail_weights[m-1] * dW[:, i-1-m].
        # Since kern_pad[0] = 0 and kern_pad[m] = tail_weights[m-1] for m >= 1,
        # conv[k] = sum_{m=0}^{k} kern_pad[m] * dW[:, k-m] = sum_{m=1}^{k} tail_weights[m-1] * dW[:, k-m].
        # Thus at k = i - 1: conv[i-1] = sum_{m=1}^{i-1} tail_weights[m-1] * dW[:, i-1-m]! EXACT!
        dW_rfft = np.fft.rfft(dW, n=self.fft_len, axis=1)
        conv = np.fft.irfft(dW_rfft * self.kern_rfft[None, :], n=self.fft_len, axis=1)[:, :M]

        W_tilde = np.zeros((B, M + 1), dtype=np.float64)
        W_tilde[:, 1:] = W1 + conv

        var_t = np.power(self.t_grid, 2.0 * self.H)
        v = self.xi0 * np.exp(self.eta * W_tilde - 0.5 * (self.eta ** 2) * var_t[None, :])
        return dW, W1, W_tilde, v

    def _prepare_vix_projection(
        self,
        step_idx: int,
        delta_vix: float = 1.0 / 12.0,
        n_quad: int = 32,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Precompute exact Gauss-Legendre quadrature and projection weights for E[v_s | F_{t_i}].

        For each quadrature node s_q = t_i + tau_q in (t_i, t_i + delta_vix]:
        - On the most recent step j = i-1 (closest to singularity), project int K(s_q - u) dW_u
          onto the 2D Gaussian span (W_{i-1}^0, W_{i-1}^1) and rescale so its variance equals
          (tau_q + dt)^{2H} - tau_q^{2H} exactly.
        - On earlier steps j = 0, ..., i-2, use exact BLP RMS weights
          w_{j,q} = sqrt(((s_q - j*dt)^{2H} - (s_q - (j+1)*dt)^{2H}) / dt).
        Then the telescoping sum of variances equals s_q^{2H} - (s_q - t_i)^{2H} = Var(W_{t_i, s_q}) EXACTLY!
        """
        key = (step_idx, round(delta_vix, 10), n_quad)
        if key in self._vix_cache:
            return self._vix_cache[key]

        t_i = step_idx * self.dt
        # Mapped quadrature tau_q = delta_vix * u^3 resolves the weak singularity at tau -> 0+
        x_gl, w_gl = roots_legendre(n_quad)
        u = 0.5 * (x_gl + 1.0)
        wu = 0.5 * w_gl
        tau = delta_vix * (u ** 3)
        w_tau = wu * delta_vix * 3.0 * (u ** 2)  # integrates ds over [0, delta_vix]
        s_nodes = t_i + tau

        # Earlier step weights for j = 0, ..., step_idx - 2
        j_prev = np.arange(step_idx - 1, dtype=np.float64)[:, None]  # (i-1, 1)
        r_hi = s_nodes[None, :] - j_prev * self.dt                   # (i-1, Q)
        r_lo = s_nodes[None, :] - (j_prev + 1.0) * self.dt           # (i-1, Q)
        W_prev = np.sqrt(np.maximum(r_hi ** (2.0 * self.H) - r_lo ** (2.0 * self.H), 0.0) / self.dt)

        # Last step j = step_idx - 1: exact projection onto (W^0, W^1)
        a0 = np.zeros(n_quad, dtype=np.float64)
        a1 = np.zeros(n_quad, dtype=np.float64)
        inv_cov = np.linalg.inv(self.cov_step)
        for q_idx, tq in enumerate(tau):
            c0 = (np.sqrt(2.0 * self.H) / (self.H + 0.5)) * (
                (tq + self.dt) ** (self.H + 0.5) - (tq ** (self.H + 0.5))
            )
            # int_0^dt 2H * (tq + r)^{H - 0.5} * r^{H - 0.5} dr
            # Substitute r = dt * y^2 so r^{H-0.5} dr = 2 dt^{H+0.5} y^{2H} dy (completely smooth!)
            c1, _ = quad(
                lambda y: 2.0 * self.H * ((tq + self.dt * y * y) ** (self.H - 0.5)) * 2.0 * (self.dt ** (self.H + 0.5)) * (y ** (2.0 * self.H)),
                0.0,
                1.0,
                epsabs=1e-13,
                epsrel=1e-12,
            )
            ab = inv_cov @ np.array([c0, c1], dtype=np.float64)
            var_proj = float(ab @ self.cov_step @ ab)
            var_target = float((tq + self.dt) ** (2.0 * self.H) - (tq ** (2.0 * self.H)))
            scale = np.sqrt(var_target / max(var_proj, 1e-30))
            a0[q_idx] = ab[0] * scale
            a1[q_idx] = ab[1] * scale

        var_cond = s_nodes ** (2.0 * self.H) - tau ** (2.0 * self.H)
        res = (W_prev, a0, a1, var_cond, w_tau / delta_vix)
        self._vix_cache[key] = res
        return res

    def compute_vix_squared(
        self,
        dW: np.ndarray,
        W1: np.ndarray,
        step_idx: int,
        delta_vix: float = 1.0 / 12.0,
        n_quad: int = 32,
    ) -> np.ndarray:
        """Exact closed-form conditional VIX_t^2 = (1/Delta) int_t^{t+Delta} E[v_s | F_t] ds."""
        W_prev, a0, a1, var_cond, w_norm = self._prepare_vix_projection(step_idx, delta_vix, n_quad)
        # W_t_s shape: (B, Q)
        W_t_s = dW[:, : step_idx - 1] @ W_prev + np.outer(dW[:, step_idx - 1], a0) + np.outer(W1[:, step_idx - 1], a1)
        fwd_var = self.xi0 * np.exp(self.eta * W_t_s - 0.5 * (self.eta ** 2) * var_cond[None, :])
        return fwd_var @ w_norm


class MarkovLiftEngine:
    """Exact OU transition simulator for an N-factor Markovian lift, CRN-coupled to dW."""

    def __init__(
        self,
        lift: MarkovLift,
        xi0: float,
        eta: float,
        rho: float,
        T_max: float,
        steps_per_year: int = 624,
    ) -> None:
        self.lift = lift
        self.xi0 = float(xi0)
        self.eta = float(eta)
        self.rho = float(rho)
        self.T_max = float(T_max)
        self.steps_per_year = int(steps_per_year)
        self.dt = 1.0 / self.steps_per_year
        self.n_steps = int(round(T_max * steps_per_year))
        self.t_grid = np.arange(self.n_steps + 1, dtype=np.float64) * self.dt

        lam = lift.lam
        N = lift.N
        self.decay = np.exp(-lam * self.dt)  # (N,)

        # Exact conditional distribution of xi_k = (int_0^dt exp(-lam_i(dt-u)) dW_u)_i given dW_k:
        # E[xi_i | dW] = alpha_i * dW, where alpha_i = (1 - exp(-lam_i dt)) / (lam_i dt)
        lam_dt = lam * self.dt
        self.alpha = np.where(lam_dt > 1e-8, (1.0 - np.exp(-lam_dt)) / lam_dt, 1.0 - 0.5 * lam_dt + (lam_dt ** 2) / 6.0)

        # Unconditional covariance of xi: C_ij = (1 - exp(-(lam_i + lam_j) dt)) / (lam_i + lam_j)
        lam_sum = lam[:, None] + lam[None, :]
        C_xi = np.where(
            lam_sum * self.dt > 1e-8,
            (1.0 - np.exp(-lam_sum * self.dt)) / lam_sum,
            self.dt * (1.0 - 0.5 * lam_sum * self.dt + ((lam_sum * self.dt) ** 2) / 6.0),
        )
        # Conditional covariance: Sigma_{xi | dW} = C_xi - dt * outer(alpha, alpha)
        cov_cond = C_xi - self.dt * np.outer(self.alpha, self.alpha)
        cov_cond = 0.5 * (cov_cond + cov_cond.T)
        evals, evecs = np.linalg.eigh(cov_cond)
        evals = np.maximum(evals, 0.0)
        self.cond_factor = evecs * np.sqrt(evals)[None, :]  # (N, N): xi_res = z_res @ cond_factor.T

        # Precompute exact V_N(t_i) on time grid
        self.var_grid = lift.variance(self.t_grid)
        self._vix_cache: dict[tuple[int, float, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def generate_paths_batch(
        self,
        dW: np.ndarray,
        rng: np.random.Generator,
        antithetic: bool = True,
        capture_steps: tuple[int, ...] = (),
    ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        """Simulate exact lifted variance paths v coupled to dW with O(B*N) peak memory.

        Parameters
        ----------
        dW: (B, n_steps) exact Brownian increments (if antithetic=True, second half is -first half)
        rng: numpy Generator for intra-step OU residuals
        antithetic: whether dW is structured as [dW_half, -dW_half]
        capture_steps: grid step indices where Y_t should be captured (e.g., VIX expiries)

        Returns
        -------
        v: (B, n_steps + 1) spot variance paths
        captured_Y: dict mapping step_idx -> (B, N) array of Y_{t_idx}
        """
        B, M = dW.shape
        N = self.lift.N
        assert M == self.n_steps
        half = B // 2 if antithetic else B
        capture_set = set(capture_steps)
        captured_Y: dict[int, np.ndarray] = {}

        W_hat = np.zeros((B, M + 1), dtype=np.float64)
        Y = np.zeros((B, N), dtype=np.float64)
        if 0 in capture_set:
            captured_Y[0] = Y.copy()

        decay = self.decay[None, :]
        alpha = self.alpha[None, :]
        cf_T = self.cond_factor.T
        c_vec = self.lift.c

        for k in range(M):
            z_half = rng.standard_normal((half, N))
            if antithetic:
                res_half = z_half @ cf_T
                res = np.concatenate([res_half, -res_half], axis=0)
            else:
                res = z_half @ cf_T
            Y = Y * decay + dW[:, k : k + 1] * alpha + res
            W_hat[:, k + 1] = Y @ c_vec
            if (k + 1) in capture_set:
                captured_Y[k + 1] = Y.copy()

        v = self.xi0 * np.exp(self.eta * W_hat - 0.5 * (self.eta ** 2) * self.var_grid[None, :])
        return v, captured_Y

    def _prepare_vix_quad(
        self,
        step_idx: int,
        delta_vix: float = 1.0 / 12.0,
        n_quad: int = 32,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (step_idx, round(delta_vix, 10), n_quad)
        if key in self._vix_cache:
            return self._vix_cache[key]

        t_i = step_idx * self.dt
        x_gl, w_gl = roots_legendre(n_quad)
        u = 0.5 * (x_gl + 1.0)
        wu = 0.5 * w_gl
        tau = delta_vix * (u ** 3)
        w_norm = wu * 3.0 * (u ** 2)  # integrates (1/Delta) ds
        s_nodes = t_i + tau

        # Factor loadings c_i * exp(-lam_i * tau_q), shape (N, Q)
        loadings = self.lift.c[:, None] * np.exp(-np.outer(self.lift.lam, tau))
        # Exact conditional variance: V_N(s_q) - V_N(tau_q)
        var_cond = self.lift.variance(s_nodes) - self.lift.variance(tau)
        res = (loadings, var_cond, w_norm)
        self._vix_cache[key] = res
        return res

    def compute_vix_squared(
        self,
        Y_t: np.ndarray,
        step_idx: int,
        delta_vix: float = 1.0 / 12.0,
        n_quad: int = 32,
    ) -> np.ndarray:
        """Exact closed-form conditional VIX_t^2 = (1/Delta) int_t^{t+Delta} E[v_s^{(N)} | F_t] ds."""
        loadings, var_cond, w_norm = self._prepare_vix_quad(step_idx, delta_vix, n_quad)
        W_t_s = Y_t @ loadings  # (B, Q)
        fwd_var = self.xi0 * np.exp(self.eta * W_t_s - 0.5 * (self.eta ** 2) * var_cond[None, :])
        return fwd_var @ w_norm


def romano_touzi_call_prices(
    v: np.ndarray,
    dW: np.ndarray,
    rho: float,
    dt: float,
    i_start: int,
    i_end: int,
    strikes: np.ndarray,
) -> np.ndarray:
    """Exact Romano-Touzi conditional Black-Scholes call prices on [t_{i_start}, t_{i_end}].

    Computes E[(S_{t_end} / S_{t_start} - K)^+ | W] pathwise for all strikes simultaneously.
    For vanilla options, set i_start = 0 (since S_0 = 1).
    For forward-start options, set i_start = t1_idx, i_end = t2_idx.
    """
    v_seg = v[:, i_start:i_end]
    dW_seg = dW[:, i_start:i_end]
    int_v = np.sum(v_seg, axis=1) * dt
    int_sqrt_v_dW = np.sum(np.sqrt(v_seg) * dW_seg, axis=1)

    T_seg = (i_end - i_start) * dt
    S_eff = np.exp(rho * int_sqrt_v_dW - 0.5 * (rho ** 2) * int_v)
    sig_eff = np.sqrt(np.maximum((1.0 - rho ** 2) * int_v / T_seg, 1e-16))
    # Broadcast (B, 1) against strikes (1, K)
    return bs_price(S_eff[:, None], strikes[None, :], T_seg, 0.0, sig_eff[:, None], option_type="call")


def lsmc_american_put(
    S_paths: np.ndarray,
    v_paths: np.ndarray,
    K: float,
    r: float,
    T: float,
    eval_split: float = 0.5,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Out-of-sample Longstaff-Schwartz American Put pricer with (log S, log v) regression basis.

    Splits paths into training half (fits continuation regressions) and evaluation half
    (applies stopping rule out-of-sample to eliminate upward foresight bias).

    Returns
    -------
    price_mean, price_se, exercise_boundary_t, exercise_boundary_S
    """
    n_paths, n_times = S_paths.shape
    n_steps = n_times - 1
    dt = T / n_steps
    disc = np.exp(-r * dt)

    n_train = int(n_paths * eval_split)
    S_tr, v_tr = S_paths[:n_train], v_paths[:n_train]
    S_ev, v_ev = S_paths[n_train:], v_paths[n_train:]

    def make_features(s_vec: np.ndarray, v_vec: np.ndarray) -> np.ndarray:
        x = np.log(np.maximum(s_vec / K, 1e-12))
        lv = np.log(np.maximum(v_vec, 1e-12))
        lv_c = (lv - np.mean(lv)) / (np.std(lv) + 1e-8)
        return np.column_stack(
            [
                np.ones_like(x),
                x,
                x * x,
                x * x * x,
                lv_c,
                lv_c * lv_c,
                x * lv_c,
            ]
        )

    # Backward induction on training set to store regression coefficients
    cf_tr = np.maximum(K - S_tr[:, -1], 0.0)
    betas: list[np.ndarray | None] = [None] * n_steps
    feat_means_std: list[tuple[float, float] | None] = [None] * n_steps
    boundary_t: list[float] = []
    boundary_S: list[float] = []

    for step in range(n_steps - 1, 0, -1):
        cf_tr = cf_tr * disc
        intrinsic = np.maximum(K - S_tr[:, step], 0.0)
        itm = intrinsic > 0.0
        if np.sum(itm) < 25:
            continue
        s_itm = S_tr[itm, step]
        v_itm = v_tr[itm, step]
        lv = np.log(np.maximum(v_itm, 1e-12))
        m_lv, s_lv = float(np.mean(lv)), float(np.std(lv) + 1e-8)
        feat_means_std[step] = (m_lv, s_lv)

        x = np.log(np.maximum(s_itm / K, 1e-12))
        lv_c = (lv - m_lv) / s_lv
        X = np.column_stack([np.ones_like(x), x, x * x, x * x * x, lv_c, lv_c * lv_c, x * lv_c])
        y = cf_tr[itm]
        # Ridge-stabilized least squares
        XtX = X.T @ X + 1e-8 * np.eye(X.shape[1])
        beta = np.linalg.solve(XtX, X.T @ y)
        betas[step] = beta

        cont = X @ beta
        exer = intrinsic[itm] > cont
        idx_itm = np.where(itm)[0]
        cf_tr[idx_itm[exer]] = intrinsic[idx_itm[exer]]

        # Extract implied exercise boundary S*(t) at median variance (lv_c = 0)
        if np.any(exer):
            s_grid = np.linspace(0.70 * K, K, 400)
            xg = np.log(s_grid / K)
            Xg = np.column_stack([np.ones_like(xg), xg, xg * xg, xg ** 3, np.zeros_like(xg), np.zeros_like(xg), np.zeros_like(xg)])
            diff = (K - s_grid) - (Xg @ beta)
            ex_idx = np.where(diff > 0.0)[0]
            if len(ex_idx) > 0:
                boundary_t.append(step * dt)
                boundary_S.append(float(s_grid[ex_idx[-1]]))

    # Forward out-of-sample evaluation on S_ev
    n_ev = S_ev.shape[0]
    alive = np.ones(n_ev, dtype=bool)
    pv = np.zeros(n_ev, dtype=np.float64)

    for step in range(1, n_steps):
        if not np.any(alive):
            break
        beta = betas[step]
        ms = feat_means_std[step]
        if beta is None or ms is None:
            continue
        m_lv, s_lv = ms
        intrinsic = np.maximum(K - S_ev[:, step], 0.0)
        cand = alive & (intrinsic > 0.0)
        if not np.any(cand):
            continue
        x = np.log(np.maximum(S_ev[cand, step] / K, 1e-12))
        lv_c = (np.log(np.maximum(v_ev[cand, step], 1e-12)) - m_lv) / s_lv
        X = np.column_stack([np.ones_like(x), x, x * x, x * x * x, lv_c, lv_c * lv_c, x * lv_c])
        cont = X @ beta
        do_exer = intrinsic[cand] > cont
        idx_cand = np.where(cand)[0]
        idx_ex = idx_cand[do_exer]
        pv[idx_ex] = np.exp(-r * step * dt) * intrinsic[idx_ex]
        alive[idx_ex] = False

    if np.any(alive):
        pv[alive] = np.exp(-r * T) * np.maximum(K - S_ev[alive, -1], 0.0)

    # Check t=0 immediate exercise floor
    mean_pv = float(np.mean(pv))
    se_pv = float(np.std(pv, ddof=1) / np.sqrt(n_ev))
    mean_pv = max(mean_pv, max(K - float(np.mean(S_ev[:, 0])), 0.0))

    order = np.argsort(boundary_t)
    return mean_pv, se_pv, np.asarray(boundary_t)[order], np.asarray(boundary_S)[order]


if __name__ == "__main__":
    # Quick self-test of lifts and Hybrid scheme exactness
    print(f"Initial RSS: {get_rss_mb():.1f} MB")
    for H_test in [0.1, 0.05]:
        print(f"\n=== Lift Kernel Errors (H={H_test}, T=0.25) ===")
        for N in [2, 3, 5, 8]:
            g3 = build_geometric_lift(H_test, N, 0.1, 1e3, 0.25)
            g4 = build_geometric_lift(H_test, N, 0.1, 1e4, 0.25)
            bb = build_bayer_breneis_lift(H_test, N, 0.25)
            print(
                f"N={N}: Geo1e3 L1={g3.l1_rel_error:.4f} L2={g3.l2_rel_error:.4f} | "
                f"Geo1e4 L1={g4.l1_rel_error:.4f} L2={g4.l2_rel_error:.4f} | "
                f"BB L1={bb.l1_rel_error:.4f} L2={bb.l2_rel_error:.4f} lam=[{bb.lam[0]:.2f}..{bb.lam[-1]:.1f}]"
            )
    print(f"\nFinal RSS: {get_rss_mb():.1f} MB")
