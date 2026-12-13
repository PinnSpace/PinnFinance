#!/usr/bin/env python
"""Part 1 -- exact verification of the non-nested Ito / Fenchel / switching-band certificates
for the 1D semilinear XVA pricing PDE

    d_t u + L u - r u + f(u) = 0,   u(T, x) = g(x),   f(u) = -s_+ u^+ + s_- u^-,

against a high-resolution Crank-Nicolson (Rannacher start, Howard policy iteration) FD solver.

Every certificate is evaluated TWICE:
  * deterministically, by solving the corresponding *linear* Feynman-Kac PDEs on the FD grid
    (used for the epsilon-sweep / superconvergence slopes, which are below MC resolution), and
  * by streaming Monte Carlo over exact GBM paths (Welford, batches of 20k), with 95% CIs.

Usage (each invocation stays < 3 min CPU):
    python verify_1d_fd.py --part conv
    python verify_1d_fd.py --part fd --cases 0,1      (then 2,3 and 4,5)
    python verify_1d_fd.py --part mc --cases 0,1,2    (then 3,4,5)
    python verify_1d_fd.py --part plot
"""
import os, sys
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import configure_cpu, get_rss_mb, WelfordAccumulator, setup_style
configure_cpu(threads=2, enable_x64=True)

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

S0, RATE, SIG = 100.0, 0.02, 0.25
X0 = np.log(S0)
EPS_LIST = [0.20, 0.10, 0.05, 0.02, 0.01, 0.005]
EPS_MC = [0.20, 0.05, 0.01]


# ----------------------------------------------------------------------------- Black-Scholes
def bs_call(S, K, tau):
    S = np.asarray(S, float)
    tau = np.asarray(tau, float) * np.ones_like(S)
    ts = np.maximum(tau, 1e-14)
    vs = SIG * np.sqrt(ts)
    d1 = (np.log(S / K) + (RATE + 0.5 * SIG**2) * ts) / vs
    c = S * ndtr(d1) - K * np.exp(-RATE * ts) * ndtr(d1 - vs)
    return np.where(tau <= 1e-14, np.maximum(S - K, 0.0), c)


def bs_put(S, K, tau):
    return bs_call(S, K, tau) - np.asarray(S, float) + K * np.exp(-RATE * np.asarray(tau, float))


class Forward:
    """g(S) = S - K  (sign-changing, linear)."""

    def __init__(self, K):
        self.K = K
        self.name = f"forward(K={K:.2f})"

    def g(self, S):
        return S - self.K

    def p_pos(self, S, tau):  # e^{-r tau} E[g^+]
        return bs_call(S, self.K, tau)

    def p_neg(self, S, tau):  # e^{-r tau} E[g^-]
        return bs_put(S, self.K, tau)


class Collar:
    """g(S) = (S - K1)^+ - ratio * (K2 - S)^+, K2 < K1 (sign-changing, kinked)."""

    def __init__(self, K1=110.0, K2=90.0, ratio=1.5):
        self.K1, self.K2, self.ratio = K1, K2, ratio
        self.name = f"collar({K1:.0f}/{K2:.0f}x{ratio})"

    def g(self, S):
        return np.maximum(S - self.K1, 0.0) - self.ratio * np.maximum(self.K2 - S, 0.0)

    def p_pos(self, S, tau):
        return bs_call(S, self.K1, tau)

    def p_neg(self, S, tau):
        return self.ratio * bs_put(S, self.K2, tau)


class Case:
    """XVA generator f(u) = -s_+ u^+ + s_- u^-; derivative f_u in {-s_+, -s_-}.

    concave  (s_+ >= s_-):  f(u) = min_{a in [s_-, s_+]} (-a u)  -> Fenchel policy gives an UPPER bound
    convex   (s_+ <  s_-):  f(u) = max_{a in [s_+, s_-]} (-a u)  -> Fenchel policy gives a LOWER bound
    """

    def __init__(self, name, payoff, T, s_plus, s_minus):
        self.name, self.payoff, self.T = name, payoff, T
        self.sp, self.sm = s_plus, s_minus
        self.amin, self.amax = min(s_plus, s_minus), max(s_plus, s_minus)
        self.concave = s_plus >= s_minus
        self.Lambda = self.amax * T

    def f(self, u):
        return -self.sp * np.maximum(u, 0.0) + self.sm * np.maximum(-u, 0.0)

    def alpha_of(self, u):  # exact slope of f on the branch containing u ("Fenchel policy")
        return np.where(u > 0.0, self.sp, self.sm)

    def lin(self, S, tau):
        return self.payoff.p_pos(S, tau) - self.payoff.p_neg(S, tau)

    def coarse_bounds(self, S, tau):
        """Clean analytic bounds u_lo <= u* <= u_hi (no candidate needed).

        zero-anchor Ito sandwich (u_theta = 0, R = f(0) = 0, Delta = g):
            Lz = e^{-amax tau} P+ - e^{-amin tau} P-,   Uz = e^{-amin tau} P+ - e^{-amax tau} P-
        constant admissible policies c in {s_-, s_+}: V^c = e^{-c tau} m are upper (concave) /
        lower (convex) bounds by the Fenchel/minimax representation.
        """
        pp, pn = self.payoff.p_pos(S, tau), self.payoff.p_neg(S, tau)
        m = pp - pn
        ea, eb = np.exp(-self.amax * tau), np.exp(-self.amin * tau)
        Lz, Uz = ea * pp - eb * pn, eb * pp - ea * pn
        V1, V2 = np.exp(-self.sp * tau) * m, np.exp(-self.sm * tau) * m
        if self.concave:
            return Lz, np.minimum(Uz, np.minimum(V1, V2))
        return np.maximum(Lz, np.maximum(V1, V2)), Uz

    def band_alphas(self, u_theta, pos_cert, neg_cert):
        """Switching-band tightening of the linearisation coefficient a = -(f(u*)-f(u_th))/(u*-u_th):
        exact slope s_+ where both u*>0 (certified) and u_th>=0; s_- where both <=0; else [amin, amax]."""
        bmin = np.full_like(u_theta, self.amin)
        bmax = np.full_like(u_theta, self.amax)
        sp_mask = pos_cert & (u_theta >= 0.0)
        sm_mask = neg_cert & (u_theta <= 0.0)
        bmin = np.where(sp_mask, self.sp, np.where(sm_mask, self.sm, bmin))
        bmax = np.where(sp_mask, self.sp, np.where(sm_mask, self.sm, bmax))
        return bmin, bmax


def make_cases():
    return [
        Case("fwd_uni", Forward(S0 * np.exp(RATE * 2.0)), 2.0, 0.10, 0.0),
        Case("collar_uni", Collar(), 2.0, 0.10, 0.0),
        Case("fwd_bilat_concave", Forward(S0 * np.exp(RATE * 2.0)), 2.0, 0.12, 0.03),
        Case("collar_bilat_concave", Collar(), 2.0, 0.12, 0.03),
        Case("collar_bilat_convex", Collar(), 2.0, 0.03, 0.12),
        Case("fwd_uni_stress", Forward(S0 * np.exp(RATE * 5.0)), 5.0, 0.30, 0.0),
    ]


# ----------------------------------------------------------------------------- perturbation phi
def phi_parts(t, x, T):
    """phi(t,x) = S0 h(t) psi(x - x0): smooth, sign-changing, Gaussian-enveloped (decays at the FD
    boundary). Returns phi and (d_t + L - r) phi analytically."""
    w = 1.5 * SIG * np.sqrt(T)
    kk, pp = 2.0, 0.3
    y = x - X0
    A = 0.4 + np.cos(kk * y + pp)
    A1 = -kk * np.sin(kk * y + pp)
    A2 = -kk**2 * np.cos(kk * y + pp)
    E = np.exp(-y**2 / (2 * w**2))
    E1 = -(y / w**2) * E
    E2 = (y**2 / w**4 - 1.0 / w**2) * E
    psi, psi1, psi2 = A * E, A1 * E + A * E1, A2 * E + 2 * A1 * E1 + A * E2
    h, h1 = 0.5 + 0.5 * t / T, 0.5 / T
    a, b = 0.5 * SIG**2, RATE - 0.5 * SIG**2
    phi = S0 * h * psi
    Lphi = S0 * (h1 * psi + h * (b * psi1 + a * psi2 - RATE * psi))
    return phi, Lphi


# ----------------------------------------------------------------------------- FD solver
class FD:
    def __init__(self, T, J, Nt, nsd=8.0, n_rannacher=4):
        self.T, self.J, self.Nt = T, J, Nt
        half = nsd * SIG * np.sqrt(T)
        self.h = 2 * half / J
        self.x = X0 + (np.arange(J + 1) - J // 2) * self.h
        self.S = np.exp(self.x)
        self.i0 = J // 2
        self.k = T / Nt
        self.t = np.linspace(0.0, T, Nt + 1)
        a, b, h = 0.5 * SIG**2, RATE - 0.5 * SIG**2, self.h
        self.lo, self.di, self.up = a / h**2 - b / (2 * h), -2 * a / h**2 - RATE, a / h**2 + b / (2 * h)
        self.n_ran = n_rannacher

    def theta(self, n):  # step from level n+1 to level n
        return 1.0 if n >= self.Nt - self.n_ran else 0.5

    def applyA(self, w):
        out = np.zeros_like(w)
        out[1:-1] = self.lo * w[:-2] + self.di * w[1:-1] + self.up * w[2:]
        return out

    def step(self, w_next, a_n, a_next, src_n, src_next, bc, n):
        """One theta-step for  d_t w + A w - a w + src = 0  (columns of w are independent RHS)."""
        th, k, J = self.theta(n), self.k, self.J
        if w_next.ndim == 1:
            rhs = w_next + (1 - th) * k * (self.applyA(w_next) - a_next * w_next) + k * (th * src_n + (1 - th) * src_next)
        else:
            Aw = np.zeros_like(w_next)
            Aw[1:-1] = self.lo * w_next[:-2] + self.di * w_next[1:-1] + self.up * w_next[2:]
            rhs = w_next + (1 - th) * k * (Aw - a_next[:, None] * w_next) + k * (th * src_n + (1 - th) * src_next)
        ab = np.zeros((3, J + 1))
        ab[1, :] = 1.0 + th * k * (-self.di + a_n)
        ab[0, 2:] = -th * k * self.up
        ab[2, :-2] = -th * k * self.lo
        ab[1, 0] = ab[1, J] = 1.0
        ab[0, 1] = 0.0
        ab[2, J - 1] = 0.0
        rhs[0], rhs[J] = bc[0], bc[1]
        return solve_banded((1, 1), ab, rhs)

    def bc_value(self, case, tau):
        S = self.S[[0, -1]]
        m = case.lin(S, tau)
        return np.where(m > 0, np.exp(-case.sp * tau) * m, np.exp(-case.sm * tau) * m)

    def solve_nonlinear(self, case, store=True):
        """Exact nonlinear CN: w - th k (A w + f(w)) = rhs, solved by Howard policy iteration."""
        J, Nt = self.J, self.Nt
        U = np.empty((Nt + 1, J + 1)) if store else None
        u = case.payoff.g(self.S).astype(float)
        if store:
            U[Nt] = u
        n_iter_max = 0
        for n in range(Nt - 1, -1, -1):
            tau = self.T - self.t[n]
            bc = self.bc_value(case, tau)
            a_next = case.alpha_of(u)
            a_cur = a_next.copy()
            for it in range(50):
                w = self.step(u, a_cur, a_next, 0.0, 0.0, bc, n)
                a_new = case.alpha_of(w)
                if np.array_equal(a_new, a_cur):
                    break
                a_cur = a_new
            n_iter_max = max(n_iter_max, it + 1)
            u = w
            if store:
                U[n] = u
        self.policy_iter_max = n_iter_max
        return U if store else u

    def solve_linear_policy(self, case, alpha_fn):
        """V^alpha: d_t V + L V - (r + alpha) V = 0, V(T) = g  (alpha_fn(n) -> grid array)."""
        u = case.payoff.g(self.S).astype(float)
        a_next = alpha_fn(self.Nt)
        for n in range(self.Nt - 1, -1, -1):
            a_n = alpha_fn(n)
            u = self.step(u, a_n, a_next, 0.0, 0.0, self.bc_value(case, self.T - self.t[n]), n)
            a_next = a_n
        return u


def certificates_fd(fd, case, U, eps, mc_levels=None):
    """Evaluate all certificates deterministically by joint backward linear FD solves.

    Linear PDE groups (all with zero Dirichlet data because phi, R, Delta decay at the boundary):
        L     = u_th + w[amax; R+, D+] - w[amin; R-, D-]
        U     = u_th + w[amin; R+, D+] - w[amax; R-, D-]
        Lband = u_th + w[bmax; R+, D+] - w[bmin; R-, D-]       (coarse analytic band)
        Uband = u_th + w[bmin; R+, D+] - w[bmax; R-, D-]
        Lb2/Ub2: same with the *self-consistent* band certified by the pointwise L(t,x), U(t,x)
        F_res = u_th + w[a_theta; R, D]                         (Fenchel, residual form)
        F_dir = V^{a_theta}                                     (Fenchel, direct form)
    """
    J, Nt, x, S = fd.J, fd.Nt, fd.x, fd.S
    T = case.T

    def level(n):
        t = fd.t[n]
        phi, Lphi = phi_parts(t, x, T)
        us = U[n]
        uth = us + eps * phi
        R = eps * Lphi + case.f(uth) - case.f(us)
        lo, hi = case.coarse_bounds(S, T - t)
        return uth, R, lo, hi

    zero_bc = (0.0, 0.0)
    ones = np.ones(J + 1)
    amin_v, amax_v = case.amin * ones, case.amax * ones
    # terminal values
    uthT, RT, loT, hiT = level(Nt)
    DT = case.payoff.g(S) - uthT
    Dp, Dm = np.maximum(DT, 0), np.maximum(-DT, 0)
    Rp, Rm = np.maximum(RT, 0), np.maximum(-RT, 0)
    # state blocks: (alpha_next, src_next, W)
    W_max = np.stack([Dp, Dm], 1)      # amax: [R+ (L), R- (U)]
    W_min = np.stack([Dm, Dp], 1)      # amin: [R- (L), R+ (U)]
    bmin, bmax = case.band_alphas(uthT, loT > 0, hiT < 0)
    W_bmax = np.stack([Dp, Dm], 1)
    W_bmin = np.stack([Dm, Dp], 1)
    b2min, b2max = bmin, bmax  # at T, u* = g is known exactly; coarse already exact there
    W_b2max = np.stack([Dp, Dm], 1)
    W_b2min = np.stack([Dm, Dp], 1)
    aF = case.alpha_of(uthT)
    W_F = DT.copy()
    V_F = case.payoff.g(S).astype(float)
    src_prev = dict(max=np.stack([Rp, Rm], 1), min=np.stack([Rm, Rp], 1),
                    bmax=np.stack([Rp, Rm], 1), bmin=np.stack([Rm, Rp], 1),
                    b2max=np.stack([Rp, Rm], 1), b2min=np.stack([Rm, Rp], 1), F=RT)
    a_prev = dict(bmin=bmin, bmax=bmax, b2min=b2min, b2max=b2max, F=aF)
    store = {}
    band_frac = []
    band2_frac = []

    for n in range(Nt - 1, -1, -1):
        uth, R, lo, hi = level(n)
        Rp, Rm = np.maximum(R, 0), np.maximum(-R, 0)
        s_max, s_min = np.stack([Rp, Rm], 1), np.stack([Rm, Rp], 1)
        W_max = fd.step(W_max, amax_v, amax_v, s_max, src_prev["max"], zero_bc, n)
        W_min = fd.step(W_min, amin_v, amin_v, s_min, src_prev["min"], zero_bc, n)
        Lpt = uth + W_max[:, 0] - W_min[:, 0]
        Upt = uth + W_min[:, 1] - W_max[:, 1]
        bmin, bmax = case.band_alphas(uth, lo > 0, hi < 0)
        W_bmax = fd.step(W_bmax, bmax, a_prev["bmax"], s_max, src_prev["bmax"], zero_bc, n)
        W_bmin = fd.step(W_bmin, bmin, a_prev["bmin"], s_min, src_prev["bmin"], zero_bc, n)
        Lb_pt = uth + W_bmax[:, 0] - W_bmin[:, 0]
        Ub_pt = uth + W_bmin[:, 1] - W_bmax[:, 1]
        # self-consistent band: certified sign from the pointwise certificates (coarse OR band OR raw)
        pos2 = (lo > 0) | (Lpt > 0) | (Lb_pt > 0)
        neg2 = (hi < 0) | (Upt < 0) | (Ub_pt < 0)
        b2min, b2max = case.band_alphas(uth, pos2, neg2)
        W_b2max = fd.step(W_b2max, b2max, a_prev["b2max"], s_max, src_prev["b2max"], zero_bc, n)
        W_b2min = fd.step(W_b2min, b2min, a_prev["b2min"], s_min, src_prev["b2min"], zero_bc, n)
        aF = case.alpha_of(uth)
        W_F = fd.step(W_F, aF, a_prev["F"], R, src_prev["F"], zero_bc, n)
        V_F = fd.step(V_F, aF, a_prev["F"], 0.0, 0.0, fd.bc_value(case, T - fd.t[n]), n)
        src_prev = dict(max=s_max, min=s_min, bmax=s_max, bmin=s_min, b2max=s_max, b2min=s_min, F=R)
        a_prev = dict(bmin=bmin, bmax=bmax, b2min=b2min, b2max=b2max, F=aF)
        if n % 10 == 0:
            # occupation of the uncertain band, weighted by the (linear) density is done in MC;
            # here record the band width in log-space as a diagnostic
            band_frac.append(float(np.mean(bmin != bmax)))
            band2_frac.append(float(np.mean(b2min != b2max)))
        if mc_levels is not None and n in mc_levels:
            # Lband >= L and Uband <= U pointwise, so these two arrays carry all sign information
            store[n] = dict(Lb=Lb_pt.astype(np.float32), Ub=Ub_pt.astype(np.float32))
    i0 = fd.i0
    uth0 = uth[i0]
    res = dict(
        u_theta0=float(uth0),
        L=float(uth0 + W_max[i0, 0] - W_min[i0, 0]),
        U=float(uth0 + W_min[i0, 1] - W_max[i0, 1]),
        Lband=float(uth0 + W_bmax[i0, 0] - W_bmin[i0, 0]),
        Uband=float(uth0 + W_bmin[i0, 1] - W_bmax[i0, 1]),
        Lband2=float(uth0 + W_b2max[i0, 0] - W_b2min[i0, 0]),
        Uband2=float(uth0 + W_b2min[i0, 1] - W_b2max[i0, 1]),
        F_res=float(uth0 + W_F[i0]),
        F_dir=float(V_F[i0]),
    )
    return res, store


# ----------------------------------------------------------------------------- Monte Carlo
class Interp:
    def __init__(self, x):
        self.x, self.h, self.x_first = x, x[1] - x[0], x[0]

    def weights(self, xq):
        pos = (xq - self.x_first) / self.h
        idx = np.clip(np.floor(pos).astype(np.int64), 0, len(self.x) - 2)
        w = np.clip(pos - idx, 0.0, 1.0)
        return idx, w

    @staticmethod
    def ev(arr, idx, w):
        return arr[idx] * (1 - w) + arr[idx + 1] * w


def mc_certificates(fd, case, U, eps, store, n_mc, n_paths, rng, batch=20_000):
    """Streaming MC of every certificate on exact GBM paths (trapezoid in time)."""
    Nt, T = fd.Nt, case.T
    assert Nt % n_mc == 0
    stride = Nt // n_mc
    dt = T / n_mc
    ip = Interp(fd.x)
    keys = ["L", "Lband", "Lband2", "F_res", "F_dir", "Uband2", "Uband", "U", "F_minus_dir"]
    acc = {k: WelfordAccumulator() for k in keys}
    viol = 0
    band_occ = WelfordAccumulator()
    band2_occ = WelfordAccumulator()
    drift, vol = (RATE - 0.5 * SIG**2) * dt, SIG * np.sqrt(dt)
    done = 0
    while done < n_paths:
        nb = min(batch, n_paths - done)
        done += nb
        xs = np.full(nb, X0)
        names = ["max", "min", "bmax", "bmin", "b2max", "b2min", "F"]
        logD = {k: np.zeros(nb) for k in names}
        rate_prev = None
        I = {k: np.zeros(nb) for k in ["L", "U", "Lb", "Ub", "Lb2", "Ub2", "F"]}
        integ_prev = None
        occ1 = np.zeros(nb)
        occ2 = np.zeros(nb)
        for j in range(n_mc + 1):
            if j > 0:
                xs = xs + drift + vol * rng.standard_normal(nb)
            n = j * stride
            t = fd.t[n]
            idx, w = ip.weights(xs)
            us = Interp.ev(U[n], idx, w)
            phi, Lphi = phi_parts(t, xs, T)
            uth = us + eps * phi
            R = eps * Lphi + case.f(uth) - case.f(us)
            S = np.exp(xs)
            lo, hi = case.coarse_bounds(S, T - t)
            bmin, bmax = case.band_alphas(uth, lo > 0, hi < 0)
            if n == Nt:
                Lbp = Ubp = case.payoff.g(S)
            else:
                st = store[n]
                Lbp, Ubp = Interp.ev(st["Lb"], idx, w), Interp.ev(st["Ub"], idx, w)
            pos2 = (lo > 0) | (Lbp > 0)
            neg2 = (hi < 0) | (Ubp < 0)
            b2min, b2max = case.band_alphas(uth, pos2, neg2)
            aF = case.alpha_of(uth)
            rates = dict(max=case.amax + 0 * xs, min=case.amin + 0 * xs, bmax=bmax, bmin=bmin,
                         b2max=b2max, b2min=b2min, F=aF)
            if rate_prev is not None:
                for k in names:
                    logD[k] -= 0.5 * dt * (rates[k] + rate_prev[k]) + RATE * dt
            rate_prev = rates
            D = {k: np.exp(logD[k]) for k in names}
            Rp, Rm = np.maximum(R, 0), np.maximum(-R, 0)
            integ = dict(
                L=D["max"] * Rp - D["min"] * Rm, U=D["min"] * Rp - D["max"] * Rm,
                Lb=D["bmax"] * Rp - D["bmin"] * Rm, Ub=D["bmin"] * Rp - D["bmax"] * Rm,
                Lb2=D["b2max"] * Rp - D["b2min"] * Rm, Ub2=D["b2min"] * Rp - D["b2max"] * Rm,
                F=D["F"] * R)
            o1, o2 = (bmin != bmax).astype(float), (b2min != b2max).astype(float)
            if integ_prev is not None:
                for k in I:
                    I[k] += 0.5 * dt * (integ[k] + integ_prev[k])
                occ1 += 0.5 * dt * (o1 + o1_prev)
                occ2 += 0.5 * dt * (o2 + o2_prev)
            else:
                u0 = uth[0]
            integ_prev, o1_prev, o2_prev = integ, o1, o2
        g = case.payoff.g(S)
        Dl = g - uth
        Dp, Dm = np.maximum(Dl, 0), np.maximum(-Dl, 0)
        est = dict(
            L=u0 + D["max"] * Dp - D["min"] * Dm + I["L"],
            U=u0 + D["min"] * Dp - D["max"] * Dm + I["U"],
            Lband=u0 + D["bmax"] * Dp - D["bmin"] * Dm + I["Lb"],
            Uband=u0 + D["bmin"] * Dp - D["bmax"] * Dm + I["Ub"],
            Lband2=u0 + D["b2max"] * Dp - D["b2min"] * Dm + I["Lb2"],
            Uband2=u0 + D["b2min"] * Dp - D["b2max"] * Dm + I["Ub2"],
            F_res=u0 + D["F"] * Dl + I["F"],
            F_dir=D["F"] * g,
        )
        est["F_minus_dir"] = est["F_res"] - est["F_dir"]
        tol = 1e-9 * (1 + np.abs(est["U"]))
        if case.concave:
            chain = [est["L"], est["Lband"], est["Lband2"], est["F_res"], est["Uband2"], est["Uband"], est["U"]]
        else:
            chain = [est["L"], est["Lband"], est["Lband2"], est["F_res"], est["Uband2"], est["Uband"], est["U"]]
        for a, b in zip(chain[:-1], chain[1:]):
            viol += int(np.sum(a > b + tol))
        for k in keys:
            acc[k].update(est[k])
        band_occ.update(occ1 / T)
        band2_occ.update(occ2 / T)
    out = {k: acc[k].summary() for k in keys}
    out["pathwise_order_violations"] = viol
    out["band_occupation_frac"] = band_occ.summary()["mean"]
    out["band2_occupation_frac"] = band2_occ.summary()["mean"]
    out["var_ratio_direct_over_residual"] = float(acc["F_dir"].variance / max(acc["F_res"].variance, 1e-300))
    return out


# ----------------------------------------------------------------------------- driver parts
def grid_params(T, J=4800):
    return dict(J=J, Nt=int(round(500 * T)))


def run_conv():
    t0 = time.perf_counter()
    cases = make_cases()
    conv = {}
    for case in [cases[1], cases[3], cases[5]]:
        rows = []
        for J, Nt_per_T in [(600, 62.5), (1200, 125), (2400, 250), (4800, 500), (9600, 1000)]:
            fd = FD(case.T, J, int(round(Nt_per_T * case.T)))
            u = fd.solve_nonlinear(case, store=False)
            rows.append(dict(J=J, Nt=fd.Nt, h=fd.h, k=fd.k, u0=float(u[fd.i0]), pi_max=fd.policy_iter_max))
        ref = rows[-1]["u0"]
        for r_ in rows:
            r_["err_vs_finest"] = abs(r_["u0"] - ref)
        diffs = [abs(rows[i + 1]["u0"] - rows[i]["u0"]) for i in range(len(rows) - 1)]
        orders = [float(np.log2(diffs[i] / diffs[i + 1])) if diffs[i + 1] > 0 else None for i in range(len(diffs) - 1)]
        trow = []
        for Nt_per_T in [125, 250, 500, 1000]:
            fd = FD(case.T, 2400, int(round(Nt_per_T * case.T)))
            u = fd.solve_nonlinear(case, store=False)
            trow.append(dict(Nt=fd.Nt, u0=float(u[fd.i0])))
        conv[case.name] = dict(rows=rows, successive_diff=diffs, observed_order=orders, time_refinement=trow)
        print(f"[conv] {case.name}: u0 finest={ref:.8f} diffs={['%.2e' % d for d in diffs]} orders={orders}", flush=True)
    with open(CACHE / "part1_conv.json", "w") as fh:
        json.dump(dict(convergence=conv, runtime_s=time.perf_counter() - t0), fh, indent=1)
    print(f"[conv] done {time.perf_counter() - t0:.1f}s rss={get_rss_mb():.0f}MB", flush=True)


def run_fd(case_ids):
    t0 = time.perf_counter()
    cases = make_cases()
    n_mc = 100
    for ci in case_ids:
        case = cases[ci]
        gp = grid_params(case.T)
        fd = FD(case.T, gp["J"], gp["Nt"])
        U = fd.solve_nonlinear(case, store=True)
        ustar = float(U[0, fd.i0])
        lin0 = float(case.lin(S0, case.T))
        lo0, hi0 = case.coarse_bounds(np.array([S0]), case.T)
        cres = dict(T=case.T, s_plus=case.sp, s_minus=case.sm, concave=case.concave, Lambda=case.Lambda,
                    payoff=case.payoff.name, u_star_fd=ustar, linear_price=lin0,
                    coarse_lo=float(lo0[0]), coarse_hi=float(hi0[0]), J=fd.J, Nt=fd.Nt,
                    policy_iter_max=fd.policy_iter_max, eps={})
        cres["frac_grid_pos_t0_within_3sd"] = float(np.mean(U[0][np.abs(fd.x - X0) < 3 * SIG * np.sqrt(case.T)] > 0))
        mc_levels = set(range(0, fd.Nt + 1, fd.Nt // n_mc))
        stores = {}
        for eps in EPS_LIST:
            res, store = certificates_fd(fd, case, U, eps, mc_levels if eps in EPS_MC else None)
            res["gap_F"] = res["F_dir"] - ustar
            res["gap_L"] = ustar - res["L"]
            res["gap_U"] = res["U"] - ustar
            res["gap_Lband"] = ustar - res["Lband"]
            res["gap_Uband"] = res["Uband"] - ustar
            res["gap_Lband2"] = ustar - res["Lband2"]
            res["gap_Uband2"] = res["Uband2"] - ustar
            cres["eps"][str(eps)] = res
            if eps in EPS_MC:
                stores[eps] = store
        eps_arr = np.array(EPS_LIST)
        slopes = {}
        for key in ["gap_F", "gap_L", "gap_U", "gap_Lband", "gap_Uband", "gap_Lband2", "gap_Uband2"]:
            vals = np.array([abs(cres["eps"][str(e)][key]) for e in EPS_LIST])
            ok = vals > 1e-13
            slopes[key] = float(np.polyfit(np.log(eps_arr[ok]), np.log(vals[ok]), 1)[0]) if ok.sum() >= 3 else None
        cres["slopes"] = slopes
        cres["runtime_s"] = time.perf_counter() - t0
        print(f"[fd] {case.name}: u*={ustar:.6f} lin={lin0:.4f} slopes={ {k: (round(v, 3) if v else v) for k, v in slopes.items()} } "
              f"t={time.perf_counter() - t0:.1f}s rss={get_rss_mb():.0f}MB", flush=True)
        np.save(CACHE / f"U_{case.name}.npy", U[:: fd.Nt // n_mc].copy())
        with open(CACHE / f"stores_{case.name}.pkl", "wb") as fh:
            pickle.dump(stores, fh)
        with open(CACHE / f"part1_fd_{case.name}.json", "w") as fh:
            json.dump(cres, fh, indent=1)
        del U, stores


def run_mc(case_ids, n_paths=60_000, n_mc=100):
    t0 = time.perf_counter()
    cases = make_cases()
    for ci in case_ids:
        case = cases[ci]
        rng = np.random.default_rng(20261213 + ci)
        with open(CACHE / f"part1_fd_{case.name}.json") as fh:
            fdc = json.load(fh)
        with open(CACHE / f"stores_{case.name}.pkl", "rb") as fh:
            stores = pickle.load(fh)
        mc_out = {}
        gp = grid_params(case.T)
        fd = FD(case.T, gp["J"], gp["Nt"])
        Usub = np.load(CACHE / f"U_{case.name}.npy")
        stride = fd.Nt // n_mc
        Ufull = {n: Usub[n // stride] for n in range(0, fd.Nt + 1, stride)}
        ustar = fdc["u_star_fd"]
        for eps in EPS_MC:
            st = stores[eps]
            r = mc_certificates(fd, case, Ufull, eps, st, n_mc, n_paths, rng)
            # containment checks with 95% MC confidence bands
            lower_keys = ["L", "Lband", "Lband2"] + ([] if case.concave else ["F_res"])
            upper_keys = ["U", "Uband", "Uband2"] + (["F_res"] if case.concave else [])
            contain = {k: bool(r[k]["ci95_low"] <= ustar) for k in lower_keys}
            contain.update({k: bool(r[k]["ci95_high"] >= ustar) for k in upper_keys})
            r["containment_95"] = contain
            r["all_contained"] = all(contain.values())
            # identity:  F_res == F_dir (paired difference z-score)
            dd = r["F_minus_dir"]
            r["identity_z"] = float(dd["mean"] / dd["se"]) if dd["se"] > 0 else 0.0
            fdv = fdc["eps"][str(eps)]
            r["fd_values"] = {k: fdv[k] for k in ["L", "Lband", "Lband2", "F_dir", "F_res", "Uband2", "Uband", "U"]}
            r["mc_minus_fd_z"] = {k: float((r[k]["mean"] - fdv[k if k != "F_dir" else "F_dir"]) / r[k]["se"])
                                  for k in ["L", "Lband", "F_res", "F_dir", "U"] if r[k]["se"] > 0}
            mc_out[str(eps)] = r
            print(f"[mc] {case.name} eps={eps}: u*={ustar:.5f} L={r['L']['mean']:.5f}+-{r['L']['se']:.1e} "
                  f"Lb={r['Lband']['mean']:.5f} Lb2={r['Lband2']['mean']:.5f} F={r['F_res']['mean']:.5f}+-{r['F_res']['se']:.1e} "
                  f"Fdir={r['F_dir']['mean']:.5f}+-{r['F_dir']['se']:.1e} U={r['U']['mean']:.5f} "
                  f"contained={r['all_contained']} viol={r['pathwise_order_violations']} "
                  f"VR={r['var_ratio_direct_over_residual']:.1f} t={time.perf_counter() - t0:.1f}s", flush=True)
        with open(CACHE / f"part1_mc_{case.name}.json", "w") as fh:
            json.dump(dict(n_paths=n_paths, n_mc=n_mc, eps=mc_out, runtime_s=time.perf_counter() - t0), fh, indent=1)
    print(f"[mc] total {time.perf_counter() - t0:.1f}s rss={get_rss_mb():.0f}MB")


def merge_part1():
    with open(CACHE / "part1_conv.json") as fh:
        conv = json.load(fh)
    fdres = {"params": dict(S0=S0, r=RATE, sigma=SIG, eps=EPS_LIST, eps_mc=EPS_MC),
             "convergence": conv["convergence"], "cases": {}}
    mcres = {"cases": {}}
    for case in make_cases():
        with open(CACHE / f"part1_fd_{case.name}.json") as fh:
            fdres["cases"][case.name] = json.load(fh)
        with open(CACHE / f"part1_mc_{case.name}.json") as fh:
            mm = json.load(fh)
        mcres["cases"][case.name] = mm["eps"]
        mcres["n_paths"], mcres["n_mc"] = mm["n_paths"], mm["n_mc"]
    merged = dict(fd=fdres, mc=mcres)
    with open(CACHE / "part1_merged.json", "w") as fh:
        json.dump(merged, fh, indent=1)
    return fdres, mcres


def run_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shared import OKABE_ITO as C
    setup_style()
    fdres, mcres = merge_part1()
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.6))
    # (a) FD convergence
    ax = axs[0, 0]
    cols = [C["blue"], C["vermillion"], C["bluish_green"]]
    for (name, cv), col in zip(fdres["convergence"].items(), cols):
        rows = cv["rows"][:-1]
        h = np.array([r_["h"] for r_ in rows])
        e = np.array([r_["err_vs_finest"] for r_ in rows])
        ax.loglog(h, e, "o-", color=col, label=f"{name}")
    hh = np.array([fdres["convergence"][name]["rows"][0]["h"] for name in fdres["convergence"]])
    href = np.geomspace(1.5e-3, 2e-2, 10)
    ax.loglog(href, 2e1 * href**2, "k--", lw=1, label=r"$O(h^2)$")
    ax.set_xlabel(r"grid step $h$ (log-space), $\Delta t\propto h$")
    ax.set_ylabel(r"$|u^*_h(0,x_0)-u^*_{\rm finest}|$")
    ax.set_title("(a) CN-Rannacher + Howard FD: grid/time convergence")
    ax.legend(fontsize=8)
    # (b) sandwich forest at eps=0.05 (MC CIs)
    ax = axs[0, 1]
    names = list(mcres["cases"].keys())
    keys = [("L", C["gray"], "Itô $L_\\theta$"), ("Lband", C["sky_blue"], "band $L^{band}$"),
            ("Lband2", C["blue"], "self-band $L^{band2}$"), ("F_res", C["vermillion"], "Fenchel $U^F$ / $L^F$"),
            ("Uband", C["orange"], "band $U^{band}$"), ("U", C["black"], "Itô $U_\\theta$")]
    for i, name in enumerate(names):
        r = mcres["cases"][name]["0.05"]
        us = fdres["cases"][name]["u_star_fd"]
        for j, (k, col, lab) in enumerate(keys):
            y = i + (j - 2.5) * 0.12
            lo_, hi_ = (r[k]["ci95_low"] - us) / S0 * 1e4, (r[k]["ci95_high"] - us) / S0 * 1e4
            m_ = (r[k]["mean"] - us) / S0 * 1e4
            ax.plot([lo_, hi_], [y, y], color=col, lw=3, solid_capstyle="butt")
            ax.plot([m_], [y], "|", color=col, ms=7, label=lab if i == 0 else None)
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlabel(r"bound $-\,u^*_{FD}$  [bps of $S_0$], MC 95% CI ($\epsilon=5\%$)")
    ax.set_title("(b) Sandwich $L\\leq L^{band}\\leq u^*\\leq U^F\\leq U$ (all cases)")
    ax.legend(fontsize=7, loc="lower right")
    # (c) superconvergence
    ax = axs[1, 0]
    eps = np.array(fdres["params"]["eps"])
    show = [("fwd_uni", "-"), ("collar_bilat_concave", "--"), ("collar_bilat_convex", ":")]
    gk = [("gap_F", C["vermillion"], "Fenchel"), ("gap_L", C["gray"], "Itô lower"),
          ("gap_Lband", C["sky_blue"], "band lower"), ("gap_Lband2", C["blue"], "self-band lower")]
    for name, ls in show:
        cr = fdres["cases"][name]
        for key, col, lab in gk:
            v = np.array([abs(cr["eps"][str(e)][key]) for e in eps])
            sl = cr["slopes"][key]
            ax.loglog(eps, np.maximum(v, 1e-12), ls, marker="o", ms=3.5, color=col,
                      label=f"{lab} [{name}] slope={sl:.2f}" if sl is not None else None)
    ax.loglog(eps, 0.5 * eps**2 * 100, "k-", lw=0.8, alpha=0.5)
    ax.text(eps[2], 0.5 * eps[2]**2 * 100 * 0.4, r"$\propto\epsilon^2$", fontsize=9)
    ax.loglog(eps, 30 * eps, "k-", lw=0.8, alpha=0.5)
    ax.text(eps[2], 30 * eps[2] * 1.4, r"$\propto\epsilon$", fontsize=9)
    ax.set_xlabel(r"perturbation size $\epsilon$  ($u_\theta=u^*+\epsilon\,\phi$)")
    ax.set_ylabel(r"certificate gap $|B-u^*|$ (FD-exact)")
    ax.set_title("(c) Fenchel superconvergence $O(\\epsilon^2)$ vs Itô $O(\\epsilon)$")
    ax.legend(fontsize=6, ncol=1, loc="lower right")
    # (d) variance reduction and identity
    ax = axs[1, 1]
    for name, col in zip(names, [C["blue"], C["vermillion"], C["bluish_green"], C["orange"], C["reddish_purple"], C["black"]]):
        e_mc = [float(e) for e in mcres["cases"][name].keys()]
        vr = [mcres["cases"][name][str(e)]["var_ratio_direct_over_residual"] for e in mcres["cases"][name]]
        ax.loglog(e_mc, vr, "o-", color=col, label=name)
    ax.set_xlabel(r"$\epsilon$")
    ax.set_ylabel(r"Var$[D^{\alpha_\theta}g]$ / Var$[D^{\alpha_\theta}\Delta_T+\int D^{\alpha_\theta}R_\theta]$")
    ax.set_title("(d) Fenchel identity = control variate: MC variance reduction")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_1d_verification_superconvergence.png")
    print("saved fig1")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="plot", choices=["conv", "fd", "mc", "plot"])
    ap.add_argument("--cases", default="0,1,2,3,4,5")
    a = ap.parse_args()
    ids = [int(c) for c in a.cases.split(",")]
    if a.part == "conv":
        run_conv()
    elif a.part == "fd":
        run_fd(ids)
    elif a.part == "mc":
        run_mc(ids)
    else:
        run_plot()
