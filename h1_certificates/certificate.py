"""Non-nested Ito / Fenchel / switching-band certificates evaluated by streaming Monte Carlo, and
the honest baselines (linear proxy, shifted Picard 1/2 with nested inner MC, LSMC deg 2/3).

A *candidate* is any object with
    eval(t, S) -> (u, R)     u_theta(t, S) and its exact PDE residual
                             R = d_t u + L u - r u + f(x, u)   at time t for a batch S (n, d)
    name : str
For every candidate the same engine returns, on the same exact GBM paths,
    L, U          raw Ito sandwich (alpha in [alpha_-, alpha_+(x)])
    Lband, Uband  switching-band sandwich (coarse analytic sign certification)
    F             Fenchel upper bound (residual / control-variate form)
    F_dir         Fenchel upper bound, direct policy-payoff form E[D^{a_theta} g]
with Welford 95% CIs. All pathwise orderings L <= Lband <= F <= Uband <= U hold exactly.
"""
from __future__ import annotations

import itertools
import time

import numpy as np

import sys
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import WelfordAccumulator  # noqa: E402

from xva_model import coarse_bounds, band_alphas  # noqa: E402

Z95 = 1.959963984540054


def certify(cand, mkt, xva, pay, n_paths, n_steps, rng, batch=20_000, x0=None, with_band=True):
    t_start = time.perf_counter()
    T = mkt.T
    dt = T / n_steps
    x0 = mkt.S0 if x0 is None else np.asarray(x0, float)
    keys = ["L", "U", "Lband", "Uband", "F", "F_dir"]
    acc = {k: WelfordAccumulator() for k in keys}
    acc_lambda = WelfordAccumulator()
    acc_occ = WelfordAccumulator()
    acc_absR = WelfordAccumulator()
    viol = 0
    done = 0
    r = mkt.r
    am = xva.am
    while done < n_paths:
        nb = min(batch, n_paths - done)
        done += nb
        S = np.repeat(x0[None, :], nb, axis=0)
        names = ["max", "min", "bmax", "bmin", "F"]
        logD = {k: np.zeros(nb) for k in names}
        I = {k: np.zeros(nb) for k in ["L", "U", "Lb", "Ub", "F"]}
        lam_int = np.zeros(nb)
        occ = np.zeros(nb)
        absR = np.zeros(nb)
        prev = None
        for n in range(n_steps + 1):
            if n > 0:
                S = mkt.step(S, dt, rng)
            t = n * dt
            u, R = cand.eval(t, S)
            ap = xva.alpha_plus(S)
            amv = np.full(nb, am)
            if with_band:
                lo, hi = coarse_bounds(xva, pay, t, S)
                bmin, bmax = band_alphas(u, lo > 0, hi < 0, ap, am)
            else:
                bmin, bmax = amv, ap
            aF = np.where(u > 0, ap, am)
            rates = dict(max=ap, min=amv, bmax=bmax, bmin=bmin, F=aF)
            if prev is not None:
                for k in names:
                    logD[k] -= 0.5 * dt * (rates[k] + prev["rates"][k]) + r * dt
            D = {k: np.exp(logD[k]) for k in names}
            Rp, Rm = np.maximum(R, 0.0), np.maximum(-R, 0.0)
            integ = dict(L=D["max"] * Rp - D["min"] * Rm, U=D["min"] * Rp - D["max"] * Rm,
                         Lb=D["bmax"] * Rp - D["bmin"] * Rm, Ub=D["bmin"] * Rp - D["bmax"] * Rm, F=D["F"] * R)
            o = (bmin != bmax).astype(float)
            if prev is not None:
                for k in I:
                    I[k] += 0.5 * dt * (integ[k] + prev["integ"][k])
                lam_int += 0.5 * dt * (ap + prev["ap"])
                occ += 0.5 * dt * (o + prev["o"])
                absR += 0.5 * dt * (np.abs(R) + prev["absR"])
            else:
                u0 = float(u[0])
            prev = dict(rates=rates, integ=integ, ap=ap, o=o, absR=np.abs(R))
        g = pay.g(S)
        Dl = g - u
        Dp, Dm = np.maximum(Dl, 0.0), np.maximum(-Dl, 0.0)
        est = dict(
            L=u0 + D["max"] * Dp - D["min"] * Dm + I["L"],
            U=u0 + D["min"] * Dp - D["max"] * Dm + I["U"],
            Lband=u0 + D["bmax"] * Dp - D["bmin"] * Dm + I["Lb"],
            Uband=u0 + D["bmin"] * Dp - D["bmax"] * Dm + I["Ub"],
            F=u0 + D["F"] * Dl + I["F"],
            F_dir=D["F"] * g,
        )
        tol = 1e-9 * (1.0 + np.abs(est["U"]))
        chain = [est["L"], est["Lband"], est["F"], est["Uband"], est["U"]]
        for a, b in zip(chain[:-1], chain[1:]):
            viol += int(np.sum(a > b + tol))
        for k in keys:
            acc[k].update(est[k])
        acc_lambda.update(lam_int)
        acc_occ.update(occ / T)
        acc_absR.update(absR / T)
    out = {k: acc[k].summary() for k in keys}
    out["u0"] = u0
    out["pathwise_order_violations"] = viol
    out["Lambda"] = float(acc_lambda.mean)
    out["band_occupation"] = float(acc_occ.mean)
    out["mean_abs_residual"] = float(acc_absR.mean)
    out["var_ratio_Fdir_over_F"] = float(acc["F_dir"].variance / max(acc["F"].variance, 1e-300))
    # certified intervals (95%: lower CI of the lower bound, upper CI of the upper bound)
    out["cert_raw"] = [out["L"]["ci95_low"], out["U"]["ci95_high"]]
    out["cert_band_F"] = [out["Lband"]["ci95_low"], out["F"]["ci95_high"]]
    out["cert_raw_F"] = [out["L"]["ci95_low"], out["F"]["ci95_high"]]
    out["n_paths"], out["n_steps"] = n_paths, n_steps
    out["cert_time_s"] = time.perf_counter() - t_start
    return out


# ============================================================================= baselines
class ProxyCandidate:
    """u = V^c = e^{-c tau} m(t,x): (d_t + L - r) V^c = c V^c exactly, so R = c V^c + f(x, V^c)."""

    def __init__(self, xva, pay, c):
        self.xva, self.pay, self.c = xva, pay, c
        self.name = "proxy"

    def eval(self, t, S):
        tau = self.pay.mkt.T - t
        V = np.exp(-self.c * tau) * self.pay.m(t, S)
        return V, self.c * V + self.xva.f(S, V)


def picard(mkt, xva, pay, c, rng, n_single=20_000, n_steps=40, n_out=2048, n_out_steps=20, m_in=32,
           n_in_steps=10, batch=20_000):
    """Shifted Picard  u^{k+1} = E[e^{-(r+c)tau} g + int e^{-(r+c)(s-t)} (f(u^k) + c u^k) ds],  u^0 = V^c.

    Picard-1 at (0,x0) is single-level MC (u^0 closed form). Picard-2 needs u^1(t, X_t) on every
    outer node -> genuinely nested inner MC (cost measured). The same nested u^1 estimates give an
    adapted (randomised) policy a = alpha_+ 1{u^1>0} + alpha_- 1{u^1<=0}, whose value is a *valid
    upper bound* (Fenchel), evaluated with the V^c martingale control variate
        U^a = V^c(0) + E[ int D^a (c - a) V^c dt ].
    Variance reduction (fair to Picard): both nested quantities are computed as paired differences
    against their single-level counterparts (Picard-1, proxy-policy bound) on the same outer paths.
    """
    out = {}
    T, r = mkt.T, mkt.r
    x0 = mkt.S0
    Vc0 = float(np.exp(-c * T) * pay.m(0.0, x0[None, :])[0])
    # ---------------- single level: Picard-1 and proxy-policy (Fenchel of V^c) upper bound
    t0 = time.perf_counter()
    dt = T / n_steps
    acc1, accP = WelfordAccumulator(), WelfordAccumulator()
    done = 0
    while done < n_single:
        nb = min(batch, n_single - done)
        done += nb
        S = np.repeat(x0[None, :], nb, axis=0)
        I1, IP, logDP = np.zeros(nb), np.zeros(nb), np.zeros(nb)
        prev = None
        for n in range(n_steps + 1):
            if n > 0:
                S = mkt.step(S, dt, rng)
            t = n * dt
            V = np.exp(-c * (T - t)) * pay.m(t, S)
            h = np.exp(-(r + c) * t) * (xva.f(S, V) + c * V)
            a = np.where(V > 0, xva.alpha_plus(S), xva.am)
            if prev is not None:
                logDP -= 0.5 * dt * (a + prev[1]) + r * dt
            hp = np.exp(logDP) * (c - a) * V
            if prev is not None:
                I1 += 0.5 * dt * (h + prev[0])
                IP += 0.5 * dt * (hp + prev[2])
            prev = (h, a, hp)
        acc1.update(Vc0 + I1)
        accP.update(Vc0 + IP)
    t_single = time.perf_counter() - t0
    out["picard1"] = dict(acc1.summary(), time_s=t_single, n_paths=n_single)
    out["proxy_policy_upper"] = dict(accP.summary(), time_s=t_single)
    # ---------------- Picard-2 (nested) + Picard-1-policy upper bound, as paired differences
    t0 = time.perf_counter()
    dto = T / n_out_steps
    S = np.repeat(x0[None, :], n_out, axis=0)
    I2, I1o = np.zeros(n_out), np.zeros(n_out)
    logDa, logDp = np.zeros(n_out), np.zeros(n_out)
    IU, IUp = np.zeros(n_out), np.zeros(n_out)
    prev = None
    inner_se = []
    for n in range(n_out_steps + 1):
        if n > 0:
            S = mkt.step(S, dto, rng)
        t = n * dto
        V = np.exp(-c * (T - t)) * pay.m(t, S)
        if n < n_out_steps:
            tau = T - t
            dti = tau / n_in_steps
            Si = np.repeat(S, m_in, axis=0)
            corr = np.zeros(n_out * m_in)
            hprev = None
            for k in range(n_in_steps + 1):
                if k > 0:
                    Si = mkt.step(Si, dti, rng)
                s_ = t + k * dti
                Vi = np.exp(-c * (T - s_)) * pay.m(s_, Si)
                h = np.exp(-(r + c) * (s_ - t)) * (xva.f(Si, Vi) + c * Vi)
                if hprev is not None:
                    corr += 0.5 * dti * (h + hprev)
                hprev = h
            corr = corr.reshape(n_out, m_in)
            inner_se.append(float(np.mean(corr.std(axis=1, ddof=1) / np.sqrt(m_in))))
            U1 = V + corr.mean(axis=1)
        else:
            U1 = pay.g(S)
        ap = xva.alpha_plus(S)
        disc = np.exp(-(r + c) * t)
        h2 = disc * (xva.f(S, U1, ap) + c * U1)
        h1 = disc * (xva.f(S, V, ap) + c * V)
        a = np.where(U1 > 0, ap, xva.am)
        ap_ = np.where(V > 0, ap, xva.am)
        if prev is not None:
            logDa -= 0.5 * dto * (a + prev["a"]) + r * dto
            logDp -= 0.5 * dto * (ap_ + prev["ap_"]) + r * dto
        hu = np.exp(logDa) * (c - a) * V
        hup = np.exp(logDp) * (c - ap_) * V
        if prev is not None:
            I2 += 0.5 * dto * (h2 + prev["h2"])
            I1o += 0.5 * dto * (h1 + prev["h1"])
            IU += 0.5 * dto * (hu + prev["hu"])
            IUp += 0.5 * dto * (hup + prev["hup"])
        prev = dict(a=a, ap_=ap_, h2=h2, h1=h1, hu=hu, hup=hup)
    t_nested = time.perf_counter() - t0
    d2 = I2 - I1o
    dU = IU - IUp
    p1, pp = out["picard1"], out["proxy_policy_upper"]
    se2 = float(np.sqrt(d2.var(ddof=1) / n_out + p1["se"] ** 2))
    seU = float(np.sqrt(dU.var(ddof=1) / n_out + pp["se"] ** 2))
    m2 = p1["mean"] + float(d2.mean())
    mU = pp["mean"] + float(dU.mean())
    out["picard2"] = dict(mean=m2, se=se2, ci95_low=m2 - Z95 * se2, ci95_high=m2 + Z95 * se2,
                          time_s=t_nested + t_single, nested_time_s=t_nested, n_out=n_out, m_in=m_in,
                          n_out_steps=n_out_steps, n_in_steps=n_in_steps, mean_inner_se=float(np.mean(inner_se)))
    out["picard1_policy_upper"] = dict(mean=mU, se=seU, ci95_low=mU - Z95 * seU, ci95_high=mU + Z95 * seU,
                                       time_s=t_nested + t_single)
    return out


# ----------------------------------------------------------------------------- polynomial LSMC
class PolyBasis:
    """All monomials of total degree <= deg in y in R^d (incl. constant), with the exact
    generator matrix of L = b.grad + 1/2 sum C_ij d_ij acting on coefficient vectors."""

    def __init__(self, d, deg):
        self.d, self.deg = d, deg
        exps = [tuple([0] * d)]
        parent, var = [-1], [-1]
        index = {exps[0]: 0}
        for p in range(1, deg + 1):
            for combo in itertools.combinations_with_replacement(range(d), p):
                e = [0] * d
                for i in combo:
                    e[i] += 1
                e = tuple(e)
                index[e] = len(exps)
                exps.append(e)
                # parent: remove one power of the last variable in the combo
                j = combo[-1]
                pe = list(e)
                pe[j] -= 1
                parent.append(index[tuple(pe)])
                var.append(j)
        self.exps = np.array(exps, dtype=np.int64)
        self.parent, self.var = np.array(parent), np.array(var)
        self.index = index
        self.K = len(exps)

    def eval(self, y):
        n = y.shape[0]
        M = np.empty((n, self.K))
        M[:, 0] = 1.0
        for k in range(1, self.K):
            M[:, k] = M[:, self.parent[k]] * y[:, self.var[k]]
        return M

    def generator(self, b, C):
        A = np.zeros((self.K, self.K))
        for k, e in enumerate(self.exps):
            e = list(e)
            for i in range(self.d):
                if e[i] >= 1:
                    t = e.copy(); t[i] -= 1
                    A[self.index[tuple(t)], k] += b[i] * e[i]
                if e[i] >= 2:
                    t = e.copy(); t[i] -= 2
                    A[self.index[tuple(t)], k] += 0.5 * C[i, i] * e[i] * (e[i] - 1)
                for j in range(i + 1, self.d):
                    if e[i] >= 1 and e[j] >= 1:
                        t = e.copy(); t[i] -= 1; t[j] -= 1
                        A[self.index[tuple(t)], k] += C[i, j] * e[i] * e[j]
        return A


def legendre(x, q):
    """Legendre polynomials P_0..P_q and derivatives at x (array or scalar)."""
    x = np.asarray(x, float)
    P = [np.ones_like(x), x]
    dP = [np.zeros_like(x), np.ones_like(x)]
    for k in range(1, q):
        P.append(((2 * k + 1) * x * P[k] - k * P[k - 1]) / (k + 1))
        dP.append(dP[k - 1] + (2 * k + 1) * P[k])
    return np.stack(P[: q + 1], -1), np.stack(dP[: q + 1], -1)


class LSMCCandidate:
    """Smoothed LSMC surrogate (space-time regression of the LSMC pathwise targets):
        u(t,x) = sum_{k,j} a_kj M_k(y) P_j(tau') + sum_j b_j P_j(tau') m(t,x),
        y = ln(S/S0)/(sigma sqrt T), tau' = 2t/T - 1,  P_j Legendre.
    Exact residual:  (d_t + L - r) u = M(y).(c' + A c - r c) + beta' m,
    with c(t) = a P(tau'), beta(t) = b.P(tau') (m solves the linear PDE)."""

    def __init__(self, mkt, xva, pay, deg, q, a, b, name):
        self.mkt, self.xva, self.pay, self.q = mkt, xva, pay, q
        self.basis = PolyBasis(mkt.d, deg)
        self.sT = mkt.sigma * np.sqrt(mkt.T)
        self.A = self.basis.generator(mkt.mu / self.sT, mkt.rho / mkt.T)
        self.a, self.b = a, b          # (K, q+1), (q+1,)
        self.name = name

    def eval(self, t, S):
        T = self.mkt.T
        P, dP = legendre(2.0 * t / T - 1.0, self.q)
        c, dc = self.a @ P, self.a @ dP * (2.0 / T)
        bta, dbta = float(self.b @ P), float(self.b @ dP) * (2.0 / T)
        M = self.basis.eval(np.log(S / self.mkt.S0) / self.sT)
        m = self.pay.m(t, S)
        u = M @ c + bta * m
        gen = M @ (dc + self.A @ c - self.mkt.r * c) + dbta * m
        return u, gen + self.xva.f(S, u)


def lsmc_fit(mkt, xva, pay, deg, c_shift, n_paths, n_steps, rng, ridge=1e-6, q=4, max_global=120_000):
    """(1) Multi-step (Longstaff-Schwartz / Gobet-Turkedjiev MDP) regression BSDE scheme with shift c:
        target_n = e^{-(r+c)dt} (target_{n+1} + dt [f(x, Y_{n+1}) + c Y_{n+1}]),   Y_n = proj_n(target_n)
    basis = monomials of degree <= deg in normalised log-prices + the linear price m(t,x)
    -> point estimate Y_0 = mean(target_0)  (uncertified).
    (2) One global ridge regression of all pathwise targets on (basis x Legendre_q(t)) -> smooth
    C^{1,2} surrogate u_theta(t,x) with exact residual -> plugged into the Ito/Fenchel certificates."""
    t0 = time.perf_counter()
    T, r, d = mkt.T, mkt.r, mkt.d
    dt = T / n_steps
    X = np.empty((n_steps + 1, n_paths, d))
    X[0] = mkt.S0
    for n in range(1, n_steps + 1):
        X[n] = mkt.step(X[n - 1], dt, rng)
    basis = PolyBasis(d, deg)
    sT = mkt.sigma * np.sqrt(T)
    K = basis.K
    targets = np.empty((n_steps + 1, n_paths))
    target = pay.g(X[n_steps])
    targets[n_steps] = target
    Yfit = target.copy()
    disc = np.exp(-(r + c_shift) * dt)
    for n in range(n_steps - 1, 0, -1):
        target = disc * (target + dt * (xva.f(X[n + 1], Yfit) + c_shift * Yfit))
        targets[n] = target
        Sn = X[n]
        Phi = np.concatenate([basis.eval(np.log(Sn / mkt.S0) / sT), pay.m(n * dt, Sn)[:, None]], axis=1)
        sc = Phi.std(axis=0)
        sc[0] = 1.0
        sc[sc < 1e-12] = 1.0
        Pm = Phi / sc
        G = Pm.T @ Pm
        G[np.diag_indices_from(G)] += ridge * n_paths
        beta = np.linalg.solve(G, Pm.T @ target) / sc
        Yfit = Phi @ beta
    target0 = disc * (target + dt * (xva.f(X[1], Yfit) + c_shift * Yfit))
    targets[0] = target0
    t_bsde = time.perf_counter() - t0
    # ---------------- global smooth space-time regression
    nq = q + 1
    tot = (n_steps + 1) * n_paths
    n_glob = min(max_global, tot)
    sel = rng.choice(tot, size=n_glob, replace=False)
    nn, pp_ = sel // n_paths, sel % n_paths
    nf = K * nq + nq
    G = np.zeros((nf, nf))
    rhs = np.zeros(nf)
    sc = None
    chunk = max(2000, int(4e7 // (8 * nf)))
    feats = []
    for i in range(0, n_glob, chunk):
        ni, pi = nn[i:i + chunk], pp_[i:i + chunk]
        tt = ni * dt
        Sx = X[ni, pi]
        Pt, _ = legendre(2.0 * tt / T - 1.0, q)
        M = basis.eval(np.log(Sx / mkt.S0) / sT)
        F = np.concatenate([(M[:, :, None] * Pt[:, None, :]).reshape(len(ni), K * nq),
                            pay.m(tt, Sx)[:, None] * Pt], axis=1)
        if sc is None:
            sc = F.std(axis=0)
            sc[sc < 1e-12] = 1.0
            sc[0] = 1.0
        F /= sc
        G += F.T @ F
        rhs += F.T @ targets[ni, pi]
    G[np.diag_indices_from(G)] += ridge * n_glob
    coef = np.linalg.solve(G, rhs) / sc
    a = coef[: K * nq].reshape(K, nq)
    b = coef[K * nq:]
    del X, targets
    fit_time = time.perf_counter() - t0
    cand = LSMCCandidate(mkt, xva, pay, deg, q, a, b, f"LSMC-deg{deg}")
    return cand, dict(point_estimate=float(target0.mean()), point_se=float(target0.std(ddof=1) / np.sqrt(n_paths)),
                      fit_time_s=fit_time, bsde_time_s=t_bsde, n_basis=K + 1, n_global_features=nf,
                      n_global_samples=n_glob, n_paths=n_paths, n_steps=n_steps, time_degree=q)
