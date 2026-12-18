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


def _crn_stepper(mkt, n_steps, crn):
    """Exact GBM stepping driven by a fixed FINE Gaussian stream (common random numbers across time
    grids): coarse step n consumes `ratio = n_fine / n_steps` fine N(0, I) draws, Z = sum / sqrt(ratio).
    Grids that divide n_fine therefore see the *same* Brownian path (dtcheck stage)."""
    seed, n_fine = crn
    assert n_fine % n_steps == 0, "n_fine must be a multiple of n_steps"
    ratio = n_fine // n_steps
    state = {"batch": -1, "rng": None}

    def new_batch():
        state["batch"] += 1
        state["rng"] = np.random.default_rng([int(seed), state["batch"]])

    def step(S, dt):
        rb = state["rng"]
        Z = np.zeros(S.shape)
        for _ in range(ratio):
            Z += rb.standard_normal(S.shape)
        Z = (Z / np.sqrt(ratio)) @ mkt.chol.T
        return S * np.exp(mkt.mu * dt + mkt.sigma * np.sqrt(dt) * Z)

    return new_batch, step


def certify(cand, mkt, xva, pay, n_paths, n_steps, rng, batch=10_000, x0=None, with_band=True,
            time_budget=None, min_paths=0, t_start=None, crn=None, return_paths=False):
    """Streaming certificate engine (see module docstring).

    Generalised band ("gb", primary certificate of Part 2, applied identically to EVERY candidate):
    where the coarse analytic bounds certify the sign of u* (u_lo > 0 or u_hi < 0), the error
    e = u* - u solves a LINEAR equation with the exact rate beta = alpha_+ (resp. alpha_-) and the
    modified source  R~ = R + (alpha_+ - alpha_-) u^-   (resp. + (alpha_+ - alpha_-) u^+),
    whatever the sign of the candidate; elsewhere beta in [alpha_-, alpha_+(x)] (raw envelope).
        Lgb/Ugb : envelope of u0 + E[D^beta_T Delta_T + int D^beta R~ dt]
        Fgb     : Fenchel bound E[D^a_T g] for the certified-sign policy a (exact optimal policy on
                  certified nodes, candidate sign elsewhere), control-variate form with
                  R^a = R - f(u) - a u = (d_t + L - r - a) u.
    time_budget : anytime mode -- stop after the batch in which the wall clock (from t_start) exceeds
                  time_budget, once at least min_paths paths were used.
    crn         : (seed, n_fine) common-random-number fine Brownian stream (time-step refinement tests).
    """
    t_start = time.perf_counter() if t_start is None else t_start
    T = mkt.T
    dt = T / n_steps
    x0 = mkt.S0 if x0 is None else np.asarray(x0, float)
    keys = ["L", "U", "Lband", "Uband", "F", "F_dir", "Lgb", "Ugb", "Fgb", "Fgb_dir"]
    acc = {k: WelfordAccumulator() for k in keys}
    acc_lambda = WelfordAccumulator()
    acc_occ = WelfordAccumulator()
    acc_occ_gb = WelfordAccumulator()
    acc_absR = WelfordAccumulator()
    viol = 0
    viol_gb = 0
    done = 0
    r = mkt.r
    am = xva.am
    if crn is not None:
        new_batch, crn_step = _crn_stepper(mkt, n_steps, crn)
    paths = {k: [] for k in keys} if return_paths else None
    nb_next = min(batch, 500) if time_budget is not None else batch    # anytime: small first batch to time it
    while done < n_paths:
        now = time.perf_counter()
        if time_budget is not None and done >= max(min_paths, 1) and now - t_start >= time_budget:
            break
        nb = min(nb_next, n_paths - done)
        if time_budget is not None and done >= max(min_paths, 1):
            # do not start a batch that would overshoot the budget by more than ~ half a batch
            per_path = (now - t_loop) / max(done, 1)
            nb = int(min(nb, max(250, (time_budget - (now - t_start)) / max(per_path, 1e-9) + 125)))
        qnt = int(getattr(cand, "batch_quantum", 1))          # e.g. fixed JIT chunk of a PINN: avoid padding waste
        nb = int(np.ceil(nb / qnt) * qnt)
        if done == 0:
            t_loop = time.perf_counter()
        done += nb
        if crn is not None:
            new_batch()
        S = np.repeat(x0[None, :], nb, axis=0)
        names = ["max", "min", "bmax", "bmin", "F", "gmax", "gmin", "G"]
        logD = {k: np.zeros(nb) for k in names}
        I = {k: np.zeros(nb) for k in ["L", "U", "Lb", "Ub", "F", "Lg", "Ug", "Fg"]}
        lam_int = np.zeros(nb)
        occ = np.zeros(nb)
        occ_gb = np.zeros(nb)
        absR = np.zeros(nb)
        prev = None
        for n in range(n_steps + 1):
            if n > 0:
                S = crn_step(S, dt) if crn is not None else mkt.step(S, dt, rng)
            t = n * dt
            u, R = cand.eval(t, S)
            ap = xva.alpha_plus(S)
            amv = np.full(nb, am)
            if with_band:
                lo, hi = coarse_bounds(xva, pay, t, S)
                posc, negc = lo > 0, hi < 0
                bmin, bmax = band_alphas(u, posc, negc, ap, am)
            else:
                posc = negc = np.zeros(nb, dtype=bool)
                bmin, bmax = amv, ap
            aF = np.clip(np.where(u > 0, ap, am), bmin, bmax)
            # ---- generalised band (exact rate on sign-certified nodes, modified source)
            gmin = np.where(posc, ap, am)
            gmax = np.where(negc, am, ap)
            fu = xva.f(S, u, ap)
            Rt = R + (ap - am) * (np.where(negc, np.maximum(u, 0.0), 0.0) + np.where(posc, np.maximum(-u, 0.0), 0.0))
            aG = np.where(posc, ap, np.where(negc, am, np.where(u > 0, ap, am)))
            Ra = R - fu - aG * u
            rates = dict(max=ap, min=amv, bmax=bmax, bmin=bmin, F=aF, gmax=gmax, gmin=gmin, G=aG)
            if prev is not None:
                for k in names:
                    logD[k] -= 0.5 * dt * (rates[k] + prev["rates"][k]) + r * dt
            D = {k: np.exp(logD[k]) for k in names}
            Rp, Rm = np.maximum(R, 0.0), np.maximum(-R, 0.0)
            Rtp, Rtm = np.maximum(Rt, 0.0), np.maximum(-Rt, 0.0)
            integ = dict(L=D["max"] * Rp - D["min"] * Rm, U=D["min"] * Rp - D["max"] * Rm,
                         Lb=D["bmax"] * Rp - D["bmin"] * Rm, Ub=D["bmin"] * Rp - D["bmax"] * Rm, F=D["F"] * R,
                         Lg=D["gmax"] * Rtp - D["gmin"] * Rtm, Ug=D["gmin"] * Rtp - D["gmax"] * Rtm, Fg=D["G"] * Ra)
            o = (bmin != bmax).astype(float)
            o_gb = (gmin != gmax).astype(float)
            if prev is not None:
                for k in I:
                    I[k] += 0.5 * dt * (integ[k] + prev["integ"][k])
                lam_int += 0.5 * dt * (ap + prev["ap"])
                occ += 0.5 * dt * (o + prev["o"])
                occ_gb += 0.5 * dt * (o_gb + prev["o_gb"])
                absR += 0.5 * dt * (np.abs(R) + prev["absR"])
            else:
                u0 = float(u[0])
            prev = dict(rates=rates, integ=integ, ap=ap, o=o, o_gb=o_gb, absR=np.abs(R))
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
            Lgb=u0 + D["gmax"] * Dp - D["gmin"] * Dm + I["Lg"],
            Ugb=u0 + D["gmin"] * Dp - D["gmax"] * Dm + I["Ug"],
            Fgb=u0 + D["G"] * Dl + I["Fg"],
            Fgb_dir=D["G"] * g,
        )
        tol = 1e-9 * (1.0 + np.abs(est["U"]))
        chain = [est["L"], est["Lband"], est["F"], est["Uband"], est["U"]]
        for a, b in zip(chain[:-1], chain[1:]):
            viol += int(np.sum(a > b + tol))
        viol_gb += int(np.sum(est["Lgb"] > est["Ugb"] + tol))
        for k in keys:
            acc[k].update(est[k])
            if return_paths:
                paths[k].append(np.asarray(est[k], float))
        acc_lambda.update(lam_int)
        acc_occ.update(occ / T)
        acc_occ_gb.update(occ_gb / T)
        acc_absR.update(absR / T)
        if time_budget is not None:
            per_path = (time.perf_counter() - t_loop) / max(done, 1)
            nb_next = int(np.clip(0.1 * time_budget / max(per_path, 1e-9), 250, batch))
            if done < min_paths:
                nb_next = max(nb_next, min(batch, min_paths - done))
    out = {k: acc[k].summary() for k in keys}
    out["u0"] = u0
    out["pathwise_order_violations"] = viol
    out["pathwise_order_violations_gb"] = viol_gb
    out["Lambda"] = float(acc_lambda.mean)
    out["band_occupation"] = float(acc_occ.mean)
    out["gb_uncertified_occupation"] = float(acc_occ_gb.mean)
    out["mean_abs_residual"] = float(acc_absR.mean)
    out["var_ratio_Fdir_over_F"] = float(acc["F_dir"].variance / max(acc["F"].variance, 1e-300))
    out["var_ratio_Fgbdir_over_Fgb"] = float(acc["Fgb_dir"].variance / max(acc["Fgb"].variance, 1e-300))
    # certified intervals (95%: lower CI of the lower bound, upper CI of the upper bound)
    out["cert_raw"] = [out["L"]["ci95_low"], out["U"]["ci95_high"]]
    out["cert_band_F"] = [out["Lband"]["ci95_low"], out["F"]["ci95_high"]]
    out["cert_raw_F"] = [out["L"]["ci95_low"], out["F"]["ci95_high"]]
    out["cert_gb"] = [out["Lgb"]["ci95_low"], out["Fgb"]["ci95_high"]]          # PRIMARY (Part 2)
    out["cert_gb_raw"] = [out["Lgb"]["ci95_low"], out["Ugb"]["ci95_high"]]
    out["n_paths"], out["n_steps"] = done, n_steps
    out["cert_time_s"] = time.perf_counter() - t_start
    if return_paths:
        out["paths"] = {k: np.concatenate(v) for k, v in paths.items()}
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
           n_in_steps=10, batch=10_000):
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
    # Chunked outer loop so inner MC arrays strictly obey <= batch (<= 10_000) paths.
    t0 = time.perf_counter()
    dto = T / n_out_steps
    acc_d2, acc_dU = WelfordAccumulator(), WelfordAccumulator()
    inner_se_acc = WelfordAccumulator()
    chunk_out = max(1, min(n_out, batch // max(m_in, 1)))
    done_out = 0
    while done_out < n_out:
        no = min(chunk_out, n_out - done_out)
        done_out += no
        S = np.repeat(x0[None, :], no, axis=0)
        I2, I1o = np.zeros(no), np.zeros(no)
        logDa, logDp = np.zeros(no), np.zeros(no)
        IU, IUp = np.zeros(no), np.zeros(no)
        prev = None
        for n in range(n_out_steps + 1):
            if n > 0:
                S = mkt.step(S, dto, rng)
            t = n * dto
            V = np.exp(-c * (T - t)) * pay.m(t, S)
            if n < n_out_steps:
                tau = T - t
                dti = tau / n_in_steps
                Si = np.repeat(S, m_in, axis=0)
                corr = np.zeros(no * m_in)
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
                corr = corr.reshape(no, m_in)
                inner_se_acc.update(corr.std(axis=1, ddof=1) / np.sqrt(m_in))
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
        acc_d2.update(I2 - I1o)
        acc_dU.update(IU - IUp)
    t_nested = time.perf_counter() - t0
    p1, pp = out["picard1"], out["proxy_policy_upper"]
    se2 = float(np.sqrt(acc_d2.se ** 2 + p1["se"] ** 2))
    seU = float(np.sqrt(acc_dU.se ** 2 + pp["se"] ** 2))
    m2 = p1["mean"] + float(acc_d2.mean)
    mU = pp["mean"] + float(acc_dU.mean)
    out["picard2"] = dict(mean=m2, se=se2, ci95_low=m2 - Z95 * se2, ci95_high=m2 + Z95 * se2,
                          time_s=t_nested + t_single, nested_time_s=t_nested, n_out=n_out, m_in=m_in,
                          n_out_steps=n_out_steps, n_in_steps=n_in_steps, mean_inner_se=float(inner_se_acc.mean))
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
    """Smoothed control-variated LSMC surrogate with exact terminal condition u(T,x) = g(x):
        u(t,x) = V^c(t,x) + (T - t) [ sum_{k,j} a_kj M_k(y) P_j(tau') + sum_j b_j P_j(tau') m(t,x) ],
        y = ln(S/S0)/(sigma sqrt T), tau' = 2t/T - 1,  P_j Legendre,  V^c = e^{-c(T-t)} m(t,x).
    Exact residual:
        (d_t + L - r) u = c V^c + M(y).[-c(t) + (T-t)(c'(t) + A c(t) - r c(t))]
                          + [-beta(t) + (T-t) beta'(t)] m(t,x),
    with c(t) = a P(tau'), beta(t) = b.P(tau') (m solves the linear PDE)."""

    def __init__(self, mkt, xva, pay, deg, q, a, b, c_shift, name):
        self.mkt, self.xva, self.pay, self.q, self.c_shift = mkt, xva, pay, q, float(c_shift)
        self.basis = PolyBasis(mkt.d, deg)
        self.sT = mkt.sigma * np.sqrt(mkt.T)
        self.A = self.basis.generator(mkt.mu / self.sT, mkt.rho / mkt.T)
        self.a, self.b = a, b          # (K, q+1), (q+1,)
        self.name = name

    def eval(self, t, S):
        T = self.mkt.T
        tau = T - t
        P, dP = legendre(2.0 * t / T - 1.0, self.q)
        c, dc = self.a @ P, self.a @ dP * (2.0 / T)
        bta, dbta = float(self.b @ P), float(self.b @ dP) * (2.0 / T)
        M = self.basis.eval(np.log(S / self.mkt.S0) / self.sT)
        m = self.pay.m(t, S)
        Vc = np.exp(-self.c_shift * tau) * m
        u = Vc + tau * (M @ c + bta * m)
        gen = self.c_shift * Vc + M @ (-c + tau * (dc + self.A @ c - self.mkt.r * c)) + (-bta + tau * dbta) * m
        return u, gen + self.xva.f(S, u)


def lsmc_fit(mkt, xva, pay, deg, c_shift, n_paths, n_steps, rng, ridge=1e-6, q=4, max_global=100_000):
    """(1) Control-variated multi-step (Longstaff-Schwartz / Gobet-Turkedjiev MDP) regression BSDE
    for the XVA adjustment W = Y - V^c (W_T = 0, cancelling the exact martingale e^{-(r+c)t} V^c):
        W_target_n = e^{-(r+c)dt} (W_target_{n+1} + dt [f(x, Y_{n+1}) + c Y_{n+1}]),   Y = V^c + W_proj
    basis = monomials of degree <= deg in normalised log-prices + the linear price m(t,x)
    -> point estimate Y_0 = V^c(0,x0) + mean(W_target_0)  (uncertified, apples-to-apples with PINN/Picard).
    (2) One global ridge regression of pathwise XVA adjustments W_target on (T-t)*(basis x Legendre_q(t))
    -> smooth C^{1,2} surrogate u_theta(t,x) with exact terminal BC and exact residual -> certificates."""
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
    W_targets = np.empty((n_steps + 1, n_paths))
    W_target = np.zeros(n_paths)
    W_targets[n_steps] = 0.0
    Yfit = pay.g(X[n_steps])
    disc = np.exp(-(r + c_shift) * dt)
    for n in range(n_steps - 1, 0, -1):
        W_target = disc * (W_target + dt * (xva.f(X[n + 1], Yfit) + c_shift * Yfit))
        W_targets[n] = W_target
        Sn = X[n]
        mn = pay.m(n * dt, Sn)
        Phi = np.concatenate([basis.eval(np.log(Sn / mkt.S0) / sT), mn[:, None]], axis=1)
        sc = Phi.std(axis=0)
        sc[0] = 1.0
        sc[sc < 1e-12] = 1.0
        Pm = Phi / sc
        G = Pm.T @ Pm
        G[np.diag_indices_from(G)] += ridge * n_paths
        beta = np.linalg.solve(G, Pm.T @ W_target) / sc
        Wfit = Phi @ beta
        Yfit = np.exp(-c_shift * (T - n * dt)) * mn + Wfit
    W_target0 = disc * (W_target + dt * (xva.f(X[1], Yfit) + c_shift * Yfit))
    W_targets[0] = W_target0
    Vc0 = float(np.exp(-c_shift * T) * pay.m(0.0, mkt.S0[None, :])[0])
    target0 = Vc0 + W_target0
    t_bsde = time.perf_counter() - t0
    # ---------------- global smooth space-time regression of W = (T-t) * [M.c + beta*m]
    nq = q + 1
    tot = n_steps * n_paths   # exclude t=T where T-t = 0 and W = 0 identically
    n_glob = min(max_global, tot)
    sel = rng.choice(tot, size=n_glob, replace=False)
    nn, pp_ = sel // n_paths, sel % n_paths
    nf = K * nq + nq
    G = np.zeros((nf, nf))
    rhs = np.zeros(nf)
    sc = None
    chunk = max(2000, int(4e7 // (8 * nf)))
    for i in range(0, n_glob, chunk):
        ni, pi = nn[i:i + chunk], pp_[i:i + chunk]
        tt = ni * dt
        tau = (T - tt)[:, None]
        Sx = X[ni, pi]
        Pt, _ = legendre(2.0 * tt / T - 1.0, q)
        M = basis.eval(np.log(Sx / mkt.S0) / sT)
        F = tau * np.concatenate([(M[:, :, None] * Pt[:, None, :]).reshape(len(ni), K * nq),
                                  pay.m(tt, Sx)[:, None] * Pt], axis=1)
        if sc is None:
            sc = F.std(axis=0)
            sc[sc < 1e-12] = 1.0
            sc[0] = 1.0
        F /= sc
        G += F.T @ F
        rhs += F.T @ W_targets[ni, pi]
    G[np.diag_indices_from(G)] += ridge * n_glob
    coef = np.linalg.solve(G, rhs) / sc
    a = coef[: K * nq].reshape(K, nq)
    b = coef[K * nq:]
    del X, W_targets
    fit_time = time.perf_counter() - t0
    cand = LSMCCandidate(mkt, xva, pay, deg, q, a, b, c_shift, f"LSMC-deg{deg}")
    return cand, dict(point_estimate=float(target0.mean()), point_se=float(target0.std(ddof=1) / np.sqrt(n_paths)),
                      fit_time_s=fit_time, bsde_time_s=t_bsde, n_basis=K + 1, n_global_features=nf,
                      n_global_samples=n_glob, n_paths=n_paths, n_steps=n_steps, time_degree=q)
