"""Shifted Picard iterates plugged into the SAME generalised-band Ito envelope and Fenchel upper bound.

Picard map (shift c), for any explicit source function v:
    Phi(v)(t,x) = E[ e^{-(r+c) tau} g(X_T) + int_t^T e^{-(r+c)(s-t)} H_v(s, X_s) ds | X_t = x ],
    H_v = f(x, v) + c v.
u^k := Phi(v) solves (d_t + L - r - c) u^k = -H_v, hence its EXACT residual is a function of values only:
    R^k = (d_t + L - r) u^k + f(x, u^k) = H(u^k) - H_v .
  Picard-1 : v = u^0 = V^c = e^{-c tau} m (closed-form clean price)   [no-formula protocol: v = 0]
  Picard-2 : v = u~^1, a ridge-regression surrogate (rich deg-2 basis) of nested Picard-1 values
             (regression-Picard; the iterate Phi(u~^1) is EXACT for the source it uses).
At every outer certification node u^k is estimated by nested inner Monte Carlo with the random-time
representation of the source integral (s ~ U(t,T), X_s drawn exactly): UNBIASED, no inner quadrature. Validity with noisy values (no Lipschitz inflation needed):
  * sign-certified nodes (generalised band, rate beta exact):  R~ = (c - beta) u^k - H_v is AFFINE in
    u^k, so the noisy integrand is unbiased;
  * uncertified nodes: the lower-bound integrand D^{alpha+} R^+ - D^{alpha-} R^- is concave and increasing
    in R, and R = H(u^k) - H_v is concave in u^k (f concave), so by Jensen E[noisy] <= exact: CONSERVATIVE.
  * upper bound: Fenchel E[D^a_T g] for the randomised adapted policy a = sign of an INDEPENDENT half A of
    the inner sample (valid for ANY adapted policy); control variate u^k estimated from the other half B
    (affine in u^k_B, independent of a -> unbiased).
Nothing here is a heuristic correction: the only bias is the OUTER time quadrature (shared by all methods).
"""
from __future__ import annotations

import time

import numpy as np

import sys
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import WelfordAccumulator  # noqa: E402

from xva_model import coarse_bounds  # noqa: E402
from lsmc_rich import RichBasis, RichCandidate, design, split_coef, sample_colloc  # noqa: E402


class VcSource:
    """v = V^c = e^{-c tau} m(t, x) (closed form)."""

    def __init__(self, pay, c):
        self.pay, self.c = pay, c

    def value(self, t, S):
        return np.exp(-self.c * (self.pay.mkt.T - t)) * self.pay.m(t, S)


def _H(xva, c, S, v, ap=None):
    return xva.f(S, v, ap) + c * v


INNER_CHUNK = 20_000        # max rows per inner-draw evaluation (memory)


def inner_draws(src, mkt, xva, pay, c, t, X, m_in, n_in, rng, closed_form):
    """Per-draw UNBIASED inner estimates (nb, m_in) of u^k(t, X) - [V^c(t, X) if closed_form] (scalar t).

    Random-time representation (no inner time-quadrature bias, one exact lognormal step per draw):
        int_t^T e^{-(r+c)(s-t)} H_v(s, X_s) ds  =  tau E[ e^{-(r+c)(s-t)} H_v(s, X_s) ],  s ~ U(t, T),
    with each half (A = first m_in//2 columns, B = the rest) stratified over (t, T) independently, so
    the halves stay independent. Without the closed form, e^{-(r+c) tau} g(X_T) is added with X_T an
    exact continuation of the same draw. ``n_in`` is unused (kept for the trapezoid variant below)."""
    nb, d = X.shape
    T, r = mkt.T, mkt.r
    tau = T - t
    hA = m_in // 2
    j = np.concatenate([np.arange(hA), np.arange(m_in - hA)]).astype(float)
    nj = np.concatenate([np.full(hA, hA), np.full(m_in - hA, m_in - hA)]).astype(float)
    so = (tau * (j[None, :] + rng.random((nb, m_in))) / nj[None, :]).ravel()     # s - t in (0, tau)
    val = np.empty(nb * m_in)
    Xr = np.repeat(X, m_in, axis=0)
    for i in range(0, nb * m_in, INNER_CHUNK):
        sl = slice(i, min(i + INNER_CHUNK, nb * m_in))
        Ss = mkt.step(Xr[sl], so[sl, None], rng)
        v = np.zeros(Ss.shape[0])
        if src is not None:
            v += tau * np.exp(-(r + c) * so[sl]) * _H(xva, c, Ss, src.value(t + so[sl], Ss))
        if not closed_form:
            ST = mkt.step(Ss, (tau - so[sl])[:, None], rng)
            v += np.exp(-(r + c) * tau) * pay.g(ST)
        val[sl] = v
    return val.reshape(nb, m_in)


def inner_draws_trapezoid(src, mkt, xva, pay, c, t, X, m_in, n_in, rng, closed_form):
    """v1 estimator (kept for the record / tests): one inner path per draw, trapezoid on n_in steps."""
    nb, d = X.shape
    T, r = mkt.T, mkt.r
    tau = T - t
    Si = np.repeat(X, m_in, axis=0)
    val = np.zeros(nb * m_in)
    if src is not None:
        k = max(1, int(np.ceil(n_in * tau / T - 1e-9)))
        h = tau / k
        Hprev = np.repeat(_H(xva, c, X, src.value(t, X)), m_in)
        for j in range(1, k + 1):
            Si = mkt.step(Si, h, rng)
            s = t + j * h
            Hj = np.exp(-(r + c) * (s - t)) * _H(xva, c, Si, src.value(s, Si))
            val += 0.5 * h * (Hprev + Hj)
            Hprev = Hj
    else:
        Si = mkt.step(Si, tau, rng)          # exact one-step to T
    if not closed_form:
        val += np.exp(-(r + c) * tau) * pay.g(Si)
    return val.reshape(nb, m_in)


def nested_values(src, mkt, xva, pay, c, t, X, m_in, n_in, rng, closed_form):
    """Inner MC estimates of u^k = Phi(src) at the nodes (t, X) (scalar t, X (nb, d)).
    Returns (u_full, u_A, u_B, inner_se) each (nb,); halves A/B are independent."""
    nb = X.shape[0]
    if mkt.T - t <= 1e-14:
        g = pay.g(X)
        return g, g, g, np.zeros(nb)
    val = inner_draws(src, mkt, xva, pay, c, t, X, m_in, n_in, rng, closed_form)
    h_ = m_in // 2
    uA, uB = val[:, :h_].mean(axis=1), val[:, h_:].mean(axis=1)
    uF = val.mean(axis=1)
    sd = val.std(axis=1, ddof=1) / np.sqrt(m_in)
    if closed_form:
        Vc = np.exp(-c * (mkt.T - t)) * pay.m(t, X)
        uA, uB, uF = uA + Vc, uB + Vc, uF + Vc
    return uF, uA, uB, sd


def certify_picard(src, mkt, xva, pay, c, rng, time_budget, n_steps, m_in, n_in, closed_form=True, x0=None,
                   batch_out=250, m_root=20_000, min_out=250, t_start=None, max_out=10**6, name="Picard",
                   root_frac=0.2, n_in_root=None):
    """root_frac: share of the budget spent on the root value u^k(0, x0) (it shifts BOTH bounds, so its SE
    must be small); the root uses the same unbiased random-time draws, in chunks of 10_000 (each chunk is
    two independently stratified halves)."""
    t_start = time.perf_counter() if t_start is None else t_start
    T, r, am = mkt.T, mkt.r, xva.am
    dt = T / n_steps
    x0 = mkt.S0 if x0 is None else np.asarray(x0, float)
    n_in_root = 0 if n_in_root is None else n_in_root
    # ---------------- root value u^k(0, x0): >= m_root unbiased draws in independent REPLICATES of 500 draws,
    # each stratified over (0, T); A = first-half replicates, B = second-half replicates of every chunk.
    # SE from the replicate means (exact for iid replicates; it credits the time stratification).
    repA, repB = [], []
    done = 0
    t_root0 = time.perf_counter()
    root_time = root_frac * max(time_budget - (t_root0 - t_start), 0.0)     # share of the REMAINING budget
    while done < m_root or (time.perf_counter() - t_root0 < root_time and done < 20_000_000):
        v = inner_draws(src, mkt, xva, pay, c, 0.0, np.repeat(x0[None, :], 10, axis=0), 1000, n_in_root, rng,
                        closed_form)                       # (10, 1000): 20 stratified replicates of 500
        done += v.size
        repA.append(v[:, :500].mean(axis=1))
        repB.append(v[:, 500:].mean(axis=1))
    repA, repB = np.concatenate(repA), np.concatenate(repB)
    shift0 = float(np.exp(-c * T) * pay.m(0.0, x0[None, :])[0]) if closed_form else 0.0
    reps = np.concatenate([repA, repB]) + shift0
    root = float(reps.mean())
    root_se = float(reps.std(ddof=1) / np.sqrt(len(reps)))
    rootA, rootB = float(repA.mean()) + shift0, float(repB.mean()) + shift0
    vals = np.empty(done)                                  # only its length is reported
    Vc0 = float(np.exp(-c * T) * pay.m(0.0, x0[None, :])[0]) if closed_form else None
    # ---------------- outer certification paths (anytime)
    keys = ["IL", "IF", "IFVc", "Fdir", "IU"]
    acc = {k: WelfordAccumulator() for k in keys}
    acc_occ, acc_isd, acc_lam = WelfordAccumulator(), WelfordAccumulator(), WelfordAccumulator()
    n_out = 0
    nb_next = 50                    # small first batch to measure the nested cost per outer path
    t_loop = time.perf_counter()
    while n_out < max_out:
        now = time.perf_counter()
        if n_out >= min_out and now - t_start >= time_budget:
            break
        nb = nb_next
        if n_out >= min_out:
            per_path = (now - t_loop) / max(n_out, 1)
            nb = int(min(nb, max(25, (time_budget - (now - t_start)) / max(per_path, 1e-9) + 10)))
        n_out += nb
        S = np.repeat(x0[None, :], nb, axis=0)
        logD = {k: np.zeros(nb) for k in ["gmax", "gmin", "G"]}
        I = {k: np.zeros(nb) for k in ["IL", "IF", "IFVc", "IU"]}
        occ = np.zeros(nb)
        isd = np.zeros(nb)
        lam = np.zeros(nb)
        prev = None
        for n in range(n_steps + 1):
            if n > 0:
                S = mkt.step(S, dt, rng)
            t = n * dt
            ap = xva.alpha_plus(S)
            if n == 0:
                uF, uA, uB, sd = (np.full(nb, root), np.full(nb, rootA), np.full(nb, rootB), np.full(nb, root_se))
            else:
                uF, uA, uB, sd = nested_values(src, mkt, xva, pay, c, t, S, m_in, n_in, rng, closed_form)
            Hv = _H(xva, c, S, src.value(t, S), ap) if src is not None else np.zeros(nb)
            if closed_form:
                lo, hi = coarse_bounds(xva, pay, t, S)
                posc, negc = lo > 0, hi < 0
            else:
                posc = negc = np.zeros(nb, dtype=bool)
            gmin = np.where(posc, ap, am)
            gmax = np.where(negc, am, ap)
            aG = np.where(posc, ap, np.where(negc, am, np.where(uA > 0, ap, am)))
            R = _H(xva, c, S, uF, ap) - Hv
            Rt = R + (ap - am) * (np.where(negc, np.maximum(uF, 0.0), 0.0) + np.where(posc, np.maximum(-uF, 0.0), 0.0))
            rates = dict(gmax=gmax, gmin=gmin, G=aG)
            if prev is not None:
                for k in logD:
                    logD[k] -= 0.5 * dt * (rates[k] + prev["rates"][k]) + r * dt
            D = {k: np.exp(logD[k]) for k in logD}
            Rtp, Rtm = np.maximum(Rt, 0.0), np.maximum(-Rt, 0.0)
            integ = dict(IL=D["gmax"] * Rtp - D["gmin"] * Rtm,
                         IU=D["gmin"] * Rtp - D["gmax"] * Rtm,
                         IF=D["G"] * ((c - aG) * uB - Hv))
            if closed_form:
                Vc = np.exp(-c * (T - t)) * pay.m(t, S)
                integ["IFVc"] = D["G"] * (c - aG) * Vc
            else:
                integ["IFVc"] = np.zeros(nb)
            o = (gmin != gmax).astype(float)
            if prev is not None:
                for k in I:
                    I[k] += 0.5 * dt * (integ[k] + prev["integ"][k])
                occ += 0.5 * dt * (o + prev["o"])
                isd += 0.5 * dt * (sd + prev["sd"])
                lam += 0.5 * dt * (ap + prev["ap"])
            prev = dict(rates=rates, integ=integ, o=o, sd=sd, ap=ap)
        g = pay.g(S)
        acc["IL"].update(I["IL"])
        acc["IU"].update(I["IU"])
        acc["IF"].update(I["IF"])
        acc["IFVc"].update(I["IFVc"])
        acc["Fdir"].update(D["G"] * g)
        acc_occ.update(occ / T)
        acc_isd.update(isd / T)
        acc_lam.update(lam)
        per_path = (time.perf_counter() - t_loop) / max(n_out, 1)
        nb_next = int(np.clip(0.08 * max(time_budget, 1.0) / max(per_path, 1e-9), 25, batch_out))
        if n_out < min_out:
            nb_next = max(nb_next, min(batch_out, min_out - n_out))
    Z = 1.959963984540054

    def comb(base, base_se, a):
        m = base + float(a.mean)
        se = float(np.sqrt(base_se ** 2 + a.se ** 2))
        return dict(mean=m, se=se, lo=m - Z * se, hi=m + Z * se)

    out = dict(name=name, u0=root, u0_se=root_se,
               L=comb(root, root_se, acc["IL"]), U=comb(root, root_se, acc["IU"]),
               F=comb(root, root_se, acc["IF"]),
               F_dir=comb(0.0, 0.0, acc["Fdir"]))
    if closed_form:
        out["F_Vc"] = comb(Vc0, 0.0, acc["IFVc"])
    out["cert_gb"] = [out["L"]["lo"], out["F"]["hi"]]        # PRIMARY (pre-registered: split-half u^k CV)
    out["cert_gb_raw"] = [out["L"]["lo"], out["U"]["hi"]]
    out["n_paths"] = n_out
    out["n_steps"] = n_steps
    out["m_in"], out["n_in"], out["m_root"], out["n_in_root"] = m_in, n_in, int(len(vals)), n_in_root
    out["gb_uncertified_occupation"] = float(acc_occ.mean)
    out["mean_inner_se_time_avg"] = float(acc_isd.mean)
    out["Lambda"] = float(acc_lam.mean)
    vF = acc["IF"].variance
    out["var_ratio_Fdir_over_F"] = float(acc["Fdir"].variance / max(vF, 1e-300))
    out["elapsed_s"] = time.perf_counter() - t_start
    return out


def fit_picard_source(mkt, xva, pay, c, rng, n_train, m_train, n_in, closed_form=True, deg=2, q=4, x0=None,
                      ridges=(1e-8, 1e-6, 1e-4, 1e-2), name="Picard-1 surrogate"):
    """Ridge regression (rich deg-2 basis, held-out MSE selection) of nested Picard-1 values -> explicit
    surrogate u~^1 used as the source of Picard-2."""
    t0 = time.perf_counter()
    x0 = mkt.S0 if x0 is None else np.asarray(x0, float)
    src1 = VcSource(pay, c) if closed_form else None
    rb = RichBasis(mkt, deg)
    n_cols = (rb.K + mkt.d + (1 if closed_form else 0)) * (q + 1)
    n_train = int(min(n_train, 100e6 / (8 * n_cols)))        # design matrix <= 100 MB
    tt, SS = sample_colloc(mkt, rng, n_train, x0)
    tt[: n_train // 20] = 0.0          # a few points at t = 0 ...
    SS[: n_train // 20] = x0           # ... where the certificate starts
    y = np.empty(n_train)
    # nested values (group by time not possible: times differ) -> loop in chunks of equal t via sorting
    order = np.argsort(tt)
    tq = np.round(tt[order] / mkt.T * 200) / 200 * mkt.T     # bucket to a 200-point time grid
    tt[order] = tq
    for tv in np.unique(tq):
        idx = order[tq == tv]
        for i in range(0, len(idx), 400):
            ii = idx[i:i + 400]
            uF, _, _, _ = nested_values(src1, mkt, xva, pay, c, float(tv), SS[ii], m_train, n_in, rng, closed_form)
            y[ii] = uF
    A, _ = design(rb, mkt, pay, q, tt, SS, closed_form, with_gen=False)
    target = y - (np.exp(-c * (mkt.T - tt)) * pay.m(tt, SS) if closed_form else 0.0)
    sc = A.std(axis=0)
    sc[sc < 1e-12] = 1.0
    A /= sc
    nv = n_train // 5
    G_tr = A[nv:].T @ A[nv:]
    rhs = A[nv:].T @ target[nv:]
    best = None
    for lam in ridges:
        Gl = G_tr.copy()
        Gl[np.diag_indices_from(Gl)] += lam * (n_train - nv)
        th = np.linalg.solve(Gl, rhs)
        e = float(np.mean((A[:nv] @ th - target[:nv]) ** 2))
        if best is None or e < best[0]:
            best = (e, lam)
    G = A.T @ A
    G[np.diag_indices_from(G)] += best[1] * n_train
    th = np.linalg.solve(G, A.T @ target) / sc
    K, L = rb.K, mkt.d + (1 if closed_form else 0)
    a, b = split_coef(th, K, L, q)
    cand = RichCandidate(mkt, xva, pay, rb, q, a, b, c, closed_form, name)
    return cand, dict(fit_time_s=time.perf_counter() - t0, n_train=n_train, m_train=m_train, ridge=best[1],
                      val_mse=best[0])
