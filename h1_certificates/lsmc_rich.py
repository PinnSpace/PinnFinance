"""Well-tuned classical baselines with EXACT residuals, for the equal-wall-clock kill test.

Rich smooth feature basis (all generators exact, verified against autodiff in test_generators.py):
    y = ln(S/S0) / (sigma sqrt T)      (dy = b dt + dW/sqrt(T),  b = mu/(sigma sqrt T),  Cov = rho/T)
  * all monomials of total degree <= deg in y          G phi = exact generator matrix (PolyBasis)
  * smooth order statistics (log-sum-exp, kappa = 5):  smax(y), smin(y), smax(y_1,y_2), their squares,
    smax*smin                                            G via softmax gradient / Hessian + carre du champ
  * price features h solving the LINEAR pricing PDE exactly ((d_t + L - r) h = 0):
    forwards S_i e^{-q_i tau}/S0 (always closed form) and, when available, the clean price m(t, x).
Surrogate (anchored, terminal condition exact):
    u = V^c + (T - t) [ sum_k phi_k(y) a_k.P(t') + sum_l h_l(t,x) b_l.P(t') ],   P = Legendre_q(2t/T - 1)
Surrogate (free, no closed-form clean price: Delta_T = g - u(T) != 0 is handled by the certificate):
    u = sum_k phi_k(y) a_k.P(t') + sum_l h_l b_l.P(t')
Residual R = (d_t + L - r) u + f(x, u) is computed exactly from the generator of every feature.

Methods
  lsmc_rich_fit : multi-step (MDP) regression BSDE with the rich basis (per-step ridge regression),
                  then a global ridge regression of the pathwise targets on the space-time surrogate;
                  ridge chosen on a held-out PDE-residual criterion (never on certification paths).
  lsq_fit       : classical least-squares collocation of the SAME linear-in-parameter surrogate:
                  Gauss-Newton / active-set iterations minimising mean R^2 over sampled collocation
                  points (the exact loss of the PINN, but a polynomial model solved by linear algebra).
"""
from __future__ import annotations

import time

import numpy as np

from certificate import PolyBasis, legendre

KAPPA = 5.0


# ============================================================================= smooth features
class RichBasis:
    def __init__(self, mkt, deg, order_stats=True):
        self.mkt, self.deg = mkt, deg
        d, T = mkt.d, mkt.T
        self.sT = mkt.sigma * np.sqrt(T)
        self.b = mkt.mu / self.sT
        self.C = mkt.rho / T
        self.poly = PolyBasis(d, deg)
        self.A = self.poly.generator(self.b, self.C)
        self.order_stats = order_stats
        self.n_os = 7 if order_stats else 0
        self.K = self.poly.K + self.n_os
        self.names = [f"mono{tuple(e)}" for e in self.poly.exps] + (
            ["smax", "smin", "smax2", "smin2", "smax*smin", "smax12", "smax12^2"] if order_stats else [])

    def y(self, S):
        return np.log(S / self.mkt.S0) / self.sT

    def _lse(self, y, sign):
        """smooth max (sign=+1) / min (sign=-1) of the columns of y with gradient weights p and
        G-value  b.p + sign*kappa/2 (sum_i C_ii p_i - p^T C p)  and  grad^T C grad = p^T C p."""
        z = sign * KAPPA * y
        zm = z.max(axis=1, keepdims=True)
        e = np.exp(z - zm)
        se = e.sum(axis=1, keepdims=True)
        p = e / se
        val = sign * (zm[:, 0] + np.log(se[:, 0])) / KAPPA
        return val, p

    def features(self, S):
        """Phi (n, K) and G Phi (n, K) (time-independent features, G = b.grad + 1/2 tr(C Hess))."""
        y = self.y(S)
        M = self.poly.eval(y)
        GM = M @ self.A
        if not self.order_stats:
            return M, GM
        d = self.mkt.d
        C, b = self.C, self.b
        cdiag = np.diag(C)
        out, gout = [], []
        # smooth max / min over all assets
        smax, p = self._lse(y, +1.0)
        pCp = np.einsum("ni,ij,nj->n", p, C, p)
        g_smax = p @ b + 0.5 * KAPPA * (p @ cdiag - pCp)
        smin, pm = self._lse(y, -1.0)
        pmCpm = np.einsum("ni,ij,nj->n", pm, C, pm)
        g_smin = pm @ b - 0.5 * KAPPA * (pm @ cdiag - pmCpm)
        pCpm = np.einsum("ni,ij,nj->n", p, C, pm)
        # pair max over assets 1, 2 (the max-spread leg)
        y12 = y[:, :2]
        C12 = C[:2, :2]
        s12, p12 = self._lse(y12, +1.0)
        p12Cp12 = np.einsum("ni,ij,nj->n", p12, C12, p12)
        g_s12 = p12 @ b[:2] + 0.5 * KAPPA * (p12 @ np.diag(C12) - p12Cp12)
        out = [smax, smin, smax**2, smin**2, smax * smin, s12, s12**2]
        gout = [g_smax, g_smin,
                2 * smax * g_smax + pCp,
                2 * smin * g_smin + pmCpm,
                smax * g_smin + smin * g_smax + pCpm,
                g_s12,
                2 * s12 * g_s12 + p12Cp12]
        Phi = np.concatenate([M, np.stack(out, axis=1)], axis=1)
        GPhi = np.concatenate([GM, np.stack(gout, axis=1)], axis=1)
        return Phi, GPhi


def price_features(mkt, pay, t, S, use_m=True):
    """Features h solving (d_t + L - r) h = 0 exactly: forwards (always) and the clean price m (if known)."""
    tau = np.asarray(mkt.T - t, float)
    tcol = tau[..., None] if np.ndim(tau) else tau
    fw = S * np.exp(-mkt.q * tcol) / mkt.S0_scalar
    if use_m:
        return np.concatenate([fw, pay.m(t, S)[:, None] / mkt.S0_scalar], axis=1)
    return fw


# ============================================================================= surrogate candidate
class RichCandidate:
    """u(t,x) = [V^c] + w(t) [Phi(y) a.P + H(t,x) b.P],  w = T - t (anchored) or 1 (free)."""

    def __init__(self, mkt, xva, pay, rb, q, a, b, c_shift, anchored, name):
        self.mkt, self.xva, self.pay, self.rb, self.q = mkt, xva, pay, rb, q
        self.a, self.b, self.c, self.anchored, self.name = a, b, float(c_shift), anchored, name

    def value(self, t, S):
        return self._eval(t, S, need_R=False)[0]

    def eval(self, t, S):
        return self._eval(t, S, need_R=True)

    def _eval(self, t, S, need_R):
        mk = self.mkt
        T = mk.T
        tau = T - t
        w, dw = (tau, -1.0) if self.anchored else (1.0, 0.0)
        P, dP = legendre(2.0 * t / T - 1.0, self.q)
        dP = dP * (2.0 / T)
        Phi, GPhi = self.rb.features(S)
        H = price_features(mk, self.pay, t, S, use_m=self.anchored)
        if np.ndim(t) > 0 and not need_R:      # per-row times (random-time nested Picard draws)
            u = w * (np.einsum("nk,nk->n", Phi, P @ self.a.T) + np.einsum("nk,nk->n", H, P @ self.b.T))
            if self.anchored:
                u = u + np.exp(-self.c * tau) * self.pay.m(t, S)
            return u, None
        ca, cb = self.a @ P, self.b @ P
        u = w * (Phi @ ca + H @ cb)
        if self.anchored:
            Vc = np.exp(-self.c * tau) * self.pay.m(t, S)
            u = u + Vc
        if not need_R:
            return u, None
        dca, dcb = self.a @ dP, self.b @ dP
        gen = Phi @ (dw * ca + w * dca) + w * ((GPhi - mk.r * Phi) @ ca) + H @ (dw * cb + w * dcb)
        if self.anchored:
            gen = gen + self.c * Vc
        return u, gen + self.xva.f(S, u)


def design(rb, mkt, pay, q, t, S, anchored, with_gen):
    """Rows for samples with individual times t (n,): value features A (n, nf) [and generator
    features B with (d_t + L - r)(feature) for the residual], plus the anchor V^c and c V^c parts."""
    T = mkt.T
    tau = T - t
    w = tau if anchored else np.ones_like(t)
    dw = -np.ones_like(t) if anchored else np.zeros_like(t)
    P, dP = legendre(2.0 * t / T - 1.0, q)          # (n, q+1)
    dP = dP * (2.0 / T)
    Phi, GPhi = rb.features(S)
    H = price_features(mkt, pay, t, S, use_m=anchored)
    n, K = Phi.shape
    L = H.shape[1]
    nq = q + 1
    A = np.concatenate([(w[:, None, None] * Phi[:, :, None] * P[:, None, :]).reshape(n, K * nq),
                        (w[:, None, None] * H[:, :, None] * P[:, None, :]).reshape(n, L * nq)], axis=1)
    if not with_gen:
        return A, None
    tP = dw[:, None] * P + w[:, None] * dP                               # d/dt (w P_j)
    B = np.concatenate([(Phi[:, :, None] * tP[:, None, :] + w[:, None, None] * (GPhi - mkt.r * Phi)[:, :, None]
                         * P[:, None, :]).reshape(n, K * nq),
                        (H[:, :, None] * tP[:, None, :]).reshape(n, L * nq)], axis=1)
    return A, B


def split_coef(theta, K, L, q):
    nq = q + 1
    return theta[:K * nq].reshape(K, nq), theta[K * nq:].reshape(L, nq)


def sample_colloc(mkt, rng, n, x0, vol_inflate=1.15):
    t = rng.uniform(0.0, mkt.T, n)
    S = mkt.sample_marginal(x0, t, rng, vol_inflate)
    return t, S


def _anchor(mkt, pay, c, t, S, anchored):
    if not anchored:
        return np.zeros(S.shape[0])
    return np.exp(-c * (mkt.T - t)) * pay.m(t, S)


def residual_of(theta, A, B, Vc, c, xva, S, anchored):
    u = Vc + A @ theta
    gen = B @ theta + (c * Vc if anchored else 0.0)
    return u, gen + xva.f(S, u)


# ============================================================================= LSMC (rich basis)
def lsmc_rich_fit(mkt, xva, pay, deg, c, rng, n_paths, n_steps, n_glob, q=4, anchored=True, x0=None,
                  ridges=(1e-9, 1e-7, 1e-5, 1e-3), n_val=3000, order_stats=True, chunk=4000):
    """Returns (candidate, info). Point estimate Y_0 is the classical (uncertified) LSMC price."""
    t0 = time.perf_counter()
    T, r, d = mkt.T, mkt.r, mkt.d
    x0 = mkt.S0 if x0 is None else np.asarray(x0, float)
    dt = T / n_steps
    rb = RichBasis(mkt, deg, order_stats)
    X = np.empty((n_steps + 1, n_paths, d))
    X[0] = x0
    for n in range(1, n_steps + 1):
        X[n] = mkt.step(X[n - 1], dt, rng)
    disc = np.exp(-(r + c) * dt)
    targets = np.empty((n_steps + 1, n_paths))
    # -------- backward MDP regression on the rich basis (+ raw order statistics, non-smooth is fine here)
    if anchored:
        Wt = np.zeros(n_paths)
        targets[n_steps] = 0.0
        Yfit = pay.g(X[n_steps])
    else:
        Wt = pay.g(X[n_steps])
        targets[n_steps] = Wt
        Yfit = Wt.copy()
    for n in range(n_steps - 1, -1, -1):
        Wt = disc * (Wt + dt * (xva.f(X[n + 1], Yfit) + c * Yfit))
        targets[n] = Wt
        if n == 0:
            break
        Sn = X[n]
        yn = rb.y(Sn)
        Phi, _ = rb.features(Sn)
        H = price_features(mkt, pay, n * dt, Sn, use_m=anchored)   # m only when its formula is allowed
        Fm = np.concatenate([Phi, H, yn.max(axis=1, keepdims=True), yn.min(axis=1, keepdims=True)], axis=1)
        sc = Fm.std(axis=0)
        sc[sc < 1e-12] = 1.0
        sc[0] = 1.0
        Fm = Fm / sc
        G = Fm.T @ Fm
        G[np.diag_indices_from(G)] += 1e-7 * n_paths
        beta = np.linalg.solve(G, Fm.T @ Wt)
        proj = Fm @ beta
        Yfit = (np.exp(-c * (T - n * dt)) * pay.m(n * dt, Sn) + proj) if anchored else proj
    Vc0 = float(np.exp(-c * T) * pay.m(0.0, x0[None, :])[0]) if anchored else 0.0
    y0 = Vc0 + targets[0]
    t_bsde = time.perf_counter() - t0
    # -------- global smooth space-time ridge regression of the pathwise targets
    n_lo = 0
    n_hi = n_steps if anchored else n_steps + 1     # anchored: exclude t = T (w = 0, target 0)
    tot = (n_hi - n_lo) * n_paths
    n_glob = int(min(n_glob, tot))
    sel = rng.choice(tot, size=n_glob, replace=False)
    nn, pp = sel // n_paths + n_lo, sel % n_paths
    K = rb.K
    L = d + (1 if anchored else 0)
    nf = (K + L) * (q + 1)
    G = np.zeros((nf, nf))
    rhs = np.zeros(nf)
    sc = None
    for i in range(0, n_glob, chunk):
        ni, pi = nn[i:i + chunk], pp[i:i + chunk]
        tt = ni * dt
        A, _ = design(rb, mkt, pay, q, tt, X[ni, pi], anchored, with_gen=False)
        if sc is None:
            sc = A.std(axis=0)
            sc[sc < 1e-12] = 1.0
        A /= sc
        G += A.T @ A
        rhs += A.T @ targets[ni, pi]
    del X, targets
    # -------- ridge selection on held-out PDE residual (fresh collocation points, never cert paths)
    tv, Sv = sample_colloc(mkt, rng, n_val, x0)
    Av, Bv = design(rb, mkt, pay, q, tv, Sv, anchored, with_gen=True)
    Vcv = _anchor(mkt, pay, c, tv, Sv, anchored)
    best = None
    scores = {}
    for lam in ridges:
        Gl = G.copy()
        Gl[np.diag_indices_from(Gl)] += lam * n_glob
        try:
            th = np.linalg.solve(Gl, rhs) / sc
        except np.linalg.LinAlgError:
            continue
        _, Rv = residual_of(th, Av, Bv, Vcv, c, xva, Sv, anchored)
        s = float(np.mean(Rv ** 2))
        scores[lam] = s
        if best is None or s < best[0]:
            best = (s, lam, th)
    del Av, Bv
    a, b = split_coef(best[2], K, L, q)
    cand = RichCandidate(mkt, xva, pay, rb, q, a, b, c, anchored, f"LSMC-deg{deg}")
    info = dict(point_estimate=float(y0.mean()), point_se=float(y0.std(ddof=1) / np.sqrt(n_paths)),
                fit_time_s=time.perf_counter() - t0, bsde_time_s=t_bsde, n_paths=n_paths, n_steps=n_steps,
                n_glob=n_glob, n_features=nf, K_spatial=K, time_degree=q, ridge=best[1],
                val_res_mse={str(k): v for k, v in scores.items()}, anchored=anchored)
    return cand, info


# ============================================================================= LSQ collocation (classical residual fit)
def lsq_fit(mkt, xva, pay, deg, c, rng, n_col, q=4, anchored=True, x0=None, iters=4,
            ridges=(1e-10, 1e-8, 1e-6, 1e-4), n_val=3000, order_stats=True, chunk=3000, deadline=None,
            theta0=None):
    """Gauss-Newton / active-set least squares on the exact PDE residual (+ terminal penalty when free).
    R(theta) = (B - a(u) A) theta + (c - a(u)) V^c  with  a(u) = alpha_+ 1{u>0} + alpha_- 1{u<=0}  (f = -a(u) u)."""
    t0 = time.perf_counter()
    x0 = mkt.S0 if x0 is None else np.asarray(x0, float)
    rb = RichBasis(mkt, deg, order_stats)
    d = mkt.d
    K = rb.K
    L = d + (1 if anchored else 0)
    nf = (K + L) * (q + 1)
    tc, Sc = sample_colloc(mkt, rng, n_col, x0)
    apc = xva.alpha_plus(Sc)
    Vcc = _anchor(mkt, pay, c, tc, Sc, anchored)
    if not anchored:     # terminal collocation points: penalty on u(T) - g
        nT = max(n_col // 4, 500)
        tT = np.full(nT, mkt.T)
        ST = mkt.sample_marginal(x0, tT, rng, 1.15)
        gT = pay.g(ST)
        AT, _ = design(rb, mkt, pay, q, tT, ST, anchored, with_gen=False)
        wT = 10.0 / mkt.T    # terminal mismatch weight (residual has units of value / time)
    tv, Sv = sample_colloc(mkt, rng, n_val, x0)
    Av, Bv = design(rb, mkt, pay, q, tv, Sv, anchored, with_gen=True)
    Vcv = _anchor(mkt, pay, c, tv, Sv, anchored)
    theta = np.zeros(nf) if theta0 is None else theta0.copy()
    sc = None
    hist = []
    lam_best = None
    for it in range(iters):
        if deadline is not None and it > 0 and time.perf_counter() > deadline:
            break
        G = np.zeros((nf, nf))
        rhs = np.zeros(nf)
        for i in range(0, n_col, chunk):
            sl = slice(i, i + chunk)
            A, B = design(rb, mkt, pay, q, tc[sl], Sc[sl], anchored, with_gen=True)
            if sc is None:
                sc = np.maximum(B.std(axis=0), A.std(axis=0) / mkt.T)
                sc[sc < 1e-12] = 1.0
            u = Vcc[sl] + A @ theta
            a = np.where(u > 0, apc[sl], xva.am)
            J = (B - a[:, None] * A) / sc                     # residual is affine in theta given a
            y = -(c - a) * Vcc[sl] if anchored else np.zeros(A.shape[0])
            G += J.T @ J
            rhs += J.T @ y
            del A, B, J
        if not anchored:
            JT = wT * AT / sc
            G += JT.T @ JT
            rhs += JT.T @ (wT * gT)
        n_eff = n_col
        best = None
        for lam in (ridges if lam_best is None else [lam_best]):
            Gl = G.copy()
            Gl[np.diag_indices_from(Gl)] += lam * n_eff * np.mean(np.diag(G)) / max(n_eff, 1)
            try:
                th = np.linalg.solve(Gl, rhs) / sc
            except np.linalg.LinAlgError:
                continue
            _, Rv = residual_of(th, Av, Bv, Vcv, c, xva, Sv, anchored)
            s = float(np.mean(Rv ** 2))
            if not anchored:
                s += float(np.mean((AT[:2000] @ th - gT[:2000]) ** 2)) * wT ** 2
            if best is None or s < best[0]:
                best = (s, lam, th)
        lam_best = best[1]
        theta = best[2]
        hist.append(dict(iter=it, val_obj=best[0], ridge=lam_best, t=time.perf_counter() - t0))
    a, b = split_coef(theta, K, L, q)
    cand = RichCandidate(mkt, xva, pay, rb, q, a, b, c, anchored, f"PolyLSQ-deg{deg}")
    info = dict(fit_time_s=time.perf_counter() - t0, n_col=n_col, n_features=nf, K_spatial=K, time_degree=q,
                ridge=lam_best, iters=len(hist), history=hist, anchored=anchored)
    return cand, info
