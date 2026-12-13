"""Multi-asset GBM market, bilateral CVA/DVA/FVA generator with wrong-way risk, payoffs with
closed-form *linear* prices, and clean analytic coarse bounds u_lo <= u* <= u_hi.

PDE (value to the bank, risk-neutral, collateral rate r):
    d_t u + L u - r u + f(x, u) = 0,         u(T, x) = g(x)
    f(x, u) = -alpha_+(x) u^+ + alpha_- u^-
    alpha_+(x) = Delta_s_fund + (1 - R_C) lambda_WWR(x),  lambda_WWR(x) = lambda_0 exp(-gamma (Sbar/S0 - 1))
    alpha_-    = (1 - R_B) lambda_B
f is concave in u iff alpha_+(x) >= alpha_- for all x (checked), hence
    f(x, u) = min_{a in [alpha_-, alpha_+(x)]} (-a u)        (Fenchel / minimax representation).
Imported only after the caller has applied the CPU environment contract.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr


# ----------------------------------------------------------------------------- Black helpers
def black_call(F, K, df, vs):
    vs = np.maximum(vs, 1e-12)
    d1 = (np.log(F / K) + 0.5 * vs * vs) / vs
    return df * (F * ndtr(d1) - K * ndtr(d1 - vs))


def black_put(F, K, df, vs):
    return black_call(F, K, df, vs) - df * (F - K)


# ----------------------------------------------------------------------------- market
class Market:
    """d correlated GBMs (one-factor correlation), exact log-normal stepping."""

    def __init__(self, d, T, r=0.03, q=0.01, S0=100.0, sigma=None, beta=None, sigma_scale=1.0):
        self.d, self.T, self.r = d, float(T), float(r)
        self.q = np.full(d, q)
        self.S0 = np.full(d, S0)
        self.S0_scalar = float(S0)
        self.sigma = (np.linspace(0.18, 0.32, d) if sigma is None else np.asarray(sigma, float)) * sigma_scale
        beta = np.linspace(0.55, 0.80, d) if beta is None else np.asarray(beta, float)
        rho = np.outer(beta, beta)
        np.fill_diagonal(rho, 1.0)
        self.rho = rho
        self.chol = np.linalg.cholesky(rho)
        self.mu = self.r - self.q - 0.5 * self.sigma**2

    def step(self, S, dt, rng):
        Z = rng.standard_normal(S.shape) @ self.chol.T
        return S * np.exp(self.mu * dt + self.sigma * np.sqrt(dt) * Z)

    def sample_marginal(self, x0, t, rng, vol_inflate=1.0):
        """Exact sample of S_t | S_0 = x0 for an array of times t (n,)."""
        n = t.shape[0]
        Z = rng.standard_normal((n, self.d)) @ self.chol.T
        sd = self.sigma * vol_inflate
        return x0[None, :] * np.exp(self.mu[None, :] * t[:, None] + sd[None, :] * np.sqrt(t)[:, None] * Z)

    def describe(self):
        return dict(d=self.d, T=self.T, r=self.r, q=float(self.q[0]), S0=self.S0_scalar,
                    sigma=self.sigma.tolist(), rho_offdiag_range=[float(self.rho[np.triu_indices(self.d, 1)].min()),
                                                                 float(self.rho[np.triu_indices(self.d, 1)].max())])


# ----------------------------------------------------------------------------- XVA generator
class XVA:
    def __init__(self, mkt, dS, lam0, gamma, RC=0.4, lamB=0.01, RB=0.4):
        self.mkt = mkt
        self.dS, self.lam0, self.gamma, self.RC, self.lamB, self.RB = dS, lam0, gamma, RC, lamB, RB
        self.am = (1.0 - RB) * lamB
        self.sup_ap = dS + (1.0 - RC) * lam0 * np.exp(gamma)   # Sbar >= 0  =>  lambda_WWR <= lam0 e^gamma
        self.inf_ap = dS                                         # lambda_WWR -> 0 as Sbar -> inf
        if self.inf_ap < self.am:
            raise ValueError("generator not concave: need Delta_s >= (1-R_B) lambda_B")

    def alpha_plus(self, S):
        sbar = S.mean(axis=-1) / self.mkt.S0_scalar
        return self.dS + (1.0 - self.RC) * self.lam0 * np.exp(-self.gamma * (sbar - 1.0))

    def f(self, S, u, ap=None):
        ap = self.alpha_plus(S) if ap is None else ap
        return -ap * np.maximum(u, 0.0) + self.am * np.maximum(-u, 0.0)

    def describe(self):
        return dict(Delta_s=self.dS, lambda0=self.lam0, gamma=self.gamma, R_C=self.RC, lambda_B=self.lamB,
                    R_B=self.RB, alpha_minus=self.am, sup_alpha_plus=float(self.sup_ap))


# ----------------------------------------------------------------------------- payoffs
class BasketSwap:
    """g1 = omega (sum_i w_i S_i - K), K = ATM basket forward (linear value 0 at t=0).

    omega = -1: the bank pays the basket (receives K); its exposure is positive when the market
    falls, i.e. exactly when lambda_WWR (rising as Sbar falls) is high -> genuine wrong-way risk.
    """

    def __init__(self, mkt, omega=-1.0):
        self.mkt, self.omega = mkt, float(omega)
        self.w = np.full(mkt.d, 1.0 / mkt.d)
        T = mkt.T
        self.K = float(np.sum(self.w * mkt.S0 * np.exp((mkt.r - mkt.q) * T)))
        self.name = f"basket_swap(omega={omega:+.0f})"

    def g(self, S):
        return self.omega * (S @ self.w - self.K)

    def m(self, t, S):
        """Linear price e^{-r tau} E[g | S_t = S] (closed form)."""
        tau = np.asarray(self.mkt.T - t, float)
        tcol = tau[..., None]
        return self.omega * ((S * np.exp(-self.mkt.q * tcol)) @ self.w - self.K * np.exp(-self.mkt.r * tau))

    def neg_upper(self, t, S):
        """Upper bound on e^{-r tau} E[g^- | S_t = S] via (sum w_i (X_i))^+ <= sum w_i X_i^+ with
        forward-proportional strike split sum_i w_i K_i = K."""
        mk = self.mkt
        tau = mk.T - t
        F = S * np.exp((mk.r - mk.q) * tau)
        Ki = self.K * F / (F @ self.w)[:, None]
        df = np.exp(-mk.r * tau)
        vs = mk.sigma * np.sqrt(tau)
        if self.omega > 0:
            return (black_put(F, Ki, df, vs)) @ self.w
        return (black_call(F, Ki, df, vs)) @ self.w


class MaxSpread:
    """g2 = omega (max(S1, S2) - mean(S3..Sd) - K0), K0 tuned so the linear value is 0 at t=0.

    The linear price is available through Margrabe's exchange-option formula
    (max(S1,S2) = S2 + (S1-S2)^+), but g2^+ / g2^- (spread of a max against a basket) have no
    closed form, so the coarse band and every nonlinear quantity must be approximated.
    """

    def __init__(self, mkt, omega=-1.0):
        assert mkt.d >= 3
        self.mkt, self.omega = mkt, float(omega)
        s1, s2 = mkt.sigma[0], mkt.sigma[1]
        self.sx = np.sqrt(s1**2 + s2**2 - 2 * mkt.rho[0, 1] * s1 * s2)
        self.K0 = 0.0
        T = mkt.T
        mx0 = self._max_price(0.0, mkt.S0[None, :])[0]
        rest0 = np.mean(mkt.S0[2:] * np.exp(-mkt.q[2:] * T))
        self.K0 = float((mx0 - rest0) * np.exp(mkt.r * T))
        self.name = f"max_spread(omega={omega:+.0f})"

    def _max_price(self, t, S):
        mk = self.mkt
        tau = np.asarray(mk.T - t, float)
        a = S[:, 0] * np.exp(-mk.q[0] * tau)
        b = S[:, 1] * np.exp(-mk.q[1] * tau)
        vs = np.maximum(self.sx * np.sqrt(np.maximum(tau, 0.0)), 1e-12)
        d1 = (np.log(a / b) + 0.5 * vs * vs) / vs
        return b + a * ndtr(d1) - b * ndtr(d1 - vs)

    def g(self, S):
        return self.omega * (np.maximum(S[:, 0], S[:, 1]) - S[:, 2:].mean(axis=1) - self.K0)

    def m(self, t, S):
        mk = self.mkt
        tau = np.asarray(mk.T - t, float)
        rest = (S[:, 2:] * np.exp(-mk.q[2:] * tau[..., None])).mean(axis=1)
        return self.omega * (self._max_price(t, S) - rest - self.K0 * np.exp(-mk.r * tau))

    def neg_upper(self, t, S):
        mk = self.mkt
        tau = mk.T - t
        F = S * np.exp((mk.r - mk.q) * tau)
        df = np.exp(-mk.r * tau)
        vs = mk.sigma * np.sqrt(tau)
        k_rest = F[:, 2:]
        k0 = self.K0 + k_rest.mean(axis=1)
        if self.omega > 0:
            # (K0 + A - M)^+ <= (k0 - S_j)^+ + mean_i (S_i - k_i)^+,  j in {1,2}: take the min
            calls = black_call(F[:, 2:], k_rest, df, vs[2:]).mean(axis=1)
            p1 = black_put(F[:, 0], k0, df, vs[0])
            p2 = black_put(F[:, 1], k0, df, vs[1])
            return np.minimum(p1, p2) + calls
        # (M - A - K0)^+ <= sum_j (S_j - A - K0)^+ <= sum_j [(S_j - k0)^+ + mean_i (k_i - S_i)^+]
        puts = black_put(F[:, 2:], k_rest, df, vs[2:]).mean(axis=1)
        c1 = black_call(F[:, 0], k0, df, vs[0])
        c2 = black_call(F[:, 1], k0, df, vs[1])
        return c1 + c2 + 2.0 * puts


# ----------------------------------------------------------------------------- coarse bounds / band
def coarse_bounds(xva, pay, t, S, m=None):
    """u_lo <= u* <= u_hi, closed form, no candidate needed.

    u_hi: constant policies c in [alpha_-, inf alpha_+] are admissible, so u* <= e^{-c tau} m.
    u_lo: comparison with the constant-coefficient problem alpha_+ == sup alpha_+ (f >= f_tilde), whose
          solution dominates the zero-anchor Ito lower bound e^{-abar tau}(m + P) - e^{-am tau} P,
          which is decreasing in P = e^{-r tau}E[g^-] -> replace P by the analytic upper bound.
    """
    tau = xva.mkt.T - t
    m = pay.m(t, S) if m is None else m
    u_hi = np.where(m > 0, np.exp(-xva.inf_ap * tau) * m, np.exp(-xva.am * tau) * m)
    if tau <= 0:
        return pay.g(S), pay.g(S)
    P = pay.neg_upper(t, S)
    u_lo = np.exp(-xva.sup_ap * tau) * (m + P) - np.exp(-xva.am * tau) * P
    return u_lo, u_hi


def band_alphas(u_theta, pos_cert, neg_cert, ap, am):
    """Exact linearisation slope where the signs of u* (certified) and u_theta agree."""
    sp = pos_cert & (u_theta >= 0.0)
    sm = neg_cert & (u_theta <= 0.0)
    bmin = np.where(sp, ap, am)
    bmax = np.where(sm, am, ap)
    return bmin, bmax


# ----------------------------------------------------------------------------- regimes
REGIMES = {
    # Regime A (mild): no WWR, 100 bps funding
    "A": dict(T=1.0, dS=0.0100, lam0=0.00, gamma=0.0),
    # Regime B (strong XVA + WWR): 250 bps funding, lambda0 = 300 bps, gamma = 3
    "B": dict(T=5.0, dS=0.0250, lam0=0.03, gamma=3.0),
    # Regime C (stress): 10y, strong WWR + funding, Lambda = E[alpha_max] T in [0.5, 2]
    "C": dict(T=10.0, dS=0.0400, lam0=0.06, gamma=3.0),
}
N_STEPS = {1.0: 20, 2.0: 24, 3.0: 30, 5.0: 40, 10.0: 50}


def build(regime, d, payoff, omega=-1.0, sigma_scale=1.0, overrides=None):
    p = dict(REGIMES[regime]) if isinstance(regime, str) else dict(regime)
    if overrides:
        p.update(overrides)
    mkt = Market(d, p["T"], sigma_scale=sigma_scale)
    xva = XVA(mkt, p["dS"], p["lam0"], p["gamma"])
    pay = BasketSwap(mkt, omega) if payoff == "g1" else MaxSpread(mkt, omega)
    return mkt, xva, pay
