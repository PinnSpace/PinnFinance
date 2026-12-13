"""
Breeden-Litzenberger-factorized Dirac-Frenkel TDVP solver (core library).

Factorization:  p(t, x, y) = p_mkt(t, x) * q_theta(t, y | x)     (y = scaled factors yt_k = Y_k / s_k(t))

q_theta(t, . | x) = sum_j pi_j(z) N(mu_j(z), C_j(z) C_j(z)^T),  z = x / (sigma_ref sqrt t),
with mu_j, log diag C_j, offdiag C_j, logits pi_j all Chebyshev expansions in z (coefficients theta(t)).

Exact closed forms (no Monte Carlo):
    m_f(t,x) = E_q[exp(2 eta psi) | x] e^{-2 eta^2 V_t} = sum_j pi_j exp(lam_t.mu_j + |C_j^T lam_t|^2 / 2) e^{-2 eta^2 V_t}
    L_theta(t,x) = sigma_Dup(t,x) / (sigma0 sqrt(m_f(t,x)))
    g(t,x,y)   = exp(lam_t.y) / E_q[exp(lam_t.y) | x]            (so  int g q dy = 1)

BL-factorized conditional evolution (derived in REPORT_H3.md, verified against the grid FP in bl_tdvp_solver.py):
    d_t q = G_BL[q] = 1/2 D d_xx(g q) + (D_x + (s + 1/2) D) d_x(g q) + tau (g - 1) q
                    + sum_k kt_k d_k(y_k q) + 1/2 sum_kl Dt_kl d_kl q
                    + sum_k c_k d_k[ d_x(sigma_D sqrt(g) q) + s sigma_D sqrt(g) q ]
    D = sigma_Dup^2,  s = d_x log p_mkt,  h = d_xx log p_mkt,
    tau = d_t log p_mkt = 1/2 D_xx + (s + 1/2) D_x + 1/2 (h + s^2 + s) D      (Dupire FP identity)
Every coefficient is a smooth O(1) market log-derivative; p_mkt itself never appears -> no tail underflow.

TDVP (McLachlan / Dirac-Frenkel in the Fisher-Rao metric, uniform weight in z):
    theta_dot = argmin  int dz  E_q[ (grad_theta log q . theta_dot - R)^2 ],
    R = G_BL[q]/q + x d_x log q / (2t)     (moving-frame correction, z = x / (sigma_ref sqrt t))
Quadrature: Gauss-Legendre in z  x  per-component tensor Gauss-Hermite in y  (deterministic).
"""
from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import logsumexp

from lsv_setup import T0, FactorModel, copula_u, graded_times

jax.config.update("jax_enable_x64", True)


def _tensor_gh(n: int, m: int):
    xi, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / math.sqrt(2 * math.pi)
    grids = np.meshgrid(*([xi] * m), indexing="ij")
    wg = np.meshgrid(*([w] * m), indexing="ij")
    XI = np.stack([g.ravel() for g in grids], axis=1)
    W = np.prod(np.stack([g.ravel() for g in wg], axis=1), axis=1)
    return XI, W


class BLTDVP:
    def __init__(self, model: FactorModel, eta: float, market, K: int = 2, nb: int = 12,
                 z_range=(-6.5, 4.0), n_z: int = 48, n_gh: int | None = None, sigma_ref: float = 0.2,
                 t0: float = T0, delta: float = 0.3, ridge: float = 1e-9):
        self.model, self.eta, self.market = model, eta, market
        m = model.m
        self.m, self.K, self.nb = m, K, nb
        self.zlo, self.zhi = z_range
        self.sigma_ref, self.t0, self.delta, self.ridge = sigma_ref, t0, delta, ridge
        self.n_gh = n_gh or {1: 12, 2: 7, 3: 5}[m]
        self.nod = m * (m - 1) // 2
        self.sizes = [K * nb * m, K * nb * m, K * nb * self.nod, (K - 1) * nb]
        self.P = int(sum(self.sizes))
        gz, gw = np.polynomial.legendre.leggauss(n_z)
        self.z_nodes = 0.5 * (self.zhi - self.zlo) * gz + 0.5 * (self.zhi + self.zlo)
        self.wz = 0.5 * (self.zhi - self.zlo) * gw / (self.zhi - self.zlo)   # uniform probability weight in z
        self.n_z = n_z
        XI, WG = _tensor_gh(self.n_gh, m)
        self.XI, self.WG = jnp.asarray(XI), jnp.asarray(WG)
        self.G = XI.shape[0]
        self.kappa = jnp.asarray(model.kappa)
        self.rho = jnp.asarray(model.rho)
        self.Dy = jnp.asarray(model.Dy)
        self.lam = jnp.asarray(model.lam(eta))
        self.tril = np.tril_indices(m, -1)
        self._build()

    # ------------------------------------------------------------------ parametrization
    def unpack(self, th):
        K, nb, m = self.K, self.nb, self.m
        i0 = 0
        out = []
        for sz, shp in zip(self.sizes, [(K, nb, m), (K, nb, m), (K, nb, self.nod), (K - 1, nb)]):
            out.append(th[i0:i0 + sz].reshape(shp))
            i0 += sz
        return out

    def pack(self, mu, ld, od, al):
        return jnp.concatenate([jnp.ravel(mu), jnp.ravel(ld), jnp.ravel(od), jnp.ravel(al)])

    def cheb(self, z):
        zh = (2.0 * z - (self.zlo + self.zhi)) / (self.zhi - self.zlo)
        Ts = [jnp.ones_like(zh), zh]
        for _ in range(2, self.nb):
            Ts.append(2.0 * zh * Ts[-1] - Ts[-2])
        return jnp.stack(Ts[: self.nb], axis=-1)

    def comp(self, th, z):
        mu_c, ld_c, od_c, al_c = self.unpack(th)
        B = self.cheb(z)
        mu = jnp.einsum("kbm,b->km", mu_c, B)
        ld = jnp.einsum("kbm,b->km", ld_c, B)
        logits = jnp.concatenate([jnp.zeros(1), al_c @ B])
        logpi = logits - logsumexp(logits)
        C = jax.vmap(jnp.diag)(jnp.exp(ld))
        if self.nod:
            od = jnp.einsum("kbo,b->ko", od_c, B)
            C = C.at[:, self.tril[0], self.tril[1]].set(od)
        return logpi, mu, C, ld

    # time-dependent coefficients of the scaled-factor dynamics
    def coefs(self, t):
        s = jnp.sqrt(1.0 - jnp.exp(-2.0 * self.kappa * t))
        kt = self.kappa / s ** 2
        ck = self.rho * jnp.sqrt(2.0 * self.kappa) / s
        Dt = self.Dy / jnp.outer(s, s)
        lt = self.lam * s
        return kt, ck, Dt, lt

    def ell(self, th, x, y, t):
        z = x / (self.sigma_ref * jnp.sqrt(t))
        logpi, mu, C, ld = self.comp(th, z)

        def lognorm(muj, Cj, ldj):
            w = solve_triangular(Cj, y - muj, lower=True)
            return -0.5 * jnp.dot(w, w) - jnp.sum(ldj) - 0.5 * self.m * math.log(2 * math.pi)

        return logsumexp(logpi + jax.vmap(lognorm)(mu, C, ld))

    def lse(self, th, x, t):
        """log E_q[exp(lam_t . y) | x]."""
        z = x / (self.sigma_ref * jnp.sqrt(t))
        logpi, mu, C, ld = self.comp(th, z)
        lt = self.coefs(t)[3]
        v = logpi + mu @ lt + 0.5 * jnp.sum(jnp.einsum("kab,a->kb", C, lt) ** 2, axis=1)
        return logsumexp(v)

    # ------------------------------------------------------------------ RHS
    def _build(self):
        m = self.m
        ell = self.ell
        grad_th = jax.grad(ell, argnums=0)

        def ell_xy(xy, th, t):
            return ell(th, xy[0], xy[1:], t)

        g_xy = jax.grad(ell_xy)
        h_xy = jax.hessian(ell_xy)
        lse_x = jax.grad(self.lse, argnums=1)
        lse_xx = jax.grad(lse_x, argnums=1)

        def node_R(th, x, y, t, mk, lsev):
            D, Dx, Dxx, s, h, tau = mk
            L0, L1, L2 = lsev
            kt, ck, Dt, lt = self.coefs(t)
            xy = jnp.concatenate([jnp.atleast_1d(x), y])
            gr = g_xy(xy, th, t)
            H = h_xy(xy, th, t)
            lx, ly = gr[0], gr[1:]
            lxx, lxy, lyy = H[0, 0], H[0, 1:], H[1:, 1:]
            lg = jnp.dot(lt, y) - L0
            lg = jnp.minimum(lg, 60.0)
            gv = jnp.exp(lg)
            p1x = -L1 + lx
            p1xx = -L2 + lxx
            dgq = gv * p1x
            d2gq = gv * (p1xx + p1x ** 2)
            xterm = 0.5 * D * d2gq + (Dx + (s + 0.5) * D) * dgq + tau * (gv - 1.0)
            p2x = Dx / (2.0 * D) - 0.5 * L1 + lx
            p2y = 0.5 * lt + ly
            vq = jnp.sqrt(D * gv)
            cross = jnp.sum(ck * vq * (p2y * (p2x + s) + lxy))
            yterm = jnp.sum(kt * (1.0 + y * ly)) + 0.5 * jnp.sum(Dt * (lyy + jnp.outer(ly, ly)))
            G = xterm + cross + yterm
            return G + x * lx / (2.0 * t), G

        self._node_R = node_R

        def nodes(th, t):
            xz = jnp.asarray(self.z_nodes) * self.sigma_ref * jnp.sqrt(t)
            logpi, mu, C, ld = jax.vmap(lambda z: self.comp(th, z))(jnp.asarray(self.z_nodes))
            y = mu[:, :, None, :] + jnp.einsum("zkab,gb->zkga", C, self.XI)
            w = jnp.exp(logpi)[:, :, None] * self.WG[None, None, :]
            nz, K, G = self.n_z, self.K, self.G
            xs = jnp.repeat(xz, K * G)
            return xz, xs, y.reshape(nz * K * G, m), w.reshape(nz, K * G)

        def rhs(th, t, mk):
            xz, xs, ys, w = nodes(th, t)
            nz, KG = self.n_z, self.K * self.G
            L0 = jax.vmap(lambda x: self.lse(th, x, t))(xz)
            L1 = jax.vmap(lambda x: lse_x(th, x, t))(xz)
            L2 = jax.vmap(lambda x: lse_xx(th, x, t))(xz)
            mkr = jnp.repeat(mk, KG, axis=0)
            lsev = jnp.stack([jnp.repeat(L0, KG), jnp.repeat(L1, KG), jnp.repeat(L2, KG)], axis=1)
            J = jax.vmap(grad_th, in_axes=(None, 0, 0, None))(th, xs, ys, t)
            R, Graw = jax.vmap(lambda x, y, mm, ll: node_R(th, x, y, t, mm, ll))(xs, ys, mkr, lsev)
            J = J.reshape(nz, KG, self.P)
            R = R.reshape(nz, KG)
            Jc = J - jnp.sum(w[..., None] * J, axis=1, keepdims=True)
            Rc = R - jnp.sum(w * R, axis=1, keepdims=True)
            sw = jnp.sqrt(w * jnp.asarray(self.wz)[:, None])
            A = (sw[..., None] * Jc).reshape(nz * KG, self.P)
            b = (sw * Rc).reshape(nz * KG)
            M = A.T @ A
            F = A.T @ b
            eps = self.ridge * jnp.trace(M) / self.P
            thd = jnp.linalg.solve(M + eps * jnp.eye(self.P), F)
            res = jnp.sqrt(jnp.sum((A @ thd - b) ** 2) / jnp.maximum(jnp.sum(b ** 2), 1e-300))
            return thd, res

        self.rhs = jax.jit(rhs)

        def lev(th, t, x, D):
            L0 = jax.vmap(lambda xx: self.lse(th, xx, t))(x)
            V = self._var_psi(t)
            mf = jnp.exp(L0 - 2.0 * self.eta ** 2 * V)
            return jnp.sqrt(D / (self.model.sigma0 ** 2 * mf)), L0

        self._lev = jax.jit(lev)

        def cond_moments(th, t, x):
            z = x / (self.sigma_ref * jnp.sqrt(t))
            logpi, mu, C, ld = jax.vmap(lambda zz: self.comp(th, zz))(z)
            pi = jnp.exp(logpi)
            mean = jnp.einsum("nk,nkm->nm", pi, mu)
            return mean, pi, mu, C

        self.cond_moments = jax.jit(cond_moments)
        self.node_G = jax.jit(jax.vmap(lambda th, x, y, t, mm, ll: node_R(th, x, y, t, mm, ll)[1],
                                       in_axes=(None, 0, 0, None, 0, 0)))
        self.lse_terms = jax.jit(jax.vmap(lambda th, x, t: jnp.stack([self.lse(th, x, t), lse_x(th, x, t),
                                                                      lse_xx(th, x, t)]),
                                          in_axes=(None, 0, None)))
        self.ell_v = jax.jit(jax.vmap(self.ell, in_axes=(None, 0, 0, None)))

    def _var_psi(self, t):
        kk = self.kappa
        ks = kk[:, None] + kk[None, :]
        C = jnp.asarray(self.model.R) * 2.0 * jnp.sqrt(jnp.outer(kk, kk)) / ks * (1.0 - jnp.exp(-ks * t))
        w = jnp.asarray(self.model.wv)
        return self.model.omega0 ** 2 * w @ C @ w

    # ------------------------------------------------------------------ market at nodes
    def market_nodes(self, t, x=None):
        x = self.z_nodes * self.sigma_ref * math.sqrt(t) if x is None else x
        return np.stack(self.market.bundle(t, x), axis=1)

    # ------------------------------------------------------------------ initial condition
    def init_theta(self):
        m, K, nb = self.m, self.K, self.nb
        t0 = self.t0
        zf = np.cos(np.pi * (np.arange(4 * nb) + 0.5) / (4 * nb))
        zf = 0.5 * (self.zhi - self.zlo) * zf + 0.5 * (self.zhi + self.zlo)
        xf = zf * self.sigma_ref * math.sqrt(t0)
        u = copula_u(self.market, t0, xf)
        mean, S = self.model.copula_cond(t0, u)
        s = self.model.sY(t0)
        mt = mean / s
        St = S / np.outer(s, s)
        lt = np.asarray(self.lam) * s
        v = St @ lt / math.sqrt(lt @ St @ lt)
        d = self.delta
        if K == 1:
            offs, Sc = [0.0], St
        elif K == 2:
            offs, Sc = [-d, d], St - d * d * np.outer(v, v)
        else:
            offs = list(np.linspace(-d, d, K))
            Sc = St - np.mean(np.square(offs)) * np.outer(v, v)
        Ch = np.linalg.cholesky(Sc)
        B = np.asarray(self.cheb(jnp.asarray(zf)))
        mu_c = np.zeros((K, nb, m))
        for j in range(K):
            target = mt + offs[j] * v[None, :]
            coef, *_ = np.linalg.lstsq(B, target, rcond=None)
            mu_c[j] = coef
        ld_c = np.zeros((K, nb, m))
        ld_c[:, 0, :] = np.log(np.diag(Ch))
        od_c = np.zeros((K, nb, self.nod))
        if self.nod:
            od_c[:, 0, :] = Ch[self.tril]
        al_c = np.zeros((K - 1, nb))
        fit_err = float(np.max(np.abs(B @ mu_c[0] - (mt + offs[0] * v[None, :]))))
        return jnp.asarray(self.pack(mu_c, ld_c, od_c, al_c)), fit_err

    # ------------------------------------------------------------------ leverage
    def leverage(self, th, t, x):
        x = np.asarray(x, float)
        zc = np.clip(x / (self.sigma_ref * math.sqrt(t)), self.zlo, self.zhi)
        xc = zc * self.sigma_ref * math.sqrt(t)
        D = self.market.D(t, x)
        L, _ = self._lev(th, t, jnp.asarray(xc), jnp.asarray(D))
        return np.asarray(L)

    # ------------------------------------------------------------------ integrator
    def run(self, T: float, g: float = 0.03, dt_max: float = 0.005, record_times=(), x_report=None,
            store_every: int = 1, verbose: bool = False):
        th, fit_err = self.init_theta()
        times = graded_times(self.t0, T, g, dt_max)
        rec, Lrows, trow, res_hist = {}, [], [], []
        t_start = time.time()
        rhs = self.rhs
        mkf = self.market_nodes

        def f(thv, tt):
            return rhs(thv, tt, jnp.asarray(mkf(tt)))

        for n in range(len(times) - 1):
            t, t1 = times[n], times[n + 1]
            dt = t1 - t
            if x_report is not None and n % store_every == 0:
                Lrows.append(self.leverage(th, t, x_report))
                trow.append(t)
            k1, r1 = f(th, t)
            k2, _ = f(th + 0.5 * dt * k1, t + 0.5 * dt)
            k3, _ = f(th + 0.5 * dt * k2, t + 0.5 * dt)
            k4, _ = f(th + dt * k3, t1)
            th = th + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            res_hist.append(float(r1))
            if not np.all(np.isfinite(np.asarray(th))):
                raise FloatingPointError(f"TDVP blew up at t={t1:.4f}")
            for r in record_times:
                if abs(t1 - r) < 1e-9:
                    rec[float(r)] = np.asarray(th)
            if verbose and n % 50 == 0:
                print(f"    t={t1:.4f} residual={float(r1):.3e} elapsed={time.time()-t_start:.1f}s")
        if x_report is not None:
            Lrows.append(self.leverage(th, times[-1], x_report))
            trow.append(times[-1])
        return dict(theta=np.asarray(th), times=times, rec=rec, L_hist=np.array(Lrows) if Lrows else None,
                    t_hist=np.array(trow) if trow else None, residual=np.array(res_hist),
                    cpu=time.time() - t_start, init_fit_err=fit_err)
