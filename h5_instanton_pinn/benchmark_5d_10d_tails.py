"""H5 Part 2 -- 5D & 10D correlated stochastic-vol crash tails: WKB log-PINN + Doob h-transform IS vs
classical baselines (vanilla MC, constant-drift saddlepoint IS, Freidlin-Wentzell instanton-shift IS with CE
refinement, mixture-of-instantons IS) and constant-vol Gaussian-copula proxy.

Model (one-factor Bergomi variance + d correlated equity spots, Euler skeleton on NSTEP steps; the skeleton IS
the model, so every IS estimator below is EXACTLY unbiased for it -- Gaussian mean shifts with exact LR):
    V_t   = xi0 * exp(eta*Y_t - 0.5*eta^2*h(t)),  h(t)=(1-exp(-2 kap t))/(2 kap),  dY = -kap*Y dt + dB
    dX_i  = (r - 0.5 beta_i^2 V_t) dt + beta_i sqrt(V_t) dW_i,     X_i = log(S_i/S_i0)
    corr(W_i,W_j)=rho, corr(W_i,B)=rho_sv (leverage)
Payoffs (unit notional):  basket crash digital 1{mean_i S_i(T)/S_i0 < K_B};  worst-of crash put (K_W - min_i S_i/S_i0)^+.

Stages (each invocation <= 2.5 min CPU, single thread):
    python benchmark_5d_10d_tails.py classical --dim 5 --payoff basket
    python benchmark_5d_10d_tails.py pinn      --dim 5 --payoff basket
    python benchmark_5d_10d_tails.py vanilla   --dim 5 --payoff basket
    ... (dims 5,10; payoffs basket, worst)
    python benchmark_5d_10d_tails.py report
"""
import os, sys, gc
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import configure_cpu, get_rss_mb, WelfordAccumulator, setup_style
configure_cpu(threads=1, enable_x64=True)

import argparse
import json
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import optax
from scipy.optimize import minimize

from shared import OKABE_ITO

OUT = Path(__file__).resolve().parent
PARTS = OUT / "parts"
PARTS.mkdir(exist_ok=True)
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
F32 = jnp.float32

# ----------------------------------------------------------------------------- global model constants
T, R, NSTEP = 0.25, 0.03, 50
DT = T / NSTEP
SQDT = float(np.sqrt(DT))
DISC = float(np.exp(-R * T))
XI0, ETA, KAPPA, RHO_SV, RHO = 0.04, 1.8, 2.0, -0.6, 0.5
CHUNK = 10_000
N_MC = 100_000
N_IS = 100_000
A_CAP = 4.0                          # cap on |noise shift per step| (predictable => unbiasedness preserved)

STRIKES = {(5, "basket"): 0.50, (10, "basket"): 0.50, (5, "worst"): 0.30, (10, "worst"): 0.30}   # calibrated: P(crash) ~ 1e-6..1e-5 under SV


def h_fun(t):
    return (1.0 - np.exp(-2 * KAPPA * t)) / (2 * KAPPA) if isinstance(t, float) else \
        (1.0 - jnp.exp(-2 * KAPPA * t)) / (2 * KAPPA)


class Model:
    def __init__(self, d, eta=ETA):
        self.d = d
        self.eta = float(eta)
        self.beta = np.linspace(0.85, 1.2, d)
        C = np.empty((d + 1, d + 1))
        C[0, 0] = 1.0
        C[0, 1:] = C[1:, 0] = RHO_SV
        C[1:, 1:] = RHO
        np.fill_diagonal(C[1:, 1:], 1.0)
        self.C = C
        self.L = np.linalg.cholesky(C)
        self.Lj = jnp.asarray(self.L)
        self.betaj = jnp.asarray(self.beta)

    def V(self, t, y):
        return XI0 * jnp.exp(self.eta * y - 0.5 * self.eta ** 2 * h_fun(t))

    def step(self, k, y, x, xi):
        """Euler step; xi: (..., d+1) independent P-noise."""
        t = k * DT
        V = self.V(t, y)
        e = xi @ self.Lj.T
        y_new = y - KAPPA * y * DT + SQDT * e[..., 0]
        sv = jnp.sqrt(V)[..., None]
        x_new = x + (R - 0.5 * self.betaj ** 2 * V[..., None]) * DT + self.betaj * sv * SQDT * e[..., 1:]
        return y_new, x_new


class Payoff:
    def __init__(self, kind, K, d):
        self.kind, self.K, self.d = kind, float(K), d
        self.k = float(np.log(K))

    # exact payoff (used by every estimator)
    def f(self, x):
        if self.kind == "basket":
            stat = jax.scipy.special.logsumexp(x, axis=-1) - np.log(self.d)
            return jnp.where(stat < self.k, 1.0, 0.0)
        m = jnp.min(x, axis=-1)
        return jnp.maximum(self.K - jnp.exp(m), 0.0)

    def event(self, x):
        if self.kind == "basket":
            return self.f(x)
        return jnp.where(jnp.min(x, axis=-1) < self.k, 1.0, 0.0)

    # smooth statistic used by the PINN proxy / saddlepoint
    def stat(self, x, eps_m=0.005):
        if self.kind == "basket":
            return jax.scipy.special.logsumexp(x, axis=-1) - np.log(self.d)
        return -eps_m * jax.scipy.special.logsumexp(-x / eps_m, axis=-1)


# ----------------------------------------------------------------------------- estimators (exact discrete Girsanov)
def make_sim(model, payoff, kind, S=None, logpi=None, drift=None, record=False):
    """kind: 'shift' (deterministic per-step noise shift S (N,d+1)), 'mix' (mixture of shifts S (M,N,d+1)),
    'pinn' (state-feedback noise shift drift(k,y,x)->(n,d+1))."""
    d = model.d

    if kind == "shift":
        def chunk(key, n, Sj, infl=1.0):
            def body(carry, k):
                y, x, lw, key = carry
                key, sk = jax.random.split(key)
                Z = jax.random.normal(sk, (n, d + 1)) * infl
                a = jnp.broadcast_to(Sj[k], (n, d + 1))
                xi = Z + a
                lw = lw - jnp.sum(a * Z, axis=-1) - 0.5 * jnp.sum(a * a, axis=-1)
                y2, x2 = model.step(k, y, x, xi)
                out = (y, payoff.stat(x)) if record else None
                return (y2, x2, lw, key), out
            (yT, xT, lw, _), rec = jax.lax.scan(body, (jnp.zeros(n), jnp.zeros((n, d)), jnp.zeros(n), key),
                                                jnp.arange(NSTEP))
            w = jnp.exp(lw)
            y_out = DISC * payoff.f(xT) * w
            e_out = payoff.event(xT) * w
            if record:
                ys, ss = rec
                ys = jnp.concatenate([ys, yT[None]], 0)
                ss = jnp.concatenate([ss, payoff.stat(xT)[None]], 0)
                return y_out, e_out, (ys, ss, xT)
            return y_out, e_out
        jf = jax.jit(chunk, static_argnums=(1,))
        if S is None:
            return jf
        Sj = jnp.asarray(S)
        return lambda key, n, infl=1.0: jf(key, n, Sj, infl)

    def chunk(key, n, infl=1.0):
        key, kc = jax.random.split(key)
        if kind == "mix":
            Sj = jnp.asarray(S)
            comp = jax.random.categorical(kc, jnp.asarray(logpi), shape=(n,))
            M = Sj.shape[0]
            acc0 = jnp.zeros((n, M))
        else:
            acc0 = jnp.zeros((n, 1))

        def body(carry, k):
            y, x, lw, acc, key = carry
            key, sk = jax.random.split(key)
            Z = jax.random.normal(sk, (n, d + 1)) * infl
            if kind == "mix":
                a = Sj[comp, k]
            else:
                a = drift(k, y, x)
                nrm = jnp.sqrt(jnp.sum(a * a, axis=-1, keepdims=True))
                a = a * jnp.minimum(1.0, A_CAP / jnp.maximum(nrm, 1e-12))
            xi = Z + a
            if kind == "mix":
                acc = acc + xi @ Sj[:, k].T
            else:
                lw = lw - jnp.sum(a * Z, axis=-1) - 0.5 * jnp.sum(a * a, axis=-1)
            y2, x2 = model.step(k, y, x, xi)
            out = (y, payoff.stat(x)) if record else None
            return (y2, x2, lw, acc, key), out

        init = (jnp.zeros(n), jnp.zeros((n, d)), jnp.zeros(n), acc0, key)
        (yT, xT, lw, acc, _), rec = jax.lax.scan(body, init, jnp.arange(NSTEP))
        if kind == "mix":
            half = 0.5 * jnp.sum(Sj ** 2, axis=(1, 2))
            lw = -jax.scipy.special.logsumexp(jnp.asarray(logpi) + acc - half, axis=-1)
        w = jnp.exp(lw)
        y_out = DISC * payoff.f(xT) * w
        e_out = payoff.event(xT) * w
        if record:
            ys, ss = rec
            ys = jnp.concatenate([ys, yT[None]], 0)
            ss = jnp.concatenate([ss, payoff.stat(xT)[None]], 0)
            return y_out, e_out, (ys, ss, xT)
        return y_out, e_out
    return jax.jit(chunk, static_argnums=(1,))


def run_estimator(sim, n_paths, seed, chunk=CHUNK):
    key = jax.random.PRNGKey(seed)
    out = sim(jax.random.PRNGKey(seed + 999_999), chunk)
    jax.block_until_ready(out)
    acc, acc_e = WelfordAccumulator(), WelfordAccumulator()
    s1 = s2 = s2mc = 0.0
    maxy, hits = 0.0, 0
    t0 = time.process_time()
    for i in range(n_paths // chunk):
        key, sk = jax.random.split(key)
        y, e = sim(sk, chunk)
        y, e = np.asarray(y), np.asarray(e)
        acc.update(y); acc_e.update(e)
        s1 += float(y.sum()); s2 += float((y * y).sum())
        # E_P[Y_mc^2] = E_Q[(disc f)^2 w]: since y = disc f w -> y^2 / w ; need w: w = e / 1{event}
        hits += int(np.count_nonzero(y))
        maxy = max(maxy, float(y.max()))
    cpu = time.process_time() - t0
    mean, se, var = float(acc.mean), float(acc.se), float(acc.variance)
    return dict(mean=mean, se=se, var_per_path=var, rel_var=var / mean ** 2 if mean > 0 else float("inf"),
                n_paths=acc.count, hits=hits, ess=(s1 ** 2 / s2 if s2 > 0 else 0.0),
                ess_fraction=(s1 ** 2 / s2 / acc.count if s2 > 0 else 0.0),
                max_weight_share=(maxy / s1 if s1 > 0 else float("nan")),
                event_prob=float(acc_e.mean) / 1.0, event_prob_se=float(acc_e.se),
                cpu_s=cpu, cpu_per_path_us=1e6 * cpu / acc.count)


def mc_second_moment(model, payoff, S, seed, n=50_000, logpi=None):
    """E_P[(disc f)^2] estimated by IS with shift S or mixture (S, logpi) (needed for vanilla-MC variance of the put)."""
    d = model.d
    is_mix = logpi is not None

    def chunk(key, n):
        key, kc = jax.random.split(key)
        if is_mix:
            Sj = jnp.asarray(S)
            comp = jax.random.categorical(kc, jnp.asarray(logpi), shape=(n,))
            acc0 = jnp.zeros((n, Sj.shape[0]))
        else:
            acc0 = jnp.zeros((n, 1))

        def body(carry, k):
            y, x, lw, acc, key = carry
            key, sk = jax.random.split(key)
            Z = jax.random.normal(sk, (n, d + 1))
            if is_mix:
                a = Sj[comp, k]
                xi = Z + a
                acc = acc + xi @ Sj[:, k].T
            else:
                a = jnp.asarray(S)[k]
                xi = Z + a
                lw = lw - Z @ a - 0.5 * jnp.sum(a * a)
            y2, x2 = model.step(k, y, x, xi)
            return (y2, x2, lw, acc, key), None
        (yT, xT, lw, acc, _), _ = jax.lax.scan(body, (jnp.zeros(n), jnp.zeros((n, d)), jnp.zeros(n), acc0, key),
                                               jnp.arange(NSTEP))
        if is_mix:
            half = 0.5 * jnp.sum(Sj ** 2, axis=(1, 2))
            lw = -jax.scipy.special.logsumexp(jnp.asarray(logpi) + acc - half, axis=-1)
        return (DISC * payoff.f(xT)) ** 2 * jnp.exp(lw)
    f = jax.jit(chunk, static_argnums=(1,))
    acc = WelfordAccumulator()
    key = jax.random.PRNGKey(seed)
    for i in range(n // CHUNK):
        key, sk = jax.random.split(key)
        acc.update(np.asarray(f(sk, CHUNK)))
    return float(acc.mean), float(acc.se)


def log_softplus_safe(u):
    safe_u = jnp.maximum(u, -30.0)
    return jnp.where(u < -30.0, u, jnp.log(jax.nn.softplus(safe_u)))


def log_put_smooth(K, k, ell, eps_p=0.03):
    """Overflow/underflow-safe smooth log(K - exp(ell))^+ matching exact put ITM and linear OTM."""
    u = (k - ell) / eps_p
    z = eps_p * jax.nn.softplus(u)
    log_z = jnp.log(eps_p) + log_softplus_safe(u)
    z_safe = jnp.maximum(z, 1e-4)
    corr = jnp.where(z < 1e-4, -0.5 * z + (z * z) / 24.0,
                     jnp.log(-jnp.expm1(-z_safe)) - jnp.log(z_safe))
    return jnp.log(K) + log_z + corr


# ----------------------------------------------------------------------------- saddlepoint / FW instanton
def terminal_logpayoff_smooth(payoff, x, asset=None):
    """smooth log-payoff used for the mode (GHS / FW) optimisation."""
    if asset is not None:
        st = x[asset]
    else:
        st = payoff.stat(x)
    if payoff.kind == "basket":
        return jax.nn.log_sigmoid((payoff.k - st) / 0.003)
    return log_put_smooth(payoff.K, payoff.k, st, eps_p=0.008)


def path_from_noise(model, Xi):
    """deterministic Euler map: noise path (N,d+1) -> states (N+1) of y and x."""
    def body(carry, k):
        y, x = carry
        y2, x2 = model.step(k, y, x, Xi[k])
        return (y2, x2), (y2, x2)
    (yT, xT), (ys, xs) = jax.lax.scan(body, (jnp.asarray(0.0), jnp.zeros(model.d)), jnp.arange(NSTEP))
    return (jnp.concatenate([jnp.zeros(1), ys]), jnp.concatenate([jnp.zeros((1, model.d)), xs], 0))


def solve_instanton(model, payoff, asset=None, const=False, x0=None, vg_asset=None):
    """maximise log f_smooth(X_T(Xi)) - 0.5|Xi|^2 over the full noise path (FW / GHS saddlepoint)."""
    d = model.d

    if asset is not None and vg_asset is not None:
        a_idx = jnp.asarray(asset, dtype=jnp.int32)
        vg = lambda p: vg_asset(p, a_idx)
    else:
        def obj(p):
            Xi = jnp.broadcast_to(p.reshape(1, d + 1), (NSTEP, d + 1)) if const else p.reshape(NSTEP, d + 1)
            _, xs = path_from_noise(model, Xi)
            return -(terminal_logpayoff_smooth(payoff, xs[-1], asset) - 0.5 * jnp.sum(Xi ** 2))
        vg = jax.jit(jax.value_and_grad(obj))
    # initial guess: spots down, vol up (in correlated space), mapped back through L^-1
    u = np.full(d + 1, -0.35)
    u[0] = 0.35
    if asset is not None:
        u[1 + asset] = -0.8
    p0 = np.linalg.solve(model.L, u)
    p0 = p0 if const else np.tile(p0, NSTEP)
    if x0 is not None:
        p0 = x0
    res = minimize(lambda p: tuple(np.asarray(a, dtype=np.float64) for a in vg(jnp.asarray(p))), p0, jac=True,
                   method="L-BFGS-B", options=dict(maxiter=3000, maxfun=6000, gtol=1e-7))
    Xi = np.broadcast_to(res.x.reshape(1, d + 1), (NSTEP, d + 1)).copy() if const else res.x.reshape(NSTEP, d + 1)
    return Xi, float(-res.fun), int(res.nit)


def ce_refine(model, payoff, S, n=20_000, iters=2, seed=0, const=False):
    """cross-entropy refinement of a deterministic shift: S <- E_Q[f w xi]/E_Q[f w] (open-loop KL-optimal)."""
    d = model.d

    def chunk(key, n, S):
        def body(carry, k):
            y, x, lw, key = carry
            key, sk = jax.random.split(key)
            Z = jax.random.normal(sk, (n, d + 1))
            a = S[k]
            xi = Z + a
            lw = lw - Z @ a - 0.5 * jnp.sum(a * a)
            y2, x2 = model.step(k, y, x, xi)
            return (y2, x2, lw, key), xi
        (yT, xT, lw, _), xis = jax.lax.scan(body, (jnp.zeros(n), jnp.zeros((n, d)), jnp.zeros(n), key),
                                            jnp.arange(NSTEP))
        wf = payoff.f(xT) * jnp.exp(lw)
        return jnp.einsum("n,knj->kj", wf, xis), jnp.sum(wf), jnp.sum(wf * wf)
    f = jax.jit(chunk, static_argnums=(1,))
    S = jnp.asarray(S)
    for it in range(iters):
        num, den, den2 = jnp.zeros((NSTEP, d + 1)), 0.0, 0.0
        key = jax.random.PRNGKey(seed + it)
        for c in range(n // 5000):
            key, sk = jax.random.split(key)
            a, b, b2 = f(sk, 5000, S)
            num, den, den2 = num + a, den + b, den2 + b2
        ess = float(den * den / den2) if float(den2) > 0 else 0.0
        if float(den) <= 0 or ess < 25.0:
            break
        S_new = num / den
        if const:
            S_new = jnp.broadcast_to(jnp.mean(S_new, axis=0, keepdims=True), S_new.shape)
        S = S_new
    return np.asarray(S)


# ----------------------------------------------------------------------------- WKB log-PINN
PINN_CFG = dict(delta=0.02, eps_sp=0.005, shift_basket=1.5, eps_q=0.004, C_N=5.0, width=64, depth=3)


def tau0_for(model, payoff):
    if payoff.kind == "basket":
        w = np.full(model.d, 1.0 / model.d)
    else:
        w = np.zeros(model.d)
        w[np.argmax(model.beta)] = 1.0
    sig2 = XI0 * float((w * model.beta) @ model.C[1:, 1:] @ (w * model.beta))
    return PINN_CFG["delta"] ** 2 / sig2


def make_v(model, payoff):
    cfg = PINN_CFG
    delta, eps = cfg["delta"], cfg["eps_sp"]
    shift = cfg["shift_basket"] * delta if payoff.kind == "basket" else 0.0
    tau0 = tau0_for(model, payoff)
    Ltot = float(np.log1p(T / tau0))
    eq = cfg["eps_q"]

    def v(net, tau, z):
        y, x = z[0], z[1:]
        ell = payoff.stat(x)
        sp = eps * jax.nn.softplus((ell - payoff.k + shift) / eps)
        gs = -0.5 * (sp / delta) ** 2
        gr = 0.0 if payoff.kind == "basket" else log_put_smooth(payoff.K, payoff.k, ell, eps_p=0.03)
        lt = jnp.log1p(tau / tau0)
        feats = jnp.concatenate([jnp.stack([2 * tau / T - 1, 2 * lt / Ltot - 1, y, (ell - payoff.k) / 0.3]),
                                 x / 0.3]).astype(F32)
        o = net(feats).astype(z.dtype)
        w = tau0 / (tau + tau0)
        return w * gs + (1 - w) * cfg["C_N"] * o[0] + w * gr + lt * o[1] - R * tau
    return v, tau0


def make_u_vanilla(model, payoff):
    cfg = PINN_CFG
    delta, eps = cfg["delta"], cfg["eps_sp"]
    shift = cfg["shift_basket"] * delta if payoff.kind == "basket" else 0.0
    tau0 = tau0_for(model, payoff)
    Ltot = float(np.log1p(T / tau0))

    def u(net, tau, z):
        y, x = z[0], z[1:]
        ell = payoff.stat(x)
        sp = eps * jax.nn.softplus((ell - payoff.k + shift) / eps)
        g = -0.5 * (sp / delta) ** 2
        gr = 0.0 if payoff.kind == "basket" else log_put_smooth(payoff.K, payoff.k, ell, eps_p=0.03)
        lt = jnp.log1p(tau / tau0)
        feats = jnp.concatenate([jnp.stack([2 * tau / T - 1, 2 * lt / Ltot - 1, y, (ell - payoff.k) / 0.3]),
                                 x / 0.3]).astype(F32)
        o = net(feats).astype(z.dtype)
        return jnp.exp(g + gr) + tau * o[0]
    return u


def coeffs(model, tau, z):
    t = T - tau
    V = model.V(t, z[0])
    G = jnp.concatenate([jnp.ones(1), model.betaj * jnp.sqrt(V)])
    cols = G[:, None] * model.Lj                       # column j = G L e_j
    b = jnp.concatenate([jnp.stack([-KAPPA * z[0]]), R - 0.5 * model.betaj ** 2 * V])
    return cols, b


def make_resid(model, vfun, log_form=True):
    gz = jax.grad(vfun, argnums=2)
    gt = jax.grad(vfun, argnums=1)

    def res(net, tau, z):
        cols, b = coeffs(model, tau, z)
        g = gz(net, tau, z)
        hv = jax.vmap(lambda c: jnp.dot(jax.jvp(lambda zz: gz(net, tau, zz), (z,), (c,))[1], c))(cols.T)
        tr = jnp.sum(hv)
        if log_form:
            q = jnp.sum((cols.T @ g) ** 2)
            rr = gt(net, tau, z) - jnp.dot(b, g) - 0.5 * tr - 0.5 * q + R
            return rr / jax.lax.stop_gradient(1.0 + 0.5 * q)
        return gt(net, tau, z) - jnp.dot(b, g) - 0.5 * tr + R * vfun(net, tau, z)
    return res


def make_pinn_drift(model, vfun, net):
    gz = jax.grad(vfun, argnums=2)

    def drift(k, y, x):
        tau = T - k * DT
        z = jnp.concatenate([y[:, None], x], axis=1)
        g = jax.vmap(gz, in_axes=(None, None, 0))(net, tau, z)
        V = model.V(k * DT, y)
        G = jnp.concatenate([jnp.ones((y.shape[0], 1)), model.betaj[None] * jnp.sqrt(V)[:, None]], axis=1)
        return SQDT * (G * g) @ model.Lj               # a = sqrt(dt) (G L)^T grad v
    return drift


def new_net(key, d):
    cfg = PINN_CFG
    net = eqx.nn.MLP(d + 5, 2, cfg["width"], cfg["depth"], activation=jnp.tanh, key=key)
    net = jax.tree_util.tree_map(lambda a: a.astype(F32) if eqx.is_inexact_array(a) else a, net)
    return eqx.tree_at(lambda m: m.layers[-1].weight, net, net.layers[-1].weight * 0.1)


def states_to_pool(rec, rng):
    ys, ss, _ = rec
    return np.asarray(ys), np.asarray(ss)


def sample_pool(model, payoff, sim_rec, n_paths, infl, seed):
    """simulate n_paths with recording of full states for collocation."""
    d = model.d
    _, _, _ = None, None, None
    return sim_rec(jax.random.PRNGKey(seed), n_paths, infl)


def make_state_recorder(model, kind, S=None, logpi=None, drift=None):
    """returns jitted fn(key, n, infl) -> (taus (N*n,), zs (N*n, d+1)) of visited states."""
    d = model.d

    def chunk(key, n, infl):
        key, kc = jax.random.split(key)
        if kind == "mix":
            comp = jax.random.categorical(kc, jnp.asarray(logpi), shape=(n,))

        def body(carry, k):
            y, x, key = carry
            key, sk = jax.random.split(key)
            Z = jax.random.normal(sk, (n, d + 1)) * infl
            if kind == "shift":
                a = jnp.asarray(S)[k]
            elif kind == "mix":
                a = jnp.asarray(S)[comp, k]
            elif kind == "pinn":
                a = drift(k, y, x)
                nrm = jnp.sqrt(jnp.sum(a * a, axis=-1, keepdims=True))
                a = a * jnp.minimum(1.0, A_CAP / jnp.maximum(nrm, 1e-12))
            else:
                a = 0.0
            y2, x2 = model.step(k, y, x, Z + a)
            return (y2, x2, key), jnp.concatenate([y[:, None], x], axis=1)
        (_, _, _), zs = jax.lax.scan(body, (jnp.zeros(n), jnp.zeros((n, d)), key), jnp.arange(NSTEP))
        return zs                                     # (N, n, d+1)
    f = jax.jit(chunk, static_argnums=(1,))

    def sample(seed, n, infl, rng):
        zs = np.asarray(f(jax.random.PRNGKey(seed), n, infl))
        taus = T - np.arange(NSTEP)[:, None] * DT - rng.uniform(0, DT, zs.shape[:2])
        return np.clip(taus, 1e-6, T).reshape(-1), zs.reshape(-1, d + 1)
    return sample


def train_pinn(model, payoff, resid, net, base_sampler, onpol_sampler_factory, budget_s, batch, seed,
               refresh=(0.5, 0.75)):
    rng = np.random.default_rng(seed)
    pool_P = base_sampler["P"](seed + 1, 300, 1.0, rng)
    pool_T0 = base_sampler["tube"](seed + 2, 600, 1.5, rng)
    pool_T = pool_T0
    opt = optax.inject_hyperparams(
        lambda learning_rate: optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate)))(
        learning_rate=3e-3)
    st = opt.init(eqx.filter(net, eqx.is_array))

    def loss(m, taus, zs):
        r = jax.vmap(resid, in_axes=(None, 0, 0))(m, taus, zs)
        return jnp.mean(r ** 2)

    @eqx.filter_jit
    def step(m, st, taus, zs):
        l, g = eqx.filter_value_and_grad(loss)(m, taus, zs)
        upd, st = opt.update(g, st, m)
        return eqx.apply_updates(m, upd), st, l

    nP = int(0.2 * batch)
    nT0 = int(0.3 * batch)
    nT = batch - nP - nT0
    hist = []
    t0 = time.process_time()
    it = 0
    done = set()
    while True:
        frac = (time.process_time() - t0) / budget_s
        if frac >= 1.0:
            break
        for fr in refresh:
            if frac >= fr and fr not in done:
                done.add(fr)
                pool_T = onpol_sampler_factory(net)(seed + 10 + it, 600, 1.2, rng)
        lr = 3e-5 + 0.5 * (3e-3 - 3e-5) * (1 + np.cos(np.pi * frac))
        st.hyperparams["learning_rate"] = jnp.asarray(lr)
        iP = rng.integers(0, pool_P[0].size, nP)
        iT0 = rng.integers(0, pool_T0[0].size, nT0)
        iT = rng.integers(0, pool_T[0].size, nT)
        taus = jnp.asarray(np.concatenate([pool_P[0][iP], pool_T0[0][iT0], pool_T[0][iT]]))
        zs = jnp.asarray(np.concatenate([pool_P[1][iP], pool_T0[1][iT0], pool_T[1][iT]]))
        net, st, l = step(net, st, taus, zs)
        if it % 50 == 0:
            hist.append((it, time.process_time() - t0, float(l)))
        it += 1
    hist.append((it, time.process_time() - t0, float(l)))
    return net, hist, it, time.process_time() - t0


# ----------------------------------------------------------------------------- stages
def part_path(d, payoff, stage, ext="json"):
    return PARTS / f"{d}d_{payoff}_{stage}.{ext}"


def stage_classical(d, pk, args):
    t_all = time.process_time()
    K = STRIKES[(d, pk)] if args.K is None else args.K
    res = dict(dim=d, payoff=pk, K=K, model=dict(xi0=XI0, eta=ETA, kappa=KAPPA, rho_sv=RHO_SV, rho=RHO, T=T, r=R,
                                                  nstep=NSTEP, beta=list(np.linspace(0.85, 1.2, d))))
    out_npz = {}
    for mname, eta in (("sv", ETA), ("cv", 0.0)):
        model = Model(d, eta)
        payoff = Payoff(pk, K, d)
        r = {}
        # --- instantons
        t0 = time.process_time()
        Xi_fw, J_fw, nit = solve_instanton(model, payoff)
        t_fw = time.process_time() - t0
        t0 = time.process_time()
        Xi_cd, J_cd, _ = solve_instanton(model, payoff, const=True)
        t_cd = time.process_time() - t0
        r["instanton"] = dict(J_fw=J_fw, J_cd=J_cd, nit=nit, norm2_fw=float(np.sum(Xi_fw ** 2)),
                              norm2_cd=float(np.sum(Xi_cd ** 2)), cpu_fw=t_fw, cpu_cd=t_cd)
        mix = None
        if pk == "worst":
            t0 = time.process_time()
            def obj_asset(p, a_idx):
                Xi = p.reshape(NSTEP, d + 1)
                _, xs = path_from_noise(model, Xi)
                return -(terminal_logpayoff_smooth(payoff, xs[-1], a_idx) - 0.5 * jnp.sum(Xi ** 2))
            vg_asset = jax.jit(jax.value_and_grad(obj_asset, argnums=0))
            comps, Js = [], []
            for i in range(d):
                Xi_i, J_i, _ = solve_instanton(model, payoff, asset=i, vg_asset=vg_asset)
                comps.append(Xi_i); Js.append(J_i)
            Js = np.array(Js)
            pi = 0.7 * np.exp(Js - Js.max()) / np.exp(Js - Js.max()).sum() + 0.3 / d
            pi = pi / pi.sum()
            mix = (np.stack(comps), np.log(pi))
            r["mixture"] = dict(J_assets=Js.tolist(), weights=pi.tolist(), cpu=time.process_time() - t0)
            # global FW instanton = best per-asset route (soft-min objective may sit between routes)
            ib = int(np.argmax(Js))
            if Js[ib] > J_fw:
                Xi_fw, J_fw = comps[ib], float(Js[ib])
                r["instanton"]["J_fw"] = J_fw
        t0 = time.process_time()
        Xi_ce = ce_refine(model, payoff, Xi_fw, seed=11)
        t_ce = time.process_time() - t0
        Xi_cdce = ce_refine(model, payoff, Xi_cd, seed=12, const=True)
        r["instanton"]["cpu_ce"] = t_ce
        print(f"[{mname}] J_fw={J_fw:.3f} J_cd={J_cd:.3f}  |Xi_fw|^2={np.sum(Xi_fw**2):.2f}  "
              f"inst cpu {t_fw:.1f}s ce {t_ce:.1f}s", flush=True)
        # --- estimators (share ONE compiled shift kernel across all deterministic-shift methods)
        shift_kernel = make_sim(model, payoff, "shift")
        ests = {}
        if mname == "sv":
            ests["vanilla_mc"] = (lambda S_: lambda key, n, infl=1.0: shift_kernel(key, n, S_, infl))(jnp.zeros((NSTEP, d + 1)))
            ests["const_drift_is"] = (lambda S_: lambda key, n, infl=1.0: shift_kernel(key, n, S_, infl))(jnp.asarray(Xi_cdce))
            ests["fw_instanton_is"] = (lambda S_: lambda key, n, infl=1.0: shift_kernel(key, n, S_, infl))(jnp.asarray(Xi_fw))
            ests["fw_ce_instanton_is"] = (lambda S_: lambda key, n, infl=1.0: shift_kernel(key, n, S_, infl))(jnp.asarray(Xi_ce))
            if mix is not None:
                ests["mixture_instanton_is"] = make_sim(model, payoff, "mix", S=mix[0], logpi=mix[1])
        else:
            ests["fw_ce_instanton_is"] = (lambda S_: lambda key, n, infl=1.0: shift_kernel(key, n, S_, infl))(jnp.asarray(Xi_ce))
            if mix is not None:
                ests["mixture_instanton_is"] = make_sim(model, payoff, "mix", S=mix[0], logpi=mix[1])
        r["estimators"] = {}
        for j, (en, sim) in enumerate(ests.items()):
            n = N_MC if en == "vanilla_mc" else N_IS
            e = run_estimator(sim, n, seed=100 * j + (0 if mname == "sv" else 7))
            r["estimators"][en] = e
            print(f"  [{mname}] {en:22s} mean {e['mean']:.4e} se {e['se']:.2e} relvar {e['rel_var']:.3e} "
                  f"ESS {e['ess']:8.1f} hits {e['hits']:6d} maxshare {e['max_weight_share']:.3f} "
                  f"cpu {e['cpu_s']:.1f}s", flush=True)
            gc.collect()
        # setup costs
        r["setup_cpu"] = dict(const_drift_is=t_cd, fw_instanton_is=t_fw, fw_ce_instanton_is=t_fw + t_ce,
                              mixture_instanton_is=(r.get("mixture", {}).get("cpu", 0.0) + t_fw), vanilla_mc=0.0)
        if mname == "sv" and pk == "worst":
            m2, m2se = mc_second_moment(model, payoff, mix[0], seed=5, logpi=mix[1])
            r["mc_second_moment"] = dict(mean=m2, se=m2se)
        res[mname] = r
        ys, xs = path_from_noise(model, jnp.asarray(Xi_ce if mname == "sv" else Xi_ce))
        Vs = np.asarray(model.V(jnp.arange(NSTEP + 1) * DT, ys))
        out_npz[f"{mname}_inst_x"] = np.asarray(xs)
        out_npz[f"{mname}_inst_V"] = Vs
        ys2, xs2 = path_from_noise(model, jnp.asarray(Xi_fw))
        out_npz[f"{mname}_fw_x"] = np.asarray(xs2)
        out_npz[f"{mname}_fw_V"] = np.asarray(model.V(jnp.arange(NSTEP + 1) * DT, ys2))
        out_npz[f"{mname}_Xi_ce"] = Xi_ce
        out_npz[f"{mname}_Xi_fw"] = Xi_fw
        if mix is not None:
            out_npz[f"{mname}_mix_S"] = mix[0]
            out_npz[f"{mname}_mix_logpi"] = mix[1]
            mx = [np.asarray(path_from_noise(model, jnp.asarray(mix[0][i]))[1]) for i in range(d)]
            out_npz[f"{mname}_mix_x"] = np.stack(mx)
        jax.clear_caches()
        gc.collect()
    res["cpu_total"] = time.process_time() - t_all
    res["rss_mb"] = get_rss_mb()
    json.dump(res, open(part_path(d, pk, "classical"), "w"), indent=1, default=float)
    np.savez(part_path(d, pk, "classical", "npz"), **out_npz)
    print(f"classical stage done: cpu {res['cpu_total']:.1f}s rss {res['rss_mb']:.0f}MB", flush=True)


def stage_pinn(d, pk, args, vanilla=False):
    t_all = time.process_time()
    cl = json.load(open(part_path(d, pk, "classical")))
    npz = np.load(part_path(d, pk, "classical", "npz"))
    K = cl["K"]
    model = Model(d, ETA)
    payoff = Payoff(pk, K, d)
    budget = args.budget
    batch = 256 if d >= 10 else 384
    if vanilla:
        vfun = make_u_vanilla(model, payoff)
        resid = make_resid(model, vfun, log_form=False)
    else:
        vfun, tau0 = make_v(model, payoff)
        resid = make_resid(model, vfun, log_form=True)
    rec_P = make_state_recorder(model, "shift", S=np.zeros((NSTEP, d + 1)))
    if pk == "worst":
        rec_T = make_state_recorder(model, "mix", S=npz["sv_mix_S"], logpi=npz["sv_mix_logpi"])
    else:
        rec_T = make_state_recorder(model, "shift", S=npz["sv_Xi_ce"])

    def onpol_factory(net):
        if vanilla:
            return rec_T
        return make_state_recorder(model, "pinn", drift=make_pinn_drift(model, vfun, net))

    net = new_net(jax.random.PRNGKey(3), d)
    net, hist, nsteps, t_train = train_pinn(model, payoff, resid, net, dict(P=rec_P, tube=rec_T), onpol_factory,
                                            budget, batch, seed=17 + d)
    jax.clear_caches()
    gc.collect()
    z0 = jnp.zeros(d + 1)
    val0 = float(vfun(net, jnp.asarray(T), z0))
    res = dict(dim=d, payoff=pk, K=K, train_cpu_s=t_train, train_steps=nsteps, batch=batch, loss_hist=hist,
               budget_s=budget, pinn_cfg=PINN_CFG)
    tag = "vanilla" if vanilla else "pinn"
    eval_chunk = 5_000
    if vanilla:
        res["price_u0"] = val0
        print(f"vanilla PINN {d}D {pk}: steps {nsteps}, loss {hist[-1][2]:.3e}, u(0,z0)={val0:.4e}", flush=True)
        # vanilla-PINN-derived Doob drift  a = sqrt(dt) sigma^T grad log max(u, 1e-30)  (exact LR => unbiased)
        def vlog(net_, tau_, z_):
            return jnp.log(jnp.maximum(vfun(net_, tau_, z_), 1e-30))
        zs_chk = jnp.zeros((64, d + 1)).at[:, 1:].set(jnp.linspace(payoff.k - 0.1, 0.1, 64)[:, None])
        res["frac_u_nonpositive_on_diag"] = float(jnp.mean(jax.vmap(
            lambda zz: vfun(net, jnp.asarray(T), zz))(zs_chk) <= 0))
        sim = make_sim(model, payoff, "pinn", drift=make_pinn_drift(model, vlog, net))
        e = run_estimator(sim, args.n_pinn, seed=4343, chunk=eval_chunk)
        res["estimator"] = e
        print(f"  vanilla_pinn_drift_is mean {e['mean']:.4e} se {e['se']:.2e} ESS {e['ess']:8.1f} hits {e['hits']} "
              f"cpu {e['cpu_s']:.1f}s", flush=True)
    else:
        res["tau0"] = tau0
        res["price_exp_v0"] = float(np.exp(val0))
        res["v0"] = val0
        print(f"WKB PINN {d}D {pk}: steps {nsteps}, loss {hist[-1][2]:.3e}, exp(v(0,z0))={np.exp(val0):.4e}",
              flush=True)
        drift = make_pinn_drift(model, vfun, net)
        sim = make_sim(model, payoff, "pinn", drift=drift)
        e = run_estimator(sim, args.n_pinn, seed=4242, chunk=eval_chunk)
        res["estimator"] = e
        print(f"  pinn_doob_is mean {e['mean']:.4e} se {e['se']:.2e} relvar {e['rel_var']:.3e} ESS {e['ess']:8.1f} "
              f"hits {e['hits']} maxshare {e['max_weight_share']:.3f} cpu {e['cpu_s']:.1f}s "
              f"({e['cpu_per_path_us']:.0f}us/path)", flush=True)
        # conditional crash-path statistics + noise-free Doob flow (PINN "instanton")
        simr = make_sim(model, payoff, "pinn", drift=drift, record=True)
        yw, ew, (ys, ss, xT) = simr(jax.random.PRNGKey(77), 4000)
        res_np = dict(cond_w=np.asarray(yw), cond_y=np.asarray(ys), cond_stat=np.asarray(ss),
                      cond_argmin=np.asarray(jnp.argmin(xT, axis=-1)))

        def flow(k_, carry):
            y, x = carry
            a = drift(k_, y[None], x[None])[0]
            nrm = jnp.sqrt(jnp.sum(a * a))
            a = a * jnp.minimum(1.0, A_CAP / jnp.maximum(nrm, 1e-12))
            return model.step(k_, y, x, a)
        ys_f, xs_f = [np.zeros(())], [np.zeros(d)]
        y, x = jnp.asarray(0.0), jnp.zeros(d)
        flow_j = jax.jit(flow)
        for k_ in range(NSTEP):
            y, x = flow_j(k_, (y, x))
            ys_f.append(np.asarray(y)); xs_f.append(np.asarray(x))
        ys_f = np.array(ys_f)
        res_np["flow_x"] = np.stack(xs_f)
        res_np["flow_V"] = np.asarray(model.V(jnp.arange(NSTEP + 1) * DT, jnp.asarray(ys_f)))
        np.savez(part_path(d, pk, "pinn", "npz"), **res_np)
    res["cpu_total"] = time.process_time() - t_all
    res["rss_mb"] = get_rss_mb()
    json.dump(res, open(part_path(d, pk, tag), "w"), indent=1, default=float)
    print(f"{tag} stage done: cpu {res['cpu_total']:.1f}s rss {res['rss_mb']:.0f}MB", flush=True)


def stage_calib(d, pk, args):
    """quick strike scan: FW-CE IS with 2e4 paths for a few strikes (SV and CV)."""
    for K in args.scan:
        for mname, eta in (("sv", ETA), ("cv", 0.0)):
            model = Model(d, eta)
            payoff = Payoff(pk, K, d)
            Xi, J, _ = solve_instanton(model, payoff)
            if pk == "worst":
                Js = []
                for i in range(d):
                    Xi_i, J_i, _ = solve_instanton(model, payoff, asset=i)
                    Js.append(J_i)
                    if J_i > J:
                        Xi, J = Xi_i, J_i
            Xi = ce_refine(model, payoff, Xi, n=10_000, iters=1)
            e = run_estimator(make_sim(model, payoff, "shift", S=Xi), 20_000, seed=1)
            print(f"d={d} {pk} K={K} {mname}: J={J:.2f} price {e['mean']:.3e} (relse {e['se']/max(e['mean'],1e-300):.3f})"
                  f" event P {e['event_prob']:.3e} relvar {e['rel_var']:.2f}", flush=True)


# ----------------------------------------------------------------------------- report
def stage_report(args):
    import report_h5  # noqa: F401  (kept separate for readability)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["classical", "pinn", "vanilla", "calib", "report"])
    ap.add_argument("--dim", type=int, default=5)
    ap.add_argument("--payoff", choices=["basket", "worst"], default="basket")
    ap.add_argument("--K", type=float, default=None)
    ap.add_argument("--budget", type=float, default=60.0)
    ap.add_argument("--n_pinn", type=int, default=30_000)
    ap.add_argument("--scan", type=float, nargs="*", default=[])
    args = ap.parse_args()
    if args.stage == "classical":
        stage_classical(args.dim, args.payoff, args)
    elif args.stage == "pinn":
        stage_pinn(args.dim, args.payoff, args)
    elif args.stage == "vanilla":
        stage_pinn(args.dim, args.payoff, args, vanilla=True)
    elif args.stage == "calib":
        stage_calib(args.dim, args.payoff, args)
    else:
        stage_report(args)


if __name__ == "__main__":
    main()
