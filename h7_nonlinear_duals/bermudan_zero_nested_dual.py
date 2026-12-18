#!/usr/bin/env python
"""H7 Part A -- Zero-nested sloppy-PINN Ito-martingale dual bounds for the Bermudan max-call.

Andersen-Broadie (2004) benchmark: K=100, r=0.05, dividend yield delta=0.10, sigma=0.20,
T=3, M=9 exercise dates t_k = k T / M (k=1..9), payoff g(S) = (max_i S_i - K)^+.

Methods compared head-to-head (same paths conventions, Welford + antithetic SEs):
  (1) Sloppy PINN u_theta(t,x) (one small Equinox MLP per exercise interval, trained backward by a
      differential Bellman regression: value + pathwise-Delta matching, ~60 s CPU in total).
        * primal  L_theta  = E[e^{-r tau} g(X_tau)], tau = first t_k with g >= u_theta(t_k^+, X)
        * dual    U_theta  = E[max_k (Z_k - M_k)], M = ZERO-NESTED discrete Ito martingale
                    M_{t_k} = sum_{s_m < t_k} e^{-r s_m} grad_y u_theta(s_m, X_m) . (sigma dW_m)
          (and the exact-GBM "hedge P&L" variant  e^{-r s_m} grad_y u . (exp(sigma dW - sigma^2 ds/2) - 1)),
          both exactly mean-zero for ANY u_theta -> U_theta >= V* with no inner simulation.
  (2) Longstaff-Schwartz with a rich symmetric basis (order statistics + polynomials of max_i S_i)
      + nested Andersen-Broadie dual (Broadie-Cao in-the-money restriction), cost O(N_out N_in).

Usage (each stage is designed to run in <= 2.5 min CPU on one thread):
  python bermudan_zero_nested_dual.py --config d5_rho0 --stage train
  python bermudan_zero_nested_dual.py --config d5_rho0 --stage eval
  python bermudan_zero_nested_dual.py --config d5_rho0 --stage lsmc
  python bermudan_zero_nested_dual.py --stage substeps          (fig2 data, d5_rho0)
  python bermudan_zero_nested_dual.py --stage aggregate         (results_h7.json part A + figs)
"""
import os
import sys
import gc

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import configure_cpu, get_rss_mb, WelfordAccumulator, setup_style  # noqa: E402

configure_cpu(threads=2, enable_x64=True)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import equinox as eqx  # noqa: E402
import optax  # noqa: E402

H7 = "/home/stoch/Desktop/PINNS/h7_nonlinear_duals"
FIG = os.path.join(H7, "figures")

# ----------------------------------------------------------------------------- problem data
K = 100.0
R = 0.05
DIV = 0.10
SIG = 0.20
T = 3.0
M = 9
HEX = T / M  # exercise spacing
TK = np.array([HEX * k for k in range(M + 1)])  # t_0=0 (not exercisable), t_1..t_9
S0S = [90.0, 100.0, 110.0]

CONFIGS = {
    "d5_rho0": dict(d=5, rho=0.0),
    "d5_rho03": dict(d=5, rho=0.3),
    "d10_rho0": dict(d=10, rho=0.0),
    "d10_rho03": dict(d=10, rho=0.3),
}
# Literature references (rho = 0). 5D: values quoted in the task (AB 2004 / Broadie-Cao 2008 /
# Becker-Cheridito-Jentzen 2019 consensus); 10D: Becker-Cheridito-Jentzen (2019) point estimates.
REFERENCE = {
    "d5_rho0": {"90": 16.64, "100": 26.16, "110": 36.77},
    "d10_rho0": {"90": 26.24, "100": 38.34, "110": 50.89},
}

N_SUB = 16  # Ito sub-steps per exercise interval (graded towards t_k where Delta is rough)
GRADE_P = 2.0


def substep_fracs(n_sub, p=GRADE_P):
    j = np.arange(n_sub + 1) / n_sub
    return 1.0 - (1.0 - j) ** p  # 0 ... 1, dense near the right end (t_k)


def chol_equicorr(d, rho):
    C = (1.0 - rho) * np.eye(d) + rho * np.ones((d, d))
    return np.linalg.cholesky(C)


def payoff_np(logx):
    return np.maximum(K * (np.exp(np.max(logx, axis=-1)) - 1.0), 0.0)


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------------- PINN
class IntervalNet(eqx.Module):
    """u(tau, y) on one exercise interval; y = log(S/K) (d,), tau = t_k - t in [0, HEX].
    Permutation-symmetric by construction: smooth log-sum-exp ("soft order statistic") features."""

    mlp: eqx.nn.MLP
    betas: tuple = eqx.field(static=True)

    def __init__(self, d, key, width=64, depth=3):
        self.betas = (2.0, 4.0, 8.0, 16.0, 32.0)
        self.mlp = eqx.nn.MLP(4 + len(self.betas) + 2, 1, width, depth, activation=jax.nn.silu, key=key,
                              dtype=jnp.float32)

    def __call__(self, tau, y):
        mx = jnp.max(y)
        m = jnp.exp(mx) - 1.0
        lse = [jax.nn.logsumexp(b * (y - mx)) / b for b in self.betas]  # in [0, log(d)/b]
        mean = jnp.mean(y)
        sd = jnp.sqrt(jnp.mean((y - mean) ** 2) + 1e-6)
        feats = jnp.concatenate([jnp.stack([tau / HEX, m, jax.nn.softplus(8.0 * m) / 8.0, mx / 0.3]),
                                 jnp.stack(lse) * 4.0, jnp.stack([mean / 0.3, sd / 0.3])])
        return K * (jax.nn.softplus(8.0 * m) / 8.0 + 0.1 * self.mlp(feats)[0])


def make_jax_fns():
    def u1(net, tau, y):
        return net(tau, y)

    @eqx.filter_jit
    def val_batch(net, tau, Y):
        return jax.vmap(lambda y: u1(net, tau, y))(Y)

    @eqx.filter_jit
    def grad_batch(net, tau, Y):
        return jax.vmap(jax.grad(lambda y: u1(net, tau, y)))(Y)

    @eqx.filter_jit
    def val_grad_batch(net, tau, Y):
        return jax.vmap(jax.value_and_grad(lambda y: u1(net, tau, y)))(Y)

    @eqx.filter_jit
    def grad_hess_batch(net, tau, Y):
        f = lambda y: u1(net, tau, y)  # noqa: E731
        return jax.vmap(lambda y: (jax.grad(f)(y), jax.jacfwd(jax.grad(f))(y)))(Y)

    @eqx.filter_jit
    def grad_hvp_batch(net, tau, Y, V):
        """grad_y u and Hessian-vector products D^2_y u . v for a stack of directions V (n, n_dir, d)."""
        f = lambda y: u1(net, tau, y)  # noqa: E731
        gf = jax.grad(f)

        def one(y, vs):
            g = gf(y)
            hv = jax.vmap(lambda v: jax.jvp(gf, (y,), (v,))[1])(vs)
            return g, hv
        return jax.vmap(one)(Y, V)

    return val_batch, grad_batch, val_grad_batch, grad_hess_batch, grad_hvp_batch


def train_pinn(cfg, seed=0, steps_first=1800, steps_rest=700, batch=2048, lam=1.0, verbose=True):
    """Backward differential Bellman regression, one net per interval (warm-started)."""
    d, rho = cfg["d"], cfg["rho"]
    L = jnp.asarray(chol_equicorr(d, rho), dtype=jnp.float32)
    mu = R - DIV - 0.5 * SIG ** 2
    s0s = jnp.asarray(np.log(np.array(S0S) / K), dtype=jnp.float32)
    key = jax.random.PRNGKey(seed)

    def sample(key, k_idx, nxt, last):
        kk = jax.random.split(key, 5)
        tk = k_idx * HEX
        y0 = s0s[jax.random.randint(kk[0], (batch,), 0, len(S0S))][:, None] + 0.05 * jax.random.normal(kk[1], (batch, d), dtype=jnp.float32)
        uu = jax.random.uniform(kk[2], (batch,), dtype=jnp.float32)
        half = jnp.arange(batch) < batch // 2
        tau = HEX * jnp.where(half, uu, uu ** 2)
        t = tk - tau
        Z1 = jax.random.normal(kk[3], (batch, d), dtype=jnp.float32) @ L.T
        Z2 = jax.random.normal(kk[4], (batch, d), dtype=jnp.float32) @ L.T
        yt = y0 + mu * t[:, None] + SIG * jnp.sqrt(t)[:, None] * Z1
        yT = yt + mu * tau[:, None] + SIG * jnp.sqrt(tau)[:, None] * Z2
        # target V_k(X_{t_k}) = max(g, C_k) with C_k = u_{k+1}(HEX, .)
        mx = jnp.max(yT, axis=1)
        g = jnp.maximum(K * (jnp.exp(mx) - 1.0), 0.0)
        dg = (yT == mx[:, None]) * (K * jnp.exp(mx))[:, None] * (g > 0)[:, None]
        if last:
            V, dV = g, dg
        else:
            C, dC = jax.vmap(jax.value_and_grad(lambda y: nxt(jnp.float32(HEX), y)))(yT)
            C = jax.lax.stop_gradient(C)
            dC = jax.lax.stop_gradient(dC)
            ex = g >= C
            V = jnp.where(ex, g, C)
            dV = jnp.where(ex[:, None], dg, dC)
        disc = jnp.exp(-R * tau)
        return tau, yt, disc * V, disc[:, None] * dV

    def loss_fn(net, tau, yt, Y, dY):
        u, du = jax.vmap(jax.value_and_grad(lambda tt, y: net(tt, y), argnums=1))(tau, yt)
        return (jnp.mean((u - Y) ** 2) + lam * jnp.mean(jnp.sum((du - dY) ** 2, axis=1))) / K ** 2

    def make_step(opt, last):
        @eqx.filter_jit
        def step(net, st, key, k_idx, nxt):
            tau, yt, Y, dY = sample(key, k_idx, nxt, last)
            l, gr = eqx.filter_value_and_grad(loss_fn)(net, tau, yt, Y, dY)
            up, st = opt.update(gr, st, eqx.filter(net, eqx.is_array))
            return eqx.apply_updates(net, up), st, l
        return step

    sched_last = optax.warmup_cosine_decay_schedule(
        1e-4, 3e-3, max(5, steps_first // 20), steps_first, 5e-5
    )
    opt_last = optax.adam(sched_last)
    sched_rest = optax.warmup_cosine_decay_schedule(
        1e-4, 1.5e-3, max(5, steps_rest // 20), steps_rest, 5e-5
    )
    opt_rest = optax.adam(sched_rest)
    step_last = make_step(opt_last, True)
    step_rest = make_step(opt_rest, False)

    nets = [None] * (M + 1)
    key, sk = jax.random.split(key)
    net = IntervalNet(d, sk)
    hist = {}
    t_start = time.time()
    c_start = time.process_time()
    for k in range(M, 0, -1):
        last = k == M
        n_steps = steps_first if last else steps_rest
        opt = opt_last if last else opt_rest
        step = step_last if last else step_rest
        st = opt.init(eqx.filter(net, eqx.is_array))
        nxt = nets[k + 1] if not last else net
        ls = []
        for it in range(n_steps):
            key, sk = jax.random.split(key)
            net, st, l = step(net, st, sk, jnp.float32(k), nxt)
            if it % 50 == 0 or it == n_steps - 1:
                ls.append(float(l))
        nets[k] = net
        hist[k] = ls
        if verbose:
            print(f"  interval {k}: steps={n_steps} loss start {ls[0]:.4e} end {np.mean(ls[-3:]):.4e} "
                  f"t={time.time()-t_start:.1f}s rss={get_rss_mb():.0f}MB", flush=True)
    return nets[1:], hist, time.time() - t_start, time.process_time() - c_start


def save_nets(nets, path):
    eqx.tree_serialise_leaves(path, nets)


def load_nets(cfg, path):
    skel = [IntervalNet(cfg["d"], jax.random.PRNGKey(i)) for i in range(M)]
    return eqx.tree_deserialise_leaves(path, skel)


# ----------------------------------------------------------------------------- zero-nested dual
def eval_pinn_bounds(nets, cfg, S0, n_paths, seed, n_sub=N_SUB, chunk=10000, fns=None, keep_samples=0,
                     order2=False):
    """One forward simulation per path: primal (PINN stopping), zero-nested Ito dual, CV primal.

    Martingales (all adapted: integrands evaluated at the LEFT end-point (s_m, X_{s_m}); all increments
    have conditional mean exactly 0, so E[M_{t_k}] = 0 and the Rogers / Haugh-Kogan bound is exact):
      ito : dM = e^{-r s_m} grad_y u . (sigma dW_m)
      gbm : dM = e^{-r s_m} grad_y u . R_m,  R_m,i = exp(sigma dW_m,i - sigma^2 ds/2) - 1  (E[R|F]=0)
      gbm2 (order2, Milstein-type 2nd-order Ito-Taylor term, still exactly mean-zero):
            dM = gbm + 0.5 e^{-r s_m} [R^T Gam R - tr(Gam E)],   E_ij = E[R_i R_j] = exp(sigma^2 C_ij ds) - 1,
            Gam = D^2_y u - diag(grad_y u) = (S_i S_j d^2u/dS_i dS_j)  (F_{s_m}-measurable).
        order2="hess": full Hessian (d JVPs of grad);  order2="hvp": only Hessian-vector products:
            R^T H R (1 HVP), tr(H) replaced by v^T H v with an independent Rademacher v (E[v v^T]=I, so the
            compensator is conditionally unbiased and E[dM | F_{s_m}] = 0 still holds EXACTLY), and
            1^T H 1 (1 HVP, only if rho != 0, since E = (e_d - e_o) I + e_o 11^T for equicorrelation).
    """
    d, rho = cfg["d"], cfg["rho"]
    Lc = chol_equicorr(d, rho)
    Cmat = Lc @ Lc.T
    mu = R - DIV - 0.5 * SIG ** 2
    val_batch, grad_batch, _, grad_hess_batch, grad_hvp_batch = fns
    if order2 is True:
        order2 = "hess"
    fr = substep_fracs(n_sub)
    rng = np.random.default_rng(seed)
    names = ["L", "L_cv_ito", "L_cv_gbm", "U_ito", "U_gbm", "U_ito_itm", "U_gbm_itm", "gap_ito", "gap_gbm"]
    raw_names = ["L", "L_cv_ito", "L_cv_gbm", "U_ito_itm", "U_gbm_itm"]
    if order2:
        names += ["L_cv_gbm2", "U_gbm2_itm", "gap_gbm2"]
        raw_names += ["L_cv_gbm2", "U_gbm2_itm"]
    acc = {nm: WelfordAccumulator() for nm in names}
    acc_raw = {nm: WelfordAccumulator() for nm in raw_names}
    samples = {nm: [] for nm in ["L", "L_cv_ito", "L_cv_gbm", "U_gbm", "U_ito", "U_gbm_itm", "U_ito_itm"]}
    t0 = time.time()
    c0 = time.process_time()
    n_done = 0
    while n_done < n_paths:
        n = min(chunk, n_paths - n_done)
        n -= n % 2
        half = n // 2
        logx = np.full((n, d), np.log(S0 / K))
        Mi = np.zeros(n)
        Mg = np.zeros(n)
        M2 = np.zeros(n)
        M2_st = np.zeros(n)
        U2_itm = np.full(n, -np.inf)
        stopped = np.zeros(n, dtype=bool)
        Lpay = np.zeros(n)
        Mi_st = np.zeros(n)
        Mg_st = np.zeros(n)
        Ui = np.full(n, -np.inf)
        Ug = np.full(n, -np.inf)
        Ui_itm = np.full(n, -np.inf)
        Ug_itm = np.full(n, -np.inf)
        for k in range(1, M + 1):
            net = nets[k - 1]
            for j in range(n_sub):
                s = TK[k - 1] + HEX * fr[j]
                ds = HEX * (fr[j + 1] - fr[j])
                tau = TK[k] - s
                Zh = rng.standard_normal((half, d))
                dW = np.sqrt(ds) * (np.concatenate([Zh, -Zh]) @ Lc.T)
                disc = np.exp(-R * s)
                Rr = np.expm1(SIG * dW - 0.5 * SIG ** 2 * ds)
                if order2 == "hess":
                    gy, Hy = grad_hess_batch(net, jnp.float32(tau), jnp.asarray(logx, dtype=jnp.float32))
                    gy = np.asarray(gy, dtype=np.float64)
                    Hy = np.asarray(Hy, dtype=np.float64)
                elif order2 == "hvp":
                    vrad = rng.choice(np.array([-1.0, 1.0]), size=(n, d))
                    dirs = [Rr, vrad] + ([np.ones((n, d))] if rho != 0.0 else [])
                    V = np.stack(dirs, axis=1)
                    gy, HV = grad_hvp_batch(net, jnp.float32(tau), jnp.asarray(logx, dtype=jnp.float32),
                                            jnp.asarray(V, dtype=jnp.float32))
                    gy = np.asarray(gy, dtype=np.float64)
                    HV = np.asarray(HV, dtype=np.float64)
                else:
                    gy = np.asarray(grad_batch(net, jnp.float32(tau), jnp.asarray(logx, dtype=jnp.float32)), dtype=np.float64)
                Mi += disc * SIG * np.sum(gy * dW, axis=1)
                dMg = disc * np.sum(gy * Rr, axis=1)
                Mg += dMg
                if order2 == "hess":
                    Gam = 0.5 * (Hy + np.swapaxes(Hy, 1, 2))
                    Gam[:, np.arange(d), np.arange(d)] -= gy
                    ERR = np.expm1(SIG ** 2 * Cmat * ds)
                    quad = np.einsum("nij,ni,nj->n", Gam, Rr, Rr) - np.einsum("nij,ij->n", Gam, ERR)
                    M2 += dMg + 0.5 * disc * quad
                    del Hy, Gam
                elif order2 == "hvp":
                    e_d = np.expm1(SIG ** 2 * ds)
                    e_o = np.expm1(SIG ** 2 * rho * ds)
                    sg = gy.sum(1)
                    rGr = np.sum(Rr * HV[:, 0], axis=1) - np.sum(gy * Rr * Rr, axis=1)
                    trG_hat = np.sum(vrad * HV[:, 1], axis=1) - sg
                    comp = (e_d - e_o) * trG_hat
                    if rho != 0.0:
                        comp = comp + e_o * (np.sum(HV[:, 2], axis=1) - sg)
                    M2 += dMg + 0.5 * disc * (rGr - comp)
                    del HV
                logx += mu * ds + SIG * dW
            g = payoff_np(logx)
            Zk = np.exp(-R * TK[k]) * g
            if k < M:
                C = np.asarray(val_batch(nets[k], jnp.float32(HEX), jnp.asarray(logx, dtype=jnp.float32)), dtype=np.float64)
                ex = (~stopped) & (g > 0) & (g >= C)
            else:
                ex = ~stopped
            Lpay[ex] = Zk[ex]
            Mi_st[ex] = Mi[ex]
            Mg_st[ex] = Mg[ex]
            M2_st[ex] = M2[ex]
            stopped |= ex
            Ui = np.maximum(Ui, Zk - Mi)
            Ug = np.maximum(Ug, Zk - Mg)
            itm = (g > 0) | (k == M)
            Ui_itm = np.where(itm, np.maximum(Ui_itm, Zk - Mi), Ui_itm)
            Ug_itm = np.where(itm, np.maximum(Ug_itm, Zk - Mg), Ug_itm)
            U2_itm = np.where(itm, np.maximum(U2_itm, Zk - M2), U2_itm)
        vals = {
            "L": Lpay, "L_cv_ito": Lpay - Mi_st, "L_cv_gbm": Lpay - Mg_st,
            "U_ito": Ui, "U_gbm": Ug, "U_ito_itm": Ui_itm, "U_gbm_itm": Ug_itm,
            "gap_ito": Ui_itm - (Lpay - Mi_st), "gap_gbm": Ug_itm - (Lpay - Mg_st),
        }
        if order2:
            vals.update({"L_cv_gbm2": Lpay - M2_st, "U_gbm2_itm": U2_itm, "gap_gbm2": U2_itm - (Lpay - M2_st)})
        for nm, v in vals.items():
            acc[nm].update(0.5 * (v[:half] + v[half:]))  # antithetic pair averages
        for nm in raw_names:
            acc_raw[nm].update(vals[nm])
        if keep_samples and len(samples["L"]) == 0:
            for nm in list(samples) + (["L_cv_gbm2", "U_gbm2_itm"] if order2 else []):
                samples[nm] = vals[nm][:keep_samples].tolist()
        n_done += n
        del logx, Mi, Mg, vals
        gc.collect()
    out = {nm: a.summary() for nm, a in acc.items()}
    out["raw"] = {nm: a.summary() for nm, a in acc_raw.items()}
    out["n_paths"] = n_done
    out["n_sub"] = n_sub
    out["seconds"] = time.time() - t0
    out["cpu_seconds"] = time.process_time() - c0
    # raw (non-antithetic) per-path variance proxies for the variance-reduction figure
    if keep_samples:
        out["samples"] = samples
    return out


# ----------------------------------------------------------------------------- LSMC + nested AB dual
from itertools import combinations_with_replacement  # noqa: E402

LSMC_DEG = 3
RIDGE_GRID = (1e-9, 1e-7, 1e-5, 1e-3)


def basis(logx, deg=LSMC_DEG):
    """Strong permutation-symmetric LSMC basis (the ridge fit adds the unpenalised intercept):
      * sorted order statistics p_(1) >= p_(2) >= p_(3) of S/K, FULL polynomial of total degree <= deg
        in (p_(1)-1, p_(2)-1, p_(3)-1)   [19 terms for deg=3, 9 for deg=2]
      * payoff (p_(1)-1)^+ = (max_i S_i - K)^+/K and its square, sum_i (p_i-1)^+, arithmetic mean of p
      * lower order statistics p_(4), p_(5) (linear + quadratic) when d >= 4.
    """
    d = logx.shape[1]
    p = np.exp(-np.sort(-logx, axis=1))  # descending order statistics S_(i)/K
    q = min(d, 3)
    z = p[:, :q] - 1.0
    n = z.shape[0]
    cols = []
    for dg in range(1, deg + 1):
        for comb in combinations_with_replacement(range(q), dg):
            c = np.ones(n)
            for j in comb:
                c = c * z[:, j]
            cols.append(c)
    e = np.maximum(p[:, 0] - 1.0, 0.0)
    cols += [e, e * e, np.maximum(p - 1.0, 0.0).sum(1), p.mean(1) - 1.0]
    for j in range(3, min(d, 5)):
        cols += [p[:, j] - 1.0, (p[:, j] - 1.0) ** 2]
    return np.stack(cols, axis=1)


def ridge_fit(B, y, rng, lam_grid=RIDGE_GRID):
    """Standardised ridge regression, intercept unpenalised, lambda chosen on a 20% hold-out."""
    mu = B.mean(0)
    sd = B.std(0) + 1e-12
    Z = (B - mu) / sd
    n, p_ = Z.shape

    def solve(Zt, yt, lam):
        zm = Zt.mean(0)
        ym = yt.mean()
        Zc = Zt - zm
        A = Zc.T @ Zc + lam * len(yt) * np.eye(p_)
        b = np.linalg.solve(A, Zc.T @ (yt - ym))
        return b, ym - zm @ b

    perm = rng.permutation(n)
    nv = max(n // 5, 1)
    va, tr = perm[:nv], perm[nv:]
    best_lam, best_mse = lam_grid[0], np.inf
    for lam in lam_grid:
        b, c = solve(Z[tr], y[tr], lam)
        mse = float(np.mean((Z[va] @ b + c - y[va]) ** 2))
        if mse < best_mse:
            best_lam, best_mse = lam, mse
    b, c = solve(Z, y, best_lam)
    return {"mu": mu, "sd": sd, "b": b, "c": c, "lam": best_lam}


def ridge_predict(mdl, B):
    return ((B - mdl["mu"]) / mdl["sd"]) @ mdl["b"] + mdl["c"]


def sim_dates(rng, logx0, n, d, Lc, k_from=0, k_to=M):
    """Exact GBM on exercise dates; returns list of logx at dates k_from+1..k_to (antithetic)."""
    mu = R - DIV - 0.5 * SIG ** 2
    half = n // 2
    out = []
    x = np.broadcast_to(logx0, (n, d)).copy()
    for _ in range(k_from, k_to):
        Zh = rng.standard_normal((half, d))
        x = x + mu * HEX + SIG * np.sqrt(HEX) * (np.concatenate([Zh, -Zh]) @ Lc.T)
        out.append(x)
    return out


def lsmc_fit(cfg, S0, n_train, seed, deg=LSMC_DEG):
    """Longstaff-Schwartz (realised cash-flow) backward regression on ITM paths, ridge + symmetric basis."""
    d = cfg["d"]
    Lc = chol_equicorr(d, cfg["rho"])
    rng = np.random.default_rng(seed)
    paths = sim_dates(rng, np.log(S0 / K), n_train, d, Lc)
    models = [None] * (M + 1)
    cf = payoff_np(paths[M - 1])  # value at t_M, in t_M dollars
    lams = {}
    for k in range(M - 1, 0, -1):
        cf = cf * np.exp(-R * HEX)
        x = paths[k - 1]
        g = payoff_np(x)
        itm = g > 0
        B = basis(x[itm], deg)
        mdl = ridge_fit(B, cf[itm], rng)
        mdl["deg"] = deg
        models[k] = mdl
        lams[k] = mdl["lam"]
        C = ridge_predict(mdl, B)
        ex = g[itm] >= C
        idx = np.where(itm)[0][ex]
        cf[idx] = g[idx]
    del paths
    gc.collect()
    return models, lams


def lsmc_exercise(models, k, x, g):
    if k == M:
        return g > 0
    itm = g > 0
    ex = np.zeros(len(g), dtype=bool)
    if itm.any():
        mdl = models[k]
        ex[itm] = g[itm] >= ridge_predict(mdl, basis(x[itm], mdl["deg"]))
    return ex


def lsmc_lower(cfg, models, S0, n_paths, seed, chunk=20000, cpu_budget=None, use_cv=True):
    """Independent-path policy value (valid lower bound). With cpu_budget the path count is set by
    the CPU-seconds budget (chunks of <= 20k antithetic paths, Welford-streamed).
    Well-tuned baseline: optional-stopping martingale control variate
        CV = sum_i (e^{-(r-delta) tau} S_i(tau) - S_i(0)) / d,  E[CV] = 0 exactly (tau <= T bounded),
    with the CV coefficient frozen from an independent 4k-path pilot (so the estimator stays unbiased)."""
    d = cfg["d"]
    Lc = chol_equicorr(d, cfg["rho"])
    rng = np.random.default_rng(seed)
    acc = WelfordAccumulator()
    acc_raw = WelfordAccumulator()
    done = 0
    c0 = time.process_time()
    beta = 0.0

    def run(n):
        paths = sim_dates(rng, np.log(S0 / K), n, d, Lc)
        pay = np.zeros(n)
        cv = np.zeros(n)
        stopped = np.zeros(n, dtype=bool)
        for k in range(1, M + 1):
            x = paths[k - 1]
            g = payoff_np(x)
            ex = (~stopped) & (lsmc_exercise(models, k, x, g) | (k == M))
            pay[ex] = np.exp(-R * TK[k]) * g[ex]
            cv[ex] = np.mean(np.exp(-(R - DIV) * TK[k]) * K * np.exp(x[ex]) - S0, axis=1)
            stopped |= ex
        return pay, cv

    if use_cv:
        pp, cc = run(4000)
        beta = float(np.cov(pp, cc)[0, 1] / max(np.var(cc, ddof=1), 1e-12))
    while (cpu_budget is None and done < n_paths) or (cpu_budget is not None and (done == 0 or time.process_time() - c0 < cpu_budget)):
        n = chunk if cpu_budget is not None else min(chunk, n_paths - done)
        n -= n % 2
        pay, cv = run(n)
        y = pay - beta * cv
        acc.update(0.5 * (y[: n // 2] + y[n // 2:]))
        acc_raw.update(0.5 * (pay[: n // 2] + pay[n // 2:]))
        done += n
    acc.raw = acc_raw
    acc.beta = beta
    return acc


def inner_continuation(models, k, x0, n_inner, Lc, rng):
    """Policy continuation value C_hat(t_k, x0): mean discounted LSMC-policy payoff of n_inner
    antithetic inner paths started at (t_k, x0), exercising from t_{k+1} on.  Only antithetic pairs
    with at least one live member are propagated (stopped pairs are dropped -> big speed-up)."""
    m, d = x0.shape
    mu = R - DIV - 0.5 * SIG ** 2
    half = n_inner // 2
    P = m * half
    xa = np.repeat(x0, half, axis=0)
    xb = xa.copy()
    owner = np.repeat(np.arange(m), half)
    pay = np.zeros((P, 2))
    st = np.zeros((P, 2), dtype=bool)
    alive = np.arange(P)
    sh = SIG * np.sqrt(HEX)
    dr = mu * HEX
    for kk in range(k + 1, M + 1):
        if len(alive) == 0:
            break
        Zc = rng.standard_normal((len(alive), d)) @ Lc.T
        xa[alive] += dr + sh * Zc
        xb[alive] += dr - sh * Zc
        disc = np.exp(-R * TK[kk])
        for member, xm in ((0, xa), (1, xb)):
            sel = alive[~st[alive, member]]
            if len(sel) == 0:
                continue
            xs = xm[sel]
            gi = payoff_np(xs)
            exi = lsmc_exercise(models, kk, xs, gi)
            pay[sel[exi], member] = disc * gi[exi]
            st[sel[exi], member] = True
        alive = alive[~(st[alive, 0] & st[alive, 1])]
    vals = pay.mean(axis=1)
    return np.bincount(owner, weights=vals, minlength=m) / half


def ab_nested_dual(cfg, models, S0, n_outer, n_inner, seed, cpu_budget=None, max_chunk=2000):
    """Andersen-Broadie (2004) nested dual with Broadie-Cao (2008) ITM restriction.
    Martingale from the LSMC policy value process L_k (= Z_k if exercise, C_hat_k otherwise),
    M_k = L_k - L_0 - sum_{j<k, ex_j} (C_hat_j - Z_j).  Returns accumulator of
    D = max_{k in ITM u {M}} (Z_k - L_k + Ssum_k), so U = L_0_hat + E[D].
    With cpu_budget the number of outer paths is set by the CPU-seconds budget."""
    d = cfg["d"]
    Lc = chol_equicorr(d, cfg["rho"])
    mu = R - DIV - 0.5 * SIG ** 2
    rng = np.random.default_rng(seed)
    accD = WelfordAccumulator()
    n_inner_sims = 0
    done = 0
    c0 = time.process_time()
    no = 20  # first (pilot) chunk; later chunks sized to ~2 CPU-seconds
    target = 2.0
    while True:
        if cpu_budget is None:
            if done >= n_outer:
                break
            no = min(no, n_outer - done)
        else:
            spent = time.process_time() - c0
            if done > 0 and spent >= cpu_budget:
                break
            if done > 0:
                per = spent / done
                no = int(np.clip(min(target, cpu_budget - spent) / per, 5, max_chunk))
        x = np.full((no, d), np.log(S0 / K))
        Ssum = np.zeros(no)
        D = np.full(no, -np.inf)
        for k in range(1, M + 1):
            x = x + mu * HEX + SIG * np.sqrt(HEX) * (rng.standard_normal((no, d)) @ Lc.T)
            g = payoff_np(x)
            Zk = np.exp(-R * TK[k]) * g
            if k == M:
                D = np.maximum(D, Ssum)  # Z_M - L_M + Ssum with L_M = Z_M
                break
            itm = g > 0
            ex = lsmc_exercise(models, k, x, g)
            Chat = np.zeros(no)
            idx = np.where(itm)[0]
            if len(idx):
                n_inner_sims += len(idx)
                Chat[idx] = inner_continuation(models, k, x[idx], n_inner, Lc, rng)
            Lk = np.where(ex, Zk, Chat)
            D = np.where(itm, np.maximum(D, Zk - Lk + Ssum), D)
            Ssum = Ssum + np.where(ex & itm, Chat - Zk, 0.0)
        accD.update(D)
        done += no
        gc.collect()
    return accD, n_inner_sims


# ----------------------------------------------------------------------------- stages
def stage_train(cfg_name, steps_first, steps_rest, tag=""):
    cfg = CONFIGS[cfg_name]
    print(f"[train] {cfg_name}{tag} cfg={cfg}", flush=True)
    nets, hist, secs, cpu_secs = train_pinn(cfg, seed=11, steps_first=steps_first, steps_rest=steps_rest)
    save_nets(nets, os.path.join(H7, f"pinn_{cfg_name}{tag}.eqx"))
    save_json(os.path.join(H7, f"partial_A_{cfg_name}{tag}_train.json"),
              {"config": cfg_name, "train_seconds": secs, "train_cpu_seconds": cpu_secs, "threads": 2,
               "steps_first": steps_first, "steps_rest": steps_rest,
               "loss_hist": {str(k): v for k, v in hist.items()}, "peak_rss_mb": get_rss_mb()})
    print(f"[train] done in {secs:.1f}s rss={get_rss_mb():.0f}MB", flush=True)


def stage_eval(cfg_name, n_paths, tag="", order2=False, n_sub=N_SUB, eval_tag=""):
    cfg = CONFIGS[cfg_name]
    nets = load_nets(cfg, os.path.join(H7, f"pinn_{cfg_name}{tag}.eqx"))
    fns = make_jax_fns()
    res = {}
    for i, S0 in enumerate(S0S):
        out = eval_pinn_bounds(nets, cfg, S0, n_paths, seed=1000 + i, fns=fns, order2=order2, n_sub=n_sub,
                               keep_samples=4000 if (cfg_name == "d5_rho0" and S0 == 100.0 and not tag and not eval_tag) else 0)
        res[str(int(S0))] = out
        print(f"[eval] {cfg_name}{tag} S0={S0}: L={out['L']['mean']:.4f}+-{out['L']['se']:.4f} "
              f"Lcv={out['L_cv_gbm']['mean']:.4f}+-{out['L_cv_gbm']['se']:.4f} "
              f"U_ito={out['U_ito_itm']['mean']:.4f}+-{out['U_ito_itm']['se']:.4f} "
              f"U_gbm={out['U_gbm_itm']['mean']:.4f}+-{out['U_gbm_itm']['se']:.4f} "
              + (f"U_gbm2={out['U_gbm2_itm']['mean']:.4f}+-{out['U_gbm2_itm']['se']:.4f} Lcv2={out['L_cv_gbm2']['mean']:.4f} "
                 if order2 else "")
              + f"({out['seconds']:.1f}s, cpu {out['cpu_seconds']:.1f}s, rss={get_rss_mb():.0f}MB)", flush=True)
        gc.collect()
    for v in res.values():
        v["order2_mode"] = order2
    save_json(os.path.join(H7, f"partial_A_{cfg_name}{tag}_eval{eval_tag}.json"), res)


def pinn_budget_cpu(cfg_name, tag=""):
    """Per-S0 amortised CPU-seconds of the zero-nested PINN pipeline: (train + sum_S0 eval) / 3."""
    tr = load_json(os.path.join(H7, f"partial_A_{cfg_name}{tag}_train.json"))
    ev = load_json(os.path.join(H7, f"partial_A_{cfg_name}{tag}_eval.json"))
    tot_c = tr["train_cpu_seconds"] + sum(ev[s]["cpu_seconds"] for s in ev)
    tot_w = tr["train_seconds"] + sum(ev[s]["seconds"] for s in ev)
    return tot_c / len(ev), tot_w / len(ev)


def lsmc_allocation(cfg, S0, budget, n_in_list, seed_base, n_train, frac_lower=None, deg=LSMC_DEG, charge_fit=True):
    """Equal-CPU-budget LSMC + Andersen-Broadie: one regression (n_train paths), an independent lower
    bound using frac_lower of the remaining budget, then for each n_inner an independent AB run whose
    number of outer paths N_outer is set so that t_fit + t_pilot + t_lower + t_dual == budget (CPU-s).
    frac_lower=None -> optimal split chosen from short pilots (pilot cost is charged to the budget):
    minimise 1.96 (se_L + sqrt(se_L^2 + se_D^2)) with se_L^2 = v_L c_L / (f B), se_D^2 = v_D c_D / ((1-f) B)."""
    c0, w0 = time.process_time(), time.time()
    models, lams = lsmc_fit(cfg, S0, n_train, seed=seed_base, deg=deg)
    split = {}
    if frac_lower is None:
        n_ref = sorted(n_in_list)[len(n_in_list) // 2]
        cp = time.process_time()
        accP, _ = ab_nested_dual(cfg, models, S0, 60, n_ref, seed=seed_base + 5)
        cD = (time.process_time() - cp) / 60.0
        cp = time.process_time()
        accLP = lsmc_lower(cfg, models, S0, 20000, seed=seed_base + 6)
        cL = (time.process_time() - cp) / accLP.count
        rem = max(budget - (time.process_time() - c0), 1.0)
        fs = np.linspace(0.05, 0.95, 91)
        crit = [1.96 * (np.sqrt(accLP.variance * cL / (f * rem))
                        + np.sqrt(accLP.variance * cL / (f * rem) + accP.variance * cD / ((1 - f) * rem))) for f in fs]
        frac_lower = float(fs[int(np.argmin(crit))])
        split = {"pilot_n_inner": n_ref, "pilot_cost_outer": cD, "pilot_var_D": float(accP.variance),
                 "pilot_cost_pair": cL, "pilot_var_L": float(accLP.variance), "frac_lower_opt": frac_lower}
    t_fit_c, t_fit_w = time.process_time() - c0, time.time() - w0
    t_fit_c_actual = t_fit_c
    if not charge_fit:  # amortised regime: regression (like PINN training) is not charged to the per-S0 budget
        t_fit_c = 0.0
        t_fit_w = 0.0
    c0, w0 = time.process_time(), time.time()
    accL = lsmc_lower(cfg, models, S0, None, seed=seed_base + 1,
                      cpu_budget=frac_lower * max(budget - t_fit_c, 1.0))
    t_low_c, t_low_w = time.process_time() - c0, time.time() - w0
    L, seL = float(accL.mean), float(accL.se)
    rows = []
    for j, n_in in enumerate(n_in_list):
        rem = max(budget - t_fit_c - t_low_c, 0.5)
        c0, w0 = time.process_time(), time.time()
        accD, nis = ab_nested_dual(cfg, models, S0, None, n_in, seed=seed_base + 10 + j, cpu_budget=rem)
        t_d_c, t_d_w = time.process_time() - c0, time.time() - w0
        U = L + float(accD.mean)
        seU = float(np.sqrt(seL ** 2 + accD.se ** 2))
        row = {
            "n_inner": int(n_in), "n_outer": int(accD.count), "n_inner_sims": int(nis),
            "L": L, "L_se": seL, "U": U, "U_se": seU, "gap": float(accD.mean), "gap_se": float(accD.se),
            "D_std": float(accD.std),
            "width95": (U + 1.96 * seU) - (L - 1.96 * seL),
            "t_fit_cpu": t_fit_c, "t_lower_cpu": t_low_c, "t_dual_cpu": t_d_c,
            "t_total_cpu": t_fit_c + t_low_c + t_d_c,
            "t_fit_wall": t_fit_w, "t_lower_wall": t_low_w, "t_dual_wall": t_d_w,
            "t_total_wall": t_fit_w + t_low_w + t_d_w,
        }
        rows.append(row)
        print(f"  [alloc] {S0=} budget={budget:.1f}s n_in={n_in:4d} n_out={accD.count:6d}: L={L:.4f}+-{seL:.4f} "
              f"U={U:.4f}+-{seU:.4f} gap={accD.mean:.4f}+-{accD.se:.4f} W95={row['width95']:.4f} "
              f"(cpu fit {t_fit_c:.1f} low {t_low_c:.1f} dual {t_d_c:.1f}; wall tot {row['t_total_wall']:.1f}) "
              f"rss={get_rss_mb():.0f}MB", flush=True)
        gc.collect()
    best = int(np.argmin([r["width95"] for r in rows]))
    return {"S0": S0, "budget_cpu": budget, "n_train": n_train, "deg": deg, "frac_lower": frac_lower, "split": split,
            "charge_fit": charge_fit, "t_fit_cpu_actual": t_fit_c_actual,
            "ridge_lambda": {str(k): v for k, v in lams.items()}, "n_lower": int(accL.count * 2),
            "L": accL.summary(), "L_raw_no_cv": accL.raw.summary(), "cv_beta": accL.beta,
            "lower_cv_vrf": float(accL.raw.variance / max(accL.variance, 1e-16)),
            "rows": rows, "best_idx": best, "best": rows[best]}


def _budget_arg(cfg_name, budget):
    if budget > 0:
        return budget, None
    bc, bw = pinn_budget_cpu(cfg_name)
    return bc, bw


def stage_lsmc_scan(cfg_name, budget, n_in_list, n_train, tag=""):
    """Allocation scan (S0=100): which n_inner minimises the 95% bracket width at the PINN's budget."""
    cfg = CONFIGS[cfg_name]
    b, bw = _budget_arg(cfg_name, budget)
    print(f"[lsmc_scan] {cfg_name} budget={b:.1f} CPU-s/S0 (PINN wall {bw}) n_in={n_in_list}", flush=True)
    out = lsmc_allocation(cfg, 100.0, b, n_in_list, seed_base=6100, n_train=n_train)
    out["pinn_budget_wall"] = bw
    save_json(os.path.join(H7, f"partial_A_{cfg_name}_lsmc_scan{tag}.json"), out)


def stage_lsmc(cfg_name, budget, n_inner, n_train, s0_list=None, tag=""):
    """Head-line equal-CPU-budget LSMC+AB bounds for all S0 with the pre-selected n_inner (fresh seeds)."""
    cfg = CONFIGS[cfg_name]
    b, bw = _budget_arg(cfg_name, budget)
    path = os.path.join(H7, f"partial_A_{cfg_name}_lsmc{tag}.json")
    res = load_json(path) if os.path.exists(path) else {}
    for i, S0 in enumerate(S0S):
        if s0_list is not None and int(S0) not in s0_list:
            continue
        print(f"[lsmc] {cfg_name} S0={S0} budget={b:.1f} CPU-s n_inner={n_inner}", flush=True)
        o = lsmc_allocation(cfg, S0, b, [n_inner], seed_base=2000 + 100 * i, n_train=n_train)
        best = o["best"]
        o.update({"U": best["U"], "U_se": best["U_se"], "gap": best["gap"], "gap_se": best["gap_se"],
                  "n_outer": best["n_outer"], "n_inner": best["n_inner"], "pinn_budget_wall": bw})
        res[str(int(S0))] = o
        save_json(path, res)
        gc.collect()


def stage_pareto_lsmc(cfg_name, budgets, n_in_list, n_train, S0=100.0, charge_fit=True):
    """LSMC+AB Pareto curve (S0=100): for each CPU budget an independent run per n_inner."""
    cfg = CONFIGS[cfg_name]
    path = os.path.join(H7, f"partial_A_{cfg_name}_pareto_lsmc.json")
    res = load_json(path) if os.path.exists(path) else {}
    for ib, b in enumerate(budgets):
        print(f"[pareto_lsmc] {cfg_name} budget={b:.1f} CPU-s", flush=True)
        o = lsmc_allocation(cfg, S0, b, n_in_list, seed_base=7000 + 100 * ib + (0 if charge_fit else 50),
                            n_train=n_train, charge_fit=charge_fit)
        res[f"{b:.1f}" + ("" if charge_fit else "_amort")] = o
        save_json(path, res)
        gc.collect()


def pinn_budget_variant(cfg_name, tag="", eval_tag=""):
    tr = load_json(os.path.join(H7, f"partial_A_{cfg_name}{tag}_train.json"))
    ev = load_json(os.path.join(H7, f"partial_A_{cfg_name}{tag}_eval{eval_tag}.json"))
    return ((tr["train_cpu_seconds"] + sum(ev[s]["cpu_seconds"] for s in ev)) / len(ev),
            (tr["train_seconds"] + sum(ev[s]["seconds"] for s in ev)) / len(ev))


def stage_lsmc_all(cfg_name, n_train, pareto_2x=True):
    """Full equal-budget LSMC+AB protocol for one configuration:
      1. B2 = per-S0 CPU budget of the main PINN pipeline (2nd-order dual), B1 = 1st-order pipeline.
      2. allocation scan at B2 (S0=100, n_inner in {32..512}) -> n* (min W95).
      3. head-line run, all S0, budget B2, n_inner = n*, fresh seeds.
      4. Pareto points (S0=100) at B1 (and 2*B2) with n_inner in {n*/2, n*, 2n*} -> n1* at B1.
      5. head-line run, all S0, budget B1, n_inner = n1*, fresh seeds (-> *_lsmc_o1budget.json)."""
    B2, B2w = pinn_budget_variant(cfg_name)
    B1, B1w = pinn_budget_variant(cfg_name, eval_tag="_o1")
    print(f"[lsmc_all] {cfg_name}: B2={B2:.1f} CPU-s (wall {B2w:.1f}), B1={B1:.1f} CPU-s (wall {B1w:.1f})", flush=True)
    stage_lsmc_scan(cfg_name, B2, [32, 64, 128, 256, 512], n_train)
    sc = load_json(os.path.join(H7, f"partial_A_{cfg_name}_lsmc_scan.json"))
    n_star = sc["best"]["n_inner"]
    stage_lsmc(cfg_name, B2, n_star, n_train)
    nl = sorted(set([max(16, n_star // 2), n_star, 2 * n_star]))
    budgets = [B1] + ([2.0 * B2] if pareto_2x else [])
    stage_pareto_lsmc(cfg_name, budgets, nl, n_train)
    pa = load_json(os.path.join(H7, f"partial_A_{cfg_name}_pareto_lsmc.json"))
    n1 = pa[f"{B1:.1f}"]["best"]["n_inner"]
    stage_lsmc(cfg_name, B1, n1, n_train, tag="_o1budget")


def stage_lsmc_amort(cfg_name, n_train):
    """Amortised regime (training / regression reused across many S0, e.g. intraday re-pricing): the PINN's
    marginal cost per S0 is its evaluation only; LSMC+AB symmetrically gets its regression for free and
    the same marginal CPU budget for lower bound + nested dual."""
    out = {}
    for etag in ("_o1", ""):
        ev = load_json(os.path.join(H7, f"partial_A_{cfg_name}_eval{etag}.json"))
        out[etag or "_o2"] = sum(ev[s]["cpu_seconds"] for s in ev) / len(ev)
    print(f"[lsmc_amort] {cfg_name}: eval-only CPU-s/S0 = {out}", flush=True)
    stage_pareto_lsmc(cfg_name, [out["_o1"], out["_o2"]], [64, 128, 256, 512], n_train, charge_fit=False)


def stage_lsmc_pilot(cfg_name, n_train):
    """Pilot (independent seeds, S0=100): basis degree 2 vs 3 and n_train -> policy value (lower bound)."""
    cfg = CONFIGS[cfg_name]
    rows = []
    for deg in (2, 3):
        for nt in (50000, n_train, 2 * n_train):
            c0 = time.process_time()
            models, lams = lsmc_fit(cfg, 100.0, nt, seed=9100 + deg, deg=deg)
            tf = time.process_time() - c0
            c0 = time.process_time()
            accL = lsmc_lower(cfg, models, 100.0, 200000, seed=9200)
            tl = time.process_time() - c0
            rows.append({"deg": deg, "n_train": nt, "L": float(accL.mean), "L_se": float(accL.se),
                         "t_fit_cpu": tf, "t_lower_cpu_200k": tl, "lams": {str(k): v for k, v in lams.items()}})
            print(f"[pilot] {cfg_name} deg={deg} n_train={nt}: L={accL.mean:.4f}+-{accL.se:.4f} "
                  f"(fit {tf:.1f}s, lower200k {tl:.1f}s) lam={sorted(set(lams.values()))}", flush=True)
            gc.collect()
    save_json(os.path.join(H7, f"partial_A_{cfg_name}_lsmc_pilot.json"), rows)


def stage_substeps(n_paths=10000, cfg_name="d5_rho0", order2="hess", ns_list=(1, 2, 4, 8, 16, 32, 64)):
    """Bias / variance of the zero-nested dual vs number of graded Ito sub-steps (S0=100), first-order
    (ito, gbm) and second-order (gbm2) martingales."""
    cfg = CONFIGS[cfg_name]
    nets = load_nets(cfg, os.path.join(H7, f"pinn_{cfg_name}.eqx"))
    fns = make_jax_fns()
    res = {}
    keys = ["L", "L_cv_gbm", "L_cv_ito", "U_ito_itm", "U_gbm_itm", "gap_gbm", "gap_ito", "raw"]
    if order2:
        keys += ["L_cv_gbm2", "U_gbm2_itm", "gap_gbm2"]
    for ns in ns_list:
        out = eval_pinn_bounds(nets, cfg, 100.0, n_paths, seed=777, n_sub=ns, fns=fns, order2=order2)
        res[str(ns)] = {k: out[k] for k in keys}
        res[str(ns)]["seconds"] = out["seconds"]
        res[str(ns)]["cpu_seconds"] = out["cpu_seconds"]
        msg = (f"[substeps] {cfg_name} n_sub={ns}: U_ito={out['U_ito_itm']['mean']:.4f}+-{out['U_ito_itm']['se']:.4f} "
               f"U_gbm={out['U_gbm_itm']['mean']:.4f}+-{out['U_gbm_itm']['se']:.4f} "
               f"Lcv={out['L_cv_gbm']['mean']:.4f}+-{out['L_cv_gbm']['se']:.4f}")
        if order2:
            msg += (f" | U_gbm2={out['U_gbm2_itm']['mean']:.4f}+-{out['U_gbm2_itm']['se']:.4f} "
                    f"Lcv2={out['L_cv_gbm2']['mean']:.4f}+-{out['L_cv_gbm2']['se']:.4f}")
        print(msg + f" ({out['seconds']:.1f}s)", flush=True)
        res[str(ns)]["order2_mode"] = order2
        sfx = ("" if cfg_name == "d5_rho0" else "_" + cfg_name) + ("" if order2 in ("hess", False) else "_" + str(order2))
        save_json(os.path.join(H7, f"partial_A_substeps{sfx}.json"), res)
        gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="d5_rho0")
    ap.add_argument("--stage", required=True,
                    choices=["train", "eval", "lsmc_scan", "lsmc", "pareto_lsmc", "substeps", "lsmc_pilot", "lsmc_all", "lsmc_amort"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--steps_first", type=int, default=1000)
    ap.add_argument("--steps_rest", type=int, default=450)
    ap.add_argument("--n_eval", type=int, default=20000)
    ap.add_argument("--n_train", type=int, default=60000)
    ap.add_argument("--n_inner", type=int, default=128)
    ap.add_argument("--n_in_list", type=str, default="32,64,128,256,512")
    ap.add_argument("--budget", type=float, default=0.0, help="CPU-s per S0; 0 = PINN amortised budget")
    ap.add_argument("--budgets", type=str, default="")
    ap.add_argument("--s0", type=str, default="")
    ap.add_argument("--order2", action="store_true", help="eval: also the 2nd-order (gamma) martingale")
    ap.add_argument("--no_order2", action="store_true", help="substeps: skip the 2nd-order martingale")
    ap.add_argument("--order2_mode", default="hess", choices=["hess", "hvp"])
    ap.add_argument("--ns_list", default="1,2,4,8,16,32,64")
    ap.add_argument("--n_sub", type=int, default=N_SUB)
    ap.add_argument("--eval_tag", default="")
    ap.add_argument("--amortised", action="store_true", help="pareto_lsmc: do not charge the regression")
    a = ap.parse_args()
    s0_list = [int(s) for s in a.s0.split(",")] if a.s0 else None
    n_in_list = [int(s) for s in a.n_in_list.split(",")]
    if a.stage == "train":
        stage_train(a.config, a.steps_first, a.steps_rest, a.tag)
    elif a.stage == "eval":
        stage_eval(a.config, a.n_eval, a.tag, order2=(a.order2_mode if a.order2 else False), n_sub=a.n_sub,
                   eval_tag=a.eval_tag)
    elif a.stage == "lsmc_scan":
        stage_lsmc_scan(a.config, a.budget, n_in_list, a.n_train, a.tag)
    elif a.stage == "lsmc":
        stage_lsmc(a.config, a.budget, a.n_inner, a.n_train, s0_list, a.tag)
    elif a.stage == "pareto_lsmc":
        stage_pareto_lsmc(a.config, [float(b) for b in a.budgets.split(",")], n_in_list, a.n_train,
                          charge_fit=not a.amortised)
    elif a.stage == "substeps":
        stage_substeps(n_paths=a.n_eval, cfg_name=a.config, order2=(False if a.no_order2 else a.order2_mode),
                       ns_list=[int(v) for v in a.ns_list.split(",")])
    elif a.stage == "lsmc_all":
        stage_lsmc_all(a.config, a.n_train, pareto_2x=not a.config.endswith("03"))
    elif a.stage == "lsmc_amort":
        stage_lsmc_amort(a.config, a.n_train)
    elif a.stage == "lsmc_pilot":
        stage_lsmc_pilot(a.config, a.n_train)
    print(f"[done] rss {get_rss_mb():.0f}MB", flush=True)
