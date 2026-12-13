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
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import configure_cpu, get_rss_mb, WelfordAccumulator, setup_style  # noqa: E402

configure_cpu(threads=1, enable_x64=True)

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

    return val_batch, grad_batch, val_grad_batch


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

    nets = [None] * (M + 1)
    key, sk = jax.random.split(key)
    net = IntervalNet(d, sk)
    hist = {}
    t_start = time.time()
    for k in range(M, 0, -1):
        last = k == M
        n_steps = steps_first if last else steps_rest
        sched = optax.warmup_cosine_decay_schedule(1e-4, 3e-3 if last else 1.5e-3, max(5, n_steps // 20), n_steps, 5e-5)
        opt = optax.adam(sched)
        st = opt.init(eqx.filter(net, eqx.is_array))
        step = make_step(opt, last)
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
    return nets[1:], hist, time.time() - t_start


def save_nets(nets, path):
    eqx.tree_serialise_leaves(path, nets)


def load_nets(cfg, path):
    skel = [IntervalNet(cfg["d"], jax.random.PRNGKey(i)) for i in range(M)]
    return eqx.tree_deserialise_leaves(path, skel)


# ----------------------------------------------------------------------------- zero-nested dual
def eval_pinn_bounds(nets, cfg, S0, n_paths, seed, n_sub=N_SUB, chunk=10000, fns=None, keep_samples=0):
    """One forward simulation per path: primal (PINN stopping), zero-nested Ito dual, CV primal."""
    d, rho = cfg["d"], cfg["rho"]
    Lc = chol_equicorr(d, rho)
    mu = R - DIV - 0.5 * SIG ** 2
    val_batch, grad_batch, _ = fns
    fr = substep_fracs(n_sub)
    rng = np.random.default_rng(seed)
    names = ["L", "L_cv_ito", "L_cv_gbm", "U_ito", "U_gbm", "U_ito_itm", "U_gbm_itm", "gap_ito", "gap_gbm"]
    acc = {nm: WelfordAccumulator() for nm in names}
    samples = {nm: [] for nm in ["L", "L_cv_gbm", "U_gbm", "U_ito"]}
    t0 = time.time()
    n_done = 0
    while n_done < n_paths:
        n = min(chunk, n_paths - n_done)
        n -= n % 2
        half = n // 2
        logx = np.full((n, d), np.log(S0 / K))
        Mi = np.zeros(n)
        Mg = np.zeros(n)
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
                gy = np.asarray(grad_batch(net, jnp.float32(tau), jnp.asarray(logx, dtype=jnp.float32)), dtype=np.float64)
                Zh = rng.standard_normal((half, d))
                dW = np.sqrt(ds) * (np.concatenate([Zh, -Zh]) @ Lc.T)
                disc = np.exp(-R * s)
                Mi += disc * SIG * np.sum(gy * dW, axis=1)
                Mg += disc * np.sum(gy * np.expm1(SIG * dW - 0.5 * SIG ** 2 * ds), axis=1)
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
            stopped |= ex
            Ui = np.maximum(Ui, Zk - Mi)
            Ug = np.maximum(Ug, Zk - Mg)
            itm = (g > 0) | (k == M)
            Ui_itm = np.where(itm, np.maximum(Ui_itm, Zk - Mi), Ui_itm)
            Ug_itm = np.where(itm, np.maximum(Ug_itm, Zk - Mg), Ug_itm)
        vals = {
            "L": Lpay, "L_cv_ito": Lpay - Mi_st, "L_cv_gbm": Lpay - Mg_st,
            "U_ito": Ui, "U_gbm": Ug, "U_ito_itm": Ui_itm, "U_gbm_itm": Ug_itm,
            "gap_ito": Ui_itm - (Lpay - Mi_st), "gap_gbm": Ug_itm - (Lpay - Mg_st),
        }
        for nm, v in vals.items():
            acc[nm].update(0.5 * (v[:half] + v[half:]))  # antithetic pair averages
        if keep_samples and len(samples["L"]) == 0:
            for nm in samples:
                samples[nm] = vals[nm][:keep_samples].tolist()
        n_done += n
        del logx, Mi, Mg, vals
        gc.collect()
    out = {nm: a.summary() for nm, a in acc.items()}
    out["n_paths"] = n_done
    out["n_sub"] = n_sub
    out["seconds"] = time.time() - t0
    # raw (non-antithetic) per-path variance proxies for the variance-reduction figure
    if keep_samples:
        out["samples"] = samples
    return out


# ----------------------------------------------------------------------------- LSMC + nested AB dual
def basis(logx):
    """Rich symmetric basis on order statistics p1>=p2>=p3 (S/K) and aggregates."""
    p = np.exp(-np.sort(-logx, axis=1))
    p1, p2, p3 = p[:, 0], p[:, 1], p[:, 2]
    s1 = p.sum(1)
    s2 = (p ** 2).sum(1)
    e = np.maximum(p1 - 1.0, 0.0)
    cols = [np.ones_like(p1), p1, p1 ** 2, p1 ** 3, p1 ** 4, p2, p2 ** 2, p2 ** 3, p3, p3 ** 2,
            p1 * p2, p1 * p3, p2 * p3, p1 ** 2 * p2, p1 * p2 ** 2, p1 * p2 * p3, e, e ** 2, s1, s2,
            p[:, 3] if p.shape[1] > 3 else np.zeros_like(p1)]
    return np.stack(cols, axis=1)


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


def lsmc_fit(cfg, S0, n_train, seed):
    d = cfg["d"]
    Lc = chol_equicorr(d, cfg["rho"])
    rng = np.random.default_rng(seed)
    paths = sim_dates(rng, np.log(S0 / K), n_train, d, Lc)
    betas = [None] * (M + 1)
    cf = payoff_np(paths[M - 1])  # value at t_M, discounted to t_M
    for k in range(M - 1, 0, -1):
        cf = cf * np.exp(-R * HEX)
        x = paths[k - 1]
        g = payoff_np(x)
        itm = g > 0
        B = basis(x[itm])
        beta, *_ = np.linalg.lstsq(B, cf[itm], rcond=None)
        betas[k] = beta
        C = B @ beta
        ex = g[itm] >= C
        idx = np.where(itm)[0][ex]
        cf[idx] = g[idx]
    del paths
    gc.collect()
    return betas


def lsmc_exercise(betas, k, x, g):
    if k == M:
        return g > 0
    itm = g > 0
    ex = np.zeros(len(g), dtype=bool)
    if itm.any():
        ex[itm] = g[itm] >= basis(x[itm]) @ betas[k]
    return ex


def lsmc_lower(cfg, betas, S0, n_paths, seed, chunk=10000):
    d = cfg["d"]
    Lc = chol_equicorr(d, cfg["rho"])
    rng = np.random.default_rng(seed)
    acc = WelfordAccumulator()
    done = 0
    while done < n_paths:
        n = min(chunk, n_paths - done)
        n -= n % 2
        paths = sim_dates(rng, np.log(S0 / K), n, d, Lc)
        pay = np.zeros(n)
        stopped = np.zeros(n, dtype=bool)
        for k in range(1, M + 1):
            x = paths[k - 1]
            g = payoff_np(x)
            ex = (~stopped) & lsmc_exercise(betas, k, x, g)
            pay[ex] = np.exp(-R * TK[k]) * g[ex]
            stopped |= ex
        acc.update(0.5 * (pay[: n // 2] + pay[n // 2:]))
        done += n
    return acc


def ab_nested_dual(cfg, betas, S0, n_outer, n_inner, L0_hat, seed, outer_chunk=100):
    """Andersen-Broadie (2004) nested dual with Broadie-Cao ITM restriction.
    Returns the duality-gap accumulator D (U = L0_hat + E[D])."""
    d = cfg["d"]
    Lc = chol_equicorr(d, cfg["rho"])
    mu = R - DIV - 0.5 * SIG ** 2
    rng = np.random.default_rng(seed)
    accD = WelfordAccumulator()
    n_inner_sims = 0
    done = 0
    while done < n_outer:
        no = min(outer_chunk, n_outer - done)
        # outer paths (no antithetic: each outer path is an iid sample of the max)
        x = np.full((no, d), np.log(S0 / K))
        Ssum = np.zeros(no)  # sum_{j<k, ex_j} (C_hat_j - Z_j)
        D = np.full(no, -np.inf)
        for k in range(1, M + 1):
            x = x + mu * HEX + SIG * np.sqrt(HEX) * (rng.standard_normal((no, d)) @ Lc.T)
            g = payoff_np(x)
            Zk = np.exp(-R * TK[k]) * g
            if k == M:
                Lk = Zk
                D = np.maximum(D, Zk - Lk + Ssum)
                break
            itm = g > 0
            ex = lsmc_exercise(betas, k, x, g)
            Chat = np.zeros(no)
            idx = np.where(itm)[0]
            if len(idx):
                n_inner_sims += len(idx)
                # inner simulation from (t_k, x[idx]) following the LSMC policy from k+1
                xi = np.repeat(x[idx][:, None, :], n_inner, axis=1)  # (m, n_in, d)
                m_ = len(idx)
                half = n_inner // 2
                pay = np.zeros((m_, n_inner))
                st = np.zeros((m_, n_inner), dtype=bool)
                for kk in range(k + 1, M + 1):
                    Zh = rng.standard_normal((m_, half, d))
                    xi = xi + mu * HEX + SIG * np.sqrt(HEX) * (np.concatenate([Zh, -Zh], axis=1) @ Lc.T)
                    flat = xi.reshape(-1, d)
                    gi = payoff_np(flat)
                    exi = lsmc_exercise(betas, kk, flat, gi).reshape(m_, n_inner) & (~st)
                    pay = np.where(exi, np.exp(-R * TK[kk]) * gi.reshape(m_, n_inner), pay)
                    st |= exi
                Chat[idx] = pay.mean(axis=1)
                del xi, pay, st
            Lk = np.where(ex, Zk, Chat)
            D = np.where(itm, np.maximum(D, Zk - Lk + Ssum), D)
            Ssum = Ssum + np.where(ex & itm, Chat - Zk, 0.0)
        accD.update(D + 0.0)
        done += no
        gc.collect()
    return accD, n_inner_sims


# ----------------------------------------------------------------------------- stages
def stage_train(cfg_name, steps_first, steps_rest, tag=""):
    cfg = CONFIGS[cfg_name]
    print(f"[train] {cfg_name}{tag} cfg={cfg}", flush=True)
    nets, hist, secs = train_pinn(cfg, seed=11, steps_first=steps_first, steps_rest=steps_rest)
    save_nets(nets, os.path.join(H7, f"pinn_{cfg_name}{tag}.eqx"))
    save_json(os.path.join(H7, f"partial_A_{cfg_name}{tag}_train.json"),
              {"config": cfg_name, "train_seconds": secs, "steps_first": steps_first, "steps_rest": steps_rest,
               "loss_hist": {str(k): v for k, v in hist.items()}, "peak_rss_mb": get_rss_mb()})
    print(f"[train] done in {secs:.1f}s rss={get_rss_mb():.0f}MB", flush=True)


def stage_eval(cfg_name, n_paths, tag=""):
    cfg = CONFIGS[cfg_name]
    nets = load_nets(cfg, os.path.join(H7, f"pinn_{cfg_name}{tag}.eqx"))
    fns = make_jax_fns()
    res = {}
    for i, S0 in enumerate(S0S):
        out = eval_pinn_bounds(nets, cfg, S0, n_paths, seed=1000 + i, fns=fns,
                               keep_samples=4000 if (cfg_name == "d5_rho0" and S0 == 100.0 and not tag) else 0)
        res[str(int(S0))] = out
        print(f"[eval] {cfg_name}{tag} S0={S0}: L={out['L']['mean']:.4f}+-{out['L']['se']:.4f} "
              f"Lcv={out['L_cv_gbm']['mean']:.4f}+-{out['L_cv_gbm']['se']:.4f} "
              f"U_ito={out['U_ito_itm']['mean']:.4f}+-{out['U_ito_itm']['se']:.4f} "
              f"U_gbm={out['U_gbm_itm']['mean']:.4f}+-{out['U_gbm_itm']['se']:.4f} "
              f"({out['seconds']:.1f}s, rss={get_rss_mb():.0f}MB)", flush=True)
        gc.collect()
    save_json(os.path.join(H7, f"partial_A_{cfg_name}{tag}_eval.json"), res)


def stage_lsmc(cfg_name, n_train, n_lower, n_outer, n_inner, s0_list=None, tag=""):
    cfg = CONFIGS[cfg_name]
    res = {}
    path = os.path.join(H7, f"partial_A_{cfg_name}_lsmc{tag}.json")
    if os.path.exists(path):
        res = load_json(path)
    for i, S0 in enumerate(S0S):
        if s0_list is not None and int(S0) not in s0_list:
            continue
        t0 = time.time()
        betas = lsmc_fit(cfg, S0, n_train, seed=2000 + i)
        t_fit = time.time() - t0
        t0 = time.time()
        accL = lsmc_lower(cfg, betas, S0, n_lower, seed=3000 + i)
        t_low = time.time() - t0
        t0 = time.time()
        accD, n_inner_sims = ab_nested_dual(cfg, betas, S0, n_outer, n_inner, accL.mean, seed=4000 + i)
        t_dual = time.time() - t0
        L = float(accL.mean)
        U = L + float(accD.mean)
        seU = float(np.sqrt(accL.se ** 2 + accD.se ** 2))
        res[str(int(S0))] = {
            "L": accL.summary(), "D": accD.summary(), "U": U, "U_se": seU, "gap": float(accD.mean),
            "gap_se": float(accD.se), "n_train": n_train, "n_lower": n_lower, "n_outer": n_outer,
            "n_inner": n_inner, "n_inner_sims": int(n_inner_sims), "t_fit": t_fit, "t_lower": t_low,
            "t_dual": t_dual,
        }
        print(f"[lsmc] {cfg_name} S0={S0}: L={L:.4f}+-{accL.se:.4f} U={U:.4f}+-{seU:.4f} gap={accD.mean:.4f} "
              f"(fit {t_fit:.1f}s, low {t_low:.1f}s, AB {t_dual:.1f}s, inner sims {n_inner_sims}) rss={get_rss_mb():.0f}MB",
              flush=True)
        save_json(path, res)
        gc.collect()


def stage_substeps(n_paths=4000):
    """Variance / bias of the zero-nested dual vs number of Ito sub-steps (d5_rho0, S0=100)."""
    cfg = CONFIGS["d5_rho0"]
    nets = load_nets(cfg, os.path.join(H7, "pinn_d5_rho0.eqx"))
    fns = make_jax_fns()
    res = {}
    for ns in [1, 2, 4, 8, 16, 32]:
        out = eval_pinn_bounds(nets, cfg, 100.0, n_paths, seed=777, n_sub=ns, fns=fns)
        res[str(ns)] = {k: out[k] for k in ["L", "L_cv_gbm", "L_cv_ito", "U_ito_itm", "U_gbm_itm", "gap_gbm", "gap_ito"]}
        res[str(ns)]["seconds"] = out["seconds"]
        print(f"[substeps] n_sub={ns}: U_ito={out['U_ito_itm']['mean']:.4f}+-{out['U_ito_itm']['se']:.4f} "
              f"U_gbm={out['U_gbm_itm']['mean']:.4f}+-{out['U_gbm_itm']['se']:.4f} "
              f"Lcv std={out['L_cv_gbm']['std']:.3f} ({out['seconds']:.1f}s)", flush=True)
    save_json(os.path.join(H7, "partial_A_substeps.json"), res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="d5_rho0")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--steps_first", type=int, default=1800)
    ap.add_argument("--steps_rest", type=int, default=700)
    ap.add_argument("--n_eval", type=int, default=20000)
    ap.add_argument("--n_train", type=int, default=100000)
    ap.add_argument("--n_lower", type=int, default=200000)
    ap.add_argument("--n_outer", type=int, default=1000)
    ap.add_argument("--n_inner", type=int, default=500)
    ap.add_argument("--s0", type=str, default="")
    a = ap.parse_args()
    s0_list = [int(s) for s in a.s0.split(",")] if a.s0 else None
    if a.stage == "train":
        stage_train(a.config, a.steps_first, a.steps_rest, a.tag)
    elif a.stage == "eval":
        stage_eval(a.config, a.n_eval, a.tag)
    elif a.stage == "lsmc":
        stage_lsmc(a.config, a.n_train, a.n_lower, a.n_outer, a.n_inner, s0_list, a.tag)
    elif a.stage == "substeps":
        stage_substeps()
    elif a.stage == "aggregate":
        from bermudan_aggregate import aggregate  # noqa: F401  (defined below if split)
    print(f"[done] peak-ish rss {get_rss_mb():.0f}MB", flush=True)
