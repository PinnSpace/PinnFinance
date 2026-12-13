"""H5 Part 1 -- 1D exact verification of the WKB / log-PINN + Doob h-transform IS estimator.

Model: Black-Scholes GBM, S0=100, T=0.25, sigma=0.25, r=0.03 (log-Euler on 50 steps is EXACT in law).
Payoffs: deep-OTM crash digitals 1{S_T<K}, K in {60,55,50} (P ~ 2e-5, 9e-7, 1.5e-8) and the crash put (50-S_T)^+.

Pipeline
  1. Log-transform u=exp(v) (Cole-Hopf):  v_tau = mu v_x + 0.5 s^2 (v_xx + v_x^2) - r   (viscous HJB).
  2. Semiclassical WKB ansatz with hard terminal condition (shifted Gaussian-blurred log-indicator g_s):
        v = [tau0*g_s(x) + tau*C_N*N0(tau,x)]/(tau+tau0) + g_r(x)*tau0/(tau+tau0) + log(1+tau/tau0)*N1(tau,x) - r*tau
     with tau0 = delta^2/sigma^2 (the Gaussian blur of width delta == exact heat flow started at virtual time tau0,
     so v has no tau->0 boundary-layer singularity).  N0 ~ -(rate function), N1 ~ log-prefactor.
  3. Vanilla L2-PINN on u directly (same net, same collocation, same steps).
  4. Doob h-transform IS: lambda = sigma * d_x v_theta, simulated on the discrete skeleton with exact
     Gaussian likelihood ratio  =>  EXACTLY unbiased for the BS price whatever the quality of v_theta.
Baselines: vanilla MC, optimal constant-drift IS (variance-optimal drift by exact quadrature), oracle Doob IS
(analytic v), vanilla-PINN-derived drift IS.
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

import json
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import optax
from scipy.special import ndtr, log_ndtr
from scipy.optimize import minimize_scalar
from jax.scipy.special import log_ndtr as jlog_ndtr

from shared import bs_price, OKABE_ITO

OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------- model
S0, T, SIG, R = 100.0, 0.25, 0.25, 0.03
MU = R - 0.5 * SIG ** 2
NSTEP = 50
DT = T / NSTEP
SQDT = float(np.sqrt(DT))
DISC = float(np.exp(-R * T))
N_PATHS = 100_000
CHUNK = 10_000
LAM_CAP = 5.0 / SQDT        # |lambda*sqrt(dt)| <= 5 (predictable clip -> still exactly unbiased)
F32 = jnp.float32

# smoothing of the terminal condition (proposal only; estimator always uses the exact payoff)
DELTA = 0.02
EPS_SP = 0.005
TAU0 = DELTA ** 2 / SIG ** 2
C_N = 5.0
TRAIN_STEPS = int(os.environ.get("H5_STEPS", 1000))
BATCH = 1024

CASES_ALL = [
    dict(name="digital_K60", kind="digital", K=60.0),
    dict(name="digital_K55", kind="digital", K=55.0),
    dict(name="digital_K50", kind="digital", K=50.0),
    dict(name="put_K50", kind="put", K=50.0),
]
CASES = [c for c in CASES_ALL if c["name"] in os.environ.get("H5_CASES", ",".join(c["name"] for c in CASES_ALL)).split(",")]
VANILLA_CASES = {"digital_K55", "digital_K50", "put_K50"}


def case_consts(case):
    k = float(np.log(case["K"] / S0))
    kappa = case["K"] / S0
    shift = 1.5 * DELTA if case["kind"] == "digital" else 0.0
    xlo, xhi = k - 0.30, 0.35
    return k, kappa, shift, xlo, xhi


# ----------------------------------------------------------------------------- exact quantities
ZG = np.linspace(-14.0, 8.0, 220_001)
LOGPHI = -0.5 * ZG ** 2 - 0.5 * np.log(2 * np.pi) + np.log(ZG[1] - ZG[0])


def log_payoff_np(case, xT):
    k, kappa, *_ = case_consts(case)
    with np.errstate(divide="ignore"):
        if case["kind"] == "digital":
            return np.where(xT < k, 0.0, -np.inf)
        return np.log(np.maximum(S0 * (kappa - np.exp(xT)), 0.0))


def exact_price(case):
    K = case["K"]
    if case["kind"] == "digital":
        d2 = (np.log(S0 / K) + MU * T) / (SIG * np.sqrt(T))
        return DISC * float(ndtr(-d2))
    return float(bs_price(S0, K, T, R, SIG, "put"))


def logsumexp_np(a):
    m = np.max(a)
    return m + np.log(np.sum(np.exp(a - m))) if np.isfinite(m) else -np.inf


def exact_mc_var(case):
    """Per-path variance of plain MC  (exact quadrature)."""
    lf = log_payoff_np(case, MU * T + SIG * np.sqrt(T) * ZG)
    m1 = np.exp(logsumexp_np(lf + LOGPHI))
    m2 = np.exp(logsumexp_np(2 * lf + LOGPHI))
    return DISC ** 2 * (m2 - m1 ** 2)


def opt_const_drift(case):
    """Variance-optimal constant Girsanov drift theta (exact second moment by quadrature)."""
    lf = log_payoff_np(case, MU * T + SIG * np.sqrt(T) * ZG)
    sT = np.sqrt(T)

    def log_m2(th):
        return logsumexp_np(2 * lf - th * sT * ZG + 0.5 * th * th * T + LOGPHI)

    res = minimize_scalar(log_m2, bounds=(-120.0, 0.0), method="bounded", options={"xatol": 1e-6})
    th = float(res.x)
    m2 = DISC ** 2 * np.exp(log_m2(th))
    p = exact_price(case)
    return th, float(m2 - p ** 2)


def proxy_log_price_np(case, tau, x):
    """Exact solution of the *smoothed-terminal* (proxy) problem, by log-space quadrature."""
    out = [logsumexp_np(g_total_np(case, xj + MU * tau + SIG * np.sqrt(tau) * ZG) + LOGPHI) for xj in np.atleast_1d(x)]
    return -R * tau + np.array(out)


def g_total_np(case, x):
    k, kappa, shift, *_ = case_consts(case)
    u = x - k + shift
    sp = EPS_SP * np.logaddexp(0.0, u / EPS_SP)
    gs = -0.5 * (sp / DELTA) ** 2
    if case["kind"] == "digital":
        return gs
    eq = 0.01 * kappa
    return gs + np.log(eq * np.logaddexp(0.0, (kappa - np.exp(x)) / eq)) + np.log(S0)


# ----------------------------------------------------------------------------- PINN ansatz
def make_terminal(case):
    k, kappa, shift, xlo, xhi = case_consts(case)
    eq = 0.01 * kappa

    def gs(x):
        sp = EPS_SP * jax.nn.softplus((x - k + shift) / EPS_SP)
        return -0.5 * (sp / DELTA) ** 2

    def gr(x):
        if case["kind"] == "digital":
            return jnp.zeros_like(x)
        return jnp.log(eq * jax.nn.softplus((kappa - jnp.exp(x)) / eq)) + jnp.log(S0)

    return gs, gr


def feats(tau, x, xlo, xhi):
    return jnp.stack([2 * tau / T - 1.0,
                      2 * jnp.log1p(tau / TAU0) / np.log1p(T / TAU0) - 1.0,
                      2 * (x - xlo) / (xhi - xlo) - 1.0]).astype(F32)


def make_v_wkb(case):
    gs, gr = make_terminal(case)
    *_, xlo, xhi = case_consts(case)

    def v(m, tau, x):
        o = m(feats(tau, x, xlo, xhi)).astype(tau.dtype)
        w = TAU0 / (tau + TAU0)
        return (w * gs(x) + (1 - w) * C_N * o[0] + gr(x) * w
                + jnp.log1p(tau / TAU0) * o[1] - R * tau)
    return v


def make_u_van(case):
    gs, gr = make_terminal(case)
    *_, xlo, xhi = case_consts(case)

    def u(m, tau, x):
        o = m(feats(tau, x, xlo, xhi)).astype(tau.dtype)
        return jnp.exp(gs(x) + gr(x)) + tau * o[0] * (S0 if case["kind"] == "put" else 1.0)
    return u


def wkb_resid(vfun):
    vt = jax.grad(vfun, argnums=1)
    vx = jax.grad(vfun, argnums=2)
    vxx = jax.grad(vx, argnums=2)

    def res(m, tau, x):
        gx = vx(m, tau, x)
        rr = vt(m, tau, x) - MU * gx - 0.5 * SIG ** 2 * (vxx(m, tau, x) + gx ** 2) + R
        return rr / jax.lax.stop_gradient(1.0 + 0.5 * SIG ** 2 * gx ** 2)
    return res


def van_resid(ufun):
    ut = jax.grad(ufun, argnums=1)
    ux = jax.grad(ufun, argnums=2)
    uxx = jax.grad(ux, argnums=2)

    def res(m, tau, x):
        return (ut(m, tau, x) - MU * ux(m, tau, x) - 0.5 * SIG ** 2 * uxx(m, tau, x)
                + R * ufun(m, tau, x))
    return res


def new_mlp(key):
    m = eqx.nn.MLP(3, 2, 32, 3, activation=jnp.tanh, key=key)
    m = jax.tree_util.tree_map(lambda a: a.astype(F32) if eqx.is_inexact_array(a) else a, m)
    # small last layer -> start near the pure WKB-blur ansatz
    return eqx.tree_at(lambda mm: mm.layers[-1].weight, m, m.layers[-1].weight * 0.1)


# ----------------------------------------------------------------------------- simulation (exact discrete Girsanov)
def make_sim(drift_fn, payoff_kind, k, kappa):
    """drift_fn(tau, x) -> lambda (vectorised over paths). Returns jitted chunk simulator."""
    def chunk(key, n, infl=1.0):
        def body(carry, kstep):
            x, lw, key = carry
            key, sk = jax.random.split(key)
            Z = jax.random.normal(sk, (n,)) * infl
            tau = T - kstep * DT
            lam = jnp.clip(drift_fn(tau, x), -LAM_CAP, LAM_CAP)
            xi = Z + lam * SQDT
            lw = lw - lam * SQDT * Z - 0.5 * lam ** 2 * DT
            x_new = x + MU * DT + SIG * SQDT * xi
            return (x_new, lw, key), x
        (xT, lw, _), xs = jax.lax.scan(body, (jnp.zeros(n), jnp.zeros(n), key), jnp.arange(NSTEP))
        if payoff_kind == "digital":
            f = jnp.where(xT < k, 1.0, 0.0)
        else:
            f = S0 * jnp.maximum(kappa - jnp.exp(xT), 0.0)
        return DISC * f * jnp.exp(lw), xs
    return jax.jit(chunk, static_argnums=(1,))


def run_estimator(sim, seed, n_paths=N_PATHS):
    acc = WelfordAccumulator()
    key = jax.random.PRNGKey(seed)
    y0, _ = sim(jax.random.PRNGKey(10_000 + seed), CHUNK)      # warm-up / compile, not counted
    y0.block_until_ready()
    hits, sumy, sumy2, maxy = 0, 0.0, 0.0, 0.0
    t0 = time.process_time()
    for i in range(n_paths // CHUNK):
        key, sk = jax.random.split(key)
        y, _ = sim(sk, CHUNK)
        y = np.asarray(y)
        acc.update(y)
        hits += int(np.count_nonzero(y))
        sumy += float(y.sum()); sumy2 += float((y * y).sum()); maxy = max(maxy, float(y.max()))
    cpu = time.process_time() - t0
    return acc, hits, cpu, (maxy / sumy if sumy > 0 else float("nan")), sumy, sumy2


# ----------------------------------------------------------------------------- training
def build_pool(case, drift_fn, n_paths, infl, key):
    k, kappa, shift, xlo, xhi = case_consts(case)
    sim = make_sim(drift_fn, case["kind"], k, kappa)
    _, xs = sim(key, n_paths, infl)                      # xs: (NSTEP, n)
    xs = np.asarray(xs)
    taus = T - np.arange(NSTEP)[:, None] * DT - np.random.default_rng(int(key[1])).uniform(0, DT, xs.shape)
    taus = np.clip(taus, 0.0, T)
    xs = np.clip(xs, xlo, xhi)
    return taus.reshape(-1), xs.reshape(-1)


def train(case, model, resid, vfun_for_drift, key, steps, onpolicy):
    k, kappa, shift, xlo, xhi = case_consts(case)
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2 ** 30)))
    theta_star, _ = opt_const_drift(case)
    # phase-1 pool: instanton tube (paths under the 1D FW instanton = optimal constant drift, inflated noise)
    tube = build_pool(case, lambda tau, x: theta_star * jnp.ones_like(x), 400, 1.5, jax.random.PRNGKey(1))
    nbox = 20_000
    box = (rng.uniform(0, T, nbox), rng.uniform(xlo, xhi, nbox))
    sched = optax.cosine_decay_schedule(3e-3, steps, alpha=0.01)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    st = opt.init(eqx.filter(model, eqx.is_array))

    def loss(m, taus, xs):
        r = jax.vmap(resid, in_axes=(None, 0, 0))(m, taus, xs)
        return jnp.mean(r ** 2)

    @eqx.filter_jit
    def step(m, st, taus, xs):
        l, g = eqx.filter_value_and_grad(loss)(m, taus, xs)
        upd, st = opt.update(g, st, m)
        return eqx.apply_updates(m, upd), st, l

    nb_box = int(0.3 * BATCH)
    losses = []
    t0 = time.process_time()
    for it in range(steps):
        if onpolicy and it in (int(0.5 * steps), int(0.75 * steps)):
            vx = jax.grad(vfun_for_drift, argnums=2)
            mm = model
            drift = jax.vmap(lambda tau, x: SIG * vx(mm, tau, x), in_axes=(None, 0))
            tube = build_pool(case, drift, 400, 1.2, jax.random.PRNGKey(100 + it))
        ib = rng.integers(0, nbox, nb_box)
        it_ = rng.integers(0, tube[0].size, BATCH - nb_box)
        taus = jnp.asarray(np.concatenate([box[0][ib], tube[0][it_]]))
        xs = jnp.asarray(np.concatenate([box[1][ib], tube[1][it_]]))
        model, st, l = step(model, st, taus, xs)
        if it % 250 == 0 or it == steps - 1:
            losses.append((it, float(l)))
    return model, losses, time.process_time() - t0


# ----------------------------------------------------------------------------- oracle drift
def oracle_drift(case):
    k, kappa, *_ = case_consts(case)

    def lam(tau, x):
        st = SIG * jnp.sqrt(tau)
        d2 = (x - k + MU * tau) / st
        if case["kind"] == "digital":
            logphi = -0.5 * d2 ** 2 - 0.5 * np.log(2 * np.pi)
            return -jnp.exp(logphi - jlog_ndtr(-d2)) / jnp.sqrt(tau)
        d1 = d2 + st
        q = jnp.exp(x - np.log(kappa) + R * tau + jlog_ndtr(-d1) - jlog_ndtr(-d2))
        q = jnp.minimum(q, 1 - 1e-12)
        return -SIG * q / (1 - q)
    return lam


def main():
    setup_style()
    t_start = time.process_time()
    rpath = OUT / "results_1d.json"
    results = json.load(open(rpath)) if rpath.exists() else {"cases": {}, "cpu_s_per_invocation": {}}
    results["config"] = dict(S0=S0, T=T, sigma=SIG, r=R, n_steps=NSTEP, n_paths_per_method=N_PATHS,
                             chunk=CHUNK, delta_blur=DELTA, tau0=TAU0, train_steps=TRAIN_STEPS, batch=BATCH,
                             net="MLP 3->32x3(tanh)->2, float32", lam_clip_per_step=5.0,
                             onpolicy_refresh="at 50% and 75% of steps, 400 paths, noise x1.2",
                             phase1_pool="30% uniform box + 70% instanton tube (const-drift theta* paths, noise x1.5)")
    for ci, case in enumerate(CASES):
        name = case["name"]
        k, kappa, shift, xlo, xhi = case_consts(case)
        p_exact = exact_price(case)
        var_mc = exact_mc_var(case)
        th_star, var_cd_exact = opt_const_drift(case)
        print(f"\n=== {name}: exact price {p_exact:.6e}  MC var/path {var_mc:.3e}  theta*={th_star:.3f}", flush=True)

        # --- WKB log-PINN
        vfun = make_v_wkb(case)
        m_wkb, loss_wkb, t_wkb = train(case, new_mlp(jax.random.PRNGKey(ci)), wkb_resid(vfun), vfun,
                                       jax.random.PRNGKey(50 + ci), TRAIN_STEPS, onpolicy=True)
        vx = jax.grad(vfun, argnums=2)
        drift_wkb = jax.vmap(lambda tau, x: SIG * vx(m_wkb, tau, x), in_axes=(None, 0))
        v0 = float(vfun(m_wkb, jnp.asarray(T), jnp.asarray(0.0)))
        proxy0 = float(proxy_log_price_np(case, T, np.array([0.0]))[0])
        print(f"  WKB train {t_wkb:.1f}s  final loss {loss_wkb[-1][1]:.3e}  price exp(v)={np.exp(v0):.4e} "
              f"proxy-exact {np.exp(proxy0):.4e}", flush=True)
        entry = dict(exact_price=p_exact, mc_var_per_path_exact=var_mc, theta_opt_const=th_star,
                     const_drift_var_per_path_exact=var_cd_exact,
                     proxy_exact_price=float(np.exp(proxy0)),
                     wkb_pinn=dict(train_cpu_s=t_wkb, loss_history=loss_wkb, price=float(np.exp(v0)),
                                   rel_err_vs_exact=float(np.exp(v0) / p_exact - 1),
                                   rel_err_vs_proxy=float(np.exp(v0 - proxy0) - 1),
                                   log_err_vs_exact=float(v0 - np.log(p_exact))))

        # --- vanilla L2 PINN
        m_van = None
        if name in VANILLA_CASES:
            ufun = make_u_van(case)
            m_van, loss_van, t_van = train(case, new_mlp(jax.random.PRNGKey(ci)), van_resid(ufun), None,
                                           jax.random.PRNGKey(50 + ci), TRAIN_STEPS, onpolicy=False)
            u0 = float(ufun(m_van, jnp.asarray(T), jnp.asarray(0.0)))
            print(f"  vanilla train {t_van:.1f}s  loss {loss_van[-1][1]:.3e}  price u={u0:.4e}", flush=True)
            entry["vanilla_pinn"] = dict(train_cpu_s=t_van, loss_history=loss_van, price=u0,
                                         rel_err_vs_exact=float(u0 / p_exact - 1),
                                         abs_rel_err=float(abs(u0 / p_exact - 1)))

        # --- estimators
        methods = {
            "vanilla_mc": lambda tau, x: jnp.zeros_like(x),
            "const_drift_is": lambda tau, x: th_star * jnp.ones_like(x),
            "wkb_pinn_doob_is": drift_wkb,
            "oracle_doob_is": oracle_drift(case),
        }
        if m_van is not None:
            ux = jax.grad(ufun, argnums=2)
            mv = m_van

            def drift_van(tau, x, ux=ux, mv=mv, uf=ufun):
                uu = jax.vmap(lambda xx: uf(mv, tau, xx))(x)
                gg = jax.vmap(lambda xx: ux(mv, tau, xx))(x)
                return SIG * gg / jnp.maximum(uu, 1e-30)
            methods["vanilla_pinn_drift_is"] = drift_van

        entry["estimators"] = {}
        for mname, dfn in methods.items():
            sim = make_sim(dfn, case["kind"], k, kappa)
            acc, hits, cpu, maxshare, sumy, sumy2 = run_estimator(sim, seed=1000 * ci + len(entry["estimators"]))
            mean, se, var = float(acc.mean), float(acc.se), float(acc.variance)
            relvar = var / p_exact ** 2
            ess = float(sumy ** 2 / sumy2) if sumy2 > 0 else 0.0
            z = (mean - p_exact) / se if se > 0 else float("nan")
            entry["estimators"][mname] = dict(
                mean=mean, se=se, rel_se=se / p_exact, var_per_path=var, rel_var=relvar,
                z_score_vs_exact=z, rel_err=mean / p_exact - 1, hits=hits, n_paths=acc.count,
                ess_kish_payoff_weighted=ess, ess_fraction=ess / acc.count,
                vrf_vs_mc=var_mc / var if var > 0 else float("inf"),
                cpu_s=cpu, cpu_per_path_us=1e6 * cpu / acc.count,
                max_weight_share=maxshare)
            print(f"  {mname:24s} mean {mean:.5e}  se {se:.2e}  z {z:+.2f}  hits {hits:6d}  "
                  f"ESS {ess:9.1f}  VRF {var_mc / var if var > 0 else np.inf:.3e}  cpu {cpu:.2f}s", flush=True)
        # theoretical MC ESS ~ N p ; work-normalised VRF
        mc_cpu = entry["estimators"]["vanilla_mc"]["cpu_per_path_us"]
        for mname, e in entry["estimators"].items():
            e["work_normalized_vrf_vs_mc"] = e["vrf_vs_mc"] * mc_cpu / e["cpu_per_path_us"]
        entry["mc_theoretical_ess"] = N_PATHS / (1 + var_mc / p_exact ** 2)
        entry["const_drift_exact_vrf"] = var_mc / var_cd_exact
        # --- unbiasedness stress test: extra independent replications of the WKB-PINN Doob estimator
        n_rep = int(os.environ.get("H5_EXTRA_REPS", "0"))
        if n_rep > 0:
            sim = make_sim(drift_wkb, case["kind"], k, kappa)
            reps = []
            for j in range(n_rep):
                acc, hits, cpu, maxshare, *_ = run_estimator(sim, seed=777_000 + 13 * j)
                reps.append(dict(mean=float(acc.mean), se=float(acc.se), max_weight_share=maxshare,
                                 z=float((acc.mean - p_exact) / acc.se)))
            m_all = np.array([r_["mean"] for r_ in reps] + [entry["estimators"]["wkb_pinn_doob_is"]["mean"]])
            se_all = np.array([r_["se"] for r_ in reps] + [entry["estimators"]["wkb_pinn_doob_is"]["se"]])
            pooled = float(np.mean(m_all))
            pooled_se = float(np.sqrt(np.sum(se_all ** 2)) / len(m_all))
            entry["wkb_unbiasedness_stress"] = dict(
                replications=reps, n_total_paths=int(N_PATHS * len(m_all)), pooled_mean=pooled,
                pooled_se=pooled_se, pooled_z=(pooled - p_exact) / pooled_se,
                pooled_rel_err=pooled / p_exact - 1)
            print(f"  stress test: {len(m_all)}x1e5 paths pooled {pooled:.5e} +- {pooled_se:.1e} "
                  f"z={(pooled - p_exact) / pooled_se:+.2f}", flush=True)
        results["cases"][name] = entry

        # --- data for figures
        if name in ("digital_K50", "put_K50"):
            Sg = np.linspace(40.0, 140.0, 101)
            xg = np.log(Sg / S0)
            vw = np.asarray(jax.vmap(lambda xx: vfun(m_wkb, jnp.asarray(T), xx))(jnp.asarray(xg)))
            if case["kind"] == "digital":
                d2 = (np.log(Sg / case["K"]) + MU * T) / (SIG * np.sqrt(T))
                ex = DISC * ndtr(-d2)
            else:
                ex = bs_price(Sg, case["K"], T, R, SIG, "put")
            prox = np.exp(proxy_log_price_np(case, T, xg))
            uv = (np.asarray(jax.vmap(lambda xx: make_u_van(case)(m_van, jnp.asarray(T), xx))(jnp.asarray(xg)))
                  if m_van is not None else None)
            # drift slices
            xs_sl = np.linspace(k - 0.05, 0.1, 120)
            sl = {}
            for tau_s in (T, 0.5 * T, 0.1 * T):
                lw = np.asarray(drift_wkb(jnp.asarray(tau_s), jnp.asarray(xs_sl)))
                lo = np.asarray(oracle_drift(case)(jnp.asarray(tau_s), jnp.asarray(xs_sl)))
                sl[tau_s] = (lw, lo)
            # sample paths: const drift vs WKB-Doob
            pth = {}
            for mname in ("const_drift_is", "wkb_pinn_doob_is"):
                sim = make_sim(methods[mname], case["kind"], k, kappa)
                _, xs = sim(jax.random.PRNGKey(7), 40)
                pth[mname] = np.asarray(xs)
            sl_arr = np.array([[sl[ts][0], sl[ts][1]] for ts in (T, 0.5 * T, 0.1 * T)])
            np.savez(OUT / f"plotdata_1d_{name}.npz", Sg=Sg, ex=ex, prox=prox, wkb=np.exp(vw),
                     van=(uv if uv is not None else np.full_like(Sg, np.nan)), xs_sl=xs_sl, sl=sl_arr,
                     k=k, paths_cd=pth["const_drift_is"], paths_wkb=pth["wkb_pinn_doob_is"])
            # grid error diagnostics (bulk vs tail)
            for lab, arr in (("wkb_pinn", np.exp(vw)), ("vanilla_pinn", uv)):
                if arr is None:
                    continue
                ae = np.abs(arr - ex)
                tail = Sg >= 70
                entry[lab]["grid_S40_140"] = dict(
                    max_abs_err=float(ae.max()), max_abs_err_itm_S_lt_K=float(ae[Sg < case["K"]].max()),
                    median_abs_rel_err_tail_S_ge_70=float(np.median(ae[tail] / ex[tail])),
                    max_abs_rel_err_tail_S_ge_70=float(np.max(ae[tail] / ex[tail])),
                    frac_negative=float(np.mean(arr < 0)))
        gc.collect()
        print(f"  RSS {get_rss_mb():.0f} MB, elapsed CPU {time.process_time() - t_start:.1f}s", flush=True)

    results["cpu_s_per_invocation"][",".join(c["name"] for c in CASES)] = time.process_time() - t_start
    results["rss_mb_end_last_invocation"] = get_rss_mb()
    with open(rpath, "w") as f:
        json.dump(results, f, indent=1, default=float)
    print(f"\nInvocation CPU {time.process_time() - t_start:.1f}s  RSS {get_rss_mb():.0f}MB")


def load_plotdata():
    ps = {}
    for nm in ("digital_K50", "put_K50"):
        z = np.load(OUT / f"plotdata_1d_{nm}.npz")
        d = {k: z[k] for k in z.files}
        d["van"] = None if np.all(np.isnan(d["van"])) else d["van"]
        d["sl"] = {ts: (d["sl"][i, 0], d["sl"][i, 1]) for i, ts in enumerate((T, 0.5 * T, 0.1 * T))}
        d["paths"] = {"const_drift_is": d["paths_cd"], "wkb_pinn_doob_is": d["paths_wkb"]}
        d["k"] = float(d["k"])
        ps[nm] = d
    return ps


def make_figure(results, ps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = OKABE_ITO
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.6))
    d = ps["digital_K50"]
    a = ax[0, 0]
    a.semilogy(d["Sg"], d["ex"], color=C["black"], lw=2.4, label="exact BS digital")
    a.semilogy(d["Sg"], d["prox"], color=C["gray"], ls=":", lw=2, label="exact smoothed-terminal proxy")
    a.semilogy(d["Sg"], d["wkb"], color=C["blue"], ls="--", lw=2, label="WKB log-PINN  exp(v_θ)")
    if d["van"] is not None:
        van = d["van"]
        a.semilogy(d["Sg"], np.abs(van), color=C["vermillion"], lw=1.6, label="|vanilla L2-PINN u_θ|")
        neg = van < 0
        a.scatter(d["Sg"][neg], np.abs(van[neg]), s=10, color=C["vermillion"], marker="x", zorder=5,
                  label="vanilla u_θ < 0")
    a.axvline(100, color=C["gray"], lw=0.8)
    a.set_xlabel("spot S at t=0"); a.set_ylabel("price"); a.set_title("(a) K=50 crash digital, T=3m: price")
    a.set_ylim(1e-12, 2); a.legend(loc="upper right", fontsize=8)

    a = ax[0, 1]
    for nm, col, lab in (("digital_K50", C["blue"], "digital K=50"), ("put_K50", C["bluish_green"], "put K=50")):
        dd = ps[nm]
        a.semilogy(dd["Sg"], np.abs(dd["wkb"] / dd["ex"] - 1), color=col, ls="--", label=f"WKB log-PINN, {lab}")
        if dd["van"] is not None:
            a.semilogy(dd["Sg"], np.abs(dd["van"] / dd["ex"] - 1), color=col, lw=1.2, alpha=0.8,
                       label=f"vanilla L2-PINN, {lab}")
    a.axhline(1.0, color=C["black"], lw=0.8, ls=":")
    a.text(53, 1.4, "100% error", fontsize=8)
    a.set_xlabel("spot S at t=0"); a.set_ylabel("|relative error| vs exact BS")
    a.set_title("(b) relative price error over 7 decades"); a.legend(fontsize=7.5, loc="upper left")

    a = ax[0, 2]
    cols = [C["blue"], C["orange"], C["reddish_purple"]]
    for (tau_s, (lw, lo)), col in zip(d["sl"].items(), cols):
        a.plot(d["xs_sl"], lo * SQDT, color=col, lw=2.2, label=f"exact Doob, t={T - tau_s:.3f}")
        a.plot(d["xs_sl"], lw * SQDT, color=col, ls="--", lw=1.6, label=f"WKB-PINN, t={T - tau_s:.3f}")
    a.axvline(d["k"], color=C["gray"], ls=":", lw=1)
    a.set_xlabel("log-moneyness x = log(S/S0)"); a.set_ylabel("Doob drift per step  λ√Δt")
    a.set_title("(c) instanton drift λ = σ ∂ₓv : PINN vs exact"); a.legend(fontsize=7, ncol=2)
    a.set_ylim(-5.5, 0.5)

    a = ax[1, 0]
    names = list(results["cases"].keys())
    meths = [("vanilla_mc", "vanilla MC", C["gray"]), ("const_drift_is", "optimal const-drift IS", C["orange"]),
             ("vanilla_pinn_drift_is", "vanilla-PINN drift IS", C["vermillion"]),
             ("wkb_pinn_doob_is", "WKB-PINN Doob IS", C["blue"]), ("oracle_doob_is", "oracle Doob IS", C["black"])]
    w = 0.16
    for j, (mk, lab, col) in enumerate(meths):
        vals = [max(results["cases"][n]["estimators"].get(mk, {}).get("ess_kish_payoff_weighted", np.nan), 1e-4)
                if mk in results["cases"][n]["estimators"] else np.nan for n in names]
        if mk == "vanilla_mc":
            vals = [results["cases"][n]["mc_theoretical_ess"] for n in names]
            lab = "vanilla MC (theory N·p)"
        a.bar(np.arange(len(names)) + (j - 2) * w, vals, w, color=col, label=lab)
    a.set_yscale("log"); a.set_xticks(np.arange(len(names)))
    a.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8.5)
    a.set_ylabel("payoff-weighted ESS per 1e5 paths"); a.set_ylim(1e-4, 3e5)
    a.set_title("(d) effective sample size"); a.legend(fontsize=7.5, loc="lower left")

    a = ax[1, 1]
    for j, (mk, lab, col) in enumerate(meths[1:]):
        zz = [results["cases"][n]["estimators"].get(mk, {}).get("z_score_vs_exact", np.nan) for n in names]
        a.scatter(np.arange(len(names)) + (j - 1.5) * 0.12, zz, color=col, s=40, label=lab, zorder=3)
    a.axhspan(-2, 2, color=C["bluish_green"], alpha=0.12, label="±2 SE")
    a.axhline(0, color=C["black"], lw=0.8)
    a.set_xticks(np.arange(len(names))); a.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8.5)
    a.set_ylabel("(mean − exact BS) / SE"); a.set_title("(e) exact unbiasedness vs analytic BS")
    a.set_ylim(-5, 5); a.legend(fontsize=7.5, loc="lower left")

    a = ax[1, 2]
    tt = np.arange(NSTEP) * DT
    for mname, col, lab in (("const_drift_is", C["orange"], "optimal const-drift IS"),
                            ("wkb_pinn_doob_is", C["blue"], "WKB-PINN Doob IS")):
        xs = d["paths"][mname]
        for j in range(xs.shape[1]):
            a.plot(tt, S0 * np.exp(xs[:, j]), color=col, lw=0.7, alpha=0.45, label=lab if j == 0 else None)
    a.axhline(50, color=C["black"], ls=":", lw=1, label="crash strike K=50")
    a.set_xlabel("t (years)"); a.set_ylabel("S_t"); a.set_title("(f) 40 IS paths per proposal (K=50 digital)")
    a.legend(fontsize=8)
    fig.suptitle("H5 Part 1: WKB log-PINN vs vanilla L2-PINN on 1e-5…1e-8 crash tails, and exactly unbiased "
                 "Doob h-transform IS", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_1d_wkb_vs_vanilla_pinn.png")
    plt.close(fig)


if __name__ == "__main__":
    # usage:  H5_CASES=digital_K60,digital_K55 python verify_1d_wkb.py   (each invocation <= 2.5 min CPU)
    #         H5_CASES=digital_K50,put_K50     python verify_1d_wkb.py
    #         python verify_1d_wkb.py --figure
    if "--figure" in sys.argv:
        setup_style()
        res = json.load(open(OUT / "results_1d.json"))
        res["cases"] = {c["name"]: res["cases"][c["name"]] for c in CASES_ALL if c["name"] in res["cases"]}
        zs = [e["z_score_vs_exact"] for c in res["cases"].values() for m, e in c["estimators"].items()
              if m != "vanilla_mc" and e["hits"] > 0 and np.isfinite(e["z_score_vs_exact"])]
        res["unbiasedness_chi2"] = dict(n=len(zs), sum_z2=float(np.sum(np.square(zs))),
                                        max_abs_z=float(np.max(np.abs(zs))), z_scores=zs)
        json.dump(res, open(OUT / "results_1d.json", "w"), indent=1, default=float)
        make_figure(res, load_plotdata())
        print("figure written", res["unbiasedness_chi2"])
    else:
        main()
