"""Sloppy JAX PINN for the d-asset XVA PDE with an exact terminal ansatz

    u_theta(t, x) = V^c(t, x) + (T - t) S0 N_theta(2t/T - 1, z),     z_i = ln(S_i/S0_i) / (sigma_i sqrt T)

V^c = e^{-c tau} m(t, x) is the closed-form linear price ((d_t + L - r) V^c = c V^c exactly), so
Delta_T = g - u_theta(T) = 0 and the residual needs derivatives of the MLP only:

    R_theta = c V^c + S0 [ -N + (T - t)(d_t N + L N - r N) ] + f(x, u_theta).

L N = b.grad_z N + 1/2 tr(C Hess_z N) with C = rho / T is computed EXACTLY by a forward-Laplacian
pass (value, directional Jacobian, and summed second directional derivatives propagated through
the tanh layers in one fused sweep; no Hessian is formed, no Hutchinson noise).
The last layer is zero-initialised, so the untrained PINN *is* the linear proxy.
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax


def init_params(key, n_in, width, depth):
    """LeCun-normal init, zero last layer. ``key`` = int seed -> numpy RNG (no eager JAX PRNG compilation,
    which costs ~7 s single-threaded and would be charged to the PINN budget); a JAX PRNGKey is accepted too."""
    sizes = [n_in] + [width] * depth + [1]
    params = []
    rng = np.random.default_rng(int(key)) if isinstance(key, (int, np.integer)) else None
    for i in range(len(sizes) - 1):
        if rng is not None:
            W = jnp.asarray(rng.standard_normal((sizes[i], sizes[i + 1])) * np.sqrt(1.0 / sizes[i]))
        else:
            key, k = jax.random.split(key)
            W = jax.random.normal(k, (sizes[i], sizes[i + 1])) * np.sqrt(1.0 / sizes[i])
        if i == len(sizes) - 2:
            W = jnp.zeros_like(W)
        params.append((W, jnp.zeros(sizes[i + 1])))
    return params


def fwdlap(params, x, dirs, n2):
    """Returns N(x), directional derivatives J[:, k] = grad N . dirs[k], and
    q = sum_{k < n2} dirs[k]^T Hess N dirs[k]."""
    W, b = params[0]
    a = x @ W + b
    Ja = dirs @ W
    h = jnp.tanh(a)
    s1 = 1.0 - h * h
    s2 = -2.0 * h * s1
    J = s1[:, None, :] * Ja[None, :, :]
    q = s2 * jnp.sum(Ja[:n2] ** 2, axis=0)[None, :]
    for (W, b) in params[1:-1]:
        a = h @ W + b
        Ja = J @ W
        qa = q @ W
        h = jnp.tanh(a)
        s1 = 1.0 - h * h
        s2 = -2.0 * h * s1
        J = s1[:, None, :] * Ja
        q = s1 * qa + s2 * jnp.sum(Ja[:, :n2, :] ** 2, axis=1)
    W, b = params[-1]
    return (h @ W + b)[:, 0], (J @ W)[..., 0], (q @ W)[:, 0]


class PINN:
    def __init__(self, mkt, xva, pay, c, width=64, depth=3, seed=0, train_mkt=None, anchored=True, w_bc=20.0):
        """anchored=True : u = V^c + (T - t) S0 N   (closed-form clean price, Delta_T = 0 exactly)
        anchored=False: u = S0 N                 (no clean-price formula; terminal loss weight w_bc,
                                                  the certificate handles Delta_T = g - u(T) exactly)"""
        self.anchored, self.w_bc = bool(anchored), float(w_bc)
        self.mkt, self.xva, self.pay, self.c = mkt, xva, pay, float(c)
        self.train_mkt = mkt if train_mkt is None else train_mkt
        self.d = mkt.d
        self.width, self.depth = width, depth
        self.params = init_params(int(seed), self.d + 1, width, depth)
        self.S0 = mkt.S0_scalar
        self._build()

    # --------------------------------------------------------------- operator pieces (per market)
    def _dirs(self, mk):
        d, T = self.d, self.mkt.T
        sT = self.mkt.sigma * np.sqrt(T)             # input normalisation is fixed (nominal market)
        # z = ln(S/S0)/sT  ->  in z-space: drift b_i = mu_i / sT_i, covariance C_ij = rho_ij s_i s_j / (sT_i sT_j)
        cov = mk.rho * np.outer(mk.sigma, mk.sigma) / np.outer(sT, sT)
        Lc = np.linalg.cholesky(cov)
        b = mk.mu / sT
        dirs = np.zeros((d + 2, d + 1))
        dirs[:d, 1:] = Lc.T
        dirs[d, 1:] = b
        dirs[d + 1, 0] = 2.0 / T
        return jnp.asarray(dirs)

    def _build(self):
        d, T, S0, r, am, c = self.d, self.mkt.T, self.S0, self.mkt.r, self.xva.am, self.c

        anchored, w_bc = self.anchored, self.w_bc

        def residual(params, xin, tt, Vc, ap, dirs):
            N, J, q = fwdlap(params, xin, dirs, d)
            LN = J[:, d] + 0.5 * q
            dtN = J[:, d + 1]
            if anchored:
                w = (T - tt) * S0 * N
                genw = S0 * (-N + (T - tt) * (dtN + LN - r * N))
                u = Vc + w
                gen = c * Vc + genw
            else:
                u = S0 * N
                gen = S0 * (dtN + LN - r * N)
            f = -ap * jax.nn.relu(u) + am * jax.nn.relu(-u)
            return u, gen + f

        self._residual = jax.jit(residual)

        def u_only(params, xin):
            h = xin
            for (W, b) in params[:-1]:
                h = jnp.tanh(h @ W + b)
            return S0 * (h @ params[-1][0] + params[-1][1])[:, 0]

        def loss(params, xin, tt, Vc, ap, dirs, xin_bc, g_bc):
            _, R = residual(params, xin, tt, Vc, ap, dirs)
            lv = jnp.mean((R / S0) ** 2)
            if not anchored:
                lv = lv + w_bc * jnp.mean(((u_only(params, xin_bc) - g_bc) / S0) ** 2)
            return lv

        self._loss = loss
        self.opt = optax.inject_hyperparams(optax.adam)(learning_rate=3e-3)

        @jax.jit
        def step(params, opt_state, xin, tt, Vc, ap, dirs, lr, xin_bc, g_bc):
            opt_state.hyperparams["learning_rate"] = lr
            lval, grads = jax.value_and_grad(loss)(params, xin, tt, Vc, ap, dirs, xin_bc, g_bc)
            updates, opt_state = self.opt.update(grads, opt_state, params)
            return optax.apply_updates(params, updates), opt_state, lval

        self._step = step

    def inputs(self, t, S):
        T = self.mkt.T
        z = np.log(S / self.mkt.S0) / (self.mkt.sigma * np.sqrt(T))
        tt = np.broadcast_to(np.asarray(t, float), (S.shape[0],))
        return np.concatenate([(2.0 * tt / T - 1.0)[:, None], z], axis=1), tt

    # --------------------------------------------------------------- training
    def sample(self, rng, n, x0, vol_inflate=1.15, box=None):
        T = self.mkt.T
        t = rng.uniform(0.0, T, n)
        S = self.train_mkt.sample_marginal(x0, t, rng, vol_inflate)
        if box is not None:   # OOD test: restrict training data to a narrow box in z-space
            z = np.log(S / self.mkt.S0) / (self.mkt.sigma * np.sqrt(T))
            z = np.clip(z, -box, box)
            S = self.mkt.S0 * np.exp(z * self.mkt.sigma * np.sqrt(T))
        return t, S

    def train(self, budget_s, rng, batch=512, lr0=3e-3, lr_min=5e-5, checkpoints=(), x0=None, box=None,
              log_every=200, dtype=None):
        """Adam + cosine LR for a wall-clock budget. dtype=jnp.float32 trains in single precision (~2x faster
        on CPU); parameters are cast back to float64 afterwards, and the certificate always evaluates the
        EXACT float64 residual of whatever parameters come out, so precision never affects validity."""
        x0 = self.mkt.S0 if x0 is None else x0
        mk = self.train_mkt
        dirs = self._dirs(mk)
        # training-operator pieces may be misspecified (train_mkt): V^c and alpha_+ use nominal formulas
        cast = (lambda a: jnp.asarray(a, dtype)) if dtype is not None else (lambda a: a)
        params = jax.tree_util.tree_map(cast, self.params)
        dirs = cast(dirs)
        opt_state = self.opt.init(params)
        hist, ckpts = [], {}
        ck = sorted(checkpoints)
        t_start = time.perf_counter()
        it = 0
        compile_time = None
        while True:
            el = time.perf_counter() - t_start
            if el >= budget_s:
                break
            while ck and el >= ck[0]:
                ckpts[ck.pop(0)] = (jax.tree_util.tree_map(lambda a: a, params), it, el)
            frac = min(el / budget_s, 1.0)
            # Python float (weak type, like the optimiser's initial hyper-parameter): a numpy float64 would be a
            # strongly typed f64 and force a second ~2 s trace of the training step on iteration 2
            lr = float(lr_min + 0.5 * (lr0 - lr_min) * (1 + np.cos(np.pi * frac)))
            t, S = self.sample(rng, batch, x0, box=box)
            xin, tt = self.inputs(t, S)
            ap = self.xva.alpha_plus(S)
            if self.anchored:
                Vc = np.exp(-self.c * (mk.T - tt)) * self.pay.m(tt, S)   # m() is vectorised in t
                xin_bc, g_bc = xin[:1], np.zeros(1)                     # unused (Delta_T = 0 by construction)
            else:
                Vc = np.zeros(batch)
                S_T = self.train_mkt.sample_marginal(x0, np.full(batch, mk.T), rng, 1.15)
                xin_bc, _ = self.inputs(mk.T, S_T)
                g_bc = self.pay.g(S_T)
            params, opt_state, lval = self._step(params, opt_state, cast(xin), cast(tt), cast(Vc), cast(ap), dirs, lr,
                                                 cast(xin_bc), cast(g_bc))
            if it == 0:
                lval.block_until_ready()
                compile_time = time.perf_counter() - t_start
            if it % log_every == 0:
                hist.append((it, time.perf_counter() - t_start, float(lval)))
            it += 1
        f64 = lambda tree: jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), tree)
        self.params = f64(params)
        for c_ in ck:
            ckpts[c_] = (params, it, time.perf_counter() - t_start)
        ckpts = {k: (f64(v[0]), v[1], v[2]) for k, v in ckpts.items()}
        return dict(steps=it, train_time_s=time.perf_counter() - t_start, compile_s=compile_time,
                    final_loss=float(hist[-1][2]) if hist else None, history=hist), ckpts

    # --------------------------------------------------------------- evaluation
    def candidate(self, params=None, mkt=None, chunk=5000, name="PINN"):
        return PINNCandidate(self, self.params if params is None else params, self.mkt if mkt is None else mkt,
                             chunk, name)


class PINNCandidate:
    def __init__(self, pinn, params, mkt, chunk, name):
        self.p, self.params, self.mkt, self.chunk, self.name = pinn, params, mkt, chunk, name
        self.batch_quantum = chunk
        self.dirs = pinn._dirs(mkt)        # residual is ALWAYS computed under the true market
        self.n_evals = 0

    def eval(self, t, S):
        p = self.p
        n = S.shape[0]
        tau = p.mkt.T - t
        Vc = np.exp(-p.c * tau) * p.pay.m(t, S) if p.anchored else np.zeros(n)
        ap = p.xva.alpha_plus(S)
        xin, tt = p.inputs(t, S)
        us, Rs = np.empty(n), np.empty(n)
        ch = self.chunk
        for i in range(0, n, ch):
            j = min(i + ch, n)
            m = j - i
            if m < ch:  # pad to a fixed shape (single compilation)
                pad = lambda a: np.concatenate([a, np.repeat(a[-1:], ch - m, axis=0)], axis=0)
                u, R = p._residual(self.params, pad(xin[i:j]), pad(tt[i:j]), pad(Vc[i:j]), pad(ap[i:j]), self.dirs)
                us[i:j], Rs[i:j] = np.asarray(u)[:m], np.asarray(R)[:m]
            else:
                u, R = p._residual(self.params, xin[i:j], tt[i:j], Vc[i:j], ap[i:j], self.dirs)
                us[i:j], Rs[i:j] = np.asarray(u), np.asarray(R)
        self.n_evals += n
        return us, Rs


def perturb_params(params, eta, key):
    """Relative Gaussian weight corruption (SR 11-7 failure-injection test)."""
    out = []
    for (W, b) in params:
        key, k1, k2 = jax.random.split(key, 3)
        sW = jnp.std(W) + 1e-3
        out.append((W + eta * sW * jax.random.normal(k1, W.shape), b + eta * sW * jax.random.normal(k2, b.shape)))
    return out
