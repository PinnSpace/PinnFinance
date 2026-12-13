import os, sys, gc
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import configure_cpu, get_rss_mb, WelfordAccumulator, setup_style
configure_cpu(threads=1, enable_x64=True)
sys.path.insert(0, "/home/stoch/Desktop/PINNS/h1_certificates")
import time
import numpy as np
import xva_model as xm
import certificate as ce
from pinn import PINN

for reg, d, pay_name in [("C", 10, "g2"), ("A", 5, "g1")]:
    mkt, xva, pay = xm.build(reg, d, pay_name)
    rng = np.random.default_rng(0)
    ap0 = float(xva.alpha_plus(mkt.S0[None, :])[0])
    print(reg, d, pay_name, "am", xva.am, "ap0", ap0, "sup", xva.sup_ap, "m0", pay.m(0.0, mkt.S0[None, :]))
    t0 = time.perf_counter()
    prox = ce.ProxyCandidate(xva, pay, 0.5 * (xva.am + ap0))
    r = ce.certify(prox, mkt, xva, pay, 10000, xm.N_STEPS[mkt.T], rng, batch=10000)
    print("proxy cert", time.perf_counter() - t0, r["cert_raw"], r["cert_band_F"], r["Lambda"], r["band_occupation"])
    p = PINN(mkt, xva, pay, 0.5 * (xva.am + ap0), width=64, depth=3)
    info, _ = p.train(8.0, rng)
    print("pinn steps in 8s", info["steps"], info["compile_s"], info["final_loss"])
    cand = p.candidate()
    t0 = time.perf_counter()
    r = ce.certify(cand, mkt, xva, pay, 10000, xm.N_STEPS[mkt.T], rng, batch=10000)
    print("pinn cert 10k", time.perf_counter() - t0, r["u0"], r["cert_raw"], r["cert_band_F"], r["F"]["se"])
    t0 = time.perf_counter()
    pc = ce.picard(mkt, xva, pay, 0.5 * (xva.am + ap0), rng, n_single=10000, n_steps=xm.N_STEPS[mkt.T], batch=10000)
    print("picard", time.perf_counter() - t0, {k: (v["mean"], v["se"], v["time_s"]) for k, v in pc.items()})
    t0 = time.perf_counter()
    cand, inf = ce.lsmc_fit(mkt, xva, pay, 3, 0.5 * (xva.am + ap0), 8000, xm.N_STEPS[mkt.T], rng, max_global=60000)
    print("lsmc3 fit", time.perf_counter() - t0, inf)
    t0 = time.perf_counter()
    r = ce.certify(cand, mkt, xva, pay, 10000, xm.N_STEPS[mkt.T], rng, batch=10000)
    print("lsmc cert", time.perf_counter() - t0, r["u0"], r["cert_raw"], r["cert_band_F"], "rss", get_rss_mb())
    gc.collect()
