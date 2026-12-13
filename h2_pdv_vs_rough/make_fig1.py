"""Render fig1_pdv_vix_fit_2005_2026.png from Part 1 outputs (no refitting).

Inputs : part1_fit_results.json, pdv_filtered_spx_vix.csv (train-fitted params only, causal filter)
Output : figures/fig1_pdv_vix_fit_2005_2026.png
"""
import os, sys, gc
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
sys.path.insert(0, "/home/stoch/Desktop/PINNS")
from shared import configure_cpu, get_rss_mb, setup_style, OKABE_ITO
configure_cpu(threads=1, enable_x64=True)

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

OUT = Path("/home/stoch/Desktop/PINNS/h2_pdv_vs_rough")


def main() -> None:
    setup_style(dpi=170)
    res = json.loads((OUT / "part1_fit_results.json").read_text())
    df = pd.read_csv(OUT / "pdv_filtered_spx_vix.csv", parse_dates=["date"])
    m = res["metrics"]
    tr, te = m["train_2006_2016"], m["test_oos_2017_2026"]
    p = res["fitted_params_train"]
    oos_start = pd.Timestamp("2017-01-01")

    fig = plt.figure(figsize=(13.5, 8.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[2.1, 1.0, 1.55], hspace=0.42, wspace=0.30)
    ax0 = fig.add_subplot(gs[0, :])
    ax1 = fig.add_subplot(gs[1, :], sharex=ax0)
    axs = [fig.add_subplot(gs[2, j]) for j in range(3)]

    c_mkt, c_pdv = OKABE_ITO["black"], OKABE_ITO["vermillion"]
    # (a) VIX level vs causal PDV
    ax0.axvspan(df["date"].iloc[0], pd.Timestamp("2005-12-31"), color="#BBBBBB", alpha=0.25, lw=0)
    ax0.axvspan(oos_start, df["date"].iloc[-1], color=OKABE_ITO["sky_blue"], alpha=0.10, lw=0)
    ax0.plot(df["date"], df["vix"], color=c_mkt, lw=0.8, label="Market VIX")
    ax0.plot(df["date"], df["vix_pdv"], color=c_pdv, lw=0.8, alpha=0.85,
             label=r"4F-PDV $\sigma(R_1,R_2)$ (train-fitted, causal filter)")
    ax0.set_yscale("log")
    ax0.set_yticks([10, 15, 20, 30, 50, 80])
    ax0.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax0.get_yaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax0.set_ylim(7, 130)
    ax0.set_ylabel("VIX (vol pts, log scale)")
    ax0.set_title("(a) Real VIX vs 4F-PDV fit: train 2006-2016 | out-of-sample 2017-2026 (no refit)")
    ax0.text(pd.Timestamp("2011-01-01"), 105, f"TRAIN  $R^2$={tr['r2_level']:.3f}, RMSE={tr['rmse_vix_pts']:.2f} pts",
             fontsize=9, ha="center")
    ax0.text(pd.Timestamp("2021-12-01"), 105, f"OUT-OF-SAMPLE  $R^2$={te['r2_level']:.3f}, RMSE={te['rmse_vix_pts']:.2f} pts",
             fontsize=9, ha="center")
    ax0.text(pd.Timestamp("2005-07-01"), 7.6, "warm-up", fontsize=8, ha="center", color="#555555")
    ax0.legend(loc="lower right", ncol=2)

    # (b) residual
    ax1.axvspan(oos_start, df["date"].iloc[-1], color=OKABE_ITO["sky_blue"], alpha=0.10, lw=0)
    ax1.fill_between(df["date"], 0, df["vix_resid_pts"], color=OKABE_ITO["blue"], lw=0, alpha=0.6)
    ax1.axhline(0, color="#333333", lw=0.7)
    ax1.set_ylabel("VIX - PDV (pts)")
    ax1.set_title("(b) Level residual (the part of VIX not explained by the SPX path)")
    ax1.xaxis.set_major_locator(mdates.YearLocator(2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # (c) daily dVIX scatter OOS
    d = df.copy()
    d["dvix_pdv"] = d["vix_pdv"].diff()
    d["dvix"] = d["vix"].diff()
    oos = d[(d["date"] >= oos_start)].dropna()
    ax = axs[0]
    ax.scatter(oos["dvix_pdv"], oos["dvix"], s=4, alpha=0.35, color=OKABE_ITO["blue"], lw=0)
    lim = 12
    ax.plot([-lim, lim], [-lim, lim], color="#333333", lw=0.9, ls="--", label="45° line")
    ax.set_xlim(-6, lim); ax.set_ylim(-8, lim + 6)
    ax.set_xlabel(r"PDV-implied $\Delta$VIX (pts)")
    ax.set_ylabel(r"Market $\Delta$VIX (pts)")
    ax.set_title("(c) Daily $\\Delta$VIX, OOS 2017-2026")
    ax.text(0.04, 0.95,
            f"$R^2_{{\\Delta VIX}}$={te['r2_daily_dvix']:.3f}\ncorr={te['corr_daily_dvix']:.3f}\n"
            f"OLS slope={te['dvix_ols_slope_actual_on_pred']:.2f}\nexogenous var. = {100*te['exogenous_dvix_var_frac']:.1f}%",
            transform=ax.transAxes, va="top", fontsize=8.5,
            bbox=dict(boxstyle="round", fc="white", ec="#CCCCCC"))
    ax.legend(loc="lower right")

    # (d) endogenous vs exogenous variance fractions
    ax = axs[1]
    labels = ["Train\n2006-16", "OOS\n2017-26", "Full\n2006-26"]
    keys = ["train_2006_2016", "test_oos_2017_2026", "full_2006_2026"]
    endo = np.array([1 - m[k]["exogenous_dvix_var_frac"] for k in keys]) * 100
    exo = 100 - endo
    xs = np.arange(3)
    ax.bar(xs, endo, width=0.55, color=OKABE_ITO["blue"], label="Endogenous (spanned by SPX path)")
    ax.bar(xs, exo, bottom=endo + 0.6, width=0.55, color=OKABE_ITO["orange"], label="Exogenous (unspanned)")
    for i in range(3):
        ax.text(xs[i], endo[i] / 2, f"{endo[i]:.1f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        ax.text(xs[i], endo[i] + exo[i] / 2, f"{exo[i]:.1f}%", ha="center", va="center", color="black", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(labels)
    ax.set_ylim(0, 100); ax.set_ylabel(r"Share of daily $\Delta$VIX variance (%)")
    ax.set_title("(d) Spanned vs unspanned vol risk")
    ax.legend(loc="upper center", fontsize=7.5, bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False)
    ax.grid(axis="x", visible=False)

    # (e) lam_10 profile likelihood (single y-scale: OOS dVIX R^2)
    ax = axs[2]
    prof = pd.DataFrame(res["lam10_profile"])
    ax.plot(prof["half_life_days"], prof["oos_r2_dvix"], marker="o", color=OKABE_ITO["bluish_green"],
            label=r"OOS $R^2_{\Delta VIX}$")
    hl = res["fit_diagnostics_train"]["half_life_10_days"]
    ax.axvline(hl, color="#333333", ls=":", lw=1.0)
    ax.text(hl + 0.08, 0.6775, f"train optimum\n$\\lambda_{{1,0}}$={p['lam_10']:.1f}/yr\nhalf-life {hl:.2f} d", fontsize=8)
    lv = prof["oos_r2_level"]
    ax.text(0.97, 0.97, f"OOS $R^2_{{level}}$ flat:\n{lv.min():.4f}-{lv.max():.4f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, bbox=dict(boxstyle="round", fc="white", ec="#CCCCCC"))
    ax.set_xlabel(r"Half-life of $R_{1,0}$ (trading days)")
    ax.set_ylabel(r"OOS $R^2$ of daily $\Delta$VIX")
    ax.set_title(r"(e) $\lambda_{1,0}$ profile (train-fit, OOS score)")

    fig.suptitle("Figure 1. 4F-PDV (Guyon-Lekeufack) fit to real SPX/VIX, chronological train/OOS split",
                 fontsize=13, fontweight="bold", y=0.995)
    out = OUT / "figures" / "fig1_pdv_vix_fit_2005_2026.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"saved {out}  | rss={get_rss_mb():.0f} MB")
    gc.collect()


if __name__ == "__main__":
    main()
