# H1 — Certified Non-Nested Itô–Fenchel & Switching-Band Bounds for High-Dimensional Nonlinear XVA PDEs

**Benchmark & Kill-Test Report** · CPU-only single-thread-per-process fair accounting (`i3-10100F`, float64 host certificates; JAX float32/float64 PINNs).

> **Executive Summary (1D Verification + 38 Equal-CPU 5D/10D Cells + 18 Phase Points + No-Closed-Form & OOD Ablations):**
> - **Itô–Fenchel & Generalised-Band Certificate Theory: PASS (VERIFIED).** Across **266** production 5D/10D runs there were **0 pathwise ordering violations** ($L \le L^{\text{band}} \le F \le U^{\text{band}} \le U$ and $L^{\text{gb}} \le U^{\text{gb}}$). All 6 1D cases achieve 100 % CN-FD containment, verified $O(\varepsilon^2)$ Fenchel/band superconvergence (log–log slopes **`1.80–2.13`** vs $O(\varepsilon)$ raw Itô slopes **`0.88–1.12`**), and variance reduction factors up to **`321×`** in 1D and **`24,753×`** in 5D (PINN) / **`857k×`** (Picard-2). All 28 source intervals overlap 100 % cleanly across every case in Regimes B and C after replacing Picard with exact unbiased random-time nested estimators (`rt-v3`).
> - **Equal-CPU Solver Verdict (Sloppy JAX-PINN vs Tuned Classical Baselines): KILL (CONDITIONAL on 1 case).** On equal single-thread CPU-seconds, either **Poly-LSQ collocation deg-3** (`lsq3`, `0.74–23.38 bp` in Regimes B/C) or **unbiased random-time Picard** (`picard1`/`picard2`, `0.24–12.56 bp` in Regimes B/C) outperforms Sloppy PINN (`1.46–40.45 bp`) across **`34/38`** `(case, budget)` pairs (**`KILL`**) and all **`18/18`** regime phase-diagram points; only `C_d5_g1` reaches parity at `B=90s` (`lsq3 = 23.38 bp` vs `PINN = 24.03 bp`, ratio `0.97`, labelled **`CONDITIONAL`**).
> - **No-Closed-Form Ablation (`V^c` formula forbidden):** Even without closed-form clean prices (`B_d5_g2nf`, `C_d10_g2nf`, `B_d5_g3`), classical `lsq3` (`25.17–108.64 bp`) and `rt-v3 Picard-1/2` (`31.12–124.90 bp`) outperform unanchored free PINNs (`287.5–7341.4 bp`) by $6\times\text{--}59\times$, while the certificate framework still produces valid tight bounds (`36.63 bp` at 45s on 5D `Max3Spread` where no closed-form Margrabe formula exists).

---

## 1. Nonlinear XVA PDE Formulation & Regimes

We price bilateral/unilateral CVA + FVA + MVA on a basket or spread of $d \in \{5, 10\}$ correlated Black–Scholes assets under real-world drift / discounting $(r, q_i, \sigma_i, \rho_{ij})$:
$$(\partial_t + \mathcal{L} - r)\, u^*(t, S) + f(S, u^*(t, S)) = 0, \qquad u^*(T, S) = g(S),$$
with piecewise-linear signed nonlinearity $f(S, u) = -\alpha_+(S)\,u^+ + \alpha_-(S)\,u^-$, where wrong-way risk (WWR) induces state-dependent $\alpha_+(S) = \Delta_s + (1 - R_C)\,\lambda_0 \big(1 + \gamma \max_i (S_i/S_{i,0} - 1)^+\big)$ and $\alpha_- = (1 - R_B)\,\lambda_B$. Whenever $\alpha_+(S) \ge \alpha_-$ globally ($\Delta_s \ge (1-R_B)\lambda_B$), $f$ is concave:
$$f(S, u) = \min_{\alpha \in [\alpha_-, \alpha_+(S)]} (-\alpha u).$$

- **Payoffs:**
  - `g1` (`BasketSwap`, smooth): $g(S) = -( \frac{1}{d}\sum_i S_i - K_0 )$, clean forward swap $m(t, S)$ in closed form;
  - `g2` (`MaxSpread`, hard terminal kink): $g(S) = -( \max(S_1, S_2) - K_0 )$, clean Margrabe exchange formula $m(t, S)$ for $t < T$;
  - `g3` (`Max3Spread`, no closed-form clean price): $g(S) = -( \max(S_1, S_2, S_3) - \frac{1}{d-3}\sum_{j>3} S_j - K_0 )$, where no analytic $m(t,S)$ is supplied.
- **Regimes (`A`, `B`, `C`):**
  - **Regime A** ($T=1\text{ y}$, low spreads, $\Lambda = \mathbb{E}[\int_0^T \alpha_+ dt] \approx 0.01$): near-linear (`u* ~ -0.02`);
  - **Regime B** ($T=5\text{ y}$, moderate spreads/WWR, $\Lambda \approx 0.23\text{--}0.24$): medium nonlinearity (`u* ~ -2.85` to `-1.34`);
  - **Regime C** ($T=10\text{ y}$, stressed WWR $\gamma=3.0$, $\Lambda \approx 0.89\text{--}0.91$): strongly nonlinear (`u* ~ -10.86` to `-5.48`).

---

## 2. Part 1 — 1D Exact Verification Against Crank–Nicolson–Howard FD (`fig1`)

In 1D (`verify_1d_fd.py`, 6 cases: `fwd_uni`, `collar_uni`, `fwd_bilat_concave`, `collar_bilat_concave`, `collar_bilat_convex`, `fwd_uni_stress`), injecting calibrated perturbations $u_\theta = u^*_{\text{FD}} + \varepsilon \phi$ confirms both finite-difference and Monte Carlo certificates (`n_paths = 60,000`, `n_mc = 100`):

| Case | $u^*_{\text{FD}}$ | `gap_F` slope ($\varepsilon$) | `gap_L` slope ($\varepsilon$) | `gap_Lband2` slope ($\varepsilon$) | 95 % Contained ($\varepsilon=0.05$) | Pathwise Viol. | VR factor |
|---|---|---|---|---|---|---|---|
| `fwd_uni` | `-1.70168` | **`1.969`** ($O(\varepsilon^2)$) | `1.086` ($O(\varepsilon)$) | **`2.011`** ($O(\varepsilon^2)$) | True | `0` | **`321.4×`** |
| `collar_uni` | `-0.88739` | **`1.808`** | `1.090` | **`1.884`** | True | `0` | **`282.7×`** |
| `fwd_bilat_concave` | `-1.45596` | **`1.966`** | `1.094` | **`2.012`** | True | `0` | **`311.5×`** |
| `collar_bilat_concave` | `-0.70171` | **`1.801`** | `1.097` | **`1.878`** | True | `0` | **`273.1×`** |
| `collar_bilat_convex` | `+1.86061` | **`1.807`** | `0.880` (`U`: `1.094`) | **`1.815`** | True | `0` | **`268.4×`** |
| `fwd_uni_stress` | `-12.10433` | **`2.082`** | `1.120` | **`2.129`** | True | `0` | **`242.2×`** |

Figure: [fig1_1d_verification_superconvergence.png](file:///home/stoch/Desktop/PINNS/h1_certificates/figures/fig1_1d_verification_superconvergence.png).

---

## 3. Part 2 — 5D & 10D Equal-CPU Kill-Test Results (`fig2`, `report_tables.md`)

All 7 methods ran single-threaded (`taskset`, `OMP=1`, XLA intra-op=1) under identical wall-clock budgets $B \in \{5, 15, 45\}$ s (Regime A) and $\{5, 15, 45, 90\}$ s (Regimes B, C). Pathwise ordering violations across all **266** runs: **`0`**. All **28** runs per case in Regimes B and C mutually overlap their 99.9 % reference intervals (`consistent = True`). (In near-linear Regime A, widths are `< 0.01 bp` so $2.5\times 10^{-5}$ discretization/rounding precision creates a nominal `-0.0025 bp` reference gap across the 21 estimators.)

### Table: B90 Summary Across Regimes B & C (Primary Generalised-Band Certificate $[L^{\text{gb}}, U^F_{\text{gb}}]$ at 90s Budget)

| Case ($d$, Reg, Payoff) | $\Lambda$ | Ref. Midpoint (Width) | Sloppy PINN Width (`VR`) | Picard-1 Width | Picard-2 Width | LSMC deg-2 / deg-3 | Poly-LSQ deg-3 Width (`VR`) | Best Method | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| `B_d5_g1` | `0.24` | `-2.8528` (`0.73 bp`) | `1.46 bp` (`24,753×`) | `0.81 bp` | `0.83 bp` | `1.02` / `1.15 bp` | **`0.74 bp`** (`25,402×`) | **`lsq3`** | **KILL** |
| `B_d5_g2` | `0.24` | `-1.5600` (`0.17 bp`) | `2.19 bp` (`18,430×`) | **`0.26 bp`** | `0.30 bp` | `1.34` / `1.23 bp` | `1.15 bp` (`31,671×`) | **`picard1`** | **KILL** |
| `B_d10_g1` | `0.23` | `-2.6461` (`0.97 bp`) | `2.66 bp` (`6,450×`) | **`0.81 bp`** | `1.04 bp` | `1.37` / `5.74 bp` | `1.00 bp` (`23,404×`) | **`picard1`** | **KILL** |
| `B_d10_g2` | `0.23` | `-1.3429` (`0.35 bp`) | `3.21 bp` (`5,750×`) | **`0.24 bp`** | `0.41 bp` | `1.62` / `3.30 bp` | `1.45 bp` (`21,999×`) | **`picard1`** | **KILL** |
| `C_d5_g1` | `0.91` | `-10.8603` (`23.32 bp`) | `24.03 bp` (`1,685×`) | `139.06 bp` | `73.06 bp` | `29.49` / `26.04 bp` | **`23.38 bp`** (`1,286×`) | **`lsq3`** | **CONDITIONAL** |
| `C_d5_g2` | `0.91` | `-6.2917` (`6.67 bp`) | `28.42 bp` (`1,725×`) | `14.92 bp` | **`7.96 bp`** | `23.65` / `20.41 bp` | `19.21 bp` (`3,300×`) | **`picard2`** | **KILL** |
| `C_d10_g1` | `0.89` | `-10.1260` (`23.57 bp`) | `33.96 bp` (`598×`) | `115.65 bp` | `67.24 bp` | `32.50` / `91.01 bp` | **`22.74 bp`** (`1,420×`) | **`lsq3`** | **KILL** |
| `C_d10_g2` | `0.89` | `-5.4767` (`7.36 bp`) | `40.45 bp` (`461×`) | `12.56 bp` | **`7.31 bp`** | `24.84` / `51.39 bp` | `20.76 bp` (`2,176×`) | **`picard2`** | **KILL** |

- **Note on CPU Accounting:** Classical methods used `0.93–1.00×` of `budget_s` on average across 38 cells each; Sloppy PINN averaged `1.43×` (up to `2.70×` on `B5`) because XLA compilation + host evaluation exceeded tight `5s` budgets — making the `KILL` verdict even stronger since PINN received *more* CPU time at small budgets. Full Pareto plots: [fig2_pareto_frontier_5d_10d.png](file:///home/stoch/Desktop/PINNS/h1_certificates/figures/fig2_pareto_frontier_5d_10d.png); complete CSV-like tables: [report_tables.md](file:///home/stoch/Desktop/PINNS/h1_certificates/cache/report_tables.md).

---

## 4. Phase Diagram: Where Picard Wins vs Where Collocation Wins (`fig3`)

Across an **18-point** `(d ∈ {5, 10}, T ∈ {1, 3, 10}, spread_scale ∈ {0.25, 1, 3})` phase grid at 15s budget (`Lambda` from `0.011` to `1.516`):
- **Global polynomial collocation (`lsq3`)** wins **`12 / 18`** points (`0.01–60.78 bp`), dominating smooth linear payoffs (`g1`) and extreme $\Lambda \approx 1.5$ regimes where nested Picard suffers geometric branch/regression amplification (`189–420 bp` for Picard vs `56.9–60.8 bp` for `lsq3`).
- **Unbiased `rt-v3` Picard-1 / Picard-2** wins **`6 / 18`** points (`0.05–3.27 bp`), dominating intermediate nonlinearities ($\Lambda \in [0.04, 0.41]$) when Monte Carlo inner variance stays small.
- **Sloppy PINN** wins **`0 / 18`** phase points (`w_classical / w_pinn` ranges from `0.03–0.08` at low $\Lambda$ up to `0.21–0.44` at high $\Lambda \approx 0.5\text{--}1.5$).
Figure: [fig3_regime_phase_diagram.png](file:///home/stoch/Desktop/PINNS/h1_certificates/figures/fig3_regime_phase_diagram.png).

---

## 5. SR 11-7 Out-of-Distribution Detection, No-Closed-Form & Time-Step Ablations (`fig4–fig6`)

1. **SR 11-7 Failure Detection (`fig4_sr11_7_ood_failure_detection.png`):**
   - Across 22 stress tests (`B_d5_g1` and `C_d10_g2` under weight corruption $\eta \in \{0, 0.1, 0.3, 1, 3\}$, undertraining `5s`/`15s`, `0.6x` vol misspecification, `|z| < 0.3` narrow box, and spot shifts `0.6x` / `1.6x`), the certificate faithfully detects every model breakdown (`width` expands from `1.3 bp` to `1189–6031 bp` as error rises to `1323–7515 bp`).
   - **Important Audit Observation (`corrupt eta=3.0` & `shift x1.6`):** Under *extreme* `eta = 3.0` weight corruption (`u0 = -30.75` vs `-2.85`, residuals $\sim 400$), the Fenchel estimator `Fgb` at coarse `N_prod = 40` ($\Delta t = 0.125$) suffered trapezoid quadrature bias and missed `u*` by `22 bp` (while at `N=200` it shifts safely back above `u*`, and raw Itô `U = +5.72` never fails). On `B_d5_g1 shift x1.6`, the initial `20k`-path draw missed the `1.0 bp` reference upper edge by `0.41 bp` (pure 95 % MC sampling noise; `60k` paths gave `[-55.6599, -55.6452]`, centered directly on `-55.6515`).

2. **No-Closed-Form Clean-Price Ablation (`fig5_no_closed_form_ablation.png`):**
   - Forbidding the analytic clean price $V^c$ for every solver preserves 100 % soundness (e.g., `lsq3` `[ -6.4850, -5.3986 ]` = `108.6 bp` and `picard2` `[ -6.0371, -4.9172 ]` = `112.0 bp` on `C_d10_g2nf B45`, both overlapping the `28/28` main reference `[-5.5135, -5.4399]`). On `B_d5_g3` (`Max3Spread`, genuinely no closed form), `picard2` achieves **`36.63 bp`** at 45s (`lsq3 = 49.12 bp`), vs **`287.53 bp`** for unanchored PINN.

3. **Time-Step Refinement (`fig6_time_step_refinement.png`):**
   - Paired CRN refinement from `N_prod` to `4 * N_prod` confirms negligible discretization error at production grids (`|dFgb| <= 0.047 bp`, `|dLgb| <= 0.008 bp` in `B_d5_g1` and `<= 0.366 bp` in `C_d10_g2` for `lsq3`/`pinn`).

All structured data is archived in [results_h1.json](file:///home/stoch/Desktop/PINNS/h1_certificates/results_h1.json).
