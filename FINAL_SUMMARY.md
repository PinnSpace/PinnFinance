# FINAL SUMMARY — H1 + H7: Certified non-nested [L, U] bounds for nonlinear PDEs in high dimension

Detailed reports: [`h1_certificates/REPORT_H1.md`](h1_certificates/REPORT_H1.md),
[`h7_nonlinear_duals/REPORT_H7.md`](h7_nonlinear_duals/REPORT_H7.md),
[`h7_nonlinear_duals/tables_h7.md`](h7_nonlinear_duals/tables_h7.md).
Independent audits: [`audits/AUDIT_H1.md`](audits/AUDIT_H1.md), [`audits/AUDIT_H7.md`](audits/AUDIT_H7.md).
Hardware: CPU only (i3-10100F, 4 cores / 8 threads), single-process pinned with `taskset`, budgets in CPU-seconds.

## 0. Bottom line (honest)

| Claim | Verdict |
|---|---|
| **Theory:** non-nested certificates give valid `[L, U]` for *any* candidate `u_θ` (H1: Itô–Fenchel for semilinear XVA; H7: zero-nested martingale duals for Bermudan and UVM/BSB) | **PASSED** — 0 ordering violations in 266 H1 production runs, 0 L>U inversions in H7, 100 % containment of FD (1D) and published Becker–Cheridito–Jentzen references |
| **Certificate is a strong control variate** | **PASSED** — VR 240–320× (H1 1D), up to 24 753× (H1 5D), 114–463× (H7 Bermudan), 24× (H7 5D UVM) |
| **PINN as the *solver* beats well-tuned classical baselines at equal CPU** | **KILLED** — H1: 34/38 cells KILL, 1 CONDITIONAL (`C_d5_g1`, B=90 s: ratio 0.97), 0/18 phase points won. H7 Bermudan: 12/12 KILL vs tuned LSMC + Andersen–Broadie |
| **5D uncertain volatility (no classical static bracket exists)** | **CONDITIONAL PASS** — PINN feedback lower bound 47.52 ± 0.02 beats all 9 static covariances by ≥ 8.1 %; best rigorous upper bound is the 0.1 CPU-s sublinear decomposition (62.56), not the PINN |

**What is most promising:** the *certificate framework itself* (it is solver-agnostic: it certified Poly-LSQ, Picard and
PINN candidates equally), and the **5D UVM/BSB problem**, where no static/linear method brackets V\* and a learned
feedback policy gives a provably better lower bound. The open problem is a *certified* upper bound in 5D UVM
(the PINN supersolution is only sampled-sup verified). PINNs as fast solvers on CPU are dead for these benchmarks;
GPU timings were not tested.

---

## 1. Comparison tables

### 1a. H1 — 5D/10D nonlinear XVA, primary generalised-band certificate `[L^gb, U^gb_F]`, budget 90 CPU-s

Regime B: T=5 y, Λ≈0.24 (moderately nonlinear). Regime C: T=10 y, stressed WWR γ=3, Λ≈0.9 (strongly nonlinear).
Widths in bp of notional. VR = variance reduction vs raw MC of the same estimator.

| Case | d | Λ | Ref. mid | PINN width (VR) | Picard-1 | Picard-2 | LSMC-2 / -3 | Poly-LSQ-3 (VR) | Best | Verdict (PINN) |
|---|---|---|---|---|---|---|---|---|---|---|
| B_d5_g1  | 5  | 0.24 | −2.8528  | 1.46 (24 753×) | 0.81 | 0.83 | 1.02 / 1.15 | **0.74** (25 402×) | lsq3 | KILLED |
| B_d5_g2  | 5  | 0.24 | −1.5600  | 2.19 (18 430×) | **0.26** | 0.30 | 1.34 / 1.23 | 1.15 | picard1 | KILLED |
| B_d10_g1 | 10 | 0.23 | −2.6461  | 2.66 (6 450×)  | **0.81** | 1.04 | 1.37 / 5.74 | 1.00 | picard1 | KILLED |
| B_d10_g2 | 10 | 0.23 | −1.3429  | 3.21 (5 750×)  | **0.24** | 0.41 | 1.62 / 3.30 | 1.45 | picard1 | KILLED |
| C_d5_g1  | 5  | 0.91 | −10.8603 | 24.03 (1 685×) | 139.06 | 73.06 | 29.49 / 26.04 | **23.38** | lsq3 | CONDITIONAL (0.97) |
| C_d5_g2  | 5  | 0.91 | −6.2917  | 28.42 (1 725×) | 14.92 | **7.96** | 23.65 / 20.41 | 19.21 | picard2 | KILLED |
| C_d10_g1 | 10 | 0.89 | −10.1260 | 33.96 (598×)   | 115.65 | 67.24 | 32.50 / 91.01 | **22.74** | lsq3 | KILLED |
| C_d10_g2 | 10 | 0.89 | −5.4767  | 40.45 (461×)   | 12.56 | **7.31** | 24.84 / 51.39 | 20.76 | picard2 | KILLED |

Wall-clock: classical methods used 0.93–1.00× of budget; PINN 1.43× on average (up to 2.7× at B=5 s, due to XLA compile),
i.e. PINN got *more* time and still lost.

**Regime map (where who wins, 18-point grid d∈{5,10}, T∈{1,3,10}, spread×{0.25,1,3}, 15 s):**
- Picard-1/2 (`rt-v3`, unbiased random-time) wins 6/18: intermediate nonlinearity Λ ∈ [0.04, 0.41].
- Poly-LSQ deg-3 wins 12/18: smooth payoffs and extreme Λ≈1.5 (Picard blows up to 189–420 bp from branching variance).
- PINN wins 0/18. (`h1_certificates/figures/fig3_regime_phase_diagram.png`, Pareto: `fig2_pareto_frontier_5d_10d.png`.)

**No closed-form clean price allowed:** lsq3 25–109 bp, Picard 31–125 bp, unanchored PINN 288–7 341 bp (6–59× worse).
Certificate still valid; `B_d5_g3` (Max3Spread, no closed form) certified to 36.6 bp at 45 s.

**1D verification vs Crank–Nicolson FD (6 cases):** 100 % containment, Fenchel/band gap slope 1.80–2.13 (O(ε²)) vs raw Itô
slope 0.88–1.12 (O(ε)), VR 242–321×.

### 1b. H7 Part A — Bermudan max-call (Andersen–Broadie), equal CPU per S0, 95 % bracket width W95

| d | ρ | CPU-s / S0 | PINN 2nd-order HVP W95 (S0=90/100/110) | LSMC + AB W95 (90/100/110) | PINN VR (L/U) @100 | Verdict |
|---|---|---|---|---|---|---|
| 5  | 0.0 | 143 | 0.110 / 0.165 / 0.195 | **0.065 / 0.072 / 0.082** | 139× / 139× | KILLED |
| 5  | 0.3 | 174 | 0.070 / 0.093 / 0.099 | **0.053 / 0.079 / 0.092** | 242× / 416× | KILLED |
| 10 | 0.0 | 235 | 0.267 / 0.360 / 0.329 | **0.131 / 0.098 / 0.114** | 123× / 88×  | KILLED |
| 10 | 0.3 | 235 | 0.123 / 0.166 / 0.166 | **0.066 / 0.080 / 0.107** | 222× / 237× | KILLED |

All ρ=0 brackets contain the BCJ-2019 references (5D: 16.64 / 26.16 / 36.77; 10D: 26.24 / 38.34 / 50.89).
KILL also holds when LSMC is restricted to the smaller 1st-order budget (12/12) and in the amortised regime (no training
or regression cost charged). Baseline: degree-3 order-statistics ridge basis, CV lower bound, live-pair inner AB with
pilot-scanned N_in (512). Second-order martingale removes sub-step dual bias by n_sub=8–32 (U = 26.204 ± 0.019 vs BCJ 26.159).

### 1c. H7 Part B — Uncertain volatility (BSB), σ ∈ [0.15, 0.45]

1D call spread, T=1 (reference: CN-FD):

| S0 | L_θ ± se | V\*_FD | U_cert | (U−L)/V\* | VR(L) |
|---|---|---|---|---|---|
| 80  | 7.507 ± 0.007  | 7.620  | 7.884  | 4.94 % | 87 |
| 100 | 13.371 ± 0.006 | 13.504 | 13.815 | 3.29 % | 74 |
| 120 | 17.687 ± 0.004 | 17.730 | 17.953 | 1.50 % | 49 |

(In 1D FD costs 2 CPU-s vs 1 470 for the PINN pipeline — 1D is a validation bed only.)

5D mixed-gamma portfolio:

| Quantity | Value | Status | CPU-s |
|---|---|---|---|
| Best static Σ (9 tested, incl. anisotropic) | 43.97 ± 0.09 | lower bound | 0.18 |
| **PINN feedback lower bound L_θ** | **47.517 ± 0.024** (VR 24×) | statistical lower bound | 98 + 137 |
| PINN supersolution U (`cert_super`) | 62.98 | sampled sup — *not certified* | 189 + 92 |
| **Sublinear decomposition U (T7)** | **62.564 ± 0.104** | rigorous statistical upper bound | 0.10 |
| **Final bracket** | **[47.52, 62.56]**, 27 % relative width | 96 % of slack is on the upper side | |

Γ_θ indefinite on 90.1 % of 1.2 M path-steps; optimal feedback has effective correlation −0.18 (outside the isotropic family).

### 1d. Independent audit (see `audits/`)

| Audit check | H1 | H7 |
|---|---|---|
| New-seed containment (L ≤ u\* ≤ U) | 35/35 runs (15 × 1D vs FD, 20 × 5D Regime C), 0 violations | 30/30 Bermudan brackets, 0 inversions, all BCJ references contained |
| Main-study ordering violations | 0 / 266 | 0 |
| Time-step refinement | ≤ 0.15 bp at N_t ≥ 100 (O(Δt)); exact only as Δt → 0 | U valid at every n_sub, monotone tightening 4 → 32 |
| Kink at t = T | valid for anchored and smooth candidates; smooth one ~55× wider | — (dual is exact for any θ) |
| Martingale mean-zero | Fenchel identity z ∈ [−1.9, +1.3] | drift z = +0.65 / +0.66 / +0.79 |
| UVM admissibility | — | 0/10 000 Loewner violations; 1D FD containment 7/7 |
| Equal CPU | baselines used ≤ budget, PINN 1.21× median (2.7× max) | LSMC/PINN CPU ratio 1.000–1.002 |
| Verdict | theory **PASSED**, PINN solver **KILLED** | theory **PASSED**, PINN solver **KILLED** (Bermudan), 5D PINN U **not certified** |

Reference overlap in the H1 main study: 239/266. All 27 misses are in near-linear Regime A, where widths are < 0.01 bp.

---

## 2. Theorems, inequalities and assumptions (whiteboard version)

Notation: X_t is a d-dim GBM under the pricing measure, generator 𝓛 = Σ μ_i x_i ∂_i + ½ Σ ρ_ij σ_i σ_j x_i x_j ∂_ij.
Discount factor along a rate process β: D^β_t = exp(−∫_0^t (r + β_s) ds).

### H1 — Itô–Fenchel certificates for semilinear PDEs

**Problem.** (∂_t + 𝓛 − r) u\* + f(x, u\*) = 0, u\*(T, ·) = g, with
f(x, u) = −α₊(x) u⁺ + α₋ u⁻, 0 ≤ α₋ ≤ α₊(x) ≤ ᾱ (CVA/FVA with wrong-way risk α₊(x) = Δ_s + (1−R_C) λ₀ (1 + γ max_i(x_i/x_{i,0} − 1)⁺)).
If α₊ ≥ α₋ everywhere, f is concave and **f(x, u) = min_{a ∈ [α₋, α₊(x)]} (−a u)**.

**Assumptions (A1–A4).**
A1: α₋, α₊ measurable, bounded, α₋ ≤ α₊.  A2: candidate u_θ ∈ C^{1,2} on [0,T)×ℝ^d with polynomial growth (any net,
any Picard/LSQ iterate — no accuracy assumed). A3: u\* is the unique polynomial-growth (viscosity/classical) solution.
A4: g of polynomial growth (may be kinked at t=T; handled by the terminal defect Δ_T, no smoothness needed).

**Definitions.** Residual R(t,x) = (∂_t + 𝓛 − r) u_θ + f(x, u_θ). Terminal defect Δ_T(x) = g(x) − u_θ(T, x).

**Lemma 1 (error equation).** e = u\* − u_θ satisfies
(∂_t + 𝓛 − r − β) e = −R, e(T) = Δ_T, with β(t,x) ∈ [α₋, α₊(x)]
(β is the difference quotient −(f(u\*) − f(u_θ))/(u\* − u_θ); for this piecewise-linear f it lies between the two slopes).

**Theorem 1 (raw Itô sandwich, O(ε)).** By Feynman–Kac,
e(0, x₀) = E[ D^β_T Δ_T(X_T) + ∫_0^T D^β_t R(t, X_t) dt ].
β is unknown, but bounded, so
**L := u_θ(0,x₀) + E[ inf_β Φ^β ] ≤ u\*(0,x₀) ≤ u_θ(0,x₀) + E[ sup_β Φ^β ] =: U**,
Φ^β = D^β_T Δ_T + ∫ D^β_t R dt, inf/sup over β-paths with values in [α₋, α₊(X_t)]; computed pathwise by the backward
recursion Y_k = R_k Δt + e^{−(r+β_k)Δt} Y_{k+1}, choosing β_k = α₋ or α₊ by the sign of Y_{k+1}.
Width = O(‖R‖ + ‖Δ_T‖) = O(ε). *No nested simulation.*

**Theorem 2 (Fenchel upper bound, O(ε²)).** Concavity gives the control representation
**u\*(0,x₀) = inf_a E[ D^a_T g(X_T) ]**, a progressively measurable with a_t ∈ [α₋, α₊(X_t)].
Hence for the greedy policy of the candidate, a_θ = α₊ if u_θ > 0 and α₋ if u_θ < 0:
**u\*(0,x₀) ≤ F := E[ D^{a_θ}_T g(X_T) ] = u_θ(0,x₀) + E[ D^{a_θ}_T Δ_T + ∫ D^{a_θ}_t R^{a}_t dt ]**,
R^a = (∂_t + 𝓛 − r − a) u_θ (second form = control-variate form, same mean, much lower variance — this is where the
VR factors come from). Gap F − u\* = O(ε²): the policy is suboptimal only where sign(u_θ) ≠ sign(u\*), a set of
width O(ε) on which |u\*| ≤ ε.

**Theorem 3 (switching band / generalised band).** If a coarse analytic bound certifies the sign of u\* on a region
(u_lo > 0 or u_hi < 0), then on that region β is known exactly (α₊ resp. α₋) and the error equation becomes linear with
modified source R̃ = R + (α₊ − α₋) u_θ^∓. Replacing [α₋, α₊] by the exact rate there gives
**L ≤ L^band ≤ F ≤ U^band ≤ U** pathwise (and L^gb ≤ U^gb). This is the primary certificate in all 5D/10D tables.

**Baselines (same envelope).** Picard: u^{(k+1)} = linear FK with source f(u^{(k)}); `rt-v3` uses an unbiased
random-time (exponential clock) estimator of the time integral, so iterates are unbiased; plugged in as candidates.
Poly-LSQ: least-squares collocation of the PDE on a degree-3 polynomial basis. LSMC: regression-based BSDE.

**Caveats proven in the experiments:** (i) time quadrature of ∫ D R dt is trapezoidal — at Δt = 0.125 and an extremely
bad candidate (η=3 corruption, |R| ~ 400) the Fenchel estimate missed u\* by 22 bp; at N=200 steps it is fine. The
bound is exact only in the Δt → 0 limit; production grids changed results by ≤ 0.37 bp under 4× refinement.
(ii) All bounds are statistical (95 % CI on the MC mean), not deterministic.

### H7 — Zero-nested martingale duals

**T1 (Rogers 2002 / Haugh–Kogan 2004).** Z_k = e^{−r t_k} g(X_{t_k}), V₀ = sup_τ E[Z_τ]. For every martingale M with
M₀ = 0 (w.r.t. any filtration 𝒢 ⊇ 𝓕): **V₀ ≤ E[ max_k (Z_k − M_k) ]**.
Proof: for any stopping time τ, E[Z_τ] = E[Z_τ − M_τ] ≤ E[max_k(Z_k − M_k)] (optional stopping). Equality for the
Doob martingale of the Snell envelope. ITM restriction (Broadie–Cao): since g ≥ 0 one may take max over
I(ω) = {k : Z_k > 0} ∪ {K}.

**T2 (zero-nested martingales — the key idea).** On a sub-grid s₀ < … < s_N, evaluate the network at the **left
end-point before** the increment ΔW_m is drawn:
- 1st order: ΔM_m = e^{−r s_m} ∇u_θ(s_m, X_{s_m}) · R_m, R_{m,i} = exp(σ_i ΔW_{m,i} − σ_i² ds/2) − 1, E[R_m | 𝓕_{s_m}] = 0.
- 2nd order: add ½ e^{−r s_m} [R_mᵀ Γ_θ R_m − tr(Γ_θ E_m)], E_m = E[R Rᵀ], E_{m,ij} = exp(σ_iσ_j C_ij ds) − 1.
- HVP form: replace tr(Γ_θ E_m) by unbiased Hutchinson estimate with Rademacher v (cost independent of d).
Each ΔM_m has conditional mean zero **for any θ** ⇒ M is a true martingale ⇒ T1 gives a valid upper bound **with no
inner simulation**. Network quality affects only tightness/variance, never validity. Same M is a mean-zero control
variate for the primal lower bound.

**T3 (primal lower bound).** Any 𝓕-stopping rule τ_θ (e.g. exercise if g ≥ u_θ(t_k, X)) gives E[Z_{τ_θ}] ≤ V₀.

**T4 (Andersen–Broadie nested dual — the baseline).** M built from the LSMC policy value with inner-simulated
continuation values Ĉ; inner noise biases U *upward* (Jensen), so U stays valid; bias ≈ 1/N_in.

**T5 (UVM lower bound).** V\*(0,x) = sup_{Σ_t ∈ [σ_lo² I, σ_hi² I]} E[e^{−rT} g(X_T)]. Any admissible feedback
Σ_θ(t, x) = Q diag(σ_e²) Qᵀ (σ_e ∈ {σ_lo, σ_hi}, from the eigen-decomposition of Γ_θ) gives E[e^{−rT} g(X^θ_T)] ≤ V\*.
BSB Hamiltonian: ½ sup_Σ tr(Σ Γ) = ½ Σ_{λ∈eig Γ} (σ_hi² λ⁺ − σ_lo² λ⁻), Γ = S_i S_j ∂_ij v.

**T6 (verification / Itô-comparison upper bound).** For w ∈ C^{1,2} with exponential growth, define
Δ_T = sup_x (g − w(0,·))⁺, ρ(τ) = sup_x (𝒩w)⁺(τ, x), 𝒩w = −∂_τ w + ½ sup_Σ tr(Σ Γ_w) + r 1·∇w − r w. Then
**V\*(T, x₀) ≤ w(T, x₀) + e^{−rT} Δ_T + ∫_0^T e^{−r(T−τ)} ρ(τ) dτ.**
Proof: w̃ = w + correction terms has 𝒩w̃ ≤ 0 and w̃(0,·) ≥ g ⇒ e^{−rt} w̃(T−t, X_t) is a supermartingale under every
admissible Σ. Rigorous **only as far as the sup in ρ is rigorous** (1D: Lipschitz-corrected grid certificate; 5D: sampled).

**T7 (sublinear decomposition — rigorous 5D upper bound).** V\*[g₁ + g₂] ≤ V\*[g₁] + V\*[g₂]; for convex g, σ_hi² I
Black–Scholes solves BSB; for concave g, σ_lo² I does. Split g = g_cvx + g_ccv ⇒
**V\* ≤ E_{σ_hi}[e^{−rT} g_cvx] + E_{σ_lo}[e^{−rT} g_ccv]** (exact up to MC error).

**Assumptions for H7:** GBM with exact log-stepping; integrability of M (nets with bounded gradients/Hessians on paths);
discrete exercise dates (American/continuous exercise not tested); for T6 the growth condition on w and a true sup in ρ.

---

## 3. Status of shelved tracks

H2 (PDV vs rough, SPX/VIX: R² 96 % in-sample / 85 % OOS) paused after part 1. H3, H4 (mode-collapse trap hit), H5,
H6 (killed at 0.8 % gap) and idea generation stopped by request. Partial code and results remain in their folders.
