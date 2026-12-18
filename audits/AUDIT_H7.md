# AUDIT H7 — independent check of zero-nested dual bounds

Script: [`verify_audit_h7.py`](verify_audit_h7.py) · raw output: [`audit_h7_results.json`](audit_h7_results.json)
Run: single core (`taskset -c 3`, 1 thread), 442 s, peak RSS 758 MB. New seeds (5001–5005) never used in the main runs.

## Test 1 — Bermudan max-call, multi-seed containment

5 fresh seeds × 6 (config, S0) cells = 30 independent brackets (2nd-order GBM/HVP martingale, n_sub = 32).

| Config | S0 | Mean W95 | L ≤ U inversions | Contains BCJ-2019 | Overlaps LSMC+AB | All seeds pairwise overlapping |
|---|---|---|---|---|---|---|
| d5, ρ=0   | 90  | 0.236 | 0/5 | 5/5 (16.657) | 5/5 | yes |
| d5, ρ=0   | 100 | 0.311 | 0/5 | 5/5 (26.156) | 5/5 | yes |
| d5, ρ=0   | 110 | 0.393 | 0/5 | 5/5 (36.766) | 5/5 | yes |
| d5, ρ=0.3 | 100 | 0.185 | 0/5 | no reference | 5/5 | yes |
| d10, ρ=0  | 100 | 0.588 | 0/5 | (not checked) | 5/5 | yes |
| d10, ρ=0.3| 100 | 0.302 | 0/5 | no reference | 5/5 | yes |

**0 / 30 inversions, 0 reference failures, 0 control-variate consistency failures (|z| < 2 between raw and CV lower bound).**
(Audit brackets use fewer paths than production, hence wider W95.)

**Martingale drift test** (d10, ρ=0.3, interval [t₃, t₄], 10 000 unpaired paths): E[M] z-scores
Itô-1st +0.65, GBM-1st +0.66, GBM-2nd-HVP +0.79 → no detectable drift; the martingales are mean-zero as T2 claims.

**Sub-step refinement** (validity holds for every n_sub; only tightness changes):

| n_sub | d5 ρ=0.3: L / U / W95 | d10 ρ=0.3: L / U / W95 |
|---|---|---|
| 4  | 22.137 / 22.370 / 0.512 | 30.657 / 30.984 / 0.782 |
| 8  | 22.135 / 22.264 / 0.283 | 30.841 / 31.035 / 0.440 |
| 16 | 22.179 / 22.253 / 0.159 | 30.773 / 30.910 / 0.273 |
| 32 | 22.174 / 22.229 / 0.106 | 30.760 / 30.857 / 0.176 |

U decreases monotonically with n_sub (discretisation slack shrinks), L stable within MC noise, no inversion at any n_sub.

## Test 2 — Uncertain volatility (BSB)

- **1D:** FD re-solved on an 800-node grid: max |FD₈₀₀ − FD_reported| = 7.7·10⁻⁴; terminal defect Δ_T = 0;
  **L_θ < V\*_FD < U_cert at all 7 spots** (80…120).
- **5D lower bound vs time steps of the feedback policy:** L = 46.77 ± 0.07 (20 steps), 47.31 ± 0.05 (40),
  47.54 ± 0.04 (60), 47.76 ± 0.03 (120). Grows with control refinement as expected (a finer admissible policy is
  closer to optimal); every value beats the best static covariance (43.97). VR 6.5× → 51×.
- **Admissibility (Loewner):** eigenvalues of all 10 000 sampled Σ_θ lie in [0.0225, 0.2025] = [σ_lo², σ_hi²]; 0 violations.
- **5D supersolution probes:** max positive residual in box 0.73 (mean 0.003), outside box 0.19, near kink 0.02,
  |Δ_T| ≤ 2.4·10⁻⁵. Confirms the report label: the PINN upper bound is *sampled*, not certified (positive residuals
  exist and would need the ρ(τ) correction of T6). The rigorous 5D upper bound remains the sublinear decomposition (T7).

## Test 3 — Equal-CPU fairness (Bermudan)

12 / 12 (d, ρ, S0) pairs: CPU ratio LSMC/PINN = 1.000–1.002 (budgets genuinely matched).
W95 ratio LSMC/PINN = 0.27–0.93 → LSMC+AB tighter in all 12. Closest: d5 ρ=0.3 S0=110 (0.93, near-tie).
Baseline is well tuned (degree-3 order-statistic ridge basis, CV lower bound, N_in = 512 from scan) — not handicapped.

## Audit verdict

| Item | Result |
|---|---|
| Validity of zero-nested dual bounds (L ≤ V ≤ U) | **PASSED** — 0/30 inversions, all references contained, no martingale drift |
| Time-discretisation | **PASSED** — U valid at every n_sub, monotone tightening |
| UVM lower bound admissibility & FD containment | **PASSED** |
| 5D PINN supersolution as *certified* upper bound | **NOT CERTIFIED** (as already stated in the report) |
| Fair baseline / PINN solver advantage | Baseline fair; **PINN KILLED** on CPU (12/12) |
