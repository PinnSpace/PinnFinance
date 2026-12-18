# AUDIT H1 — independent check of Itô–Fenchel / generalised-band certificates

Script: [`verify_audit_h1.py`](verify_audit_h1.py). Tests 1–2 log: [`audit_h1_tests1_2_log.txt`](audit_h1_tests1_2_log.txt);
test 3: [`audit_h1_test3.json`](audit_h1_test3.json). Single core, 1 thread, fresh seeds (1001–1005, 2001–2005).

Note: the full script crashed twice on API mismatches in the audit code itself (`xva.ap`, `eval_batch`, then a `None`
field in test 3). These were fixed. Tests 1–2 finished cleanly on the third run; test 3 (JSON-only checks) was re-run
on its own. No result from the main study was changed.

## Test 1 — 1D multi-seed containment vs Crank–Nicolson FD

3 cases (`collar_uni`, `fwd_bilat_concave`, `fwd_uni_stress`) × 5 seeds = 15 runs:
**15/15 contain u\*_FD, 0 pathwise ordering violations**, Fenchel identity z-scores in [−1.92, +0.97] (no bias),
widths stable across seeds (18.8–19.0 / 14.2–14.3 / 41.3–42.0 bp), VR 240–318×.

## Test 2 — 5D multi-seed, time-step refinement, kink at t = T

**Multi-seed (Regime C, strongly nonlinear):** 2 cases × 2 candidates × 5 seeds = 20 runs,
**20/20 contain the reference, 0 violations.**

| Case | Candidate | Width (bp, 5 seeds) | VR |
|---|---|---|---|
| C_d5_g1 | lsq3 | 25.8–26.1 | 1 250–1 310× |
| C_d5_g1 | PINN | 21.9–22.6 | 1 500–1 880× |
| C_d5_g2 | lsq3 | 20.8–21.2 | 3 250–3 350× |
| C_d5_g2 | PINN | 24.8–25.5 | 1 650–1 720× |

(The PINN is tighter than lsq3 on C_d5_g1 here, consistent with the one CONDITIONAL cell in the main study.)

**CRN time-step refinement (C_d5_g2, paired vs N_t = 400):**

| N_t | lsq3 ΔL^gb / ΔF^gb (bp) | PINN ΔL^gb / ΔF^gb (bp) |
|---|---|---|
| 25  | −0.92 / −0.39 | −1.01 / −0.31 |
| 50  | −0.32 / −0.07 | −0.41 / −0.10 |
| 100 | −0.10 / +0.02 | −0.15 / −0.01 |
| 200 | −0.04 / 0.00  | −0.06 / −0.02 |

Discretisation error ≈ O(Δt), ≤ 0.15 bp at N_t ≥ 100 vs widths of 21–26 bp. Coarse grids bias L *downward*
(conservative) here. The upper bound F^gb also moves by up to −0.39 bp at N_t = 25, i.e. the upper bound is only exact
as Δt → 0 (same caveat as the η=3 stress case in REPORT_H1).

**Kink at t = T (C_d5_g2, MaxSpread payoff):** anchored PINN (exact kink through the closed-form clean price) vs a smooth
unanchored C^{1,2} PINN whose terminal defect Δ_T absorbs the whole kink:
- both: **0 violations** at N_t = 50 and 200; the identity E[F − F_dir] = 0 holds (z = +0.92 and +1.26, not significant);
- anchored width 26 bp vs unanchored 1 460–1 470 bp: the kink is handled *correctly* (the bound stays valid) but a candidate
  that does not represent the kink pays ~55× in width. Validity does not need smoothness at T, tightness does.

## Test 3 — cache integrity and equal-CPU fairness (266 main-study runs)

- 112 Picard cache files, 0 stale (all from the corrected `rt-v3` estimator).
- **0 generalised-band ordering violations in 266 runs.**
- Reference overlap 239/266. **All 27 non-overlaps are in Regime A** (near-linear, widths < 0.01 bp, where a 2.5·10⁻⁵
  rounding/discretisation offset between estimators shows up). 0 non-overlaps in Regimes B and C.
- CPU used / budget (median [max]): proxy 0.94 [0.99], picard1 0.95 [1.00], picard2 0.97 [1.03], lsmc2 0.94 [1.03],
  lsmc3 0.95 [1.88], lsq3 0.93 [1.76], **PINN 1.21 [2.70]**. Classical baselines were not given more time than the PINN;
  if anything the PINN got more.

## Audit verdict

| Item | Result |
|---|---|
| Containment L ≤ u\* ≤ U across seeds | **PASSED** — 35/35 new runs, 0 violations |
| Time discretisation | **PASSED with caveat** — error ≤ 0.15 bp at production grids, bounds exact only as Δt → 0 |
| Kink at t = T | **PASSED** — valid with or without smooth candidate; tightness needs the kink in the candidate |
| Baseline fairness | **PASSED** — baselines got ≤ the PINN's CPU; Picard cache clean |
| PINN as solver vs tuned baselines | **KILLED** (unchanged from main report; 1 conditional cell) |
