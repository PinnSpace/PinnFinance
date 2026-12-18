#!/usr/bin/env python
"""Console summary of results_h1.json (equal-CPU kill test, phase diagram, SR 11-7, dt-check, no-formula ablation)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "results_h1.json")) as fh:
    R = json.load(fh)
P2 = R["part2_5d_10d"]
ORDER = ["proxy", "picard1", "picard2", "lsmc2", "lsmc3", "lsq3", "pinn"]

print("=== EQUAL-CPU KILL TEST: primary certified width [bp] (CPU-s budget) ===")
for key, c in P2["cases"].items():
    print(f"\n{key}  Lambda={c['Lambda']:.3f}  ref=[{c['reference']['lo']:.4f},{c['reference']['hi']:.4f}] "
          f"({c['reference']['width_bps']:.2f}bp)  verdict={c['verdict']}  winners={c['winners']}  "
          f"no-overlap={c['n_no_overlap']}")
    for B, wt in c["width_table"].items():
        print(f"  B={B:>3}s  " + "  ".join(f"{m}={wt[m]:8.2f}" for m in ORDER if m in wt))

print("\n=== PHASE DIAGRAM (B = 15 CPU-s, payoff g1) ===")
for p in P2.get("phase", []):
    print(f"  d={p['d']:2d} T={p['T']:4.1f} s={p['scale']:4.2f} Lambda={p['Lambda']:6.3f} winner={p['winner']:8s} "
          f"best classical={p['best_classical']:8s} ratio={p['ratio']:6.2f}")

for part, o in (P2.get("ood") or {}).items():
    if not o:
        continue
    print(f"\n=== SR 11-7 part {part}: {o['case']}  violations={o['containment_violations']}  "
          f"never_understates={o['all_never_understate']} ===")
    for t in o["tests"]:
        print(f"  {t['name']:<28} u0={t['u0']:9.4f} cert=[{t['cert'][0]:9.4f},{t['cert'][1]:9.4f}] w={t['width_bps']:8.1f}bp "
              f"claimed={t['claimed_err_bps']:8.1f} true>={t['true_err_lower_bps']:7.1f} overlap={t['overlaps_ref']}")

dt = P2.get("dtcheck")
if dt:
    print("\n=== TIME-STEP REFINEMENT (CRN, shift vs 4N grid, bp) ===")
    for key, v in dt.items():
        for nm, rows in v["candidates"].items():
            print(f"  {key} {nm:6s} " + "  ".join(f"N={r['n_steps']}: dL={r['dLgb_vs_4N_bps']:+.3f}+-{r['dLgb_vs_4N_se_bps']:.3f} "
                                              f"dU={r['dFgb_vs_4N_bps']:+.3f}+-{r['dFgb_vs_4N_se_bps']:.3f}" for r in rows))

ncf = R.get("no_closed_form_ablation")
if ncf:
    print("\n=== NO CLOSED-FORM CLEAN PRICE ===")
    for case, c in ncf["cases"].items():
        print(f"  {case}: main-grid ref={c.get('main_grid_reference')}")
        for r in sorted(c["runs"], key=lambda z: (z["budget_s"], z["method"])):
            print(f"    B={r['budget_s']:>4} {r['method']:8s} w={r['width_bps']:8.2f}bp cert=[{r['cert'][0]:.4f},{r['cert'][1]:.4f}] "
                  f"overlap_main={r.get('overlaps_main_reference')}")
