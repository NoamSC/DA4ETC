#!/usr/bin/env python
"""Post-rebuild validation: faithfulness vs backup meta, hybrid table, mirror rank."""
import json
from pathlib import Path
import numpy as np

OUT = Path("/home/anatbr/students/noamshakedc/da4etc/results/critics_repro/flip")
R = json.load(open(OUT / "results_matrix.json"))
M = json.load(open(OUT / "mirror_validation.json"))
BAK = json.load(open(OUT / "results_matrix.json.bak_pre_hybrid"))

TRUE_XOVER = {"medic_narrow", "medic_wide", "eager_K1", "eager_K2", "eager_K3",
              "eager_K5", "splice30", "dann"}
NEG = {"cotta", "tent", "st", "droidevolver", "unialign"}

print("=== FAITHFULNESS: rebuilt meta vs backup (should match closely) ===")
for k in sorted(R):
    m, b = R[k]["_meta"], BAK.get(k, {}).get("_meta", {})
    def d(f):
        a, c = m.get(f), b.get(f)
        if a is None or c is None: return "na"
        return f"{a-c:+.4f}" if isinstance(a, float) else ("=" if a == c else f"{a}/{c}")
    print(f"{k:14s} env{d('oracle_env_area')} st{d('always_static_area')} "
          f"bg{d('always_bg_area')} xover{d('true_crossover')}")

rec = R[list(R)[0]]["_meta"]["hybrid_recommended"]
recf = R[list(R)[0]]["_meta"]["hybrid_recommended_labelfree"]
print(f"\n=== RECOMMENDED hybrid cell: {rec}  (label-free: {recf}) ===")

def table(cell):
    print(f"{'stream':14s} {'tag':4s} {'xover':>6s} {'flipwk':>6s} {'flip_err':>8s} "
          f"{'regret':>8s} {'gain_bg':>8s} {'gain_st':>8s}")
    for k in ["medic_narrow","medic_wide","eager_K1","eager_K2","eager_K3","eager_K5",
              "splice30","dann","cotta","tent","st","droidevolver","unialign"]:
        if k not in R or cell not in R[k]["controllers"]: continue
        c = R[k]["controllers"][cell]; m = R[k]["_meta"]
        tag = "XOVR" if k in TRUE_XOVER else ("NEG" if k in NEG else "-")
        print(f"{k:14s} {tag:4s} {str(m['true_crossover']):>6s} {str(c['flip_week']):>6s} "
              f"{str(c['flip_err']):>8s} {str(c['regret_vs_oracle']):>8s} "
              f"{str(c['gain_vs_always_bg']):>8s} {str(c['gain_vs_always_static']):>8s}")

print(f"\n--- RECOMMENDED {rec} ---"); table(rec)
print(f"\n--- label-free {recf} ---"); table(recf)

# droidevolver D cells present?
print("\n=== DROIDEVOLVER D cells (fix check) ===")
dcells = {c: R["droidevolver"]["controllers"][c] for c in R["droidevolver"]["controllers"] if c.startswith("D_")}
print("D cells:", list(dcells))
for c, v in dcells.items():
    print(f"  {c}: flip_week={v['flip_week']} regret={v['regret_vs_oracle']} gain_bg={v['gain_vs_always_bg']}")
print("droid_fix_note:", R["droidevolver"]["_meta"].get("droid_fix_note"))

# mirror ranking
print("\n=== MIRROR VALIDATION: signal ranking (mean Spearman across streams) ===")
agg = {}
for sk, sigs in M.items():
    for s, st in sigs.items():
        if st.get("spearman") is not None:
            agg.setdefault(s, []).append(st["spearman"])
rank = sorted(agg.items(), key=lambda kv: -np.mean(kv[1]))
for s, vals in rank:
    signs = []
    leads = []
    for sk, sigs in M.items():
        if s in sigs:
            if sigs[s].get("sign_agree") is not None: signs.append(sigs[s]["sign_agree"])
            if sigs[s].get("lead") is not None: leads.append(sigs[s]["lead"])
    print(f"  {s:18s} mean_rho={np.mean(vals):+.3f} mean|rho|={np.mean(np.abs(vals)):.3f} "
          f"n={len(vals)} mean_sign={np.mean(signs):.2f} mean_lead={np.mean(leads):+.2f}" if leads
          else f"  {s:18s} mean_rho={np.mean(vals):+.3f} mean|rho|={np.mean(np.abs(vals)):.3f} "
          f"n={len(vals)} mean_sign={np.mean(signs):.2f} lead=na")

# winner on crossover streams specifically (where a lead is meaningful)
print("\n=== MIRROR: per-XOVER-stream best-lead signal ===")
for sk in ["medic_narrow","medic_wide","eager_K1","eager_K2","eager_K3","eager_K5"]:
    if sk not in M: continue
    best = None
    for s, st in M[sk].items():
        if st.get("spearman") is None: continue
        key = (abs(st["spearman"]), st.get("sign_agree") or 0)
        if best is None or key > best[1]: best = (s, key, st)
    if best:
        s, _, st = best
        print(f"{sk:14s} best={s:16s} rho={st['spearman']:+.3f} sign={st['sign_agree']} "
              f"lead={st.get('lead')} sig_xover={st.get('signal_crossover')} true_xover={st.get('true_crossover')}")

print("\n=== JSON completeness ===")
print(f"results_matrix streams={len(R)} total_cells={sum(len(R[k]['controllers']) for k in R)}")
print(f"mirror streams={len(M)} total_signals={sum(len(M[k]) for k in M)}")
