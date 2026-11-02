#!/usr/bin/env python
"""Compact report over results_matrix.json + mirror_validation.json.

For each stream: best controller by regret_vs_envelope (excluding oracle/baseline
references), its flip week vs true crossover; whether every controller correctly
STAYS static on negative-transfer streams and correctly FLIPS on good streams;
the eager_medic_K2 head-to-head; the mirror-validation winner.
"""
import json
from pathlib import Path

OUT = Path("/home/anatbr/students/noamshakedc/da4etc/results/critics_repro/flip")
R = json.load(open(OUT / "results_matrix.json"))
M = json.load(open(OUT / "mirror_validation.json"))

# controllers that are hindsight references / trivial baselines (not "real" controllers)
REF = {"always_static", "always_bg", "oracle_commit_flip"}
def is_ref(c):
    return c in REF or c.startswith("fixed_w")

NEG_TRANSFER = {"CoTTA", "TENT", "Self-training", "DroidEvolver", "UniAlign"}
SHOULD_FLIP  = {"MEDIC-narrow", "eager_medic_K2", "splice_cross30", "DANN"}

def label(mkey):
    return R[mkey]["_meta"]["bg_label"]

print("="*100)
print("PER-STREAM BEST CONTROLLER (by regret vs oracle envelope); flip vs true crossover")
print("="*100)
print(f"{'stream(mkey)':34s} {'label':14s} {'xover':5s} {'oc_flip':7s} "
      f"{'best_ctrl':22s} {'reg_env':>7s} {'flipwk':>6s} {'flip_err':>8s}")
for mkey, d in R.items():
    meta = d["_meta"]; ctrls = d["controllers"]
    cand = {c: v for c, v in ctrls.items() if not is_ref(c)}
    best = min(cand.items(), key=lambda kv: (kv[1]["regret_vs_envelope"]
                                             if kv[1]["regret_vs_envelope"] is not None else 9))
    bc, bv = best
    print(f"{mkey:34s} {label(mkey):14s} {str(meta['true_crossover']):5s} "
          f"{str(meta['oracle_commit_flip_week']):7s} {bc:22s} "
          f"{bv['regret_vs_envelope']:>7.3f} {str(bv['flip_week']):>6s} "
          f"{str(bv['flip_err_vs_crossover']):>8s}")

print()
print("="*100)
print("CORRECTNESS: STAY on negative-transfer (regret_vs_always_bg should be <0, i.e. we BEAT always-bg)")
print("            FLIP on good streams (positive value; flip landed)")
print("="*100)
# Evaluate a small panel of representative real controllers
PANEL = ["A_proxy_neg_bbse_h2", "A_proxy_conf_h2", "A_proxy_margin_h2",
         "C_changepoint_lam5.0", "B_ab_sprt_K25", "D_arb_conf_h2"]
for mkey, d in R.items():
    lab = label(mkey)
    ctrls = d["controllers"]
    ab = d["_references"]["always_bg"]["area"]
    st = d["_references"]["always_static"]["area"]
    tag = "NEG" if lab in NEG_TRANSFER else ("GOOD" if lab in SHOULD_FLIP else "-")
    row = [f"{mkey:34s} {lab:14s} [{tag:4s}] alwaysBG={ab:.3f} static={st:.3f}"]
    print(" ".join(row))
    for c in PANEL:
        if c not in ctrls:
            continue
        v = ctrls[c]
        fw = v["flip_week"]; rvb = v["regret_vs_always_bg"]; area = v["area"]
        stayed = v["stayed_static"]
        # correctness verdict
        if lab in NEG_TRANSFER:
            ok = "OK-stay" if stayed else f"FLIP@{fw}(bad)"
        elif lab in SHOULD_FLIP:
            ok = f"OK-flip@{fw}" if (fw is not None) else "MISS(stayed)"
        else:
            ok = f"flip@{fw}" if fw is not None else "stay"
        print(f"      {c:22s} area={area:.3f} reg_vs_bg={rvb:+.3f} -> {ok}")

print()
print("="*100)
print("EAGER_MEDIC_K2 HEAD-TO-HEAD (oracle-flip vs real controllers)")
print("="*100)
mk = next((k for k in R if label(k) == "eager_medic_K2"), None)
if mk:
    d = R[mk]; ctrls = d["controllers"]
    oc = ctrls["oracle_commit_flip"]
    xo = d["_meta"]["true_crossover"]
    print(f"true_crossover={xo}  oracle_commit_flip_week={d['_meta']['oracle_commit_flip_week']}")
    print(f"{'controller':24s} {'area':>6s} {'fq':>6s} {'flipwk':>6s} {'flip_err':>8s} {'reg_env':>7s}")
    print(f"{'oracle_commit_flip':24s} {oc['area']:>6.3f} {oc['fq_mean']:>6.3f} "
          f"{str(oc['flip_week']):>6s} {str(oc['flip_err_vs_crossover']):>8s} "
          f"{oc['regret_vs_envelope']:>7.3f}")
    for c in ["A_proxy_neg_bbse_h2", "A_proxy_conf_h2", "A_proxy_margin_h2",
              "A_proxy_neg_entropy_h2", "A_proxy_neg_energy_h2",
              "C_changepoint_lam5.0", "B_ab_sprt_K25", "B_ab_cusum_K25",
              "D_arb_conf_h2", "D_arb_margin_h2"]:
        if c in ctrls:
            v = ctrls[c]
            print(f"{c:24s} {v['area']:>6.3f} {v['fq_mean']:>6.3f} "
                  f"{str(v['flip_week']):>6s} {str(v['flip_err_vs_crossover']):>8s} "
                  f"{v['regret_vs_envelope']:>7.3f}")

print()
print("="*100)
print("MIRROR VALIDATION: best signal per stream (max |spearman|)")
print("="*100)
# aggregate ranking across streams
agg = {}
for mkey, sigs in M.items():
    best_sig, best_rho = None, -9
    for s, st in sigs.items():
        rho = st.get("spearman")
        if rho is None:
            continue
        if abs(rho) > abs(best_rho):
            best_rho, best_sig = rho, s
    if best_sig:
        st = sigs[best_sig]
        print(f"{mkey:34s} best={best_sig:14s} rho={best_rho:+.3f} "
              f"sign={st.get('sign_agree')} lead={st.get('lead')}")
    for s, st in sigs.items():
        if st.get("spearman") is None:
            continue
        agg.setdefault(s, []).append(st["spearman"])

print("\n-- signal ranking (mean Spearman across streams) --")
import numpy as np
rank = sorted(agg.items(), key=lambda kv: -np.mean(kv[1]))
for s, vals in rank:
    print(f"  {s:16s} mean_rho={np.mean(vals):+.3f}  n={len(vals)}  "
          f"mean|rho|={np.mean(np.abs(vals)):.3f}")
