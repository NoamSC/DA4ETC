#!/usr/bin/env python
"""Compare all hybrid (h,margin,variant) configs: safety violations on NEG,
promptness (flip-err) on XOVER, mean regret. Reads results_matrix.json only."""
import json
from pathlib import Path
import numpy as np

OUT = Path("/home/anatbr/students/noamshakedc/da4etc/results/critics_repro/flip")
R = json.load(open(OUT / "results_matrix.json"))
TRUE_XOVER = ["medic_narrow", "medic_wide", "eager_K1", "eager_K2", "eager_K3", "eager_K5"]
NEG = ["cotta", "tent", "st", "droidevolver", "unialign"]

def oc_flip(sk):  # the meaningful crossover (oracle commit flip week)
    return R[sk]["_meta"].get("oracle_commit_flip_week")

configs = []
for h in (1, 2, 3):
    for m in (0.25, 0.5, 1.0):
        for var in ("H_hybrid", "H_hybrid_budget"):
            cn = f"{var}_h{h}_m{m}"
            viol = sum(1 for sk in NEG if R[sk]["controllers"][cn]["flip_week"] is not None)
            regs = [R[sk]["controllers"][cn]["regret_vs_oracle"] for sk in TRUE_XOVER]
            regs = [x for x in regs if x is not None]
            # flip-err vs oracle-commit-flip on the 6 medic/eager crossover streams
            ferrs = []
            nflip = 0
            for sk in TRUE_XOVER:
                fw = R[sk]["controllers"][cn]["flip_week"]
                ocf = oc_flip(sk)
                if fw is not None:
                    nflip += 1
                    if ocf is not None:
                        ferrs.append(fw - ocf)
            neg_gain = np.mean([R[sk]["controllers"][cn]["gain_vs_always_bg"] or 0 for sk in NEG])
            configs.append((var, h, m, viol, np.mean(regs), nflip,
                            np.mean(ferrs) if ferrs else None, neg_gain))

print(f"{'variant':16s} {'h':>2s} {'marg':>4s} {'viol':>4s} {'meanReg':>8s} "
      f"{'nFlip/6':>7s} {'flipErrVsOC':>11s} {'negGain':>8s}")
for var, h, m, viol, mr, nflip, fe, ng in sorted(configs, key=lambda c: (c[3], c[4])):
    star = " *REC" if (var, h, m) == ("H_hybrid", 3, 1.0) else ""
    print(f"{var:16s} {h:>2d} {m:>4.2f} {viol:>4d} {mr:>8.4f} {nflip:>5d}/6 "
          f"{str(round(fe,1) if fe is not None else None):>11s} {ng:>8.3f}{star}")
