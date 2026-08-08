"""Per-app DISAGREEMENT ARBITER (port of the global winner).

For each eligible app, at each week w decide CAUSALLY (using only signal weeks
<= w): MEDIC "wins" app a in week w if disagree_medic_winrate[a,w] > 0.5 + margin.

Commit-once flip rule: flip app a at the FIRST week where MEDIC has won for `h`
consecutive weeks; else never flip.

NaN handling: weeks where disagree_medic_winrate is NaN (insufficient
disagreement flows, disagree_count < 20 build guard) are SKIPPED -- they do not
count toward the streak and DO NOT reset it (HOLD, not reset). Rationale: a NaN
is "no information", not "MEDIC lost"; resetting on every low-volume week would
make the streak nearly impossible for sparse apps, biasing toward never-flip.
We also report the RESET variant for completeness.

count-weighted variant: additionally require disagree_count[a,w] >= count_min to
treat a week as a valid "MEDIC won" observation (otherwise the win doesn't
count -- treated like NaN / skipped under HOLD).

Sweep: h in {1,2,3,4}, margin in {0.0,0.05,0.10,0.15}, plus count_min variants.
Scored via perapp_shared.score_policy. Best = max macro_area, tie -> min regret.
"""
import importlib.util
import os

spec = importlib.util.spec_from_file_location(
    "perapp_shared",
    "/home/anatbr/students/noamshakedc/da4etc/scripts/scratch/flip_controller/perapp_shared.py")
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)

import numpy as np

D = ps.load_perapp()
WEEKS = list(D["weeks"])           # 17..52
ELIG = D["eligible"]
ELIG_IDX = np.where(ELIG)[0]
WINRATE = D["disagree_medic_winrate"]   # [180,36], NaN where <20 disagree flows
COUNT = D["disagree_count"]             # [180,36]


def build_policy(h, margin, count_min=0, nan_mode="hold"):
    """Causal commit-once flip policy under the disagreement arbiter.

    For each eligible app, sweep weeks left->right. A week is a "MEDIC won"
    observation iff winrate > 0.5+margin AND (count_min==0 or count>=count_min)
    AND winrate not NaN. Flip at the first week completing a run of `h`
    consecutive MEDIC-won weeks.

    nan_mode:
      'hold'  -> NaN / below-count weeks are skipped (streak preserved).
      'reset' -> NaN / below-count weeks reset the streak to 0.
    """
    thr = 0.5 + margin
    policy = {}
    for a in ELIG_IDX:
        a = int(a)
        streak = 0
        flip_w = None
        for wi, w in enumerate(WEEKS):
            wr = WINRATE[a, wi]
            valid = (not np.isnan(wr)) and (count_min == 0 or COUNT[a, wi] >= count_min)
            if not valid:
                if nan_mode == "reset":
                    streak = 0
                # hold: leave streak untouched
                continue
            if wr > thr:
                streak += 1
                if streak >= h:
                    flip_w = int(w)
                    break
            else:
                streak = 0
        policy[a] = flip_w
    return policy


def fmt(x, p=4):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "  nan "
    return f"{x:.{p}f}"


def main():
    hs = [1, 2, 3, 4]
    margins = [0.0, 0.05, 0.10, 0.15]
    # variants: (label, nan_mode, count_min)
    variants = [
        ("hold", "hold", 0),
        ("reset", "reset", 0),
        ("hold_cmin40", "hold", 40),
        ("hold_cmin80", "hold", 80),
    ]

    rows = []
    for vlabel, nan_mode, cmin in variants:
        for h in hs:
            for margin in margins:
                pol = build_policy(h, margin, count_min=cmin, nan_mode=nan_mode)
                r = ps.score_policy(pol, data=D)
                rows.append(dict(h=h, margin=margin, variant=vlabel, r=r, pol=pol))

    # baselines for reference
    print("baselines: always_static=0.7400 always_MEDIC=0.6898 "
          "best_global_flip=0.7651 perapp_oracle=0.8194\n")

    # markdown sweep table
    hdr = ("| h | margin | variant | macro_area | fq_macro | gain_vs_MEDIC | "
           "gain_vs_static | regret_vs_oracle | n_flipped | never_prec |")
    sep = "|---|--------|---------|-----------|----------|---------------|" \
          "----------------|------------------|-----------|------------|"
    print(hdr)
    print(sep)
    for row in rows:
        r = row["r"]
        print(f"| {row['h']} | {row['margin']:.2f} | {row['variant']} | "
              f"{fmt(r['macro_area'])} | {fmt(r['fq_macro'])} | "
              f"{fmt(r['gain_vs_always_MEDIC'],4)} | "
              f"{fmt(r['gain_vs_always_static'],4)} | "
              f"{fmt(r['regret_vs_perapp_oracle'],4)} | "
              f"{r['n_flipped']} | {fmt(r['never_flip_precision'],3)} |")

    # pick best: max macro_area, tie -> min regret
    def key(row):
        return (row["r"]["macro_area"], -row["r"]["regret_vs_perapp_oracle"])
    best = max(rows, key=key)
    br = best["r"]
    print("\nBEST config: "
          f"h={best['h']} margin={best['margin']:.2f} variant={best['variant']}")
    print("full score_policy keys:")
    for k in ["macro_area", "fq_macro", "gain_vs_always_static",
              "gain_vs_always_MEDIC", "regret_vs_perapp_oracle",
              "mean_flip_week_error", "never_flip_precision",
              "never_flip_recall", "n_flipped", "mean_flaps"]:
        v = br[k]
        print(f"  {k} = {v}")

    n_elig = len(ELIG_IDX)
    print(f"\nn_eligible={n_elig}  n_flipped={br['n_flipped']}  "
          f"n_never={n_elig - br['n_flipped']}")

    # verdict
    ma = br["macro_area"]
    print(f"\nVERDICT: best macro_area={ma:.4f} vs best_global_flip=0.7651 "
          f"delta={ma-0.7651:+.4f}")


if __name__ == "__main__":
    main()
