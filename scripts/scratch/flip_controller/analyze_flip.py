#!/usr/bin/env python
"""Three-policy flip analysis over a background stream vs static.

Policies (per-week F1):
  always-static : static curve
  always-eager  : background (eager MEDIC / splice) curve
  oracle-flip   : pick, at a single flip week f, static for w<f and background
                  for w>=f; oracle chooses the f maximizing total area.

Reports: early-deficit-window (# leading consecutive weeks static>=bg),
crossover week (first week bg durably >= static), area (sum of per-week F1),
FQ (final-quarter mean F1, weeks 41-52), regrets vs always-static/always-eager.
"""
import os, sys, json
import numpy as np
from sklearn.metrics import f1_score

REPO = "/home/anatbr/students/noamshakedc/da4etc"
STATIC = os.path.join(REPO, "results/inference_auditfix/week_16_vanilla_bs64")
WEEKS = list(range(17, 53))
FQ_WEEKS = list(range(41, 53))
NCLASS = 180


def mf1(t, p):
    return f1_score(t, p, labels=np.arange(NCLASS), average="macro", zero_division=0)


def static_curve():
    c = {}
    for w in WEEKS:
        z = np.load(os.path.join(STATIC, f"WEEK-2022-{w:02d}.npz"))
        idx = z["embedding_indices"]
        c[w] = mf1(z["true_labels"][idx], z["pred_labels"][idx])
    return np.array([c[w] for w in WEEKS])


def bg_curve(d):
    c = []
    for w in WEEKS:
        z = np.load(os.path.join(d, f"WEEK-2022-{w:02d}.npz"))
        # our saved streams use identity embedding_indices
        idx = z["embedding_indices"]
        c.append(mf1(z["true_labels"][idx], z["pred_labels"][idx]))
    return np.array(c)


def early_deficit_window(S, B):
    """# of leading consecutive weeks where static strictly beats bg."""
    n = 0
    for s, b in zip(S, B):
        if s > b:
            n += 1
        else:
            break
    return n


def crossover_week(S, B, min_run=3):
    """First week index (absolute) where bg >= static and STAYS >= for the
    remainder OR for at least min_run weeks. Returns absolute week or None."""
    n = len(S)
    for i in range(n):
        if B[i] >= S[i]:
            # durable: bg>=static for all remaining, or a long run
            rest = B[i:] >= S[i:]
            if rest.all() or rest.sum() >= max(min_run, int(0.6 * len(rest))):
                return WEEKS[i]
    return None


def oracle_flip(S, B):
    """Choose flip index f maximizing area: static for w<f, bg for w>=f."""
    n = len(S)
    best_f, best_area, best_curve = 0, -1, None
    for f in range(n + 1):
        cur = np.concatenate([S[:f], B[f:]])
        a = cur.sum()
        if a > best_area:
            best_area, best_f, best_curve = a, f, cur
    flip_week = WEEKS[best_f] if best_f < n else None  # None = never flip (stay static)
    return best_f, flip_week, best_curve


def fq_mean(curve):
    fq_idx = [WEEKS.index(w) for w in FQ_WEEKS]
    return float(np.mean(curve[fq_idx]))


def analyze(name, d, S):
    B = bg_curve(d)
    edw = early_deficit_window(S, B)
    cw = crossover_week(S, B)
    f_idx, flip_week, oc = oracle_flip(S, B)
    area_s, area_b, area_o = float(S.sum()), float(B.sum()), float(oc.sum())
    res = {
        "stream": name, "dir": d,
        "early_deficit_window_weeks": int(edw),
        "crossover_week": cw,
        "area_static": round(area_s, 4),
        "area_eager": round(area_b, 4),
        "area_oracle": round(area_o, 4),
        "fq_static": round(fq_mean(S), 4),
        "fq_eager": round(fq_mean(B), 4),
        "fq_oracle": round(fq_mean(oc), 4),
        "oracle_flip_week": flip_week,
        "regret_vs_static": round(area_o - area_s, 4),
        "regret_vs_eager": round(area_o - area_b, 4),
        "static_curve": [round(x, 4) for x in S.tolist()],
        "eager_curve": [round(x, 4) for x in B.tolist()],
    }
    return res


def main():
    S = static_curve()
    streams = []
    root = os.path.join(REPO, "results/critics_repro/flip/streams")
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        if not os.path.exists(os.path.join(d, "WEEK-2022-52.npz")):
            continue
        streams.append(analyze(name, d, S))

    out = os.path.join(REPO, "results/critics_repro/flip/flip_analysis.json")
    with open(out, "w") as f:
        json.dump({"weeks": WEEKS, "fq_weeks": FQ_WEEKS, "streams": streams}, f, indent=2)

    # compact print
    print(f"{'stream':28s} EDW xover  aS     aE     aO    reg_S  reg_E  fqS   fqE   fqO   oflip")
    for r in streams:
        print(f"{r['stream']:28s} {r['early_deficit_window_weeks']:3d} "
              f"{str(r['crossover_week']):5s} {r['area_static']:.2f} {r['area_eager']:.2f} "
              f"{r['area_oracle']:.2f} {r['regret_vs_static']:+.3f} {r['regret_vs_eager']:+.3f} "
              f"{r['fq_static']:.3f} {r['fq_eager']:.3f} {r['fq_oracle']:.3f} "
              f"{str(r['oracle_flip_week'])}")
    print("WROTE", out)


if __name__ == "__main__":
    main()
