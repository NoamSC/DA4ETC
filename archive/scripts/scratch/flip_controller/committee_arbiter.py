"""Per-app COMMITTEE / HYBRID flip controller with never-flip discipline.

Label-free per-app arbiter deciding when to switch served predictions from the
frozen STATIC model to MEDIC. Combines three label-free heads into a robust,
commit-once vote tuned so apps that should stay static do (high never-flip
precision).

Signals (all [180,36], weeks 17..52), used ONLY through perapp_shared:
    disagree_medic_winrate  head-to-head: frac of disagreements MEDIC wins
    disagree_count          evidence volume (magnitude gate)
    conf_gap                MEDIC maxprob - STATIC maxprob (absolute)
    entropy_gap             STATIC ent - MEDIC ent (absolute; MEDIC more certain)

We NEVER read *_f1 / *_score (hindsight). Only score via ps.score_policy.

Heads (per week, per app):
    H1 = disagree_medic_winrate > 0.5 + margin
    H2 = conf_gap > 0
    H3 = entropy_gap > 0
Magnitude gate M = disagree_count >= count_floor (tiny-evidence weeks can't vote).

Rule variants:
    2of3  : (H1+H2+H3) >= 2  (with M required)
    AND   : H1 AND (H2 OR H3)   [head-to-head + >=1 absolute agrees] (with M)
    1of1  : bare single signal H1 only (baseline arbiter, no gate) -- control
Sustain: fire only when the (gated) rule is TRUE for h consecutive supported
weeks; commit-once at that week (monotone, no revert).
"""
import os, sys, json, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import importlib.util
spec = importlib.util.spec_from_file_location("perapp_shared", os.path.join(HERE, "perapp_shared.py"))
ps = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps)


def _week_votes(D, a, margin, count_floor, rule):
    """Return per-week boolean 'rule fires' array (gated), plus supported mask."""
    weeks = D["weeks"]; n = len(weeks)
    wr = D["disagree_medic_winrate"][a]
    dc = D["disagree_count"][a]
    cg = D["conf_gap"][a]
    eg = D["entropy_gap"][a]
    sup = D["support"][a]
    fires = np.zeros(n, dtype=bool)
    supported = sup >= 1
    for wi in range(n):
        # magnitude gate: need enough disagreement evidence this week
        if dc[wi] < count_floor:
            continue
        h1 = (not np.isnan(wr[wi])) and (wr[wi] > 0.5 + margin)
        h2 = (not np.isnan(cg[wi])) and (cg[wi] > 0.0)
        h3 = (not np.isnan(eg[wi])) and (eg[wi] > 0.0)
        if rule == "2of3":
            fires[wi] = (int(h1) + int(h2) + int(h3)) >= 2
        elif rule == "AND":
            fires[wi] = h1 and (h2 or h3)
        elif rule == "1of1":
            fires[wi] = h1
        else:
            raise ValueError(rule)
    return fires, supported


def build_policy(D, rule, h, margin, count_floor):
    """Commit-once flip week per eligible app (or None)."""
    weeks = D["weeks"]; n = len(weeks)
    elig_idx = np.where(D["eligible"])[0]
    pol = {}
    for a in elig_idx:
        fires, _ = _week_votes(D, a, margin, count_floor, rule)
        run = 0; flip = None
        for wi in range(n):
            if fires[wi]:
                run += 1
                if run >= h:
                    flip = int(weeks[wi])
                    break
            else:
                run = 0
        pol[int(a)] = flip
    return pol


def confusion_vs_oracle_never(D, pol):
    """Of the raw-oracle never-flip apps, how many does the policy wrongly flip,
    and the macro-F1 cost of exactly those wrong flips (isolated)."""
    o_raw, _ = ps._get_oracles(D)
    elig_idx = np.where(D["eligible"])[0]
    oracle_never = [int(a) for a in elig_idx if o_raw.get(int(a), None) is None]
    wrong = [a for a in oracle_never if pol.get(a, None) is not None]
    # isolated cost: revert ONLY the wrongly-flipped never-apps to None, measure delta
    pol_fixed = dict(pol)
    for a in wrong:
        pol_fixed[a] = None
    r_pol = ps.score_policy(pol, data=D)
    r_fix = ps.score_policy(pol_fixed, data=D)
    cost = r_fix["macro_area"] - r_pol["macro_area"]   # >=0: F1 recovered by not flipping them
    return len(oracle_never), len(wrong), cost


def row(D, rule, h, margin, count_floor):
    pol = build_policy(D, rule, h, margin, count_floor)
    r = ps.score_policy(pol, data=D)
    return pol, dict(rule=rule, h=h, margin=margin, count_floor=count_floor, **r)


def main():
    D = ps.load_perapp()

    rules = ["2of3", "AND", "1of1"]
    hs = [2, 3, 4]
    margins = [0.0, 0.05, 0.10]
    floors = [0, 20, 40, 80]

    rows = []
    pols = {}
    for rule, h, margin, floor in itertools.product(rules, hs, margins, floors):
        pol, res = row(D, rule, h, margin, floor)
        key = (rule, h, margin, floor)
        rows.append(res); pols[key] = pol

    # print sweep table
    cols = ["rule","h","margin","count_floor","macro_area","fq_macro",
            "gain_vs_always_MEDIC","gain_vs_always_static","regret_vs_perapp_oracle",
            "n_flipped","never_flip_precision","never_flip_recall"]
    hdr = ["rule","h","marg","floor","macroA","fq","g_MED","g_STA","reg","nflip","nf_prec","nf_rec"]
    print("=== SWEEP (sorted by macro_area) ===")
    print("  ".join(f"{c:>7}" for c in hdr))
    for r in sorted(rows, key=lambda x: -x["macro_area"]):
        vals = [r["rule"], r["h"], f"{r['margin']:.2f}", int(r["count_floor"]),
                f"{r['macro_area']:.4f}", f"{r['fq_macro']:.4f}",
                f"{r['gain_vs_always_MEDIC']:+.4f}", f"{r['gain_vs_always_static']:+.4f}",
                f"{r['regret_vs_perapp_oracle']:.4f}", int(r["n_flipped"]),
                f"{r['never_flip_precision']:.3f}", f"{r['never_flip_recall']:.3f}"]
        print("  ".join(f"{str(v):>7}" for v in vals))

    # BEST macro_area
    best = max(rows, key=lambda x: x["macro_area"])
    bkey = (best["rule"], best["h"], best["margin"], best["count_floor"])
    print("\n=== BEST macro_area config ===")
    print(json.dumps({k:(round(v,5) if isinstance(v,float) else v) for k,v in best.items()}, indent=1))
    nf_tot, nf_wrong, nf_cost = confusion_vs_oracle_never(D, pols[bkey])
    print(f"never-flip confusion: oracle_never={nf_tot} wrongly_flipped={nf_wrong} "
          f"isolated_macroF1_cost={nf_cost:+.4f}")

    # Pareto front on (never_flip_precision, macro_area): best precision at high headroom
    # define headroom = macro_area; find configs that are Pareto-optimal
    pts = [(r, r["never_flip_precision"], r["macro_area"]) for r in rows
           if not np.isnan(r["never_flip_precision"])]
    pareto = []
    for r, p, m in pts:
        dominated = any((p2 >= p and m2 >= m and (p2 > p or m2 > m)) for _, p2, m2 in pts)
        if not dominated:
            pareto.append(r)
    pareto = sorted(pareto, key=lambda x: -x["never_flip_precision"])
    print("\n=== PARETO front (never_flip_precision vs macro_area) ===")
    print("  ".join(f"{c:>7}" for c in hdr))
    for r in pareto:
        vals = [r["rule"], r["h"], f"{r['margin']:.2f}", int(r["count_floor"]),
                f"{r['macro_area']:.4f}", f"{r['fq_macro']:.4f}",
                f"{r['gain_vs_always_MEDIC']:+.4f}", f"{r['gain_vs_always_static']:+.4f}",
                f"{r['regret_vs_perapp_oracle']:.4f}", int(r["n_flipped"]),
                f"{r['never_flip_precision']:.3f}", f"{r['never_flip_recall']:.3f}"]
        print("  ".join(f"{str(v):>7}" for v in vals))

    # best-precision config that still beats global flip (0.7651)
    beats = [r for r in rows if r["macro_area"] > 0.7651 and not np.isnan(r["never_flip_precision"])]
    if beats:
        bp = max(beats, key=lambda x: x["never_flip_precision"])
    else:
        bp = max((r for r in rows if not np.isnan(r["never_flip_precision"])),
                 key=lambda x: (x["never_flip_precision"], x["macro_area"]))
    bpkey = (bp["rule"], bp["h"], bp["margin"], bp["count_floor"])
    print("\n=== BEST-PRECISION Pareto config (that beats global 0.7651 if possible) ===")
    print(json.dumps({k:(round(v,5) if isinstance(v,float) else v) for k,v in bp.items()}, indent=1))
    nf_tot2, nf_wrong2, nf_cost2 = confusion_vs_oracle_never(D, pols[bpkey])
    print(f"never-flip confusion: oracle_never={nf_tot2} wrongly_flipped={nf_wrong2} "
          f"isolated_macroF1_cost={nf_cost2:+.4f}")

    # bare single-signal control (best over its own sub-sweep) for the verdict
    bare = max((r for r in rows if r["rule"] == "1of1"), key=lambda x: x["macro_area"])
    print("\n=== BARE single-signal (1of1) best ===")
    print(json.dumps({k:(round(v,5) if isinstance(v,float) else v) for k,v in bare.items()}, indent=1))
    bkeyb = (bare["rule"], bare["h"], bare["margin"], bare["count_floor"])
    t,w,c = confusion_vs_oracle_never(D, pols[bkeyb])
    print(f"never-flip confusion: oracle_never={t} wrongly_flipped={w} isolated_macroF1_cost={c:+.4f}")

    print("\n=== BASELINES ===")
    print("always_static 0.7400 | always_MEDIC 0.6898 | global_flip(w36) 0.7651 | oracle 0.8194")


if __name__ == "__main__":
    main()
