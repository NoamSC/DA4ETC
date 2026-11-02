"""Per-app CONFIDENCE / ENTROPY PROXY flip controller (absolute-signal).

Causally (weeks <= w only), flip app a to MEDIC when MEDIC looks more
trustworthy than static on that app by a confidence/entropy criterion,
sustained h weeks, commit-once (monotone).

Signal variants:
  (i)   conf_gap[a,w]        > margin   (MEDIC mean max-softmax > static's)
  (ii)  entropy_gap[a,w]     > margin   (static more uncertain than MEDIC)
  (iii) medic_negentropy z-score vs own early-baseline > k  (CAUSAL z)
  (iv)  (i) OR (ii)

Sweep h in {1,2,3}; margin {0,0.02,0.05,0.1}; k {0.5,1.0,1.5}.
NaN weeks are SKIPPED (do not count toward or reset the sustained streak;
"hold" semantics). Commit-once at the first week whose trailing h *valid*
(non-NaN) observations all satisfy the criterion.
"""
import os
import importlib.util
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "perapp_shared", os.path.join(_HERE, "perapp_shared.py"))
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)

D = ps.load_perapp()
WEEKS = D["weeks"]
N_WEEKS = len(WEEKS)
ELIG_IDX = np.where(D["eligible"])[0]

ALWAYS_STATIC = 0.7400
ALWAYS_MEDIC = 0.6898
GLOBAL_FLIP = 0.7651
ORACLE = 0.8194


def _first_sustained_flip(sig_bool_valid, valid_mask, h):
    """First week index whose trailing h VALID observations all satisfy the
    criterion. NaN (invalid) weeks are skipped (hold), not counted/reset.
    Returns flip week (int) or None. Commit-once: flips at the week where the
    h-th consecutive valid True occurs (the current week qualifies)."""
    streak = 0
    for wi in range(N_WEEKS):
        if not valid_mask[wi]:
            continue  # skip NaN week (hold streak)
        if sig_bool_valid[wi]:
            streak += 1
            if streak >= h:
                return int(WEEKS[wi])
        else:
            streak = 0
    return None


def policy_threshold(sig, margin, h):
    """Variants (i),(ii): sig[a,w] > margin, sustained h valid weeks."""
    pol = {}
    for a in ELIG_IDX:
        s = sig[a]
        valid = ~np.isnan(s)
        crit = np.zeros(N_WEEKS, bool)
        crit[valid] = s[valid] > margin
        pol[int(a)] = _first_sustained_flip(crit, valid, h)
    return pol


def policy_combo(conf, ent, margin, h):
    """Variant (iv): (conf>margin) OR (ent>margin), sustained h valid weeks.
    Valid = at least one of the two signals present that week."""
    pol = {}
    for a in ELIG_IDX:
        c, e = conf[a], ent[a]
        vc, ve = ~np.isnan(c), ~np.isnan(e)
        valid = vc | ve
        crit = np.zeros(N_WEEKS, bool)
        for wi in range(N_WEEKS):
            if not valid[wi]:
                continue
            ok = (vc[wi] and c[wi] > margin) or (ve[wi] and e[wi] > margin)
            crit[wi] = ok
        pol[int(a)] = _first_sustained_flip(crit, valid, h)
    return pol


def policy_causal_z(negent, k, h, baseline_n=4):
    """Variant (iii): flip when medic_negentropy rises above its own early
    baseline by k sigma. CAUSAL: at candidate week w, baseline = mean/std over
    the FIRST up-to-`baseline_n` VALID weeks that occur at index <= current
    position AND before the trailing-h window (i.e. strictly earlier valid
    obs). We compute a per-week causal z using only valid obs up to and
    including w, with baseline = first up-to-baseline_n valid obs."""
    pol = {}
    for a in ELIG_IDX:
        s = negent[a]
        valid = ~np.isnan(s)
        vidx = np.where(valid)[0]
        if len(vidx) < baseline_n + 1:
            pol[int(a)] = None
            continue
        # baseline stats from first baseline_n valid weeks (fixed, causal:
        # these are the earliest observations, available before any later flip)
        base_idx = vidx[:baseline_n]
        mu = np.mean(s[base_idx])
        sd = np.std(s[base_idx])
        if sd < 1e-9:
            sd = 1e-9
        crit = np.zeros(N_WEEKS, bool)
        for wi in vidx:
            if wi <= base_idx[-1]:
                continue  # inside/at baseline window -> not yet actionable
            z = (s[wi] - mu) / sd
            crit[wi] = z > k
        pol[int(a)] = _first_sustained_flip(crit, valid, h)
    return pol


def run_sweep():
    conf = D["conf_gap"]
    ent = D["entropy_gap"]
    negent = D["medic_negentropy"]

    rows = []  # (variant, h, param, result, policy)

    HS = [1, 2, 3]
    MARGINS = [0.0, 0.02, 0.05, 0.1]
    KS = [0.5, 1.0, 1.5]

    for h in HS:
        for m in MARGINS:
            pol = policy_threshold(conf, m, h)
            r = ps.score_policy(pol, data=D)
            rows.append(("i_conf", h, m, r, pol))

            pol = policy_threshold(ent, m, h)
            r = ps.score_policy(pol, data=D)
            rows.append(("ii_ent", h, m, r, pol))

            pol = policy_combo(conf, ent, m, h)
            r = ps.score_policy(pol, data=D)
            rows.append(("iv_combo", h, m, r, pol))

        for k in KS:
            pol = policy_causal_z(negent, k, h)
            r = ps.score_policy(pol, data=D)
            rows.append(("iii_zneg", h, k, r, pol))

    return rows


def _fmt(rows):
    print(f"{'variant':<10}{'h':>2}{'param':>7}  "
          f"{'macro':>7}{'fq':>7}{'gMEDIC':>8}{'gStatic':>8}"
          f"{'regret':>8}{'nflip':>6}{'nfP':>6}")
    for var, h, p, r, _ in rows:
        print(f"{var:<10}{h:>2}{p:>7.2f}  "
              f"{r['macro_area']:>7.4f}{r['fq_macro']:>7.4f}"
              f"{r['gain_vs_always_MEDIC']:>8.4f}{r['gain_vs_always_static']:>8.4f}"
              f"{r['regret_vs_perapp_oracle']:>8.4f}{r['n_flipped']:>6d}"
              f"{r['never_flip_precision']:>6.3f}")


if __name__ == "__main__":
    rows = run_sweep()
    _fmt(rows)

    # pick best by macro_area then lowest regret
    def keyf(row):
        r = row[3]
        return (r["macro_area"], -r["regret_vs_perapp_oracle"])
    best = max(rows, key=keyf)
    var, h, p, r, pol = best
    print("\n=== BEST ===")
    print(f"variant={var} h={h} param={p}")
    for kk, vv in r.items():
        print(f"  {kk}: {vv}")
    print(f"\nbeats best-global-flip ({GLOBAL_FLIP})? "
          f"{r['macro_area'] > GLOBAL_FLIP}  "
          f"(macro_area={r['macro_area']:.4f})")

    # diagnostic: conf_gap mean (cold-start under-confidence)
    cg = D["conf_gap"]
    print(f"\nconf_gap global mean (valid): {np.nanmean(cg):.4f}")
    eg = D["entropy_gap"]
    print(f"entropy_gap global mean (valid): {np.nanmean(eg):.4f}")
