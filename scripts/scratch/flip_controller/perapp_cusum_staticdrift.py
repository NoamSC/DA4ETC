"""Per-app STATIC-DEGRADATION change-point / CUSUM flip controller.

Thesis: drift is discrete per-class. So instead of asking "is MEDIC winning"
per week, detect when STATIC's OWN behavior breaks for app a (a regime change)
and commit-flip THEN.

Label-free static-drift signals per app from D (softmax/preds only):
  (i)  rising STATIC/MEDIC disagreement  -> signal = disagree fraction proxy.
       disagree_count[a,w] / support-scale, or (1 - disagree_medic_winrate)
       trend. A burst of disagreement on app a = regime change.
  (ii) entropy_gap / conf_gap trend: these encode STATIC's degradation relative
       to MEDIC (static_ent - medic_ent). Rising = static getting worse.
  (iii) gate: change-point fires AND disagree_medic_winrate[a,w] >= 0.5 - slack
       (don't flip into a still-worse MEDIC).

Causal CUSUM: S_t = max(0, S_{t-1} + (x_t - ref - drift_slack)); fire when S_t>H.
Commit-once (first fire). Skip NaN weeks. Score with ps.score_policy.
"""
import os, sys, json
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("perapp_shared",
    os.path.join(HERE, "perapp_shared.py"))
ps = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps)

D = ps.load_perapp()
weeks = D["weeks"]
elig = D["eligible"]
elig_idx = np.where(elig)[0]
N_W = len(weeks)

# baselines (fixed, given)
B_STATIC = 0.7400
B_MEDIC = 0.6898
B_GLOBAL = 0.7651
B_ORACLE = 0.8194


def cusum_flip_week(x, ref, drift_slack, H, gate=None, gate_thresh=None):
    """Causal CUSUM over series x (per week). Commit-once.
    x: 1d array over weeks (may contain NaN -> skipped).
    Fire at first week wi where running S exceeds H. If gate provided
    (array same len), additionally require gate[wi] >= gate_thresh at fire week.
    Returns flip_week (int) or None.
    """
    S = 0.0
    for wi in range(N_W):
        xt = x[wi]
        if np.isnan(xt):
            continue
        S = max(0.0, S + (xt - ref - drift_slack))
        if S > H:
            if gate is not None:
                g = gate[wi]
                if np.isnan(g) or g < gate_thresh:
                    # don't flip into a worse MEDIC; keep accumulating
                    continue
            return int(weeks[wi])
    return None


def build_signal(variant):
    """Return per-app [180,N_W] signal array to run CUSUM on (higher=more static-drift)."""
    sup = D["support"]
    if variant == "disagree_frac":
        # disagreement volume normalized by app support scale (label-free-ish;
        # support here is true-count used only as a denominator scale, per spec
        # allowance; the numerator disagree_count is prediction-derived).
        dc = D["disagree_count"]
        denom = np.clip(sup, 1.0, None)
        sig = dc / denom            # rising disagreement fraction
        return sig
    if variant == "inv_winrate":
        # (1 - disagree_medic_winrate): high when STATIC still wins disagreements
        # -> that is NOT static-drift. We want rising disagreement REGARDLESS.
        # Use disagree_count share instead; but expose winrate-based: static
        # losing ground => winrate rising. So static-drift proxy = winrate.
        return D["disagree_medic_winrate"]
    if variant == "entropy_gap":
        # static_ent - medic_ent : rising => static more uncertain than medic
        return D["entropy_gap"]
    if variant == "conf_gap":
        # medic_max - static_max : rising => static less confident than medic
        return D["conf_gap"]
    raise ValueError(variant)


def run_variant(variant, ref, drift_slack, H, use_gate, gate_slack):
    sig = build_signal(variant)
    gate_arr = D["disagree_medic_winrate"] if use_gate else None
    gate_thresh = (0.5 - gate_slack) if use_gate else None
    policy = {}
    for a in elig_idx:
        fw = cusum_flip_week(sig[a], ref, drift_slack, H,
                             gate=(gate_arr[a] if use_gate else None),
                             gate_thresh=gate_thresh)
        policy[int(a)] = fw
    r = ps.score_policy(policy, data=D)
    r["n_flipped"] = sum(1 for a in elig_idx if policy[int(a)] is not None)
    return r, policy


# reference levels: per-signal typical baseline (use median over early weeks
# across eligible apps as the "in-control" reference).
def early_ref(variant):
    sig = build_signal(variant)
    early = sig[np.ix_(elig_idx, np.arange(min(6, N_W)))]
    return float(np.nanmedian(early))


def main():
    results = []
    # sweep grids per variant
    grids = {
        "disagree_frac": dict(
            refs=[None], slacks=[0.0, 0.02, 0.05, 0.1],
            Hs=[0.05, 0.1, 0.2, 0.4, 0.8]),
        "inv_winrate": dict(
            refs=[0.4, 0.5], slacks=[0.0, 0.05, 0.1],
            Hs=[0.2, 0.5, 1.0, 2.0]),
        "entropy_gap": dict(
            refs=[None, 0.0], slacks=[0.0, 0.05, 0.1, 0.2],
            Hs=[0.2, 0.5, 1.0, 2.0]),
        "conf_gap": dict(
            refs=[None, 0.0], slacks=[0.0, 0.02, 0.05, 0.1],
            Hs=[0.1, 0.3, 0.6, 1.2]),
    }
    gate_opts = [(False, None), (True, 0.0), (True, 0.1), (True, 0.2)]

    best = None
    for variant, g in grids.items():
        auto_ref = early_ref(variant)
        for ref in g["refs"]:
            ref_v = auto_ref if ref is None else ref
            for slack in g["slacks"]:
                for H in g["Hs"]:
                    for use_gate, gate_slack in gate_opts:
                        r, pol = run_variant(variant, ref_v, slack, H,
                                             use_gate, gate_slack)
                        row = dict(
                            variant=variant, ref=round(ref_v, 4),
                            drift_slack=slack, H=H,
                            gate=use_gate, gate_slack=gate_slack,
                            macro_area=r["macro_area"], fq_macro=r["fq_macro"],
                            gain_vs_MEDIC=r["gain_vs_always_MEDIC"],
                            gain_vs_static=r["gain_vs_always_static"],
                            regret=r["regret_vs_perapp_oracle"],
                            n_flipped=r["n_flipped"],
                            nf_prec=r["never_flip_precision"],
                            nf_rec=r["never_flip_recall"])
                        results.append(row)
                        key = (r["macro_area"], -r["regret_vs_perapp_oracle"])
                        if best is None or key > (best[0]["macro_area"],
                                                  -best[0]["regret"]):
                            best = (row, r, pol)

    # sort + print top table
    results.sort(key=lambda x: (-x["macro_area"], x["regret"]))
    hdr = ("variant", "ref", "slack", "H", "gate", "gslk", "macro", "fq",
           "gMED", "gSTA", "regret", "nflip", "nfP")
    print("=" * 118)
    print(f"{'variant':14s}{'ref':>7s}{'slack':>7s}{'H':>6s}{'gate':>6s}"
          f"{'gslk':>6s}{'macro':>8s}{'fq':>8s}{'gMED':>8s}{'gSTA':>8s}"
          f"{'regret':>8s}{'nflip':>6s}{'nfP':>7s}")
    print("-" * 118)
    for row in results[:30]:
        print(f"{row['variant']:14s}{row['ref']:>7.3f}{row['drift_slack']:>7.2f}"
              f"{row['H']:>6.2f}{str(row['gate']):>6s}"
              f"{('' if row['gate_slack'] is None else row['gate_slack']):>6}"
              f"{row['macro_area']:>8.4f}{row['fq_macro']:>8.4f}"
              f"{row['gain_vs_MEDIC']:>8.4f}{row['gain_vs_static']:>8.4f}"
              f"{row['regret']:>8.4f}{row['n_flipped']:>6d}"
              f"{(row['nf_prec'] if not np.isnan(row['nf_prec']) else -1):>7.3f}")

    print("=" * 118)
    br, bfull, bpol = best
    print("BEST CONFIG:")
    print(json.dumps({k: (float(v) if isinstance(v, (np.floating,)) else v)
                      for k, v in br.items()}, indent=2, default=str))
    print("BEST full score_policy:")
    print(json.dumps({k: (None if (isinstance(v, float) and np.isnan(v))
                          else (float(v) if isinstance(v, (np.floating, float))
                                else v))
                      for k, v in bfull.items()}, indent=2, default=str))

    print("-" * 118)
    print(f"baselines: static={B_STATIC} MEDIC={B_MEDIC} "
          f"global_flip={B_GLOBAL} oracle={B_ORACLE}")
    print(f"BEST macro_area={br['macro_area']:.4f}  "
          f"beats_global={'YES' if br['macro_area']>B_GLOBAL else 'NO'}")

    # gate vs no-gate never-flip precision comparison (best per bucket)
    def best_where(pred):
        cand = [r for r in results if pred(r) and not np.isnan(r["nf_prec"])]
        cand.sort(key=lambda x: -x["macro_area"])
        return cand[0] if cand else None
    ng = best_where(lambda r: not r["gate"])
    wg = best_where(lambda r: r["gate"])
    print("-" * 118)
    if ng and wg:
        print(f"best NO-gate : macro={ng['macro_area']:.4f} nfP={ng['nf_prec']:.3f} "
              f"nflip={ng['n_flipped']} ({ng['variant']})")
        print(f"best GATED   : macro={wg['macro_area']:.4f} nfP={wg['nf_prec']:.3f} "
              f"nflip={wg['n_flipped']} ({wg['variant']})")


if __name__ == "__main__":
    main()
