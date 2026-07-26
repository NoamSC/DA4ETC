"""E10: seed variance for the WF (Tor TemporalDrift) headline numbers.

Provenance of the numbers under test (results/critics/wf_osr_maintenance_ce.json,
produced by scripts/analysis/wf_osr_maintenance.py --run wf_day0_vanilla
--backbone ce, analysis SEEDS=[1,2]):
  0.668 = ours_bbse (MEDIC)   day-270 repaired present-class macro-F1
  0.641 = osr_entropy         day-270 repaired (the open-set comparator)
  0.526 = deployed (frozen)   day-270

Two seed axes, per the E10 spec:
  * analysis seed (bank sampling + shot selection in the repair loop) — run
    seeds 1..5 on each inference run (existing protocol used [1,2]).
  * training seed of the day-0 source model — the frozen baseline is
    deterministic given the model, so its only seed axis is the training seed.
    Runs: wf_day0_vanilla (seed 42, canonical) + wf_day0_vanilla_seed{43..46}.

Protocol is byte-identical to wf_osr_maintenance.py (helpers imported from it
and wf_ours_repair): same tau rules (valid-null mean+2*std for BBSE residual,
2*std for OSR region residual), same repair mechanics, same present-class
macro-F1 eval mask.

Output: results/critics/e10_wf_seeds.json
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import json
import numpy as np

import wf_ours_repair as W
import wf_osr_maintenance as O

FWD = W.FWD
DAYS = W.DAYS
NUM_CLASSES = W.NUM_CLASSES
ANALYSIS_SEEDS = [1, 2, 3, 4, 5]
TAU_Z = 2.0     # matches the shipped wf_osr_maintenance run (default)


def run_one(run):
    """Per-analysis-seed curves for deployed / ours_bbse / osr_entropy on one
    inference run dir. Returns {arm: {seed: {split: {...}}}}."""
    # wf_osr_maintenance's score cache is keyed by id(emb); across multiple
    # runs in one process a freed array's id can be reused -> stale hit. Clear.
    O._SCORE_CACHE.clear()
    zc = {s: W.load(run, s) for s in ['train', 'valid'] + FWD}

    # BBSE (MEDIC) reference + tau — identical to wf_osr_maintenance.py
    ref = W.build_reference(*zc['train'][:3])
    r_valid = W.r_corr_scores(zc['valid'][1], zc['valid'][2], *ref)
    fin = r_valid[np.isfinite(r_valid)]
    tau_bbse = float(fin.mean() + TAU_Z * fin.std())

    def flag_bbse(s, true, pred, soft, emb):
        r = W.r_corr_scores(pred, soft, *ref)
        return [c for c in range(NUM_CLASSES) if np.isfinite(r[c]) and r[c] > tau_bbse]

    # OSR-entropy reference + tau — identical to wf_osr_maintenance.py
    tr_true, _, _, tr_emb = zc['train']
    feat_ref = O._class_centroids(tr_emb, tr_true)
    v_true, v_pred, v_soft, v_emb = zc['valid']
    sc_v = O.per_flow_scores('entropy', v_soft, v_emb, feat_ref)
    base = O.region_baseline(v_pred, sc_v)
    finite = base[np.isfinite(base)]
    tau_ent = float(TAU_Z * finite.std())

    def flag_entropy(s, true, pred, soft, emb):
        sc = O.per_flow_scores('entropy', soft, emb, feat_ref)
        return O.osr_flag(pred, sc, base, tau_ent)

    out = {'tau_bbse': tau_bbse, 'tau_entropy': tau_ent, 'arms': {}}
    for arm, fn in [('ours_bbse', flag_bbse), ('osr_entropy', flag_entropy)]:
        per_seed = {}
        for sd in ANALYSIS_SEEDS:
            per_seed[sd] = O.repair_curve(zc, fn, sd)
            d270 = per_seed[sd]['day270']
            print(f"  [{run}] {arm} seed={sd} day270 repaired={d270['repaired']:.4f} "
                  f"deployed={d270['deployed']:.4f} budget={d270['budget']}", flush=True)
        out['arms'][arm] = per_seed
    return out


def ms(vals):
    v = np.asarray(vals, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--canonical', default='wf_day0_vanilla')
    ap.add_argument('--seed_runs', default='43,44,45,46',
                    help='training seeds with runs wf_day0_vanilla_seed<S>')
    ap.add_argument('--out', default='results/critics/e10_wf_seeds.json')
    args = ap.parse_args()

    train_seeds = [42] + [int(s) for s in args.seed_runs.split(',') if s.strip()]
    runs = {42: args.canonical}
    for s in train_seeds[1:]:
        runs[s] = f'{args.canonical}_seed{s}'

    raw = {}
    for ts, run in runs.items():
        print(f"== run {run} (train seed {ts}) ==", flush=True)
        raw[ts] = run_one(run)

    def day_vals(ts, arm, key, split):
        return [raw[ts]['arms'][arm][sd][split][key] for sd in ANALYSIS_SEEDS]

    res = {'analysis_seeds': ANALYSIS_SEEDS, 'train_seeds': train_seeds,
           'tau_z': TAU_Z, 'protocol': 'wf_osr_maintenance.py (CE backbone, '
           'present-class macro-F1, day270 primary)', 'arms': {}}

    # --- Arm 1: MEDIC/ours, analysis-seed variance on the canonical model ----
    for arm in ['ours_bbse', 'osr_entropy']:
        vals270 = day_vals(42, arm, 'repaired', 'day270')
        m, s = ms(vals270)
        per_day = {}
        for sp in FWD:
            dm, dsd = ms(day_vals(42, arm, 'repaired', sp))
            per_day[str(DAYS[sp])] = {'mean': dm, 'std': dsd,
                                      'vals': day_vals(42, arm, 'repaired', sp)}
        res['arms'][arm] = {'seed_axis': 'analysis', 'seeds': ANALYSIS_SEEDS,
                            'day270_macroF1': vals270, 'mean': m, 'std': s,
                            'per_day': per_day}

    # --- Arm 3: deployed/frozen, training-seed variance ----------------------
    # deployed is deterministic given the model up to the tiny eval-mask
    # (held-out shot) jitter; use the analysis-seed mean per training seed.
    dep_by_ts, ours_by_ts, ent_by_ts = [], [], []
    dep_per_day = {str(DAYS[sp]): [] for sp in FWD}
    for ts in train_seeds:
        dep_by_ts.append(ms(day_vals(ts, 'ours_bbse', 'deployed', 'day270'))[0])
        ours_by_ts.append(ms(day_vals(ts, 'ours_bbse', 'repaired', 'day270'))[0])
        ent_by_ts.append(ms(day_vals(ts, 'osr_entropy', 'repaired', 'day270'))[0])
        for sp in FWD:
            dep_per_day[str(DAYS[sp])].append(
                ms(day_vals(ts, 'ours_bbse', 'deployed', sp))[0])
    m, s = ms(dep_by_ts)
    res['arms']['deployed_frozen'] = {
        'seed_axis': 'source-model training seed', 'seeds': train_seeds,
        'day270_macroF1': dep_by_ts, 'mean': m, 'std': s,
        'per_day_means': {k: {'mean': ms(v)[0], 'std': ms(v)[1], 'vals': v}
                          for k, v in dep_per_day.items()},
        'note': 'frozen inference is deterministic given the source model; '
                'analysis seed only perturbs the eval mask (held-out shots), '
                'so values are analysis-seed means per training seed'}
    m, s = ms(ours_by_ts)
    res['arms']['ours_bbse_train_seeds'] = {
        'seed_axis': 'source-model training seed (analysis-seed mean)',
        'seeds': train_seeds, 'day270_macroF1': ours_by_ts, 'mean': m, 'std': s}
    m, s = ms(ent_by_ts)
    res['arms']['osr_entropy_train_seeds'] = {
        'seed_axis': 'source-model training seed (analysis-seed mean)',
        'seeds': train_seeds, 'day270_macroF1': ent_by_ts, 'mean': m, 'std': s}

    # --- headline delta (ours - deployed) and open-set gap (ours - entropy) --
    delta_an = [day_vals(42, 'ours_bbse', 'repaired', 'day270')[i]
                - day_vals(42, 'ours_bbse', 'deployed', 'day270')[i]
                for i in range(len(ANALYSIS_SEEDS))]
    gap_an = [day_vals(42, 'ours_bbse', 'repaired', 'day270')[i]
              - day_vals(42, 'osr_entropy', 'repaired', 'day270')[i]
              for i in range(len(ANALYSIS_SEEDS))]
    delta_ts = [o - d for o, d in zip(ours_by_ts, dep_by_ts)]
    gap_ts = [o - e for o, e in zip(ours_by_ts, ent_by_ts)]
    res['headline_delta_ours_minus_deployed'] = {
        'analysis_seed_axis': dict(zip(['mean', 'std'], ms(delta_an)),
                                   vals=delta_an, seeds=ANALYSIS_SEEDS),
        'train_seed_axis': dict(zip(['mean', 'std'], ms(delta_ts)),
                                vals=delta_ts, seeds=train_seeds)}
    res['openset_gap_ours_minus_entropy'] = {
        'analysis_seed_axis': dict(zip(['mean', 'std'], ms(gap_an)),
                                   vals=gap_an, seeds=ANALYSIS_SEEDS),
        'train_seed_axis': dict(zip(['mean', 'std'], ms(gap_ts)),
                                vals=gap_ts, seeds=train_seeds)}

    res['raw'] = {str(ts): {'tau_bbse': raw[ts]['tau_bbse'],
                            'tau_entropy': raw[ts]['tau_entropy'],
                            'arms': {a: {str(sd): raw[ts]['arms'][a][sd]
                                         for sd in ANALYSIS_SEEDS}
                                     for a in raw[ts]['arms']}}
                 for ts in train_seeds}

    outp = _root / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(outp, 'w'), indent=2)
    print(f"\n[json] -> {outp}")
    print(f"ours (analysis seeds): {res['arms']['ours_bbse']['mean']:.4f} "
          f"± {res['arms']['ours_bbse']['std']:.4f}")
    print(f"entropy (analysis seeds): {res['arms']['osr_entropy']['mean']:.4f} "
          f"± {res['arms']['osr_entropy']['std']:.4f}")
    print(f"deployed (train seeds): {res['arms']['deployed_frozen']['mean']:.4f} "
          f"± {res['arms']['deployed_frozen']['std']:.4f}")
    hd = res['headline_delta_ours_minus_deployed']
    og = res['openset_gap_ours_minus_entropy']
    print(f"headline delta: analysis {hd['analysis_seed_axis']['mean']:.4f}"
          f"±{hd['analysis_seed_axis']['std']:.4f} | train "
          f"{hd['train_seed_axis']['mean']:.4f}±{hd['train_seed_axis']['std']:.4f}")
    print(f"open-set gap:  analysis {og['analysis_seed_axis']['mean']:.4f}"
          f"±{og['analysis_seed_axis']['std']:.4f} | train "
          f"{og['train_seed_axis']['mean']:.4f}±{og['train_seed_axis']['std']:.4f}")


if __name__ == '__main__':
    main()
