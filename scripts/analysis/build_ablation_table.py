#!/usr/bin/env python
"""Consolidated ABLATION TABLE for the MEDIC paper (W16 canonical protocol).

Merges protocol-matched EXISTING numbers (results/critics/*.json) with the two
NEW re-run component arms (warm head, windowed bank) computed on the canonical
full-RLLS base by scripts/analysis/ablation_arms.py.

Every main-table row is FQ (weeks 41-52) all-180 macro-F1, W16 source,
results/inference_auditfix/week_16_vanilla_bs64 canonical subsample.
Protocol-mismatched numbers go to the not-comparable footnote, never the table.

OUT: results/critics/ablation_table.json + results/critics/ablation_table.md
"""
import json
from pathlib import Path

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
CR = ROOT / 'results/critics'

J = lambda p: json.load(open(p))
canon = J(CR / 'medic_fullrlls_maintenance_w16.json')
cost = J(CR / 'medic_cost_table_w16.json')
rlls = J(CR / 'rlls_full_medic.json')
est = J(CR / 'medic_prior_estimators_full.json')
kx = J(CR / 'medic_k_crossover.json')
lf = J(CR / 'medic_labelfree_tau_w16.json')
fbb = J(CR / 'flat_bbse_repair.json')
ftp = J(CR / 'budget_ft_prior_comparison.json')
fts = J(CR / 'ft_budget_sweep.json')
arms = J(CR / 'ablation/ablation_arms_w16.json')
warm_old = J(CR / 'warm_head_medic.json')
bank_old = J(CR / 'bank_management_repair.json')
jump_old = J(CR / 'jumpstay_repair.json')

FULL = canon['summary']['medic']['final_quarter']          # 0.7184
WIDE = canon['summary']['flat']['final_quarter']           # 0.7286
DEP = canon['summary']['deployed']['final_quarter']        # 0.5727
RET = canon['summary']['retrain']['final_quarter']         # 0.8058

ft_fq = sum(ftp['per_week']['UNIFORM'][str(w)] for w in ftp['fq_weeks']) / len(ftp['fq_weeks'])

assert arms['anchor_check']['passes'], 'ablation_arms anchor did not reproduce canonical!'
assert abs(arms['fq']['anchor'] - FULL) < 1e-9

lf_labels = int(round(cost['labels_per_year']['medic'] *
                      lf['n_flags_labelfree'] / lf['n_flags_hindsight']))

CANONP = 'FQ wks 41-52, all-180 macro-F1, W16 source, canonical subsample'

rows = {}
def row(key, fq, labels, source, prov, note, take):
    rows[key] = dict(fq=round(fq, 4), delta_vs_full=round(fq - FULL, 4),
                     n_labels_yr=labels, source=source, provenance=prov,
                     protocol_note=note, takeaway=take)

row('deployed (frozen, do-nothing)', DEP, 0, 'reused',
    'results/critics/medic_fullrlls_maintenance_w16.json', CANONP,
    'anchor: what MEDIC must beat')
row('MEDIC-narrow (full)', FULL, cost['labels_per_year']['medic'], 'reused',
    'results/critics/medic_fullrlls_maintenance_w16.json (re-verified bit-exact by '
    'results/critics/ablation/ablation_arms_w16.json anchor arm)', CANONP,
    'the full method; all deltas below are vs this')
row('MEDIC-wide (idealized uniform buys)', WIDE, cost['labels_per_year']['flat'],
    'reused', 'results/critics/medic_fullrlls_maintenance_w16.json', CANONP,
    'breadth arm: +0.010 for ~10x the labels')
row('MEDIC-wide (deployable, buys ∝ BBSE-pred)', fbb['arms']['flat_bbse_pred']['fq'],
    cost['labels_per_year']['flat'], 'reused',
    'results/critics/flat_bbse_repair.json', CANONP,
    'deployable wide ≈ idealized wide')
row('− prior correction (RLLS detect kept, no logit adjustment)',
    rlls['fq']['rlls_detect_uncorr'], cost['labels_per_year']['medic'], 'reused',
    'results/critics/rlls_full_medic.json (rlls_detect_uncorr)', CANONP,
    'largest single-component loss: the current-week prior is the engine')
row('− detector (random ∝-buys at narrow-matched budget, K=10 ≈776/wk)',
    kx['results']['10']['flat'], None, 'reused',
    'results/critics/medic_k_crossover.json (K=10 flat arm, budget-matched)',
    CANONP + '; FQ-mean weekly buy volume matched to narrow',
    'tie at K=10 budget; targeting pays at LOW budget (K=1: flat 0.622 vs narrow 0.666)')
row('− cold refit (warm-updated head, 30 iters/wk)', arms['fq']['warm30'],
    cost['labels_per_year']['medic'], 'rerun',
    'results/critics/ablation/ablation_arms_w16.json (warm30)', CANONP +
    '; canonical full-RLLS base (supersedes warm_head_medic.json 0.707-base)',
    'warm ≈ cold: cold kept for statelessness/parallelism')
row('− cold refit (warm-updated head, 100 iters/wk)', arms['fq']['warm100'],
    cost['labels_per_year']['medic'], 'rerun',
    'results/critics/ablation/ablation_arms_w16.json (warm100)', CANONP,
    'warm ≈ cold at higher iteration budget too')
row('− accumulating bank (windowed, keep last 5 wks of buys)',
    arms['fq']['windowed5'], cost['labels_per_year']['medic'], 'rerun',
    'results/critics/ablation/ablation_arms_w16.json (windowed5)', CANONP +
    '; canonical full-RLLS base (supersedes uncorrected-base bank_management run)',
    'forgetting old buys hurts: drift is jump-and-stay, retention pays')
row('− accumulating bank (windowed, keep last 10 wks of buys)',
    arms['fq']['windowed10'], cost['labels_per_year']['medic'], 'rerun',
    'results/critics/ablation/ablation_arms_w16.json (windowed10)', CANONP,
    'same direction, milder with the longer window')
row('estimator swap: BBSE detection (repair prior stays RLLS)',
    rlls['fq']['bbse_detect_rlls_prior'], cost['labels_per_year']['medic'], 'reused',
    'results/critics/rlls_full_medic.json (bbse_detect_rlls_prior; flags '
    'count-calibrated, 87% Jaccard)', CANONP,
    'RLLS detection worth +0.010 over BBSE detection')
row('estimator swap: BBSE both stages', est['fq']['bbse_hard'],
    cost['labels_per_year']['medic'], 'reused',
    'results/critics/medic_prior_estimators_full.json (bbse_hard; detection=BBSE panel)',
    CANONP, 'full BBSE loses 0.022: RLLS regularization suits repair')
row('estimator swap: naive q̂ prior', est['fq']['naive_qhat'], None, 'reused',
    'results/critics/medic_prior_estimators_full.json (detection fixed at BBSE '
    'panel; RLLS prior on the same base = %.4f)' % est['fq']['rlls'],
    CANONP + '; prior-ladder base (BBSE detect) sits 0.012 below full MEDIC',
    'even naive prior recovers most of the correction gain')
row('estimator swap: argmax-histogram prior', est['fq']['argmax_hist'], None, 'reused',
    'results/critics/medic_prior_estimators_full.json (same ladder)', CANONP +
    '; prior-ladder base (BBSE detect)',
    'any reasonable estimator lands within ~0.01 of RLLS')
row('oracle current-week prior (upper bound)', est['fq']['oracle'], None, 'reused',
    'results/critics/medic_prior_estimators_full.json (same ladder)', CANONP +
    '; prior-ladder base (BBSE detect)',
    'RLLS recovers ~70% of the oracle-prior gain')
row('label-free τ (ref-week null mean+2σ) instead of hindsight τ',
    lf['medic_fq_labelfree'], lf_labels, 'reused',
    'results/critics/medic_labelfree_tau_w16.json', CANONP +
    '; labels/yr ≈ scaled by flag volume (4,274 vs 1,970 flagged app-weeks)',
    'no hindsight needed: label-free τ is BETTER (+0.018) at ~2.2x flags')
row('K=1 labels per flagged app', kx['results']['1']['medic'], None, 'reused',
    'results/critics/medic_k_crossover.json', CANONP + '; labels scale ~K/10 of narrow',
    'narrow still beats budget-matched flat (0.622) at K=1')
row('K=100 labels per flagged app', kx['results']['100']['medic'], None, 'reused',
    'results/critics/medic_k_crossover.json', CANONP + '; labels scale ~10x narrow',
    'saturates ~K=25; more labels/app stop paying')
row('− frozen backbone (full-net FT, leak-free balanced, wide budget 900/wk)',
    ft_fq, cost['labels_per_year']['flat'], 'reused',
    'results/critics/budget_ft_prior_comparison.json (UNIFORM arm; = the '
    'reviewer-item-1 budget_matched_finetune_bal result)', CANONP,
    'GPU full-net FT at ~10x narrow budget still loses to both MEDICs')
row('weekly retrain (oracle ceiling)', RET, cost['labels_per_year']['retrain'],
    'reused', 'results/critics/medic_fullrlls_maintenance_w16.json', CANONP,
    'ceiling: MEDIC-narrow closes 62% of the gap at ~0.001% of the labels')

not_comparable = [
    dict(item='full-net FT at NARROW budget (~137 buys/wk)', fq=fts['ft_by_budget']['137'],
         provenance='results/critics/ft_budget_sweep.json',
         why='5-week FQ subset {41,44,47,50,52}, not the 12-week quarter '
             '(MEDIC-narrow on the same subset = %.3f); re-run needs per-week GPU '
             'full-net training — out of the CPU re-run budget. Direction is '
             'unambiguous: FT collapses at the narrow budget (−0.10 vs narrow).'
             % fts['medic_narrow']),
    dict(item='windowed-bank prior art (bank_management_repair.json windowed_lr %.3f '
              'vs accumulate %.3f; jumpstay oracle-flag windowed 0.670-0.679 vs 0.702)'
              % (bank_old['summary']['windowed_lr']['final_quarter'],
                 bank_old['summary']['medic_lr_accumulate']['final_quarter']),
         provenance='results/critics/bank_management_repair.json, jumpstay_repair.json',
         why='measured on the uncorrected-BBSE (0.67) and oracle-flag bases — '
             'superseded by the canonical-base windowed rerun in the main table.'),
    dict(item='warm-head prior art (cold %.4f vs warm30 %.4f)' %
              (warm_old['fq']['cold_refit'], warm_old['fq']['warm_30']),
         provenance='results/critics/warm_head_medic.json',
         why='measured on the BBSE-detect+RLLS-prior 0.707 base — superseded by '
             'the canonical-base warm rerun in the main table.'),
]

out = dict(
    protocol=CANONP + '; produced by scripts/analysis/medic_fullrlls_maintenance.py '
             '+ repair_core.py machinery; anchors deployed %.4f / narrow %.4f / '
             'wide %.4f / retrain %.4f' % (DEP, FULL, WIDE, RET),
    anchor_verification=dict(
        e5_anchor='results/critics/e5_label_noise/medic_fullrlls_maintenance_w16_anchor.json '
                  '(FQ %.6f, byte-match)' % FULL,
        ablation_arms_anchor=arms['anchor_check']),
    full_medic_narrow_fq=FULL,
    rows=rows, not_comparable=not_comparable)

jp = CR / 'ablation_table.json'
json.dump(out, open(jp, 'w'), indent=2)
print(f'[json] -> {jp}')

# ---------------------------------------------------------------- markdown --- #
md = ['# MEDIC consolidated ablation table (W16, FQ weeks 41-52, all-180 macro-F1)',
      '',
      'Protocol: canonical maintenance protocol (W16 source, '
      '`results/inference_auditfix/week_16_vanilla_bs64` subsample, buys excluded); '
      'all rows produced by or re-verified against the '
      '`medic_fullrlls_maintenance.py` machinery. '
      '0-ablation anchor reproduces FQ %.4f bit-exactly.' % FULL,
      '',
      '| Ablation | FQ macro-F1 | Δ vs full MEDIC-narrow | labels/yr | takeaway |',
      '|---|---|---|---|---|']
for k, r in rows.items():
    lab = ('{:,}'.format(r['n_labels_yr']) if isinstance(r['n_labels_yr'], int)
           else '—')
    d = ('—' if k == 'MEDIC-narrow (full)' else f"{r['delta_vs_full']:+.3f}")
    md.append(f"| {k} | {r['fq']:.3f} | {d} | {lab} | {r['takeaway']} |")
md += ['',
       '**Not-comparable footnote** (protocol-mismatched; excluded from the table):',
       '']
for nc in not_comparable:
    md.append(f"- {nc['item']} — {nc['why']} (`{nc['provenance']}`)")
md += ['',
       '## Caption draft',
       '',
       'Ablation of the MEDIC family under the canonical maintenance protocol '
       '(W16 source, final-quarter weeks 41–52, all-180 macro-F1): each row removes '
       'or swaps one component of MEDIC-narrow (FQ %.3f, ~%s labels/yr). '
       'The current-week prior correction is the single most load-bearing component '
       '(−%.3f when removed), followed by the accumulating label bank '
       '(−%.3f windowed to 5 weeks) and the RLLS estimator choice '
       '(−%.3f with BBSE end-to-end), whereas a warm-started head is '
       'indistinguishable from the cold refit and the detector\'s value is '
       'budget-dependent (decisive at K=1, a tie at the K=10-matched budget). '
       'Replacing the frozen backbone with budget-matched full-network fine-tuning '
       'loses %.3f despite ~10× the labels and per-week GPU training, and the '
       'label-free threshold slightly beats the hindsight-calibrated one '
       '(+%.3f), so no component relies on hindsight or heavy compute.'
       % (FULL, '{:,}'.format(cost['labels_per_year']['medic']),
          FULL - rlls['fq']['rlls_detect_uncorr'],
          FULL - arms['fq']['windowed5'],
          FULL - est['fq']['bbse_hard'],
          FULL - ft_fq,
          lf['medic_fq_labelfree'] - FULL)]
mp = CR / 'ablation_table.md'
open(mp, 'w').write('\n'.join(md) + '\n')
print(f'[md]   -> {mp}')

print('\n=== summary ===')
for k, r in rows.items():
    print(f"  {r['fq']:.4f}  {r['delta_vs_full']:+.4f}  [{r['source']:6s}] {k}")
