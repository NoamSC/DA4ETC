#!/usr/bin/env python
"""Per-app flip-trigger PAPER numbers for the two shipped MEDIC configs, using the
EXACT per-flow served-prediction macro-F1 metric (jr.macro_f1_all over 180 classes).

Pairing: MEDIC/wide eval on emb_e[idx] (idx from medic_eval_idx.npz), where emb_e is
the static-sub order.  So static_pred for a medic flow = static_sub_pred[idx], giving
exact per-flow pairing of (static_pred, medic_pred) on MEDIC's own rows.

Served metric per week: served_pred[i] = medic_pred[i] if medic_pred[i] in A(w)
else static_pred_paired[i]; macro-F1 over MEDIC's own rows via jr.macro_f1_all.

STEPS: 0 sanity, 1 per-app disagreement-winrate trigger (causal commit-once),
2 served prediction, 3 sweep (margin x h), 4 paper numbers + gap-closed + bootstrap,
5 early-vs-late decomposition.  Writes trigger_paper_numbers.json + served curves.
"""
import os, sys, json
from pathlib import Path
os.environ.setdefault('REPAIR_INF_DIR', 'results/inference/cesnet_mm_repro_w16_vanilla')
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
import numpy as np
import joint_repair_allflagged as jr

N = 180
CLS = np.arange(N)
WEEKS = list(range(17, 53))
FQ_START = 41
FQ_WEEKS = [w for w in WEEKS if w >= FQ_START]
EARLY = list(range(17, 27))          # early window 17-26
LATE = [w for w in WEEKS if w >= 27]

STATIC_DIR = ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'
MEDIC_NPZ = ROOT / 'results/critics_repro/flip/perapp/medic_softmax_K5degraded_wide.npz'
IDX_NPZ = ROOT / 'results/critics_repro/flip/perapp/medic_eval_idx.npz'
OUT_JSON = ROOT / 'results/critics_repro/flip/perapp/trigger_paper_numbers.json'
OUT_NPZ = ROOT / 'results/critics_repro/flip/perapp/trigger_served_curves.npz'

CONFIGS = {  # config_name -> (medic key prefix, idx prefix)
    'degraded_K5': ('medic', 'medic_idx'),
    'wide':        ('flat',  'flat_idx'),
}


def macro_f1(true, pred):
    return float(jr.macro_f1_all(np.asarray(true), np.asarray(pred), CLS))


def load_static_sub():
    """static_sub_pred[w] / static_sub_max[w] / static_true[w] on emb_e order."""
    pred, mx, true = {}, {}, {}
    for w in WEEKS:
        d = np.load(STATIC_DIR / f'WEEK-2022-{w:02d}.npz')
        ei = d['embedding_indices']
        sm = d['softmax'][ei]
        pred[w] = sm.argmax(1).astype(np.int64)
        mx[w] = sm.max(1).astype(np.float64)
        true[w] = d['true_labels'][ei].astype(np.int64)
    return pred, mx, true


def build_config(cfg_name, st_pred, st_max, st_true):
    """Return per-week aligned arrays for one config on MEDIC's own rows."""
    mkey, ikey = CONFIGS[cfg_name]
    md = np.load(MEDIC_NPZ)
    idx = np.load(IDX_NPZ)
    per = {}
    for w in WEEKS:
        mtrue = md[f'{mkey}_true_{w}'].astype(np.int64)
        mpred = md[f'{mkey}_pred_{w}'].astype(np.int64)
        msm = md[f'{mkey}_softmax_{w}']
        mmax = msm.max(1).astype(np.float64)
        ii = idx[f'{ikey}_{w}']
        sp = st_pred[w][ii]      # static pred paired per flow
        smx = st_max[w][ii]      # static max-softmax paired
        strue = st_true[w][ii]
        # STEP 0 pairing asserts
        assert np.array_equal(mtrue, strue), f'{cfg_name} w{w} true mismatch'
        per[w] = dict(true=mtrue, mpred=mpred, mmax=mmax,
                      spred=sp, smax=smx)
    return per


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: per-app disagreement winrate + commit-once flip schedule
# ─────────────────────────────────────────────────────────────────────────────
def winrate_matrix(per, min_flows=20):
    """winrate[a,w] = among flows where spred!=mpred AND (spred==a or mpred==a),
    fraction where mmax>smax.  NaN if <min_flows such flows."""
    wr = np.full((N, len(WEEKS)), np.nan)
    for wi, w in enumerate(WEEKS):
        d = per[w]
        disagree = d['spred'] != d['mpred']
        medic_win = d['mmax'] > d['smax']
        sp, mp = d['spred'], d['mpred']
        for a in range(N):
            invol = disagree & ((sp == a) | (mp == a))
            n = int(invol.sum())
            if n >= min_flows:
                wr[a, wi] = medic_win[invol].mean()
    return wr


def flip_schedule(wr, margin, h):
    """Flip app a at first week where winrate>0.5+margin for h consecutive
    NON-NaN weeks (NaN weeks held: skipped, streak preserved). Commit-once.
    Returns flip_week[a] (int week or -1 if never)."""
    thr = 0.5 + margin
    flip_week = np.full(N, -1, dtype=int)
    for a in range(N):
        streak = 0
        for wi, w in enumerate(WEEKS):
            v = wr[a, wi]
            if np.isnan(v):
                continue                      # HELD: skip, preserve streak
            if v > thr:
                streak += 1
                if streak >= h:
                    flip_week[a] = w          # causal: active at confirming week
                    break
            else:
                streak = 0
    return flip_week


def active_set(flip_week, w):
    return set(np.where((flip_week >= 0) & (flip_week <= w))[0].tolist())


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: served prediction + per-week macro-F1
# ─────────────────────────────────────────────────────────────────────────────
def served_curve(per, flip_week):
    curve = {}
    for w in WEEKS:
        d = per[w]
        A = active_set(flip_week, w)
        if A:
            inA = np.isin(d['mpred'], list(A))
        else:
            inA = np.zeros(len(d['mpred']), bool)
        served = np.where(inA, d['mpred'], d['spred'])
        curve[w] = macro_f1(d['true'], served)
    return curve


def static_curve(per):
    return {w: macro_f1(per[w]['true'], per[w]['spred']) for w in WEEKS}


def medic_curve(per):
    return {w: macro_f1(per[w]['true'], per[w]['mpred']) for w in WEEKS}


def whole(c):  return float(np.mean([c[w] for w in WEEKS]))
def fq(c):     return float(np.mean([c[w] for w in FQ_WEEKS]))


# ─────────────────────────────────────────────────────────────────────────────
def bootstrap_fq(per, flip_week, B=1000, seed=0):
    """Eval-bootstrap on FQ-week flows: resample each FQ week's flows with
    replacement, recompute per-week served macro-F1, mean over FQ weeks -> FQ."""
    rng = np.random.default_rng(seed)
    served_by_wk = {}
    for w in FQ_WEEKS:
        d = per[w]
        A = active_set(flip_week, w)
        inA = np.isin(d['mpred'], list(A)) if A else np.zeros(len(d['mpred']), bool)
        served_by_wk[w] = (np.where(inA, d['mpred'], d['spred']), d['true'])
    vals = np.empty(B)
    for b in range(B):
        f1s = []
        for w in FQ_WEEKS:
            served, true = served_by_wk[w]
            n = len(true)
            bi = rng.integers(0, n, n)
            f1s.append(macro_f1(true[bi], served[bi]))
        vals[b] = np.mean(f1s)
    return float(vals.mean()), float(vals.std())


ORACLE_JSON = ROOT / 'results/critics_repro/oracle_corrected_repro.json'


def load_oracle():
    """Weekly-retrain ORACLE ceiling: per-week diagonal macro-F1 -> whole/FQ,
    recomputed on the SAME weeks (17-52 whole, 41-52 FQ) for consistency."""
    j = json.load(open(ORACLE_JSON))
    pw = {int(k): v for k, v in j['per_week_diagonal_macro_f1'].items()}
    ow = float(np.mean([pw[w] for w in WEEKS]))
    of = float(np.mean([pw[w] for w in FQ_WEEKS]))
    return dict(source=str(ORACLE_JSON), whole=ow, fq=of,
                stored_year=j.get('oracle_year_macro_f1'),
                stored_fq=j.get('oracle_fq_macro_f1'))


def gap_closed(method, static, oracle):
    denom = oracle - static
    return float((method - static) / denom) if abs(denom) > 1e-12 else None


def main():
    st_pred, st_max, st_true = load_static_sub()
    oracle = load_oracle()
    result = {'meta': {'weeks': WEEKS, 'fq_start': FQ_START,
                       'metric': 'jr.macro_f1_all all-180', 'pairing': 'per-flow via medic_eval_idx.npz'},
              'oracle': oracle, 'sanity': {}, 'configs': {}}
    served_curves_out = {}

    for cfg in CONFIGS:
        per = build_config(cfg, st_pred, st_max, st_true)
        sc = static_curve(per); mc = medic_curve(per)
        result['sanity'][cfg] = dict(
            static_whole=whole(sc), static_fq=fq(sc),
            medic_whole=whole(mc), medic_fq=fq(mc))
        served_curves_out[f'{cfg}_static'] = np.array([sc[w] for w in WEEKS])
        served_curves_out[f'{cfg}_medic'] = np.array([mc[w] for w in WEEKS])

        wr = winrate_matrix(per)
        # limit checks: A empty -> served==static; A all -> served==medic
        empty_curve = served_curve(per, np.full(N, -1))
        all_curve = served_curve(per, np.zeros(N, dtype=int))  # flip all @ w17
        lim_empty = abs(whole(empty_curve) - whole(sc)) < 1e-9
        lim_all = abs(whole(all_curve) - whole(mc)) < 1e-9

        # STEP 3 sweep
        sweep = []
        best = None
        for margin in (0.0, 0.05, 0.10, 0.15):
            for h in (1, 2, 3):
                fw = flip_schedule(wr, margin, h)
                cv = served_curve(per, fw)
                nflip = int((fw >= 0).sum())
                nnever = N - nflip
                row = dict(margin=margin, h=h, whole=whole(cv), fq=fq(cv),
                           n_flipped=nflip, n_never=nnever,
                           mean_flip_week=(float(np.mean(fw[fw >= 0])) if nflip else None))
                sweep.append(row)
                key = (row['fq'], row['whole'])
                if best is None or key > (best['fq'], best['whole']):
                    best = row
        simple = next(r for r in sweep if r['margin'] == 0.10 and r['h'] == 1)

        # STEP 4 numbers for best + simple
        def curve_for(row):
            return served_curve(per, flip_schedule(wr, row['margin'], row['h']))
        best_curve = curve_for(best)
        simple_curve = curve_for(simple)
        served_curves_out[f'{cfg}_trigger_best'] = np.array([best_curve[w] for w in WEEKS])
        served_curves_out[f'{cfg}_trigger_simple'] = np.array([simple_curve[w] for w in WEEKS])

        # bootstrap FQ on best
        fw_best = flip_schedule(wr, best['margin'], best['h'])
        bmean, bstd = bootstrap_fq(per, fw_best, B=1000, seed=0)

        # STEP 5 decomposition: early vs late gain of best trigger vs medic-no-trigger?
        # gain = served(trigger) - static (the improvement over baseline static),
        # attributed to weeks. Also medic-vs-static per window.
        def wmean(c, wks): return float(np.mean([c[w] for w in wks]))
        decomp = dict(
            early_static=wmean(sc, EARLY), early_medic=wmean(mc, EARLY),
            early_trigger=wmean(best_curve, EARLY),
            late_static=wmean(sc, LATE), late_medic=wmean(mc, LATE),
            late_trigger=wmean(best_curve, LATE),
            early_gain_trigger_vs_static=wmean(best_curve, EARLY) - wmean(sc, EARLY),
            late_gain_trigger_vs_static=wmean(best_curve, LATE) - wmean(sc, LATE),
            early_gain_trigger_vs_medic=wmean(best_curve, EARLY) - wmean(mc, EARLY),
            late_gain_trigger_vs_medic=wmean(best_curve, LATE) - wmean(mc, LATE),
        )
        flip_weeks_list = sorted(int(x) for x in fw_best[fw_best >= 0])
        # gap-closed vs weekly-retrain oracle (whole + FQ), no-trigger vs with-trigger
        gc = dict(
            no_trigger_whole=gap_closed(whole(mc), whole(sc), oracle['whole']),
            no_trigger_fq=gap_closed(fq(mc), fq(sc), oracle['fq']),
            trigger_best_whole=gap_closed(whole(best_curve), whole(sc), oracle['whole']),
            trigger_best_fq=gap_closed(fq(best_curve), fq(sc), oracle['fq']),
            trigger_simple_whole=gap_closed(whole(simple_curve), whole(sc), oracle['whole']),
            trigger_simple_fq=gap_closed(fq(simple_curve), fq(sc), oracle['fq']),
            oracle_whole=oracle['whole'], oracle_fq=oracle['fq'],
        )
        result['configs'][cfg] = dict(
            limit_empty_equals_static=bool(lim_empty),
            limit_all_equals_medic=bool(lim_all),
            static=dict(whole=whole(sc), fq=fq(sc)),
            medic_no_trigger=dict(whole=whole(mc), fq=fq(mc)),
            sweep=sweep,
            best_pick=best,
            simple_pick=simple,
            trigger_best=dict(whole=whole(best_curve), fq=fq(best_curve),
                              delta_whole=whole(best_curve) - whole(mc),
                              delta_fq=fq(best_curve) - fq(mc)),
            trigger_simple=dict(whole=whole(simple_curve), fq=fq(simple_curve),
                                delta_whole=whole(simple_curve) - whole(mc),
                                delta_fq=fq(simple_curve) - fq(mc)),
            fq_bootstrap_best=dict(mean=bmean, std=bstd, B=1000),
            decomposition=decomp,
            n_flipped=int((fw_best >= 0).sum()),
            n_never=int((fw_best < 0).sum()),
            mean_flip_week=(float(np.mean(fw_best[fw_best >= 0])) if (fw_best >= 0).any() else None),
            flip_weeks=flip_weeks_list,
            gap_closed=gc,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(OUT_JSON, 'w'), indent=2, default=float)
    np.savez_compressed(OUT_NPZ, weeks=np.array(WEEKS), **served_curves_out)
    print('[done] ->', OUT_JSON)
    print('[done] ->', OUT_NPZ)

    # console summary
    for cfg in CONFIGS:
        s = result['sanity'][cfg]; c = result['configs'][cfg]
        print(f'\n=== {cfg} ===')
        print(f"  sanity static  {s['static_whole']:.4f}/{s['static_fq']:.4f}")
        print(f"  sanity medic   {s['medic_whole']:.4f}/{s['medic_fq']:.4f}")
        print(f"  limits empty==static:{c['limit_empty_equals_static']} all==medic:{c['limit_all_equals_medic']}")
        b = c['best_pick']; tb = c['trigger_best']
        print(f"  best m={b['margin']} h={b['h']}: whole={tb['whole']:.4f}(d{tb['delta_whole']:+.4f}) "
              f"fq={tb['fq']:.4f}(d{tb['delta_fq']:+.4f}) nflip={c['n_flipped']}")
        ts = c['trigger_simple']
        print(f"  simple m=.10 h=1: whole={ts['whole']:.4f}(d{ts['delta_whole']:+.4f}) fq={ts['fq']:.4f}(d{ts['delta_fq']:+.4f})")
        fb = c['fq_bootstrap_best']
        print(f"  FQ bootstrap best: {fb['mean']:.4f} +/- {fb['std']:.4f}")


if __name__ == '__main__':
    main()
