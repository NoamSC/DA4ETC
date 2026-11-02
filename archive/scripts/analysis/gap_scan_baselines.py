#!/usr/bin/env python
"""
Gap-scan baselines (2026-07-17 related-work scan): three constraint-compliant
additions requested after the literature sweep. None selects individual flows
for labeling (deployment constraint: only "N random labeled flows of app X").

A. CONFORMAL (Transcend-style, Jordaney et al. USENIX'17 / Barbero et al. S&P'22)
   as a per-application degradation detector, in the EXACT osr_extra_logit.py
   region-residual protocol so rows are comparable to the OSR bench:
     conformal_msp      : NCM = -max softmax   (logit space)
     conformal_maxlogit : NCM = -max logit     (logit space)
     conformal_centroid : NCM = ||emb - centroid[pred]||  (feature space;
                          centroids fit on half the ref subsample, calibration
                          on the other half, seed 42)
   Per-flow credibility p-value vs the reference-week calibration flows of the
   same PREDICTED region: p = (1 + #{cal >= test}) / (1 + n_cal). Per-flow OOD
   score = 1 - p; aggregated per predicted region, residual vs ref region mean.
   Output: results/critics/osr_conformal.json (same schema as osr_bench_logit).

B. ATC-style label-free accuracy estimation (Garg et al. ICLR'22) as a
   monitoring baseline:
     global : threshold t on ref-week confidence s.t. coverage = ref accuracy;
              per-week estimated accuracy = mean(conf > t); compare to true
              per-week accuracy (full arrays). Both ATC-MC (max conf) and
              ATC-NE (negative entropy).
     local  : per-PREDICTED-region ATC estimate, residual vs ref week, scored
              on the same degraded-app-week AUROC grid as the OSR bench --
              quantifies whether a global performance estimator can localize.
   Output: results/critics/atc_monitoring.json.

C. Week-level paired bootstrap for the headline tie (MEDIC vs flat, FQ):
   reads per_week curves from medic_fullrlls_maintenance_{w16,w1}.json,
   paired bootstrap (B=100k) + sign counts over the 12 FQ weeks.
   Output: results/critics/fq_tie_bootstrap.json.

Run from repo root:  python scripts/analysis/gap_scan_baselines.py [--part all]
CPU-only; reads existing inference npz + landed result JSONs. No GPU.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

from scripts.analysis.precision_isolation_ablation import (  # noqa: E402
    DELTA_DEG, EPS_HEALTHY, N_MIN, N_MIN_EMB, load_week,
)
from scripts.analysis.ood_baseline_detector import load_classifier_head  # noqa: E402
from scripts.analysis.osr_extra_logit import (  # noqa: E402
    BACKBONES, CE_CHECKPOINT, ISO_CACHE, REF_WEEK,
    get_logits, region_means, softmax_stable,
)

CRIT = ROOT / 'results/critics'
FQ_START = 41


# ══════════════════════════════════════════════════════════════════════════
# shared: forward-week iteration + AUROC grid (replicates osr_extra_logit)
# ══════════════════════════════════════════════════════════════════════════
def week_files(inference_dir):
    files = sorted(inference_dir.glob('WEEK-2022-*.npz'),
                   key=lambda p: int(re.search(r'(\d+)$', p.stem).group(1)))
    wn_of = lambda p: int(re.search(r'(\d+)$', p.stem).group(1))
    ref = next(p for p in files if wn_of(p) == REF_WEEK)
    fwd = [p for p in files if wn_of(p) > REF_WEEK]
    return ref, fwd, wn_of


def auroc_grid(S, week_nums, iso):
    """S: dict[name] -> [W, C] residual scores. Returns per-name auroc dict."""
    iso_wn = list(iso['week_nums'])
    row_of = {int(w): i for i, w in enumerate(iso_wn)}
    rows = [row_of[int(w)] for w in week_nums]
    F1_true, Ntrue, f1_ref = iso['F1_true'][rows], iso['Ntrue'][rows], iso['f1_ref']
    drop = f1_ref[None, :] - F1_true
    present = (Ntrue >= N_MIN) & np.isfinite(f1_ref)[None, :] & (f1_ref[None, :] > 0)
    gt_deg = present & (drop > DELTA_DEG)
    gt_heal = present & (drop <= EPS_HEALTHY)
    eval_mask = gt_deg | gt_heal
    out = {}
    for name, sc in S.items():
        m = eval_mask & np.isfinite(sc)
        y = gt_deg[m].astype(int)
        au = float('nan') if y.sum() in (0, m.sum()) else \
            float(roc_auc_score(y, sc[m]))
        out[name] = dict(auroc=au, n_eval=int(m.sum()), n_pos=int(y.sum()))
    return out, int(gt_deg.sum()), int(gt_heal.sum())


# ══════════════════════════════════════════════════════════════════════════
# A. conformal credibility (Transcend-style)
# ══════════════════════════════════════════════════════════════════════════
def conf_pvalues(test_ncm, test_pred, cal_ncm_sorted, num_classes):
    """Per-flow p = (1 + #{cal_c >= ncm}) / (1 + n_cal_c), region-conditional.
    cal_ncm_sorted: dict c -> ascending-sorted calibration NCMs. NaN if region
    has no calibration."""
    p = np.full(test_ncm.shape[0], np.nan)
    for c in range(num_classes):
        m = test_pred == c
        if not m.any() or c not in cal_ncm_sorted:
            continue
        cal = cal_ncm_sorted[c]
        # #{cal >= x} = n - searchsorted_left(cal, x)
        ge = cal.size - np.searchsorted(cal, test_ncm[m], side='left')
        p[m] = (1.0 + ge) / (1.0 + cal.size)
    return p


def run_conformal(out_path):
    iso = np.load(ISO_CACHE)
    result = json.load(open(out_path)) if out_path.exists() else {}
    n_deg = n_heal = None

    for bk, inf_dir in BACKBONES.items():
        ref_file, fwd, wn_of = week_files(inf_dir)
        ref_true, ref_pred, ref_soft, ref_emb, ref_eidx = load_week(ref_file)
        num_classes = ref_soft.shape[1]
        W = b = None
        if bk == 'ce':
            W, b = load_classifier_head(CE_CHECKPOINT, num_classes,
                                        ref_emb.shape[1])
        ref_logits = get_logits(ref_file, ref_eidx, bk, W, b)
        ref_sm = softmax_stable(ref_logits)
        ref_pred_emb = ref_pred[ref_eidx]

        # feature-space: split ref subsample -- centroids on half A (TRUE
        # labels), calibration NCMs from half B (per PREDICTED region)
        rng = np.random.default_rng(42)
        n = ref_emb.shape[0]
        perm = rng.permutation(n)
        A, B = perm[:n // 2], perm[n // 2:]
        centroids = np.full((num_classes, ref_emb.shape[1]), np.nan)
        ref_true_emb = ref_true[ref_eidx]
        for c in range(num_classes):
            m = ref_true_emb[A] == c
            if int(m.sum()) >= N_MIN_EMB:
                centroids[c] = ref_emb[A][m].mean(0)

        def ncm_centroid(emb, pred):
            d = np.full(emb.shape[0], np.nan)
            for c in range(num_classes):
                m = pred == c
                if m.any() and np.isfinite(centroids[c, 0]):
                    d[m] = np.linalg.norm(emb[m] - centroids[c], axis=1)
            return d

        # calibration NCM pools (per predicted region on the ref week)
        ncm_defs = {
            'conformal_msp':      lambda lg, sm, emb, pr: -sm.max(axis=1),
            'conformal_maxlogit': lambda lg, sm, emb, pr: -lg.max(axis=1),
            'conformal_centroid': lambda lg, sm, emb, pr: ncm_centroid(emb, pr),
        }
        cal = {}
        for name, fn in ncm_defs.items():
            if name == 'conformal_centroid':
                v = fn(None, None, ref_emb[B], ref_pred_emb[B])
                pr = ref_pred_emb[B]
            else:
                v = fn(ref_logits, ref_sm, None, None)
                pr = ref_pred_emb
            cal[name] = {}
            for c in range(num_classes):
                m = (pr == c) & np.isfinite(v)
                if int(m.sum()) >= N_MIN_EMB:
                    cal[name][c] = np.sort(v[m])

        # ref-week region means of (1-p) for the residual baseline
        ref_region = {}
        for name, fn in ncm_defs.items():
            v = fn(ref_logits, ref_sm, ref_emb, ref_pred_emb)
            p = conf_pvalues(v, ref_pred_emb, cal[name], num_classes)
            ref_region[name] = region_means(1.0 - p, ref_pred_emb, num_classes)

        week_nums, S = [], {name: [] for name in ncm_defs}
        for pth in fwd:
            _, pred, soft, emb, eidx = load_week(pth)
            pred_emb = pred[eidx]
            logits = get_logits(pth, eidx, bk, W, b)
            sm = softmax_stable(logits)
            for name, fn in ncm_defs.items():
                v = fn(logits, sm, emb, pred_emb)
                p = conf_pvalues(v, pred_emb, cal[name], num_classes)
                reg = region_means(1.0 - p, pred_emb, num_classes)
                S[name].append(reg - ref_region[name])
            week_nums.append(wn_of(pth))
            print(f"  [conformal/{bk}] wk {wn_of(pth):2d} done")
        S = {k: np.stack(v) for k, v in S.items()}
        res, n_deg, n_heal = auroc_grid(S, week_nums, iso)
        for name in ncm_defs:
            result.setdefault(name, {})
            result[name][f'{bk}_auroc'] = res[name]['auroc']
            result[name]['n_degraded'] = n_deg
            result[name]['n_healthy'] = n_heal
            print(f"[conformal/{bk}] {name}: AUROC {res[name]['auroc']:.3f} "
                  f"(n={res[name]['n_eval']}, pos={res[name]['n_pos']})")

    json.dump(result, open(out_path, 'w'), indent=2)
    print(f"wrote {out_path}")


# ══════════════════════════════════════════════════════════════════════════
# B. ATC monitoring (global + per-region localization)
# ══════════════════════════════════════════════════════════════════════════
def atc_threshold(conf, correct):
    """t s.t. mean(conf > t) == mean(correct)  (Garg et al. 2022)."""
    acc = correct.mean()
    return float(np.quantile(conf, 1.0 - acc))


def run_atc(out_path):
    iso = np.load(ISO_CACHE)
    inf_dir = BACKBONES['ce']                     # the paper's main backbone
    ref_file, fwd, wn_of = week_files(inf_dir)

    out = {'ref_week': REF_WEEK, 'scores': ['atc_mc', 'atc_ne'],
           'per_week': [], 'local': {}}

    ref_true, ref_pred, ref_soft, ref_emb, ref_eidx = load_week(ref_file)
    num_classes = ref_soft.shape[1]
    sm = np.clip(ref_soft, 1e-12, 1.0)
    conf_mc = ref_soft.max(axis=1)
    conf_ne = np.sum(sm * np.log(sm), axis=1)     # negative entropy
    correct = (ref_pred == ref_true)
    t_mc, t_ne = atc_threshold(conf_mc, correct), atc_threshold(conf_ne, correct)
    out['thresholds'] = {'atc_mc': t_mc, 'atc_ne': t_ne,
                         'ref_acc': float(correct.mean())}

    # ref-week per-region ATC coverage (residual baseline, on the subsample
    # like the OSR protocol; regions gated at N_MIN_EMB)
    def region_cov(conf, t, pred):
        return region_means((conf > t).astype(float), pred, num_classes)
    ref_reg_mc = region_cov(conf_mc[ref_eidx], t_mc, ref_pred[ref_eidx])
    ref_reg_ne = region_cov(conf_ne[ref_eidx], t_ne, ref_pred[ref_eidx])

    week_nums, S_mc, S_ne = [], [], []
    for pth in fwd:
        true, pred, soft, emb, eidx = load_week(pth)
        smw = np.clip(soft, 1e-12, 1.0)
        c_mc = soft.max(axis=1)
        c_ne = np.sum(smw * np.log(smw), axis=1)
        true_acc = float((pred == true).mean())
        out['per_week'].append(dict(
            week=wn_of(pth), true_acc=true_acc,
            atc_mc=float((c_mc > t_mc).mean()),
            atc_ne=float((c_ne > t_ne).mean())))
        # localization: DROP in per-region estimated accuracy (higher = worse)
        S_mc.append(ref_reg_mc - region_cov(c_mc[eidx], t_mc, pred[eidx]))
        S_ne.append(ref_reg_ne - region_cov(c_ne[eidx], t_ne, pred[eidx]))
        week_nums.append(wn_of(pth))
        print(f"  [atc] wk {wn_of(pth):2d}: true {true_acc:.3f} "
              f"mc {out['per_week'][-1]['atc_mc']:.3f} "
              f"ne {out['per_week'][-1]['atc_ne']:.3f}")

    for k in ('atc_mc', 'atc_ne'):
        est = np.array([w[k] for w in out['per_week']])
        tru = np.array([w['true_acc'] for w in out['per_week']])
        out[f'{k}_mae'] = float(np.abs(est - tru).mean())
        out[f'{k}_bias'] = float((est - tru).mean())

    res, n_deg, n_heal = auroc_grid(
        {'atc_mc_local': np.stack(S_mc), 'atc_ne_local': np.stack(S_ne)},
        week_nums, iso)
    out['local'] = {k: v for k, v in res.items()}
    out['local']['n_degraded'], out['local']['n_healthy'] = n_deg, n_heal
    print(f"[atc] global MAE mc {out['atc_mc_mae']:.4f} ne {out['atc_ne_mae']:.4f}; "
          f"local AUROC mc {res['atc_mc_local']['auroc']:.3f} "
          f"ne {res['atc_ne_local']['auroc']:.3f}")

    json.dump(out, open(out_path, 'w'), indent=2)
    print(f"wrote {out_path}")


# ══════════════════════════════════════════════════════════════════════════
# C. FQ tie bootstrap (week-level, paired)
# ══════════════════════════════════════════════════════════════════════════
def run_bootstrap(out_path, n_boot=100_000, seed=0):
    out = {'n_boot': n_boot, 'unit': 'week (paired)', 'fq_start': FQ_START,
           'regimes': {}}
    for tag in ('w16', 'w1'):
        f = CRIT / f'medic_fullrlls_maintenance_{tag}.json'
        if not f.exists():
            out['regimes'][tag] = 'missing'
            continue
        d = json.load(open(f))
        weeks = np.array(d['weeks'])
        fq_weeks = [w for w in d['weeks'] if w >= FQ_START]
        medic = np.array([d['per_week']['medic'][str(w)] for w in fq_weeks])
        flat = np.array([d['per_week']['flat'][str(w)] for w in fq_weeks])
        # provenance guard: refuse to let a smoke run masquerade as the paper
        # CI -- record the source file's quick flag + summary anchors.
        quick = bool(d.get('config', {}).get('quick', False))
        src_summary = d.get('summary', {})
        diff = flat - medic                          # >0 means flat ahead
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
        boot = diff[idx].mean(axis=1)
        out['regimes'][tag] = dict(
            source_file=str(f.name), source_quick=quick,
            source_summary=src_summary,
            n_weeks=int(diff.size),
            medic_fq=float(medic.mean()), flat_fq=float(flat.mean()),
            diff_mean=float(diff.mean()),
            diff_ci95=[float(np.quantile(boot, .025)),
                       float(np.quantile(boot, .975))],
            p_diff_le_0=float((boot <= 0).mean()),
            weeks_flat_ahead=int((diff > 0).sum()),
            weeks_medic_ahead=int((diff < 0).sum()),
            per_week_diff=[float(x) for x in diff])
        r = out['regimes'][tag]
        print(f"[boot/{tag}] flat-medic = {r['diff_mean']:+.4f} "
              f"CI95 [{r['diff_ci95'][0]:+.4f}, {r['diff_ci95'][1]:+.4f}] "
              f"P(<=0)={r['p_diff_le_0']:.3f} "
              f"({r['weeks_flat_ahead']}/{r['n_weeks']} weeks flat ahead)")
    # caveat recorded in-file: weekly points share the accumulating bank, so
    # they are serially dependent; this CI treats weeks as exchangeable.
    out['caveat'] = ('week-level paired bootstrap; weeks share the accumulated '
                     'bank (serial dependence), flow-level bootstrap would '
                     'need per-flow preds (not saved by repair scripts)')
    json.dump(out, open(out_path, 'w'), indent=2)
    print(f"wrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=['all', 'conformal', 'atc', 'boot'],
                    default='all')
    args = ap.parse_args()
    CRIT.mkdir(parents=True, exist_ok=True)
    if args.part in ('all', 'boot'):
        run_bootstrap(CRIT / 'fq_tie_bootstrap.json')
    if args.part in ('all', 'atc'):
        run_atc(CRIT / 'atc_monitoring.json')
    if args.part in ('all', 'conformal'):
        run_conformal(CRIT / 'osr_conformal.json')


if __name__ == '__main__':
    main()
