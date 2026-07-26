#!/usr/bin/env python
"""
backbone_sanity_check.py -- EXHAUSTIVE sanity harness for the model-agnosticism
backbones (FS-Net / DF / Attn-ETC).

These packet-sequence trainings are error-prone and can fail SILENTLY (dead
model collapsed to one class, constant embeddings, wrong normalization, NaNs in
softmax, MEDIC that "recovers" nothing). Before we trust a model-agnostic claim
we run every check below and print PASS/FAIL + a machine-readable JSON verdict.

Usage
-----
  PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
  $PY scripts/analysis/backbone_sanity_check.py --tag fsnet
  $PY scripts/analysis/backbone_sanity_check.py --tag df
  $PY scripts/analysis/backbone_sanity_check.py --tag attn

  # positive-control smoke (inference checks only; no train/maint dirs):
  $PY scripts/analysis/backbone_sanity_check.py --tag control \
      --inf_dir results/inference_auditfix/week_16_vanilla_bs64 \
      --exp_dir '' --maint_json '' --min_week 16 --max_week 16

Defaults per tag (overridable via flags):
  fsnet -> exps/cesnet_fsnet_src16, results/inference/fsnet_source16,
           results/critics/backbone_fsnet_maintenance.json
  df    -> exps/cesnet_df_src16,    results/inference/df_source16,
           results/critics/backbone_df_maintenance.json
  attn  -> exps/cesnet_attn_src16,  results/inference/attn_source16,
           results/critics/backbone_attn_maintenance.json

Emits results/critics/backbone_<tag>_sanity.json and prints a final verdict block.
Exit code 0 iff SANITY PASS.
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

_root = Path(__file__).resolve().parents[2]

# canonical inference keys every per-week npz must carry
CANON_KEYS = {'true_labels', 'pred_labels', 'softmax', 'embeddings',
              'embedding_indices'}
NUM_CLASSES = 180
SOURCE_WEEK = 16
VAL_ACC_FLOOR = 0.30           # well above 1/180 ~= 0.0056 random
MIN_ROWS = 100                 # a week with fewer eval rows is suspect
COLLAPSE_FRAC = 0.95           # argmax on >95% same class => dead model
SUM_TOL = 1e-3                 # softmax rows must sum to 1 within this
ACC_BALLPARK_TOL = 0.30        # week-16 npz acc must be within this of val acc


DEFAULTS = {
    'fsnet': dict(exp_dir='exps/cesnet_fsnet_src16',
                  inf_dir='results/inference/fsnet_source16',
                  maint_json='results/critics/backbone_fsnet_maintenance.json'),
    'df':    dict(exp_dir='exps/cesnet_df_src16',
                  inf_dir='results/inference/df_source16',
                  maint_json='results/critics/backbone_df_maintenance.json'),
    'attn':  dict(exp_dir='exps/cesnet_attn_src16',
                  inf_dir='results/inference/attn_source16',
                  maint_json='results/critics/backbone_attn_maintenance.json'),
}


class Checker:
    """Accumulates named PASS/FAIL checks and prints them as it goes."""

    def __init__(self):
        self.results = []   # list of (name, passed, detail)

    def check(self, name, passed, detail=''):
        passed = bool(passed)
        self.results.append((name, passed, detail))
        mark = 'PASS' if passed else 'FAIL'
        line = f"  [{mark}] {name}"
        if detail:
            line += f"  --  {detail}"
        print(line)
        return passed

    def note(self, name, detail):
        """Informational only, never affects verdict."""
        print(f"  [note] {name}  --  {detail}")

    @property
    def n_failed(self):
        return sum(1 for _, p, _ in self.results if not p)

    @property
    def failed_names(self):
        return [n for n, p, _ in self.results if not p]

    def as_list(self):
        return [dict(name=n, passed=p, detail=d) for n, p, d in self.results]


# ----------------------------------------------------------------------------
# config helpers (fsnet/df use UPPER keys, attn uses lower keys)
# ----------------------------------------------------------------------------
def cfg_get(cfg, *names, default=None):
    """Case-insensitive multi-name lookup into a config dict."""
    low = {k.lower(): v for k, v in cfg.items()}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return default


def read_val_acc(exp_week_dir):
    """Best val accuracy as a FRACTION in [0,1].

    Sources tried in order: best_model.pth['val_acc'], history.json
    (list of {val:{acc}} or {val_accuracies}), plots/training_history.pth
    (val_accuracies). Stored values are percent (0-100) -> normalized.
    Returns (acc_or_None, source_str).
    """
    def norm(v):
        v = float(v)
        return v / 100.0 if v > 1.0 else v

    # 1) checkpoint
    ckpt = exp_week_dir / 'weights' / 'best_model.pth'
    if ckpt.exists():
        try:
            import torch
            c = torch.load(ckpt, map_location='cpu', weights_only=False)
            if isinstance(c, dict) and 'val_acc' in c:
                return norm(c['val_acc']), 'best_model.pth[val_acc]'
        except Exception as e:  # noqa
            pass

    # 2) history.json
    hj = exp_week_dir / 'history.json'
    if hj.exists():
        try:
            h = json.load(open(hj))
            vals = []
            if isinstance(h, list):
                for row in h:
                    v = row.get('val', {})
                    if isinstance(v, dict) and 'acc' in v:
                        vals.append(v['acc'])
            elif isinstance(h, dict) and 'val_accuracies' in h:
                vals = list(h['val_accuracies'])
            if vals:
                return norm(max(vals)), 'history.json'
        except Exception:
            pass

    # 3) plots/training_history.pth (df stores it here)
    th = exp_week_dir / 'plots' / 'training_history.pth'
    if th.exists():
        try:
            import torch
            h = torch.load(th, map_location='cpu', weights_only=False)
            if isinstance(h, dict) and h.get('val_accuracies'):
                return norm(max(h['val_accuracies'])), 'training_history.pth'
        except Exception:
            pass

    return None, 'none'


# ----------------------------------------------------------------------------
# TRAIN checks
# ----------------------------------------------------------------------------
def check_train(ck, exp_dir):
    print("\n--- TRAIN ---")
    if not exp_dir:
        ck.note('train.skipped', 'no --exp_dir given (control mode)')
        return None
    exp_dir = Path(exp_dir)
    wk = exp_dir / f'week_{SOURCE_WEEK}'
    ck.check('train.exp_week_dir_exists', wk.exists(), str(wk))

    ckpt = wk / 'weights' / 'best_model.pth'
    ck.check('train.best_model_checkpoint_exists', ckpt.exists(), str(ckpt))

    cfg_p = wk / 'config.json'
    cfg = {}
    if ck.check('train.config_exists', cfg_p.exists(), str(cfg_p)):
        try:
            cfg = json.load(open(cfg_p))
        except Exception as e:
            ck.check('train.config_parses', False, str(e))
    if cfg:
        seed = cfg_get(cfg, 'SEED', 'seed')
        ck.check('train.seed_is_42', seed == 42, f'SEED={seed}')
        wkidx = cfg_get(cfg, 'WEEK', 'week')
        ck.check('train.source_week_is_16', wkidx == SOURCE_WEEK,
                 f'WEEK={wkidx}')
        ncls = cfg_get(cfg, 'NUM_CLASSES', 'num_classes')
        ck.check('train.num_classes_is_180', ncls == NUM_CLASSES,
                 f'NUM_CLASSES={ncls}')

    val_acc, src = read_val_acc(wk)
    if val_acc is None:
        ck.check('train.val_acc_available', False, 'no train history/ckpt val_acc')
    else:
        ck.check('train.val_acc_above_floor', val_acc > VAL_ACC_FLOOR,
                 f'best val acc {val_acc:.4f} (floor {VAL_ACC_FLOOR}) [{src}]')
    return val_acc


# ----------------------------------------------------------------------------
# INFERENCE checks (the critical, error-prone stage)
# ----------------------------------------------------------------------------
def week_index_from_name(name):
    """WEEK-2022-16.npz -> 16 ; week_16.npz -> 16 ; else None.

    CESNET files are named WEEK-<year>-<week>; the LAST numeric token is the
    week index (the middle token 2022 is the year, not the week).
    """
    base = os.path.basename(name).replace('.npz', '')
    toks = [t for t in base.replace('-', '_').split('_') if t.isdigit()]
    if not toks:
        return None
    # drop a leading 4-digit year token if a smaller week token follows
    nums = [int(t) for t in toks]
    if len(nums) >= 2 and nums[-2] >= 2000:
        return nums[-1]
    return nums[-1]


def check_one_npz(ck, path, wk):
    """Run all per-week inference checks on a single npz. Prefix keys w/ week."""
    tag = f'w{wk:02d}'
    try:
        z = np.load(path)
    except Exception as e:
        ck.check(f'inf.{tag}.loads', False, str(e))
        return None

    keys = set(z.files)
    ck.check(f'inf.{tag}.canonical_keys',
             CANON_KEYS.issubset(keys),
             f'missing={sorted(CANON_KEYS - keys)}' if not CANON_KEYS.issubset(keys)
             else 'all present')
    if not CANON_KEYS.issubset(keys):
        return None

    t = z['true_labels']
    p = z['pred_labels']
    sm = z['softmax']
    emb = z['embeddings']
    ei = z['embedding_indices']

    n = len(t)
    ck.check(f'inf.{tag}.rows_reasonable', n > MIN_ROWS, f'n={n} (>{MIN_ROWS})')

    # length consistency: true/pred/softmax align to the FULL eval set;
    # embeddings are a subsample indexed by embedding_indices.
    ck.check(f'inf.{tag}.len_true_pred_softmax_match',
             len(p) == n and len(sm) == n,
             f'true={n} pred={len(p)} softmax={len(sm)}')
    ck.check(f'inf.{tag}.softmax_180_classes',
             sm.ndim == 2 and sm.shape[1] == NUM_CLASSES,
             f'softmax shape={sm.shape}')
    ck.check(f'inf.{tag}.embeddings_2d_dim_gt1',
             emb.ndim == 2 and emb.shape[1] > 1,
             f'embeddings shape={emb.shape}')
    ck.check(f'inf.{tag}.embedding_indices_align',
             len(ei) == len(emb) and (len(ei) == 0 or ei.max() < n),
             f'ei={len(ei)} emb={len(emb)} max_idx={int(ei.max()) if len(ei) else -1} n={n}')

    # NaN / Inf
    ck.check(f'inf.{tag}.softmax_finite', np.isfinite(sm).all(),
             'NaN/Inf in softmax' if not np.isfinite(sm).all() else 'clean')
    ck.check(f'inf.{tag}.embeddings_finite', np.isfinite(emb).all(),
             'NaN/Inf in embeddings' if not np.isfinite(emb).all() else 'clean')

    # softmax rows sum to 1 (only if finite, else meaningless)
    if np.isfinite(sm).all() and sm.shape[1] == NUM_CLASSES:
        rowsum = sm.sum(axis=1)
        maxdev = float(np.max(np.abs(rowsum - 1.0)))
        ck.check(f'inf.{tag}.softmax_rows_sum_1', maxdev < SUM_TOL,
                 f'max|sum-1|={maxdev:.2e} (tol {SUM_TOL})')

        # non-degenerate: argmax not collapsed onto a single class
        am = sm.argmax(axis=1)
        vals, counts = np.unique(am, return_counts=True)
        top_frac = float(counts.max() / len(am))
        ck.check(f'inf.{tag}.not_collapsed',
                 top_frac <= COLLAPSE_FRAC,
                 f'top-class share of argmax={top_frac:.3f} '
                 f'(<= {COLLAPSE_FRAC}); {len(vals)} distinct classes')

    # embeddings non-constant per dim (dead-embedding catcher)
    if emb.ndim == 2 and np.isfinite(emb).all() and len(emb) > 1:
        var = emb.var(axis=0)
        n_dead = int((var <= 0).sum())
        ck.check(f'inf.{tag}.embeddings_nonzero_var',
                 n_dead == 0,
                 f'{n_dead}/{emb.shape[1]} dims have zero variance')

    # true_labels in [0,180)
    if len(t):
        ok = int(t.min()) >= 0 and int(t.max()) < NUM_CLASSES
        ck.check(f'inf.{tag}.true_labels_in_range', ok,
                 f'range=[{int(t.min())},{int(t.max())}]')

    acc = float((t == p).mean()) if n else float('nan')
    ck.note(f'inf.{tag}.accuracy', f'{acc:.4f} on n={n}')
    return acc


def check_inference(ck, inf_dir, val_acc, min_week, max_week):
    print("\n--- INFERENCE ---")
    if not inf_dir:
        ck.note('inference.skipped', 'no --inf_dir given')
        return
    inf_dir = Path(inf_dir)
    if not ck.check('inf.dir_exists', inf_dir.exists(), str(inf_dir)):
        return

    npzs = sorted(glob.glob(str(inf_dir / '*.npz')))
    # map week index -> path, keep only weeks in [min_week, max_week]
    wk2path = {}
    for p in npzs:
        wk = week_index_from_name(p)
        if wk is not None and min_week <= wk <= max_week:
            wk2path[wk] = p

    expected = list(range(min_week, max_week + 1))
    present = sorted(wk2path)
    missing = [w for w in expected if w not in wk2path]
    ck.check('inf.all_weeks_present',
             len(missing) == 0,
             f'have {len(present)}/{len(expected)}; missing={missing}'
             if missing else f'all {len(expected)} weeks present')

    src_acc = None
    for wk in present:
        a = check_one_npz(ck, wk2path[wk], wk)
        if wk == SOURCE_WEEK:
            src_acc = a

    # cross-check source-week in-dist accuracy vs training val ballpark
    if src_acc is not None and val_acc is not None:
        dev = abs(src_acc - val_acc)
        ck.check('inf.source_week_acc_matches_val',
                 dev <= ACC_BALLPARK_TOL,
                 f'week-16 npz acc {src_acc:.4f} vs val {val_acc:.4f} '
                 f'|dev|={dev:.4f} (tol {ACC_BALLPARK_TOL})')
    elif src_acc is not None:
        ck.note('inf.source_week_acc', f'{src_acc:.4f} (no val to compare)')


# ----------------------------------------------------------------------------
# MAINTENANCE checks  (handles both json schemas: fsnet vs df/attn)
# ----------------------------------------------------------------------------
def parse_maint(j):
    """Normalize the two maintenance json schemas to a common view.

    Returns dict with:
      fq: {deployed, medic_narrow, medic_wide, retrain}  (final-quarter macro-F1)
      gap_closed_narrow: float
      per_week_flagged: {week: n_flagged}  (may be empty for fsnet)
      per_week_eval_ok: bool               (whether we can see eval-set sizes)
    """
    fq = {}
    gap_closed = float('nan')
    per_week_flagged = {}

    if 'final_quarter' in j:               # df / attn schema
        f = j['final_quarter']
        fq = dict(deployed=f.get('deployed'),
                  medic_narrow=f.get('medic_narrow'),
                  medic_wide=f.get('medic_wide'),
                  retrain=f.get('retrain'))
        gc = j.get('gap_closed_fq', {})
        gap_closed = gc.get('medic_narrow', float('nan'))
        for w, row in j.get('per_week', {}).items():
            if isinstance(row, dict) and 'n_flagged' in row:
                per_week_flagged[w] = row['n_flagged']

    elif 'fq' in j:                        # fsnet schema
        f = j['fq']
        fq = dict(deployed=f.get('deployed'),
                  medic_narrow=f.get('medic_narrow'),
                  medic_wide=f.get('medic_wide'),
                  retrain=f.get('retrain_oracle'))
        gap_closed = j.get('gap_closed', float('nan'))
        # fsnet curve has no per-week flagged counts; leave empty
    return dict(fq=fq, gap_closed_narrow=gap_closed,
                per_week_flagged=per_week_flagged)


def check_maintenance(ck, maint_json):
    print("\n--- MAINTENANCE ---")
    if not maint_json:
        ck.note('maintenance.skipped', 'no --maint_json given')
        return
    mp = Path(maint_json)
    if not ck.check('maint.json_exists', mp.exists(), str(mp)):
        return
    try:
        j = json.load(open(mp))
    except Exception as e:
        ck.check('maint.json_parses', False, str(e))
        return

    v = parse_maint(j)
    fq = v['fq']

    # all 4 arms present + numeric
    arms = ['deployed', 'medic_narrow', 'medic_wide', 'retrain']
    missing = [a for a in arms if fq.get(a) is None]
    ck.check('maint.all_four_arms_present', len(missing) == 0,
             f'missing arms={missing}' if missing else 'deployed/narrow/wide/retrain all present')
    if missing:
        return

    # FQ values in (0,1)
    for a in arms:
        val = fq[a]
        ok = isinstance(val, (int, float)) and 0.0 < val < 1.0
        ck.check(f'maint.{a}_fq_in_0_1', ok, f'{a}={val}')

    dep, nar, ret = fq['deployed'], fq['medic_narrow'], fq['retrain']

    # ordering sanity: deployed <= narrow <= retrain
    ck.check('maint.narrow_recovers_over_deployed',
             nar >= dep,
             f'deployed={dep:.4f} <= medic_narrow={nar:.4f}'
             if nar >= dep
             else f'NO RECOVERY: deployed={dep:.4f} >= medic_narrow={nar:.4f}')
    ck.check('maint.narrow_below_retrain_oracle',
             nar <= ret + 1e-6,
             f'medic_narrow={nar:.4f} <= retrain={ret:.4f}'
             if nar <= ret + 1e-6
             else f'narrow {nar:.4f} EXCEEDS oracle {ret:.4f}')
    ck.check('maint.oracle_above_deployed',
             ret >= dep,
             f'retrain={ret:.4f} >= deployed={dep:.4f}')

    # detector actually fired (some flagged app-weeks)
    pf = v['per_week_flagged']
    if pf:
        total_flagged = sum(int(x) for x in pf.values())
        ck.check('maint.detector_fired',
                 total_flagged > 0,
                 f'{total_flagged} total flagged (class,week) across '
                 f'{len(pf)} weeks')
    else:
        ck.note('maint.detector_fired',
                'per-week n_flagged not stored in this json schema; '
                'inferred from recovery gap instead')
        # fall back: if narrow strictly recovered, detector must have fired
        ck.check('maint.recovery_implies_detection',
                 nar > dep,
                 f'narrow {nar:.4f} vs deployed {dep:.4f} '
                 f'(strict recovery => detector fired)')

    gc = v['gap_closed_narrow']
    if isinstance(gc, (int, float)) and np.isfinite(gc):
        ck.note('maint.gap_closed', f'{gc*100:.1f}%')
    return v


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True,
                    help='fsnet|df|attn (or any label in control mode)')
    ap.add_argument('--exp_dir', default=None,
                    help="training exp dir (contains week_16/). '' to skip.")
    ap.add_argument('--inf_dir', default=None,
                    help="frozen-forward inference dir of per-week npz. '' to skip.")
    ap.add_argument('--maint_json', default=None,
                    help="MEDIC maintenance json. '' to skip.")
    ap.add_argument('--min_week', type=int, default=16)
    ap.add_argument('--max_week', type=int, default=52)
    ap.add_argument('--out', default=None,
                    help='machine-readable verdict json '
                         '(default results/critics/backbone_<tag>_sanity.json)')
    args = ap.parse_args()

    d = DEFAULTS.get(args.tag, {})
    exp_dir = args.exp_dir if args.exp_dir is not None else d.get('exp_dir', '')
    inf_dir = args.inf_dir if args.inf_dir is not None else d.get('inf_dir', '')
    maint_json = args.maint_json if args.maint_json is not None \
        else d.get('maint_json', '')

    print("=" * 72)
    print(f"BACKBONE SANITY CHECK: {args.tag}")
    print(f"  exp_dir    = {exp_dir or '(skip)'}")
    print(f"  inf_dir    = {inf_dir or '(skip)'}")
    print(f"  maint_json = {maint_json or '(skip)'}")
    print(f"  weeks      = {args.min_week}..{args.max_week}")
    print("=" * 72)

    ck = Checker()
    val_acc = check_train(ck, exp_dir)
    check_inference(ck, inf_dir, val_acc, args.min_week, args.max_week)
    check_maintenance(ck, maint_json)

    verdict = 'PASS' if ck.n_failed == 0 else 'FAIL'

    # recovery gap-closed for the headline line, if maintenance ran
    gap_closed_pct = None
    if maint_json and Path(maint_json).exists():
        try:
            v = parse_maint(json.load(open(maint_json)))
            g = v['gap_closed_narrow']
            if isinstance(g, (int, float)) and np.isfinite(g):
                gap_closed_pct = round(g * 100, 1)
        except Exception:
            pass

    print("\n" + "=" * 72)
    gc_str = f"{gap_closed_pct}%" if gap_closed_pct is not None else "n/a"
    print(f"BACKBONE {args.tag}: SANITY {verdict} -- "
          f"recovery gap-closed {gc_str}; "
          f"{ck.n_failed} failed checks: {ck.failed_names}")
    print("=" * 72)

    out = args.out or str(_root / 'results' / 'critics' /
                          f'backbone_{args.tag}_sanity.json')
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(
        tag=args.tag,
        verdict=verdict,
        n_failed=ck.n_failed,
        failed_checks=ck.failed_names,
        recovery_gap_closed_pct=gap_closed_pct,
        source_val_acc=val_acc,
        exp_dir=str(exp_dir), inf_dir=str(inf_dir),
        maint_json=str(maint_json),
        weeks=[args.min_week, args.max_week],
        checks=ck.as_list(),
    ), open(out, 'w'), indent=2)
    print(f"saved {out}")

    sys.exit(0 if verdict == 'PASS' else 1)


if __name__ == '__main__':
    main()
