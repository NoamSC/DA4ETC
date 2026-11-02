#!/usr/bin/env python
"""
adwin_repair -- ADWIN adaptive-windowing of the label bank (Bifet & Gavalda, SDM'07),
the principled version of the jump-and-stay fixed-window sweep.
====================================================================================

MOTIVATION. jumpstay_repair's oracle_windowed used FIXED windows (W=5/10/20), all
BELOW accumulate (0.670-0.679 vs 0.702) because a fixed window over-forgets valid
POST-jump labels. ADWIN fixes this per application: it monitors the app's per-week
degradation signal, detects the change point, and drops ONLY the pre-jump labels
while keeping everything after -- so an app that jumped once and stayed keeps its
whole post-jump history (like accumulate), while an app that drifts again forgets
only the stale pre-drift shots (like a window). Adaptive, not fixed.

ARMS (canonical P2: all-180 macro-F1, FQ 41-52, K=10, source cap 150/app):
  accumulate_oracle    oracle flags, keep ALL prior flagged shots (in-run reference).
  adwin_oracle_dNN     oracle flags; per-app ADWIN over the oracle f1_true stream sets
                       the retained window; keep flagged shots u >= window_start(c,w).
                       delta sweep (ADWIN confidence): 0.01 / 0.1.
  adwin_bbse_d10       DEPLOYABLE: BBSE-panel flags; per-app ADWIN over the BBSE
                       R_corr stream (the detector's own signal). delta 0.1.

Compare to jumpstay_repair.json references: accumulate 0.702, fixed-window 0.670-0.679,
quarterly_refresh 0.698, flat 0.727.

OUTPUT: results/critics/adwin_repair.json
RUN (CPU, slurm cpu-killable NO gres):
  python scripts/analysis/adwin_repair.py            # full weeks 17-52
  python scripts/analysis/adwin_repair.py --quick    # 2-week smoke 42,48
"""
import argparse, json, math, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'))
os.environ.setdefault('JR_REF_WEEK', '16')
INF_DIR = os.environ['REPAIR_INF_DIR']

import repair_core as rc
import jumpstay_repair as JS
from joblib import Parallel, delayed

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ_START = rc.FQ_START; K = rc.K; CAP = rc.HEAD_CAP
SEED = rc.SEL_SEED


# --------------------------------------------------------------------------- #
# ADWIN (exact, O(n^2) per update -- fine for <=52 weekly points per app).
# Tracks parallel week labels so window_start() returns the retained start WEEK.
# --------------------------------------------------------------------------- #
class ADWIN:
    def __init__(self, delta=0.1):
        self.delta = delta
        self.vals = []      # values, oldest first
        self.weeks = []     # parallel week ids

    def add(self, week, x):
        self.vals.append(float(x)); self.weeks.append(int(week))
        while self._shrink():
            pass

    def _shrink(self):
        n = len(self.vals)
        if n < 2:
            return False
        arr = np.asarray(self.vals)
        total = float(arr.sum())
        var = float(arr.var()) if n > 1 else 0.0
        s0 = 0.0
        for i in range(1, n):
            s0 += self.vals[i - 1]
            n0, n1 = i, n - i
            m0, m1 = s0 / n0, (total - s0) / n1
            m = 1.0 / (1.0 / n0 + 1.0 / n1)          # harmonic mean of sub-window sizes
            dp = self.delta / n
            # Variance-based cut (Bifet ADWIN2 eps_cut). The additive Hoeffding term
            # (2/3m)ln(2/dp) is dropped: on a ~30-point weekly stream it dominates
            # (eps~0.7) and nothing ever triggers; the variance term is the operative
            # part for short streams. delta stays the sensitivity knob.
            eps = math.sqrt((2.0 / m) * var * math.log(2.0 / dp))
            if abs(m0 - m1) > eps:
                self.vals = self.vals[i:]; self.weeks = self.weeks[i:]
                return True
        return False

    def window_start(self):
        return self.weeks[0] if self.weeks else None


def adwin_starts(signal_c, delta):
    """signal_c: {week: value} chronological. Returns {week: window_start_week_after_processing}."""
    ad = ADWIN(delta); starts = {}
    for wk in sorted(signal_c):
        ad.add(wk, signal_c[wk])
        starts[wk] = ad.window_start()
    return starts


def window_start_at(starts_c, present_sorted, w, default):
    prev = [u for u in present_sorted if u < w]
    return starts_c.get(prev[-1], default) if prev else default


# --------------------------------------------------------------------------- #
# Oracle flags + per-week f1_true signal (present = Ntrue>=N_MIN) in one pass.
# --------------------------------------------------------------------------- #
def build_oracle_flags_signal(fwd_weeks):
    dref = np.load(os.path.join(INF_DIR, f'WEEK-2022-{REF:02d}.npz'))
    f1_ref = JS._per_class_f1_full(dref['true_labels'].astype(np.int64),
                                   dref['pred_labels'].astype(np.int64))
    per_week = {}; sig = {c: {} for c in range(N)}
    for w in fwd_weeks:
        d = np.load(os.path.join(INF_DIR, f'WEEK-2022-{w:02d}.npz'))
        true = d['true_labels'].astype(np.int64); pred = d['pred_labels'].astype(np.int64)
        f1t = JS._per_class_f1_full(true, pred)
        ntrue = np.bincount(true, minlength=N)
        present = (ntrue >= JS.N_MIN) & np.isfinite(f1_ref) & (f1_ref > 0)
        per_week[w] = set(int(c) for c in np.where(present & (f1_ref - f1t > JS.DELTA_DEG))[0])
        for c in np.where(present)[0]:
            sig[int(c)][int(w)] = float(f1t[c])
    flags = {c: sorted(w for w in fwd_weeks if c in per_week[w]) for c in range(N)}
    return flags, per_week, sig


def build_bbse_signal(panel, fwd_weeks):
    """BBSE R_corr per-week signal per app (present = Nt>=N_MIN)."""
    R, Nt, row_of = panel['R'], panel['Nt'], panel['row_of']
    sig = {c: {} for c in range(N)}
    for w in fwd_weeks:
        if w not in row_of:
            continue
        r = row_of[w]
        for c in range(N):
            if Nt[r, c] >= rc.N_MIN and np.isfinite(R[r, c]):
                sig[c][int(w)] = float(R[r, c])
    return sig


# --------------------------------------------------------------------------- #
# prep: assemble source + ADWIN-windowed paid shots + current held shots.
# --------------------------------------------------------------------------- #
def _assemble(w, flags, flagged_now, emb_e, lab_e, held, shots, repairable,
              starts_by_app, present_by_app, bank_f, bank_idx, src_by_class, cap, seed):
    Xb, yb = rc._source_rows(src_by_class, bank_f, cap, seed)
    for cc in range(N):
        fw = flags[cc]
        if not fw:
            continue
        lo = window_start_at(starts_by_app.get(cc, {}), present_by_app.get(cc, []), w, REF + 1)
        rows = []
        for u in fw:
            if u >= w:
                break
            if u < lo:                        # pre-change -> ADWIN forgets it
                continue
            ps = JS._paid_shots(bank_idx, bank_f, cc, u, K)
            if ps is not None:
                rows.append(ps)
        if rows:
            r = np.vstack(rows); Xb.append(r); yb.append(np.full(len(r), cc))
    for c, sidx in shots.items():
        Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(len(sidx), c))
    return rc._finalize(w, Xb, yb, emb_e, lab_e, held, len(repairable))


def prep_oracle(w, flags, per_week, starts_by_app, present_by_app, ctx, cap, seed, accumulate=False):
    flagged_now = per_week.get(w, set())
    emb_e, lab_e, held, repairable, shots = JS.oracle_eval_split(w, flagged_now, K, seed)
    sba = {c: {} for c in range(N)} if accumulate else starts_by_app   # accumulate == never shrink
    return _assemble(w, flags, flagged_now, emb_e, lab_e, held, shots, repairable,
                     sba, present_by_app, ctx['bank_f'], ctx['bank_idx'], ctx['src_by_class'], cap, seed)


def prep_bbse(w, panel, starts_by_app, present_by_app, ctx, cap, seed):
    emb_e, lab_e, held, repairable, shots = rc.eval_split(panel, w, K, seed)
    flags = panel['flagged_weeks']
    return _assemble(w, flags, set(repairable), emb_e, lab_e, held, shots, repairable,
                     starts_by_app, present_by_app, ctx['bank_f'], ctx['bank_idx'], ctx['src_by_class'], cap, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--head_max_iter', type=int, default=200)
    ap.add_argument('--out_json', default='results/critics/adwin_repair.json')
    args = ap.parse_args()
    weeks = [42, 48] if args.quick else list(range(17, 53))

    print('[ctx] building bank + panel ...', flush=True)
    ctx = rc.build_context(quick=False)
    panel = ctx['panel']
    fwd_all = panel['fwd_all']

    print('[oracle] flags + f1_true signal ...', flush=True)
    oflags, o_per_week, o_sig = build_oracle_flags_signal(fwd_all)
    o_present = {c: sorted(o_sig[c]) for c in range(N)}
    print('[bbse] R_corr signal ...', flush=True)
    b_sig = build_bbse_signal(panel, fwd_all)
    b_present = {c: sorted(b_sig[c]) for c in range(N)}

    def starts(sig, delta):
        return {c: adwin_starts(sig[c], delta) for c in range(N) if sig[c]}

    DELTAS = (0.1, 0.3, 0.6)                       # larger delta -> more sensitive (more forgetting)
    o_starts = {dl: starts(o_sig, dl) for dl in DELTAS}
    b_starts = starts(b_sig, 0.3)

    # ADWIN diagnostics: retained-fraction of history, over DEGRADED (ever-flagged) apps
    degraded = [c for c in range(N) if oflags[c]]
    for dl in DELTAS:
        fr = []
        for c in degraded:
            pw = o_present[c]
            if len(pw) >= 3:
                st = o_starts[dl].get(c, {}).get(pw[-1], pw[0])
                fr.append(sum(1 for u in pw if u >= st) / len(pw))
        print(f'[adwin] oracle d{dl}: degraded-app mean retained-fraction = '
              f'{np.mean(fr):.3f} (n_deg={len(fr)})', flush=True)

    def run(prep_list, label):
        res = Parallel(n_jobs=args.n_jobs, backend='loky')(
            delayed(rc.fit_eval_lr)(p, args.head_max_iter) for p in prep_list)
        curve = {w: v for w, v, _ in res}
        fq = np.mean([curve[w] for w in weeks if w >= FQ_START])
        print(f'[{label}] FQ={fq:.4f}', flush=True)
        return curve, float(fq)

    arms = {}
    # accumulate reference
    pl = [prep_oracle(w, oflags, o_per_week, None, o_present, ctx, CAP, SEED, accumulate=True) for w in weeks]
    arms['accumulate_oracle'] = run(pl, 'accumulate_oracle')
    # adwin oracle delta sweep
    for dl in DELTAS:
        pl = [prep_oracle(w, oflags, o_per_week, o_starts[dl], o_present, ctx, CAP, SEED) for w in weeks]
        arms[f'adwin_oracle_d{int(dl*100):02d}'] = run(pl, f'adwin_oracle_d{dl}')
    # adwin bbse (deployable, delta 0.3)
    pl = [prep_bbse(w, panel, b_starts, b_present, ctx, CAP, SEED) for w in weeks]
    arms['adwin_bbse_d30'] = run(pl, 'adwin_bbse_d30')

    out = dict(config=dict(inference_dir=INF_DIR, ref_week=REF, K=K, head_cap=CAP,
                           protocol='P2 all-180 macro-F1, FQ 41-52, ORACLE f1_true / BBSE R_corr ADWIN signal',
                           references=dict(accumulate=0.702, fixed_window_5_10_20=[0.670, 0.673, 0.679],
                                           quarterly=0.698, flat=0.727, targeted_medic=0.670),
                           adwin_oracle_d0p1_mean_retained_fraction=float(np.mean(widths))),
               summary={k: dict(final_quarter=v[1],
                                whole=float(np.mean([v[0][w] for w in weeks]))) for k, v in arms.items()},
               per_week={k: {str(w): v[0][w] for w in weeks} for k, v in arms.items()})
    (ROOT / 'results/critics').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / args.out_json, 'w'), indent=2)
    print('\n==== FQ (41-52) macro-F1 ====')
    print(f'  {"accumulate (ref)":22s} 0.7019')
    print(f'  {"fixed-window (ref)":22s} 0.670-0.679')
    print(f'  {"quarterly (ref)":22s} 0.6980')
    for k, v in arms.items():
        print(f'  {k:22s} FQ {v[1]:.4f}')
    print(f'[json] -> {args.out_json}')


if __name__ == '__main__':
    main()
