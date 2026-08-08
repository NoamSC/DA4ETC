#!/usr/bin/env python
"""Three per-app flip-trigger DIAGNOSTICS on the two shipped MEDIC configs,
using the EXACT per-flow served-prediction macro-F1 metric from the paper harness.

Reuses perapp_flip_paper_numbers.py loading (build_config), served metric
(served_curve/active_set/macro_f1), and whole/fq window definitions.

Activation-week convention (matches flip_week in the harness):
  a_c in {17..53}; class c is ACTIVE in week w iff 17 <= a_c <= w.
  a_c = 53 (>52) means NEVER active -> stored as flip_week = -1.

Diagnostics:
  1) GLOBAL EARLY-GUARD: single global adopt week W* in 17..53 (all classes
     share a_c=W*). Sweep, report best-whole and best-FQ.
  2) PER-APP ADOPT-BY-DEADLINE: shipped commit-once winrate trigger
     (margin=0.10,h=1) then force-flip any not-yet-flipped app at deadline D.
     Sweep D in {28,32,36,40,44,52}.
  3) PER-APP EXACT-METRIC ORACLE CEILING via coordinate ascent over per-class
     activation weeks a_c in {17..53}, two objectives (WHOLE, FQ).
"""
import os, sys, json
from pathlib import Path
os.environ.setdefault('REPAIR_INF_DIR', 'results/inference/cesnet_mm_repro_w16_vanilla')
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
sys.path.insert(0, str(ROOT / 'scripts/scratch/flip_controller'))
import numpy as np
import perapp_flip_paper_numbers as H

N = H.N
WEEKS = H.WEEKS                      # 17..52
FQ_WEEKS = H.FQ_WEEKS                # 41..52
CONFIGS = list(H.CONFIGS.keys())     # ['degraded_K5', 'wide']
ACT_WEEKS = list(range(17, 54))      # 17..53 (53 = never)

OUT_JSON = ROOT / 'results/critics_repro/flip/perapp/trigger_diagnostics.json'

# always-MEDIC baselines (exact-metric harness numbers)
ALWAYS_MEDIC = {
    'degraded_K5': dict(whole=0.7883, fq=0.7569),
    'wide':        dict(whole=0.8086, fq=0.7858),
}


def a_to_flipweek(a):
    """activation-week array (17..53) -> harness flip_week (-1 for never)."""
    fw = np.asarray(a, dtype=int).copy()
    fw[fw > 52] = -1
    return fw


# ── precompute per (class, week) the served-prediction pieces so the oracle
#    coordinate-ascent can evaluate macro-F1 fast. We recompute served per week
#    from the current activation vector but only touch the changed class.
def precompute(per):
    """For each week w: mpred, spred, true, and boolean mask per class of which
    rows have mpred==c (so activating class c only changes those rows)."""
    P = {}
    for w in WEEKS:
        d = per[w]
        P[w] = dict(true=d['true'], mpred=d['mpred'], spred=d['spred'])
    return P


def served_pred_week(P, w, active_mask):
    """served pred vector for week w given boolean active_mask over classes."""
    d = P[w]
    inA = active_mask[d['mpred']]
    return np.where(inA, d['mpred'], d['spred'])


def week_f1(P, w, active_mask):
    d = P[w]
    served = served_pred_week(P, w, active_mask)
    return H.macro_f1(d['true'], served)


# ─────────────────────────────────────────────────────────────────────────────
# 1) GLOBAL EARLY-GUARD
# ─────────────────────────────────────────────────────────────────────────────
def global_early_guard(per):
    rows = []
    for Wstar in ACT_WEEKS:
        fw = a_to_flipweek(np.full(N, Wstar))
        cv = H.served_curve(per, fw)
        rows.append(dict(Wstar=Wstar, whole=H.whole(cv), fq=H.fq(cv)))
    best_whole = max(rows, key=lambda r: r['whole'])
    best_fq = max(rows, key=lambda r: r['fq'])
    return dict(sweep=rows, best_whole=best_whole, best_fq=best_fq)


# ─────────────────────────────────────────────────────────────────────────────
# 2) PER-APP ADOPT-BY-DEADLINE
# ─────────────────────────────────────────────────────────────────────────────
def adopt_by_deadline(per, wr, deadlines=(28, 32, 36, 40, 44, 52)):
    base_fw = H.flip_schedule(wr, margin=0.10, h=1)   # shipped simple trigger
    rows = []
    for D in deadlines:
        fw = base_fw.copy()
        # force-flip any not-yet-active-by-D app: set its flip_week to D
        # (never-flipped -1, or flipped after D) -> D
        force = (fw < 0) | (fw > D)
        fw[force] = D
        cv = H.served_curve(per, fw)
        rows.append(dict(D=D, whole=H.whole(cv), fq=H.fq(cv),
                         n_forced=int(force.sum())))
    return dict(base_trigger_flips=int((base_fw >= 0).sum()), rows=rows)


# ─────────────────────────────────────────────────────────────────────────────
# 3) PER-APP EXACT-METRIC ORACLE CEILING via coordinate ascent
#    Incremental confusion-count state so a single (class, week) activation
#    change only touches the rows where mpred==class, in the affected weeks.
# ─────────────────────────────────────────────────────────────────────────────
class OracleState:
    """Maintains per-week TP/FP/FN over 180 classes and the running mean-F1 for
    the objective weeks. Activation vector act[c] in {17..53}; class c contributes
    its MEDIC prediction in week w iff act[c] <= w (else its static prediction).

    For each week we track, per class c, the set of rows with mpred==c. Toggling
    act[c] across the boundary of week w moves those rows' served pred between
    spred (static) and c (medic). We update the confusion counts of the affected
    classes incrementally. Because only rows with mpred==c change, and they flip
    to/from predicting c, the FP/TP of class c and the FP/FN of the static-target
    classes are the only ones that move."""

    def __init__(self, P, wks):
        self.wks = list(wks)
        self.W = len(self.wks)
        # per week arrays
        self.tp = {w: np.zeros(N, dtype=np.int64) for w in self.wks}
        self.fp = {w: np.zeros(N, dtype=np.int64) for w in self.wks}
        self.fn = {w: np.zeros(N, dtype=np.int64) for w in self.wks}
        self.f1w = {w: 0.0 for w in self.wks}       # current macro-F1 for week
        # per week, per class: rows where mpred==c (true, spred at those rows)
        self.rows = {}      # (w) -> dict c -> (true_c[], spred_c[])
        self.true = {}
        self.spred = {}
        self.mpred = {}
        for w in self.wks:
            d = P[w]
            t, sp, mp = d['true'], d['spred'], d['mpred']
            self.true[w] = t; self.spred[w] = sp; self.mpred[w] = mp
            byc = {}
            for c in np.unique(mp):
                m = (mp == c)
                byc[int(c)] = (t[m], sp[m])
            self.rows[w] = byc
        # start state: all-never => served == static everywhere
        self.act = np.full(N, 53, dtype=int)
        for w in self.wks:
            self._init_week_static(w)
        self.obj = float(np.mean([self.f1w[w] for w in self.wks]))

    def _init_week_static(self, w):
        t, sp = self.true[w], self.spred[w]
        tp, fp, fn = self.tp[w], self.fp[w], self.fn[w]
        np.add.at(tp, sp[sp == t], 1)
        # fp: predicted sp but true != sp ; fn: true t but pred != t
        wrong = sp != t
        np.add.at(fp, sp[wrong], 1)
        np.add.at(fn, t[wrong], 1)
        self.f1w[w] = self._week_f1(w)

    def _week_f1(self, w):
        tp, fp, fn = self.tp[w], self.fp[w], self.fn[w]
        denom_p = tp + fp
        denom_r = tp + fn
        with np.errstate(divide='ignore', invalid='ignore'):
            prec = np.where(denom_p > 0, tp / denom_p, 0.0)
            rec = np.where(denom_r > 0, tp / denom_r, 0.0)
            s = prec + rec
            f1 = np.where(s > 0, 2 * prec * rec / s, 0.0)
        f1[(denom_p == 0) | (denom_r == 0)] = 0.0
        return float(f1.mean())

    def _apply_class_in_week(self, c, w, medic_on):
        """Set class c to medic (True) or static (False) in week w. Updates
        confusion counts for the affected rows (mpred==c) only."""
        byc = self.rows[w].get(c)
        if byc is None:
            return
        t_c, sp_c = byc                      # true, static-pred at rows mpred==c
        tp, fp, fn = self.tp[w], self.fp[w], self.fn[w]
        if medic_on:
            # rows switch from predicting sp_c to predicting c
            # remove old (static) contributions
            old_correct = (sp_c == t_c)
            np.add.at(tp, sp_c[old_correct], -1)
            wrong = ~old_correct
            np.add.at(fp, sp_c[wrong], -1)
            np.add.at(fn, t_c[wrong], -1)
            # add new (predict c) contributions
            new_correct = (t_c == c)
            tp[c] += int(new_correct.sum())
            fp[c] += int((~new_correct).sum())
            np.add.at(fn, t_c[~new_correct], 1)
        else:
            # rows switch from predicting c back to sp_c
            new_correct = (t_c == c)
            tp[c] -= int(new_correct.sum())
            fp[c] -= int((~new_correct).sum())
            np.add.at(fn, t_c[~new_correct], -1)
            old_correct = (sp_c == t_c)
            np.add.at(tp, sp_c[old_correct], 1)
            wrong = ~old_correct
            np.add.at(fp, sp_c[wrong], 1)
            np.add.at(fn, t_c[wrong], 1)

    def set_class(self, c, new_a):
        """Change act[c] to new_a, updating only weeks whose medic-on status for
        class c changes, and refresh the objective."""
        old_a = self.act[c]
        if new_a == old_a:
            return self.obj
        for w in self.wks:
            was_on = old_a <= w
            now_on = new_a <= w
            if was_on == now_on:
                continue
            self._apply_class_in_week(c, w, now_on)
            self.f1w[w] = self._week_f1(w)
        self.act[c] = new_a
        self.obj = float(np.mean([self.f1w[w] for w in self.wks]))
        return self.obj

    def trial(self, c, new_a):
        """Objective if we set act[c]=new_a, WITHOUT committing (restores)."""
        old_a = self.act[c]
        val = self.set_class(c, new_a)
        self.set_class(c, old_a)
        return val


def coord_ascent(P, wks, max_passes=50):
    """Start all-never (=static). Repeatedly find the single (class, week) change
    that most improves the mean-F1 over wks; apply it; loop until no gain."""
    S = OracleState(P, wks)
    cur = S.obj
    n_eval = 0
    for _ in range(max_passes):
        best_gain = 0.0
        best_move = None
        for c in range(N):
            cur_a = int(S.act[c])
            for a in ACT_WEEKS:
                if a == cur_a:
                    continue
                val = S.trial(c, a)
                n_eval += 1
                if val - cur > best_gain + 1e-12:
                    best_gain = val - cur
                    best_move = (c, a, val)
        if best_move is None:
            break
        c, a, val = best_move
        S.set_class(c, a)
        cur = S.obj
    act = S.act.copy()
    activated = act <= 52
    n_active = int(activated.sum())
    med_week = (float(np.median(act[activated])) if n_active else None)
    return act, cur, n_active, med_week, n_eval


def _objective_direct(per, act_vec, wks):
    """Independent full recompute via the harness served_curve, for verification."""
    fw = a_to_flipweek(act_vec)
    cv = H.served_curve(per, fw)
    return float(np.mean([cv[w] for w in wks]))


def oracle_ceiling(per):
    P = precompute(per)
    out = {}
    for obj_name, wks in (('whole', WEEKS), ('fq', FQ_WEEKS)):
        act, val, n_active, med_week, n_eval = coord_ascent(P, wks)
        # report BOTH whole and fq of the resulting activation vector, via the
        # independent harness path (cross-check against incremental state)
        w_val = _objective_direct(per, act, WEEKS)
        f_val = _objective_direct(per, act, FQ_WEEKS)
        chk = w_val if obj_name == 'whole' else f_val
        out[f'max_{obj_name}'] = dict(
            objective=obj_name, whole=w_val, fq=f_val,
            n_active=n_active, median_week=med_week, n_eval=n_eval,
            incremental_obj=val, recompute_match=bool(abs(val - chk) < 1e-9))
    return out


def main():
    st_pred, st_max, st_true = H.load_static_sub()
    result = {'meta': dict(weeks=WEEKS, fq_weeks=FQ_WEEKS,
                           always_medic=ALWAYS_MEDIC,
                           metric='jr.macro_f1_all all-180, per-flow paired'),
              'configs': {}}
    for cfg in CONFIGS:
        print(f'[{cfg}] building config...', flush=True)
        per = H.build_config(cfg, st_pred, st_max, st_true)
        wr = H.winrate_matrix(per)

        print(f'[{cfg}] (1) global early-guard...', flush=True)
        d1 = global_early_guard(per)
        print(f'[{cfg}] (2) adopt-by-deadline...', flush=True)
        d2 = adopt_by_deadline(per, wr)
        print(f'[{cfg}] (3) oracle ceiling (coord ascent)...', flush=True)
        d3 = oracle_ceiling(per)

        result['configs'][cfg] = dict(
            always_medic=ALWAYS_MEDIC[cfg],
            global_early_guard=d1,
            adopt_by_deadline=d2,
            oracle_ceiling=d3,
        )

        # console
        am = ALWAYS_MEDIC[cfg]
        print(f'\n=== {cfg} (always-MEDIC {am["whole"]:.4f}/{am["fq"]:.4f}) ===')
        bw, bf = d1['best_whole'], d1['best_fq']
        print(f"  (1) best-whole W*={bw['Wstar']} {bw['whole']:.4f}/{bw['fq']:.4f}")
        print(f"      best-fq    W*={bf['Wstar']} {bf['whole']:.4f}/{bf['fq']:.4f}")
        print("  (2) deadline  whole/fq:")
        for r in d2['rows']:
            print(f"      D={r['D']:2d}: {r['whole']:.4f}/{r['fq']:.4f} (forced {r['n_forced']})")
        mw, mf = d3['max_whole'], d3['max_fq']
        print(f"  (3) max-whole {mw['whole']:.4f}/{mw['fq']:.4f} nact={mw['n_active']} med_wk={mw['median_week']}")
        print(f"      max-fq    {mf['whole']:.4f}/{mf['fq']:.4f} nact={mf['n_active']} med_wk={mf['median_week']}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(OUT_JSON, 'w'), indent=2, default=float)
    print('\n[done] ->', OUT_JSON)


if __name__ == '__main__':
    main()
