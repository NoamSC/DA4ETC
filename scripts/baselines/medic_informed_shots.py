#!/usr/bin/env python
"""
CELL B of the budget-vs-selection 2x2: TARGETED spending + INFORMED selection.
==============================================================================

VERBATIM COPY of scripts/analysis/joint_repair_discriminative.py (the MEDIC
repair pipeline) with EXACTLY ONE design axis changed, marked [2x2 CELL B]:
the K flows bought for each flagged application are no longer an arbitrary
random draw among that application's current-week flows -- they are the K the
deployed model is MOST UNCERTAIN about (max prediction entropy of the cached
frozen softmax; deployment-legal: the operator labels flows from the flagged
region and triages by model uncertainty). Applied consistently to (a) the
current-week shots and (b) the paid-bank shots of previously-flagged
class-weeks (an informed operator would have bought entropy-selected flows in
those weeks too). Selection becomes deterministic; everything else (flags,
K=10, multinomial paid-bank head, head_cap, holdout, --fast, budget
accounting) is byte-identical to the MEDIC detv5 run.

Run (mirrors slurm_files/run_disc_detv5.slurm):
    python scripts/baselines/medic_informed_shots.py --decision multinomial --bank paid \
        --fast --shots current --holdout --K 10 --head_cap 150 \
        --flags results/detection_round2/flags_v5_week16.npz

Original header follows.
-----------------------------------------------------------------------------
Discriminative (anti-poaching) joint repair — the principled fix the bake-off pointed to.
=========================================================================================

The generative nearest-mean repair poaches the confuser (places c's prototype in the
confuser's region and grabs its samples). Here every FLAGGED class is decided by a
DISCRIMINATIVE boundary trained on its few shots (positive) vs a sample of all OTHER
classes' source-week embeddings (negative, which includes the confuser and the stable
classes) -- so it only claims the part of the region that is genuinely separable, and
cannot poach. Stable classes keep NCM. No score-scale mixing: a query goes to the
flagged class whose classifier is the most confident with P>0.5, else to its nearest
STABLE prototype.

Knobs (all retraining-free):
  --clf {lr,svm,svm_rbf}     per-(class/cluster) classifier (default lr)
  --feat {raw,protodist}     features: raw 600-d, or distance-to-each-source-prototype
                             (the "prototype-distance" map -- low-dim, encodes confuser geometry)
  --clusters K               cluster-as-class: split each flagged class into <=K clusters
                             (silhouette-chosen up to K), one boundary per cluster vs
                             background+siblings, class = union. K=1 disables (default 2).
Reports global & stable macro-F1 over 180 classes (joint, sees collateral). Compare to the
NCM joint baseline 0.6008 / stable +0.0112 (results/repair/joint_repair_allflagged_v01).

    python scripts/analysis/joint_repair_discriminative.py --clf lr --feat protodist --clusters 2 [--quick]
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts/analysis"))
import few_shot_repair_loop as F
import joint_repair_allflagged as jr
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

THR, N_MIN, REF_WEEK = jr.THR, jr.N_MIN, jr.REF_WEEK
EPS_HEALTHY, K, MIN_PER_CLASS = jr.EPS_HEALTHY, jr.K, jr.MIN_PER_CLASS
DELTA_DEG = 0.15
NEG = 3000

# [2x2 CELL B] deployed-model prediction entropy for each week's embedding
# subsample (rows aligned with jr.load_week / F.load_week_embeddings, which
# index true_labels/softmax with embedding_indices). This is the informed
# triage signal: cached FROZEN softmax, available in deployment at zero cost.
_ENT_CACHE = {}


def week_entropy(week):
    week = int(week)
    if week not in _ENT_CACHE:
        d = np.load(os.path.join(F.INF_DIR, f"WEEK-2022-{week:02d}.npz"))
        p = np.clip(d["softmax"][d["embedding_indices"]].astype(np.float64), 1e-12, 1.0)
        _ENT_CACHE[week] = -(p * np.log(p)).sum(1)
    return _ENT_CACHE[week]


def make_clf(kind, seed, C=1.0):
    if kind == 'lr':
        return LogisticRegression(max_iter=300, class_weight='balanced', C=C)
    if kind == 'svm':
        return SVC(kernel='linear', probability=True, class_weight='balanced', random_state=seed, C=C)
    if kind == 'svm_rbf':
        return SVC(kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=seed, C=C)
    raise ValueError(kind)


def kmeans(X, k, seed, iters=15):
    if X.shape[0] < k or k == 1:
        return np.zeros(X.shape[0], int), 1
    rng = np.random.RandomState(seed); cen = X[rng.choice(X.shape[0], k, replace=False)]
    a = np.zeros(X.shape[0], int)
    for _ in range(iters):
        d = ((X[:, None, :] - cen[None]) ** 2).sum(2); a = d.argmin(1)
        new = np.array([X[a == j].mean(0) if (a == j).any() else cen[j] for j in range(k)])
        if np.allclose(new, cen):
            break
        cen = new
    return a, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clf', choices=['lr', 'svm', 'svm_rbf'], default='lr')
    ap.add_argument('--feat', choices=['raw', 'protodist'], default='raw')
    ap.add_argument('--clusters', type=int, default=2)
    ap.add_argument('--decision', choices=['gate', 'multinomial'], default='gate',
                    help="gate: NCM + per-class boundary corrections (gate/promote). "
                         "multinomial: REPLACE the joint decision with one multinomial LR head "
                         "over all present classes, trained on the historical bank (recent prior "
                         "weeks, per-class cap) + the K current shots for flagged classes -- "
                         "resolves inter-class competition natively (frozen embedder, linear head).")
    ap.add_argument('--bank', choices=['oracle', 'paid', 'paid_evict'], default='paid',
                    help="multinomial training bank. oracle: TRUE labels of prior forward weeks "
                         "(NOT deployment-real; upper-bound reference only). paid: only labels a "
                         "deployed system has -- full source week + the K shots already paid for "
                         "at each previously-flagged class-week (same budget as the repair).")
    ap.add_argument('--head_weeks', type=int, default=3,
                    help="multinomial: # recent prior weeks (+source) for the bank (oracle mode; "
                         "paid mode uses ALL prior paid shots -- they are few)")
    ap.add_argument('--head_cap', type=int, default=300,
                    help="multinomial: max bank samples per class per week")
    ap.add_argument('--flags', default=None,
                    help="npz with an upgraded detector flag matrix {flags:[T,180], weeks:[T]} "
                         "(build_flags_v2.py). Overrides the R_corr>thr flagging everywhere "
                         "(current shots, paid bank, routing scope).")
    ap.add_argument('--route_mode', choices=['replace', 'union'], default='replace',
                    help="replace: the head OVERRIDES deployed predictions where degradation is "
                         "in play (can demote old-mode samples). union: deployed predictions "
                         "stand everywhere -- incl. the OLD mode of a bimodal teleport, which the "
                         "deployed model knows perfectly -- and the head only ADDS new-mode "
                         "claims (head says flagged-c, deployed said a non-flagged class). "
                         "Pair with --bank paid_evict: head learns ONLY the new mode.")
    ap.add_argument('--route', action='store_true',
                    help="multinomial: SELECTIVE ROUTING -- default to the deployed frozen "
                         "softmax head; use the refit head's prediction only where degradation "
                         "is in play (the sample's softmax-predicted class OR head-predicted "
                         "class is currently flagged). Keeps deployed performance on the "
                         "healthy bulk, head performance on the broken part.")
    ap.add_argument('--fast', action='store_true',
                    help="multinomial: warm-start the head across weeks/seeds (week-N coefs "
                         "initialize week-N+1; max_iter 30 after the first fit). ~10x faster; "
                         "the head barely changes between weeks so the optimum is adjacent.")
    ap.add_argument('--max_iter', type=int, default=200,
                    help="multinomial (non-fast path): LR max_iter for the fresh per-week "
                         "fit. Raise (e.g. 500) to guarantee convergence for --fast audits.")
    ap.add_argument('--C', type=float, default=1.0, help="LR/SVM inverse-reg (lower=more margin; helps at small K)")
    ap.add_argument('--recent_weeks', type=int, default=3, help="# of recent prior weeks for --neg recent_conf")
    ap.add_argument('--neg', choices=['background', 'confuser', 'confuser_bg',
                                      'allprior', 'allprior_conf', 'recent_conf'], default='background',
                    help="negatives: background (source-week other classes); confuser (source "
                         "confuser only); allprior (ALL non-c samples from ALL weeks < eval, "
                         "labeled -> clean+abundant); allprior_conf (the confuser class from all "
                         "prior weeks, + background). The 'allprior' modes turn the PU problem "
                         "into the oracle's clean 2-class problem.")
    ap.add_argument('--transductive', type=int, default=0,
                    help="self-training rounds: expand the K positive shots with high-confidence "
                         "(prob> tp_thr) UNLABELED eval-week samples in c's region, refit. Uses the "
                         "abundant current-week data to approach the oracle boundary from few labels.")
    ap.add_argument('--tp_thr', type=float, default=0.9, help="pseudo-label confidence for --transductive")
    ap.add_argument('--gate_calib', type=float, default=0.0,
                    help="if >0, per-class demote threshold = this percentile of the support "
                         "pool's own boundary-probs (keeps true-c-like samples, demotes only "
                         "samples LESS c-like than the real distribution). Overrides gate_thr.")
    ap.add_argument('--gate_scope', choices=['global', 'confuser'], default='global',
                    help="global: demote any boundary-rejected NCM-c query. confuser: demote "
                         "only those whose nearest-stable fallback IS c's confuser (surgical -- "
                         "leaves true-c elsewhere untouched, preserving stable classes)")
    ap.add_argument('--gate_thr', type=float, default=0.5,
                    help="demote an NCM-assigned-c query if its boundary prob < this "
                         "(lower = demote fewer -> preserve true-c recall & stable)")
    ap.add_argument('--promote_thr', type=float, default=None,
                    help="if set, reclaim a query currently on a NON-flagged class to "
                         "flagged c when c's boundary prob > this (recall promotion)")
    ap.add_argument('--K', type=int, default=None, help="few-shot labels per class (default jr.K=50)")
    ap.add_argument('--holdout', action='store_true',
                    help="hold out K current-week samples per class from EVAL in BOTH shot modes "
                         "(and require current>=K+20), so stale vs current is an apples-to-apples "
                         "comparison on the identical eval set.")
    ap.add_argument('--shots', choices=['stale', 'current'], default='stale',
                    help="stale: shots from EARLIER degraded weeks (source-week negatives). "
                         "current: label K CURRENT-eval-week samples of the class (held out from "
                         "eval, no leakage) with UNLABELED current-week traffic as negatives -- "
                         "the realistic operator protocol, matches the class's current distribution.")
    ap.add_argument('--out', default=None)
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    seeds = [jr.SEEDS[0]] if args.quick else jr.SEEDS
    pt = (f"_cal{args.gate_calib}" if args.gate_calib else f"_g{args.gate_thr}") \
        + (f"_p{args.promote_thr}" if args.promote_thr else "")
    pt += "" if args.neg == 'background' else f"_{args.neg}"
    pt += "" if args.gate_scope == 'global' else "_gscopeconf"
    pt += f"_t{args.transductive}" if args.transductive else ""
    Kval = args.K if args.K else K
    pt += f"_K{Kval}" if args.K else ""
    pt += f"_C{args.C}" if args.C != 1.0 else ""
    pt += "_cur" if args.shots == 'current' else ""
    pt += "_ho" if args.holdout else ""
    pt += "_detv2" if args.flags else ""
    pt += f"_head{args.head_weeks}w{args.head_cap}_{args.bank}" if args.decision == 'multinomial' else ""
    pt += ("_route" + ("U" if args.route_mode == "union" else "")) if args.route else ""
    pt += "_QUICK" if args.quick else ""   # quick smokes must NEVER share a path with full-year runs
    tag = f"INFORMEDSHOTS_{args.clf}_{args.feat}_c{args.clusters}{pt}"   # [2x2 CELL B] distinct tag
    out = args.out or os.path.join(ROOT, f"results/repair/medic_informed_shots_{tag}_v01/metrics.json")

    names = sorted(json.load(open(F.LABEL_MAP)).keys()); n_classes = len(names)
    P = np.load(jr.PANEL); wn = P['week_nums']; R = P['R_corr']; Nt = P['Ntrue']
    F1t = P['F1_true']; f1ref = P['f1_ref']; row_of = {int(wn[i]): i for i in range(len(wn))}

    src_emb, src_lab = jr.load_week(REF_WEEK)
    src_protos, src_counts = F.class_prototypes(src_emb, src_lab, n_classes)
    src_valid = src_counts > 0
    pv_idx = np.where(src_valid)[0]; Pv = src_protos[pv_idx]

    def feat(X):
        if args.feat == 'raw':
            return X
        d = (X * X).sum(1)[:, None] - 2 * X @ Pv.T + (Pv * Pv).sum(1)[None, :]
        return np.sqrt(np.maximum(d, 0))     # distance to each source prototype

    fwd_all = sorted(int(w) for w in wn if w > REF_WEEK and int(w) in row_of)
    fwd_weeks = fwd_all[1:3] if args.quick else fwd_all
    FV2 = None
    if args.flags:
        _f = np.load(args.flags)
        FV2 = {int(w): _f['flags'][i] for i, w in enumerate(_f['weeks'])}
        print(f"detector v2 flags loaded: {args.flags}", flush=True)

    def is_flagged(w, c):
        if FV2 is not None:
            return bool(FV2[w][c])
        return R[row_of[w], c] > THR and Nt[row_of[w], c] >= N_MIN

    flagged_weeks = {c: [w for w in fwd_all if is_flagged(w, c)]
                     for c in range(n_classes)} if FV2 is not None else \
        {c: [w for w in fwd_all if R[row_of[w], c] > THR and Nt[row_of[w], c] >= N_MIN]
                     for c in range(n_classes)}
    stable_classes = np.array([c for c in range(n_classes) if src_valid[c]
                               and all(not (R[row_of[w], c] > THR and Nt[row_of[w], c] >= N_MIN) for w in fwd_all)])
    all_classes = np.arange(n_classes)
    src_feat = feat(src_emb)   # for negatives
    # historical CLEAN negative bank: labeled samples across source + all forward weeks
    # (used by --neg allprior*, restricted per eval-week to weeks < w to avoid leakage).
    bank_f = bank_l = bank_w = None
    if args.neg in ('allprior', 'allprior_conf', 'recent_conf') or args.decision == 'multinomial':
        BE = [src_feat.astype(np.float32)]; BL = [src_lab.copy()]; BW = [np.full(len(src_lab), REF_WEEK)]
        for w in fwd_all:
            e, l = jr.load_week(w)
            BE.append(feat(e).astype(np.float32)); BL.append(l); BW.append(np.full(len(l), w))
        bank_f = np.vstack(BE); bank_l = np.concatenate(BL); bank_w = np.concatenate(BW)
        # [2x2 CELL B] deployed-softmax entropy aligned row-for-row with the bank
        bank_ent = np.concatenate([week_entropy(REF_WEEK)] + [week_entropy(w) for w in fwd_all])
        assert len(bank_ent) == len(bank_l)
        print(f"historical bank: {bank_f.shape[0]} samples over {len(fwd_all)+1} weeks", flush=True)

    gb, ga, sb, sa, sm = [], [], [], [], []
    rec_b = []
    for w in fwd_weeks:
        r = row_of[w]; flagged = [c for c in range(n_classes) if is_flagged(w, c)]
        emb_e, lab_e = jr.load_week(w); fe = feat(emb_e)
        _d = np.load(os.path.join(F.INF_DIR, f'WEEK-2022-{int(w):02d}.npz'))
        pred_e = _d['pred_labels'][_d['embedding_indices']].astype(int)  # deployed softmax head
        cur_ok = [c for c in flagged if (lab_e == c).sum() >= Kval + 20]
        if args.shots == 'stale':
            pools = {}
            for c in flagged:
                pool = jr.support_pool_degraded(c, w, flagged_weeks[c])
                if pool.shape[0] >= MIN_PER_CLASS and (not args.holdout or c in cur_ok):
                    pools[c] = pool
            repairable = list(pools)
        elif args.decision == 'multinomial':
            # COVERAGE FIX (loss-accounting L1): include EVERY flagged class with >=15 current
            # samples, labeling an ADAPTIVE K_c = min(K, n_c-10) (small classes get fewer shots
            # instead of none; their paid historical shots are in the bank regardless).
            repairable = [c for c in flagged if (lab_e == c).sum() >= 15]
        else:  # current: need enough current samples to label K AND leave >=20 for eval
            repairable = cur_ok
        base = F.ncm_predict(emb_e, src_protos, src_valid)   # source-only NCM (BEFORE)
        stable_mask = src_valid.copy(); stable_mask[flagged] = False
        nearest_stable = F.ncm_predict(emb_e, src_protos, stable_mask)
        negbank = src_feat[np.isin(src_lab, repairable, invert=True)]

        gb_w, sb_w, ga_w, sa_w, sm_w = [], [], [], [], []
        ab_w, aa_w = [], []  # plain accuracy (deployed/base BEFORE, post-repair AFTER)
        head_seeds = seeds[:2] if args.decision == 'multinomial' else seeds  # head fit is costly
        for seed in head_seeds:
            rng = np.random.default_rng(seed)
            held = np.zeros(len(emb_e), bool)   # current-shot samples, excluded from eval (no leakage)
            if args.decision == 'multinomial':
                # ---- ONE multinomial head over all present classes (frozen embedder) ----
                Xb, yb = [], []
                if args.bank == 'oracle':
                    prior_ws = [u for u in fwd_all if u < w][-args.head_weeks:] + [REF_WEEK]
                    sel = np.isin(bank_w, prior_ws)
                    for cc in np.unique(bank_l[sel]):
                        ii = np.where(sel & (bank_l == cc))[0]
                        ii = ii[rng.choice(len(ii), min(args.head_cap, len(ii)), replace=False)]
                        Xb.append(bank_f[ii]); yb.append(np.full(len(ii), cc))
                else:  # paid: source week + K shots per PREVIOUSLY-flagged class-week
                    # paid shots first (also tells us which classes have post-drift labels)
                    paid_rows = {}
                    for cc in range(n_classes):
                        rows = []
                        for u in flagged_weeks[cc]:
                            if u >= w:
                                break
                            ii = np.where((bank_w == u) & (bank_l == cc))[0]
                            if len(ii) == 0:
                                continue
                            # [2x2 CELL B] INFORMED paid shots: the K max-entropy flows of
                            # class cc in week u (deterministic per (class,week) -- the same
                            # flows an informed operator bought when week u was current).
                            rows.append(ii[np.argsort(-bank_ent[ii])[:min(Kval, len(ii))]])
                        if rows:
                            paid_rows[cc] = np.concatenate(rows)
                    sel = bank_w == REF_WEEK
                    for cc in np.unique(bank_l[sel]):
                        ii = np.where(sel & (bank_l == cc))[0]
                        cap = args.head_cap
                        if args.bank == 'paid_evict' and len(paid_rows.get(cc, ())) >= Kval:
                            # class has drifted AND has post-drift labels: its source-week
                            # samples encode the PRE-teleport distribution -> cap them to the
                            # paid mass instead of letting 150 stale rows outvote ~10 fresh ones
                            cap = min(cap, len(paid_rows[cc]))
                        ii = ii[rng.choice(len(ii), min(cap, len(ii)), replace=False)]
                        Xb.append(bank_f[ii]); yb.append(np.full(len(ii), cc))
                    for cc, ii in paid_rows.items():
                        Xb.append(bank_f[ii]); yb.append(np.full(len(ii), cc))
                # + adaptive-K current shots for each repairable (flagged) class, held out of eval
                ent_e = week_entropy(w)   # [2x2 CELL B]
                for c in repairable:
                    ci = np.where(lab_e == c)[0]
                    kc = min(Kval, max(5, len(ci) - 10))   # adaptive: small classes get fewer, not none
                    # [2x2 CELL B] INFORMED current shots: the kc flows of flagged class c
                    # the deployed model is most uncertain about (max softmax entropy),
                    # instead of the parent's arbitrary rng.choice.
                    sidx = ci[np.argsort(-ent_e[ci])[:kc]]
                    held[sidx] = True
                    Xb.append(feat(emb_e[sidx]).astype(np.float32)); yb.append(np.full(kc, c))
                Xb = np.vstack(Xb); yb = np.concatenate(yb)
                if args.clf == 'svm':   # max-margin head: LinearSVC (argmax only -> no Platt, fast)
                    from sklearn.svm import LinearSVC
                    clf = LinearSVC(C=args.C, class_weight='balanced', max_iter=3000).fit(Xb, yb)
                elif args.fast:
                    global _HEAD
                    try:
                        _HEAD
                    except NameError:
                        _HEAD = LogisticRegression(max_iter=200, C=args.C, class_weight='balanced',
                                                   solver='lbfgs', n_jobs=-1, warm_start=True)
                    clf = _HEAD
                    try:
                        clf.fit(Xb, yb)
                    except Exception:   # class-set changed -> cold restart once
                        _HEAD = LogisticRegression(max_iter=200, C=args.C, class_weight='balanced',
                                                   solver='lbfgs', n_jobs=-1, warm_start=True)
                        clf = _HEAD; clf.fit(Xb, yb)
                    clf.max_iter = 30   # subsequent weeks start from the adjacent optimum
                else:
                    clf = LogisticRegression(max_iter=args.max_iter, C=args.C, class_weight='balanced',
                                             solver='lbfgs', n_jobs=-1).fit(Xb, yb)
                pred = clf.predict(fe)
                if args.route:
                    fl = np.zeros(n_classes, bool); fl[flagged] = True
                    routed = pred_e.copy()
                    if args.route_mode == 'union':
                        # old mode: deployed keeps ALL its predictions (incl. flagged classes).
                        # new mode: head ADDS claims where deployed had a non-flagged class.
                        m = fl[pred] & ~fl[pred_e]
                        routed[m] = pred[m]
                    else:  # replace
                        use_head = fl[pred_e] | fl[pred]
                        routed[use_head] = pred[use_head]
                    pred = routed
                em = ~held
                gb_w.append(jr.macro_f1_all(lab_e[em], base[em], all_classes))
                sb_w.append(jr.macro_f1_all(lab_e[em], base[em], stable_classes))
                ga_w.append(jr.macro_f1_all(lab_e[em], pred[em], all_classes))
                sa_w.append(jr.macro_f1_all(lab_e[em], pred[em], stable_classes))
                # honest baseline: the DEPLOYED frozen softmax head on the same eval mask
                sm_w.append(jr.macro_f1_all(lab_e[em], pred_e[em], all_classes))
                ab_w.append(float(np.mean(pred_e[em] == lab_e[em])))
                aa_w.append(float(np.mean(pred[em] == lab_e[em])))
                continue
            rep = src_protos.copy(); rv = src_valid.copy(); clf_prob = {}; confuser = {}; thr_c = {}
            for c in repairable:
                if args.shots == 'stale':
                    pool = pools[c]; idx = rng.choice(len(pool), size=min(Kval, len(pool)), replace=False)
                    raw_shots = pool[idx]
                    if args.holdout:   # exclude K current samples from eval too (fair vs current mode)
                        ci = np.where(lab_e == c)[0]; held[ci[rng.choice(len(ci), Kval, replace=False)]] = True
                else:
                    ci = np.where(lab_e == c)[0]; sidx = ci[rng.choice(len(ci), Kval, replace=False)]
                    held[sidx] = True; raw_shots = emb_e[sidx]; pool = raw_shots
                rep[c] = raw_shots.mean(0); rv[c] = True
                shots = feat(raw_shots)
                a, kk = kmeans(shots, max(1, args.clusters), seed)
                # confuser = nearest OTHER valid source prototype to the swapped mean
                dd = ((src_protos - rep[c]) ** 2).sum(1)
                dd[~src_valid] = np.inf; dd[c] = np.inf
                conf = int(dd.argmin()); confuser[c] = conf
                if args.shots == 'current' and args.neg == 'background':
                    negi = rng.choice(len(emb_e), min(NEG, len(emb_e)), replace=False)
                    neg = fe[negi]   # UNLABELED current-week traffic as negatives (PU)
                elif args.neg == 'recent_conf':
                    # confuser from the RECENT prior weeks (close env) -- the confuser drifts too,
                    # so year-old negatives are stale. + a little background for one-vs-all safety.
                    prior_ws = [u for u in fwd_all if u < w][-args.recent_weeks:] + [REF_WEEK]
                    m = (bank_l == conf) & np.isin(bank_w, prior_ws)
                    if m.sum() < 20:
                        m = (bank_l == conf) & (bank_w < w)
                    pi = np.where(m)[0]
                    neg = bank_f[pi[rng.choice(len(pi), min(NEG, len(pi)), replace=False)]]
                    bm = np.where((bank_l != c) & (bank_l != conf) & np.isin(bank_w, prior_ws))[0]
                    if len(bm):
                        neg = np.vstack([neg, bank_f[bm[rng.choice(len(bm), min(1500, len(bm)), replace=False)]]])
                elif args.neg in ('allprior', 'allprior_conf'):
                    prior = bank_w < w   # only weeks BEFORE eval (no leakage)
                    if args.neg == 'allprior_conf':
                        m = prior & (bank_l == conf)
                        if m.sum() < 50:
                            m = prior & (bank_l != c)
                    else:
                        m = prior & (bank_l != c)
                    pi = np.where(m)[0]
                    negi = pi[rng.choice(len(pi), min(NEG, len(pi)), replace=False)]
                    neg = bank_f[negi]
                    if args.neg == 'allprior_conf':   # + some background for regularization
                        bm = np.where(prior & (bank_l != c) & (bank_l != conf))[0]
                        if len(bm):
                            bi = bm[rng.choice(len(bm), min(1000, len(bm)), replace=False)]
                            neg = np.vstack([neg, bank_f[bi]])
                elif args.neg == 'background':
                    negi = rng.choice(negbank.shape[0], min(NEG, negbank.shape[0]), replace=False)
                    neg = negbank[negi]
                else:
                    cn = src_feat[src_lab == conf]
                    if args.neg == 'confuser_bg':
                        bgi = rng.choice(negbank.shape[0], min(1000, negbank.shape[0]), replace=False)
                        neg = np.vstack([cn, negbank[bgi]]) if cn.shape[0] else negbank[bgi]
                    else:
                        neg = cn if cn.shape[0] >= 5 else negbank[rng.choice(negbank.shape[0], min(NEG, negbank.shape[0]), replace=False)]
                p_c = np.zeros(len(emb_e))
                pool_feat = feat(pool); p_pool = np.zeros(pool.shape[0])
                for j in range(kk):
                    pos0 = shots if (a == j).sum() < 2 else shots[a == j]
                    sib = shots[a != j]
                    Xn = np.vstack([neg, sib]) if sib.shape[0] else neg
                    pos = pos0
                    clf = None
                    for r in range(args.transductive + 1):
                        Xtr = np.vstack([pos, Xn]); ytr = np.r_[np.ones(len(pos)), np.zeros(len(Xn))]
                        try:
                            clf = make_clf(args.clf, seed, args.C).fit(Xtr, ytr)
                        except Exception:
                            clf = None; break
                        if r < args.transductive:
                            pe = clf.predict_proba(fe)[:, 1]
                            hi = np.argsort(-pe)[:min(500, (pe > args.tp_thr).sum())]
                            pos = np.vstack([pos0, fe[hi]]) if len(hi) else pos0  # seeds + high-conf unlabeled
                    if clf is not None:
                        p_c = np.maximum(p_c, clf.predict_proba(fe)[:, 1])
                        p_pool = np.maximum(p_pool, clf.predict_proba(pool_feat)[:, 1])
                clf_prob[c] = p_c
                thr_c[c] = float(np.percentile(p_pool, args.gate_calib)) if args.gate_calib else args.gate_thr
            pred = F.ncm_predict(emb_e, rep, rv)
            # PRECISION GATE: an NCM-assigned-c query REJECTED by c's boundary
            # (prob < gate_thr) is a poached confuser sample -> nearest STABLE prototype.
            for c in repairable:
                m = np.where(pred == c)[0]
                if len(m):
                    rej = clf_prob[c][m] < thr_c[c]
                    if args.gate_scope == 'confuser':
                        rej = rej & (nearest_stable[m] == confuser[c])
                    dem = m[rej]
                    pred[dem] = nearest_stable[dem]
            # RECALL PROMOTION (optional): a query on a NON-flagged class confidently
            # claimed by flagged c (prob > promote_thr) -> reclaim to c (highest wins).
            if args.promote_thr is not None:
                rep_set = set(repairable)
                on_other = np.array([p not in rep_set for p in pred])
                best = np.full(len(emb_e), args.promote_thr)
                for c in repairable:
                    cand = on_other & (clf_prob[c] > best)
                    pred[cand] = c; best[cand] = clf_prob[c][cand]
            em = ~held   # exclude the labeled current-week shots from eval (no leakage)
            gb_w.append(jr.macro_f1_all(lab_e[em], base[em], all_classes))
            sb_w.append(jr.macro_f1_all(lab_e[em], base[em], stable_classes))
            ga_w.append(jr.macro_f1_all(lab_e[em], pred[em], all_classes))
            sa_w.append(jr.macro_f1_all(lab_e[em], pred[em], stable_classes))
            ab_w.append(float(np.mean(base[em] == lab_e[em])))
            aa_w.append(float(np.mean(pred[em] == lab_e[em])))
        if sm_w:
            sm.append(float(np.mean(sm_w)))
        gb.append(float(np.mean(gb_w))); sb.append(float(np.mean(sb_w)))
        ga.append(float(np.mean(ga_w))); sa.append(float(np.mean(sa_w)))
        acc_seg = (f" | acc {np.mean(ab_w):.4f}->{np.mean(aa_w):.4f}" if ab_w else "")
        print(f"[wk {w:>2}] flagged={len(flagged):>3} rep={len(repairable):>3} | "
              f"globalF1 {np.mean(gb_w):.4f} -> {np.mean(ga_w):.4f} (Δ{np.mean(ga_w)-np.mean(gb_w):+.4f}) | "
              f"stable {np.mean(sb_w):.4f}->{np.mean(sa_w):.4f}{acc_seg}", flush=True)

    res = dict(experiment=f"discriminative_joint_repair:{tag}", source_week=REF_WEEK,
               clf=args.clf, feat=args.feat, clusters=args.clusters,
               year_mean=dict(
                   global_macroF1_180_before={'mean': float(np.nanmean(gb))},
                   global_macroF1_180_after_disc={'mean': float(np.nanmean(ga))},
                   delta_global=float(np.nanmean(ga) - np.nanmean(gb)),
                   stable_macroF1_before={'mean': float(np.nanmean(sb))},
                   stable_macroF1_after_disc={'mean': float(np.nanmean(sa))},
                   delta_stable=float(np.nanmean(sa) - np.nanmean(sb))))
    if sm:
        res['year_mean']['frozen_softmax_macroF1'] = {'mean': float(np.nanmean(sm))}
        res['year_mean']['delta_vs_frozen_softmax'] = float(np.nanmean(ga) - np.nanmean(sm))
    Path(out).parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(out, 'w'), indent=2)
    print(f"\n[{tag}] GLOBAL {np.nanmean(gb):.4f} -> {np.nanmean(ga):.4f} (Δ{np.nanmean(ga)-np.nanmean(gb):+.4f}) | "
          f"STABLE {np.nanmean(sb):.4f} -> {np.nanmean(sa):.4f} (Δ{np.nanmean(sa)-np.nanmean(sb):+.4f})")
    if sm:
        print(f"vs DEPLOYED frozen-softmax head {np.nanmean(sm):.4f}: Δ{np.nanmean(ga)-np.nanmean(sm):+.4f}")
    print(f"NCM joint baseline: GLOBAL 0.5603->0.6008 (+0.0405) STABLE +0.0112  | -> {out}")


if __name__ == '__main__':
    main()
