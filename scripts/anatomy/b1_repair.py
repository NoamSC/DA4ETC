#!/usr/bin/env python
"""B1 repair on CESNET-QUICEXT-25: the lab-labels recipe (docs/results/LAB_LABELS_SUMMARY.md)
ported to QUIC through a wrapper (the TLS helpers hard-code 180 classes; their math is copied
here with N = 50).

Protocol (as TLS defaults unless noted):
  - frozen source 2024-W41; forward weeks = the 30 used weeks (excluded: 2024-W22/W23 ramp-up,
    2024-W44, 2024-W50, 2025-W11 outages); FQ = the last 12 used weeks; lag 1 (week w's head uses
    recordings from earlier used weeks); recordings accumulate (no window); cold refit per week.
  - pool = the 1/10 embedding subsample of each week's TEST split, rows of the 50 apps;
    evaluation = all pool rows of week w (lag 1: nothing held out); macro-F1 over the 50 apps
    (an app with no eval rows scores 0, TLS convention).
  - lab recording: scripts/analysis/lab_labels.record_app imported read-only; session cell =
    client x DST_ASN x day with the TLS widening ladder; client = FP_EXT (sorted TLS extension
    types; QUICEXT-25 has no client IPs and user agents are empty) -> much coarser than one machine.
    All apps, equal split, K flows x S sessions per app per used week.
  - bank = source rows (150/app, seed 1, source pool) + accumulated recordings.
  - refit head: balanced logistic regression (sklearn lbfgs, 200 iterations) on embeddings;
    priors at inference: none / BBSE (val = 80/app source pool rows, seed 7; pi_s = bank counts)
    / frozen source prior. The recipe = BBSE.
  - network heads (TLS Phase 3 HP): class-balanced sampling, batch 256, Adam, early stopping on a
    10% split of the bank, best-val checkpoint; ft = all layers from the source checkpoint, lr 1e-4,
    <= 8 epochs, patience 3; scratch = random init, lr 3e-3 cosine, <= 30 epochs, patience 5;
    one epoch = len(bank) balanced draws.
Modes: --build_pool | --supply | --refit --K 5 --S 1 --seeds 0,1,2 | --net {ft,scratch} --K k --S s --seed 0
  --refit --schedule even|tv|conf|oracle|weekly --n_rec n: record in n of the used weeks (first forward week always; the last
  serves no scored week), score every forward week after the first (whole year) and FQ. even = every 30/n used weeks (n 15/8/4 =
  every 2/4/8); tv / conf = the n-1 weeks with the largest label-free change of the predicted app mix / drop of the mean
  max-softmax (p16_detector.json, whole year's scores in view: upper bound for a trigger on that score); oracle = the n-1 weeks with the most gated steps (hindsight,
  ties by the score); weekly = every week; causal = first week + the weeks the p16 trigger fires (mean max-softmax drop above
  the largest pre-deployment drop; no look-ahead), n = 1 + fires; random --draw d = first week + n-1 random weeks (chance
  baseline for any WHEN rule; the summary pools the draws). Output refit_K<K>_S<S>_seed<s>_sch<name><n>.json; --sched_summary collects them
  (3-seed means, src_frozen_unif_s = the R4 headline prior) into repair/schedules_summary.json.
Outputs: results/anatomy/quic/repair/*.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, HERE)
sys.path.insert(0, f'{ROOT}/scripts/analysis')
sys.path.insert(0, ROOT)
import quic_data as Q  # noqa: E402
import lab_labels as LL  # noqa: E402  (read-only import of the other agent's module)

B = f'{ROOT}/results/anatomy'
PD = f'{B}/quic/repair_pool'
OUT = f'{B}/quic/repair'
RUN = Q.SRC_RUN
SRC = '2024-W41'
LIMITS = 'client+asn+day'
K_MAX = 1_000_000
HP = {'ft': dict(lr=1e-4, epochs=8, patience=3), 'scratch': dict(lr=3e-3, epochs=30, patience=5)}
BATCH = 256


def meta_info():
    r = json.load(open(f'{B}/b1_quic_anatomy.json'))
    classes = r['classes']
    fwd = r['forward_weeks']
    fq = json.load(open(f'{B}/quic/fq_weeks.json'))
    return classes, fwd, fq


# ----------------------------------------------------------------------------- pool
def build_pool(weeks, classes):
    os.makedirs(PD, exist_ok=True)
    c2i = {c: i for i, c in enumerate(classes)}
    st = dict(np.load(f'{B}/quic/{RUN}/norm_stats.npz', allow_pickle=True))
    for w in weeks:
        if os.path.exists(f'{PD}/{w}.npz') and os.path.exists(f'{PD}/{w}_inputs.npz'):
            continue
        z = np.load(f'{B}/quic/infer_{RUN}/{w}.npz')
        ei = z['embedding_indices']
        lab = pd.read_parquet(f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/{w}.parquet')
        lab = lab[lab.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
        app = pd.Series(z['rowkey'][ei]).map(lab).to_numpy()
        keep = np.isin(app, classes)
        pos = ei[keep]
        t = pq.read_table(f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks/{w}/test.parquet', columns=['FP_EXT', 'DST_ASN', 'TIME_FIRST'])
        fp = t['FP_EXT'].to_numpy()[pos]
        asn = t['DST_ASN'].to_numpy()[pos]
        day = pd.Series(t['TIME_FIRST'].to_numpy()[pos]).dt.strftime('%Y%m%d').astype(int).to_numpy()
        y = np.array([c2i[a] for a in app[keep]], np.int64)
        np.savez(f'{PD}/{w}.npz', pos=pos, emb=z['embeddings'][keep], lab=y, pred=z['pred'][pos].astype(np.int64))
        if os.path.exists(f'{PD}/{w}_inputs.npz'):      # meta + normalized inputs do not depend on the model (same norm stats)
            continue
        np.savez(f'{PD}/{w}_meta.npz', label=y, src_ip=np.array([''] * len(y)),
                 tls_ja3=np.array([f'{int(v) & 0xffffffffffff:012x}' for v in fp]), dst_asn=asn, day=day)
        d = Q.load_split(f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks/{w}/test.parquet', meta=False)
        p, f = Q.normalize(d['ppi'][pos], d['fs'][pos], st)
        np.savez(f'{PD}/{w}_inputs.npz', ppi=p, fs=f)
        print(w, 'pool rows', len(y), flush=True)


def load_pool(w):
    return dict(np.load(f'{PD}/{w}.npz'))


def week_meta(w):
    return LL.WeekMeta(f'{PD}/{w}_meta.npz', load_pool(w)['lab'])


# ----------------------------------------------------------------------------- recording
def record(weeks, N, K, S, seed):
    rec, log = {}, {}
    for ui, u in enumerate(weeks):
        m = week_meta(u)
        rows, req, obt = [], 0, 0
        for c in range(N):
            rng = np.random.default_rng([seed, ui, c])
            r, lg = LL.record_app(m, c, K * S, S, LIMITS, rng)
            req += min(K * S, K_MAX)
            obt += len(r)
            if len(r):
                rows.append(r)
        r = np.concatenate(rows) if rows else np.empty(0, np.int64)
        rec[u] = r
        log[u] = dict(requested=req, obtained=obt)
    return rec, log


def src_val_rows(lab_src, N, src_cap=150):
    def draw(cap, seed):
        if cap == 'all':                         # N40 bank-size ablation: every source-pool row
            return np.arange(len(lab_src))
        rng = np.random.default_rng(seed)
        out = []
        for c in np.unique(lab_src):
            ii = np.where(lab_src == c)[0]
            out.append(ii[rng.choice(len(ii), min(cap, len(ii)), replace=False)])
        return np.concatenate(out)
    return draw(src_cap if src_cap == 'all' else int(src_cap), 1), draw(80, 7)


# ----------------------------------------------------------------------------- metrics / priors
def macro_f1(y, p, N):
    tp = np.bincount(y[y == p], minlength=N)[:N].astype(float)
    npred = np.bincount(p, minlength=N)[:N]
    nt = np.bincount(y, minlength=N)[:N]
    den = npred + nt
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


def per_class_f1(y, p, N):
    tp = np.bincount(y[y == p], minlength=N)[:N].astype(float)
    den = np.bincount(p, minlength=N)[:N] + np.bincount(y, minlength=N)[:N]
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), np.nan)


def bbse_prior(pred_val, y_val, pred_tgt, N, eps=1e-3):
    """Same math as labelprior_repair.bbse_target_prior (C[k,j] = P(pred=k|true=j))."""
    C = np.zeros((N, N))
    np.add.at(C, (pred_val, y_val), 1.0)
    col = C.sum(0, keepdims=True)
    col[col == 0] = 1.0
    C = C / col
    mu = np.bincount(pred_tgt, minlength=N)[:N] / max(len(pred_tgt), 1)
    pv = np.bincount(y_val, minlength=N)[:N] / max(len(y_val), 1)
    w = np.clip(np.linalg.lstsq(C + eps * np.eye(N), mu, rcond=None)[0], 0, None)
    pit = w * pv
    return pit / pit.sum() if pit.sum() > 0 else pv


def f1_priors(logp, y_eval, pi_s, pred_val, y_val, p_src, N):
    pred_t = logp.argmax(1)
    out = {'none': macro_f1(y_eval, pred_t, N)}
    for name, pit in (('bbse', bbse_prior(pred_val, y_val, pred_t, N)), ('src_frozen', p_src)):
        adj = logp + np.log(np.clip(pit, 1e-12, None))[None, :] - np.log(np.clip(pi_s, 1e-12, None))[None, :]
        out[name] = macro_f1(y_eval, adj.argmax(1), N)
    return out


# ----------------------------------------------------------------------------- refit head
def refit_week(w, bank_X, bank_y, ev, val, N, p_src):
    from sklearn.linear_model import LogisticRegression
    t0 = time.time()
    clf = LogisticRegression(max_iter=200, C=1.0, class_weight='balanced', solver='lbfgs', n_jobs=1).fit(bank_X, bank_y)
    cls = clf.classes_.astype(int)

    def full_logp(X):
        lp = np.full((len(X), N), -1e9)
        lp[:, cls] = clf.predict_log_proba(X)
        return lp
    lpe = full_logp(ev['X'])
    pv = full_logp(val['X']).argmax(1)
    pis = (np.bincount(bank_y, minlength=N)[:N] + 1e-6)
    pis = pis / pis.sum()
    f1 = f1_priors(lpe, ev['y'], pis, pv, val['y'], p_src, N)
    # class_weight='balanced' => implicit uniform source prior (same variant as the network heads)
    f1u = f1_priors(lpe, ev['y'], np.full(N, 1.0 / N), pv, val['y'], p_src, N)
    f1.update({'bbse_unif_s': f1u['bbse'], 'src_frozen_unif_s': f1u['src_frozen']})
    return w, f1, macro_f1(ev['y'], ev['pred'], N), int(len(bank_y)), round(time.time() - t0, 1)


EVEN_I = {15: 2, 8: 4, 4: 8, 30: 1}


def schedule(name, n, fwd):
    if name in ('even', 'weekly'):
        if n not in EVEN_I:                      # n weeks spread as evenly as the used weeks allow
            return [fwd[int(round(i * (len(fwd) - 1) / n))] for i in range(n)]
        return [w for i, w in enumerate(fwd[:-1]) if i % EVEN_I[n] == 0]
    if name.startswith('random'):                # chance baseline for any WHEN rule: first week + n-1 random weeks (draw d)
        rng = np.random.default_rng([4242, n, int(name[len('random'):] or 0)])
        return [fwd[0]] + sorted(rng.choice(fwd[1:-1], n - 1, replace=False).tolist(), key=fwd.index)
    if name == 'causal':                         # p16 trigger: conf drop above the largest pre-deployment drop
        return [fwd[0]] + [w for w in json.load(open(f'{B}/paper/p16_detector.json'))['quic']['trigger']['fired']
                           if w not in (fwd[0], fwd[-1])]
    if name.startswith('p26'):                   # same causal rule on a stronger weekly score (p26energy/cred/ks; N32)
        return [fwd[0]] + [w for w in json.load(open(f'{B}/paper/p26_detector_baselines.json'))['quic']['weekly'][name[3:]]
                           ['trigger']['fired'] if w not in (fwd[0], fwd[-1])]
    wd = json.load(open(f'{B}/paper/p16_detector.json'))['quic']['when']
    assert wd['weeks'] == fwd
    tv, ns = dict(zip(fwd, wd['tv' if name != 'conf' else 'conf_drop'])), dict(zip(fwd, wd['n_steps']))
    key = (lambda w: (-tv[w],)) if name in ('tv', 'conf') else (lambda w: (-ns[w], -tv[w]))
    return sorted([fwd[0]] + sorted(fwd[1:-1], key=key)[:n - 1])


def run_refit(K, S, seeds, n_jobs, sched=None, n_rec=None, draw=0, src_cap='150'):
    from joblib import Parallel, delayed
    classes, fwd, fq = meta_info()
    N = len(classes)
    src = load_pool(SRC)
    src_rows, val_rows = src_val_rows(src['lab'], N, src_cap)
    p_src = np.bincount(src['lab'], minlength=N)[:N] / len(src['lab'])
    val = dict(X=src['emb'][val_rows].astype(np.float64), y=src['lab'][val_rows])
    pools = {w: load_pool(w) for w in fwd}
    os.makedirs(OUT, exist_ok=True)
    rw, scored = (schedule(sched + (str(draw) if sched == 'random' else ''), n_rec, fwd), fwd[1:]) if sched else (fwd, fq)
    for seed in seeds:
        op = f'{OUT}/refit_K{K}_S{S}_seed{seed}_v2' + ('' if str(src_cap) == '150' else f'_cap{src_cap}') + '.json'   # v2 adds uniform-pi_s variants
        if sched:
            op = f'{OUT}/refit_K{K}_S{S}_seed{seed}_sch{sched}{n_rec}' + (f'd{draw}' if sched == 'random' else '') + '.json'
        if os.path.exists(op):
            print('exists', op)
            continue
        rec, log = record(fwd, N, K, S, seed)          # same draws as the weekly runs; a schedule keeps only its weeks
        if sched:
            rec = {u: (r if u in rw else np.empty(0, np.int64)) for u, r in rec.items()}
            log = {u: (v if u in rw else dict(requested=0, obtained=0)) for u, v in log.items()}
        jobs = []
        for w in scored:
            k = fwd.index(w)
            Xs = [src['emb'][src_rows]] + [pools[u]['emb'][rec[u]] for u in fwd[:k] if len(rec[u])]
            ys = [src['lab'][src_rows]] + [pools[u]['lab'][rec[u]] for u in fwd[:k] if len(rec[u])]
            ev = dict(X=pools[w]['emb'].astype(np.float64), y=pools[w]['lab'], pred=pools[w]['pred'])
            jobs.append((w, np.vstack(Xs).astype(np.float64), np.concatenate(ys), ev))
        res = Parallel(n_jobs=n_jobs)(delayed(refit_week)(w, X, y, ev, val, N, p_src) for w, X, y, ev in jobs)
        rq = [r for r in res if r[0] in fq]
        out = dict(head='refit', K=K, S=S, seed=seed, fq_weeks=fq,
                   fq_by_prior={p: float(np.mean([r[1][p] for r in rq])) for p in res[0][1]},
                   static_fq_same_rows=float(np.mean([r[2] for r in rq])),
                   schedule=sched, rec_weeks=(rw if sched else None),
                   whole_by_prior=({p: float(np.mean([r[1][p] for r in res])) for p in res[0][1]} if sched else None),
                   static_whole_same_rows=(float(np.mean([r[2] for r in res])) if sched else None),
                   per_week={r[0]: dict(f1=r[1], static=r[2], bank=r[3], sec=r[4]) for r in res},
                   labels_per_week=float(np.mean([v['obtained'] for v in log.values()])),
                   requested_per_week=float(np.mean([v['requested'] for v in log.values()])),
                   client_proxy='FP_EXT (sorted TLS extension types); coarser than one machine')
        json.dump(out, open(op, 'w'), indent=1)
        print(f"refit K{K} S{S} seed{seed}: FQ {out['fq_by_prior']} static {out['static_fq_same_rows']:.4f} lab/wk {out['labels_per_week']:.0f}", flush=True)


def sched_summary(K=5, S=1, prior='src_frozen_unif_s'):
    import glob
    rows = {}
    for f in sorted(glob.glob(f'{OUT}/refit_K{K}_S{S}_seed*_sch*.json')):
        d = json.load(open(f))
        r = rows.setdefault(f"{d['schedule']}{len(d['rec_weeks'])}", dict(rec_weeks=d['rec_weeks'], seeds=[], fq=[], whole=[],
                                                                          labels_per_week=[]))
        r['seeds'].append(d['seed'])
        r['fq'].append(d['fq_by_prior'][prior])
        r['whole'].append(d['whole_by_prior'][prior])
        r['labels_per_week'].append(d['labels_per_week'])
        r['static_fq'], r['static_whole'] = d['static_fq_same_rows'], d['static_whole_same_rows']
    for r in rows.values():
        r.update(mean_fq=float(np.mean(r['fq'])), mean_whole=float(np.mean(r['whole'])))
    out = dict(K=K, S=S, prior=prior, whole='every forward week after the first', rows=rows)
    json.dump(out, open(f'{OUT}/schedules_summary.json', 'w'), indent=1)
    for k in sorted(rows):
        r = rows[k]
        print(f"{k:10s} n={len(r['seeds'])} FQ {r['mean_fq']:.4f} whole {r['mean_whole']:.4f} lab/wk {np.mean(r['labels_per_week']):.0f} "
              f"static {r['static_fq']:.4f}/{r['static_whole']:.4f}")


def supply(Ks=(5, 100, 1000, K_MAX), S=1):
    classes, fwd, fq = meta_info()
    N = len(classes)
    res = {}
    for K in Ks:
        rec, log = record(fwd, N, K, S, 0)
        tot_pool = float(np.mean([len(load_pool(u)['lab']) for u in fwd]))
        res[str(K)] = dict(labels_per_week=float(np.mean([v['obtained'] for v in log.values()])),
                           requested_per_week=float(np.mean([v['requested'] for v in log.values()])),
                           pool_rows_per_week=tot_pool)
        print(K, res[str(K)], flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f'{OUT}/supply.json', 'w'), indent=1)


# ----------------------------------------------------------------------------- network heads
def run_net(method, K, S, seed, weeks_subset=None, stop='acc', guard=False, diag=False, epochs=None, tag='', lr=None,
            stop_after=None, gem_pmax=None):
    import torch
    import torch.nn.functional as Fn
    from models.transformer_cesnet import make_backbone  # env ETC_BACKBONE: mm (default) | transformer
    classes, fwd, fq = meta_info()
    N = len(classes)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    # guard: skip steps with a non-finite loss and clip the gradient norm at 1.0; diag: log train loss,
    # non-finite steps and the max gradient norm per epoch (one GPU sync per step). Both default off.
    op = (f'{OUT}/{method}_K{K}_S{S}_seed{seed}' + ('' if stop == 'acc' else f'_stop{stop}')
          + (f'_{tag}' if tag else '') + '.json')
    prev = json.load(open(op)) if os.path.exists(op) else dict(per_week={})
    src = load_pool(SRC)
    src_in = dict(np.load(f'{PD}/{SRC}_inputs.npz'))
    src_rows, val_rows = src_val_rows(src['lab'], N)
    p_src = np.bincount(src['lab'], minlength=N)[:N] / len(src['lab'])
    rec, log = record(fwd, N, K, S, seed)
    inp = {}

    def inputs(u):
        if u not in inp:
            inp[u] = dict(np.load(f'{PD}/{u}_inputs.npz'))
        return inp[u]

    def logits_of(model, P_, F_, bs=8192):
        model.eval()
        out = []
        with torch.no_grad():
            for a in range(0, len(P_), bs):
                o = model((torch.from_numpy(P_[a:a + bs]).to(dev), torch.from_numpy(F_[a:a + bs]).to(dev)))
                out.append(o['class_preds'].float().cpu())
        return torch.cat(out).numpy()

    for w in (weeks_subset or fq):
        if w in prev['per_week']:
            continue
        k = fwd.index(w)
        P_ = [src_in['ppi'][src_rows]] + [inputs(u)['ppi'][rec[u]] for u in fwd[:k] if len(rec[u])]
        F_ = [src_in['fs'][src_rows]] + [inputs(u)['fs'][rec[u]] for u in fwd[:k] if len(rec[u])]
        Y = [src['lab'][src_rows]] + [load_pool(u)['lab'][rec[u]] for u in fwd[:k] if len(rec[u])]
        P_, F_, Y = np.concatenate(P_), np.concatenate(F_), np.concatenate(Y)
        model = make_backbone(num_classes=N, flowstats_input_size=44, ppi_input_channels=3,
                                  lambda_rgl=0.0, lambda_grl_gamma=0.0).to(dev)
        if method == 'ft':
            ck = torch.load(f'{B}/quic/{RUN}/weights/best_model.pth', map_location=dev, weights_only=False)
            model.load_state_dict(ck['model_state_dict'])
        hp = dict(HP[method], **({'epochs': epochs} if epochs else {}), **({'lr': lr} if lr else {}))
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(Y))
        nv = max(1, int(0.1 * len(Y)))
        vi, ti = perm[:nv], perm[nv:]
        cnt = np.bincount(Y[ti], minlength=N).astype(np.float64)
        wts = torch.from_numpy(1.0 / np.maximum(cnt[Y[ti]], 1))
        opt = torch.optim.Adam(model.parameters(), lr=hp['lr'])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp['epochs']) if method == 'scratch' else None
        tp, tf, ty = (torch.from_numpy(np.ascontiguousarray(a)).to(dev) for a in (P_[ti], F_[ti], Y[ti]))
        best, best_state, bad, hist = -1.0, None, 0, []
        g = torch.Generator().manual_seed(seed)
        t0 = time.time()
        first_bad = None
        # GeM pooling has a learnable exponent p; past p ~ 7.5, eps^p (eps 1e-6) underflows to 0 in float32 and
        # d/dp becomes -inf/NaN (NaN weights with a finite loss). gem_pmax projects p into [1, gem_pmax] after
        # every step (models/ is untouched; healthy QUIC models end at p 3.0-4.0).
        gem_all = [m_ for m_ in model.modules() if m_.__class__.__name__ == 'GeM']
        gems = gem_all if diag else []
        gem_in = torch.zeros((), device=dev)

        def _gem_hook(mod, inp, outp):          # diag only: running max |input| into GeM pooling, and non-finite output
            gem_in.copy_(torch.maximum(gem_in, inp[0].detach().abs().max()))
        hooks = [m_.register_forward_hook(_gem_hook) for m_ in gems]
        gem_at_bad = None
        for ep in range(hp['epochs']):
            model.train()
            idx = torch.multinomial(wts, len(ti), replacement=True, generator=g).to(dev)
            nl, sl, nbad, gmax = 0, 0.0, 0, 0.0
            lsum_t = torch.zeros((), device=dev)          # sync-free train-loss / non-finite-step tally
            nfin_t = torch.zeros((), device=dev)
            nbad_t = torch.zeros((), device=dev)
            for a in range(0, len(idx), BATCH):
                b = idx[a:a + BATCH]
                if len(b) < 2:
                    continue
                loss = Fn.cross_entropy(model((tp[b], tf[b]))['class_preds'], ty[b])
                if guard or diag:
                    lf = float(loss)
                    if not np.isfinite(lf):
                        nbad += 1
                        if first_bad is None and gems:
                            gem_at_bad = dict(p=[float(m_.p) for m_ in gems], max_abs_input=float(gem_in))
                        first_bad = first_bad or (ep + 1, a // BATCH)
                        if guard:
                            continue
                    else:
                        sl, nl = sl + lf, nl + 1
                else:
                    ld = loss.detach()
                    fin = torch.isfinite(ld)
                    lsum_t += torch.where(fin, ld, torch.zeros_like(ld))
                    nfin_t += fin
                    nbad_t += ~fin
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if guard or diag:
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0 if guard else float('inf')))
                    gmax = max(gmax, gn) if np.isfinite(gn) else float('inf')
                opt.step()
                if gem_pmax:
                    with torch.no_grad():
                        for m_ in gem_all:
                            m_.p.clamp_(1.0, gem_pmax)
            if sched:
                sched.step()
            lv = logits_of(model, P_[vi], F_[vi])
            pvv, yvv = lv.argmax(1), Y[vi]
            acc = float((pvv == yvv).mean())
            balacc = float(np.mean([(pvv[yvv == cc] == cc).mean() for cc in np.unique(yvv)]))
            crit = balacc if stop == 'balacc' else acc
            # cross-entropy on the held-out 10% of the BANK (training data only; never the test week)
            with np.errstate(all='ignore'):
                mx = lv.max(1, keepdims=True)
                ce = (mx[:, 0] + np.log(np.exp(lv - mx).sum(1))) - lv[np.arange(len(yvv)), yvv]
            vloss = float(ce.mean())
            vloss_bal = float(np.mean([ce[yvv == cc].mean() for cc in np.unique(yvv)]))
            hist.append(dict(epoch=ep + 1, val_acc=acc, val_balacc=balacc, val_loss=vloss, val_loss_bal=vloss_bal,
                             sec=round(time.time() - t0, 1), val_nonfinite_logits=float((~np.isfinite(lv)).any(1).mean()),
                             weights_finite=bool(all(torch.isfinite(p_).all() for p_ in model.parameters()))))
            if guard or diag:
                hist[-1].update(train_loss=sl / max(nl, 1), n_nonfinite_steps=nbad, max_gradnorm=gmax,
                                first_nonfinite=first_bad)
                if gems:
                    hist[-1].update(gem_p=[float(m_.p) for m_ in gems], gem_max_abs_input=float(gem_in), gem_at_first_nonfinite=gem_at_bad)
                    gem_in.zero_()
            else:
                hist[-1].update(train_loss=float(lsum_t / torch.clamp(nfin_t, min=1)), n_nonfinite_steps=int(nbad_t))
            print(method, w, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in hist[-1].items()}, flush=True)
            if crit > best + 1e-6:
                best, bad = crit, 0
                best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= hp['patience']:
                    break
            if stop_after and ep + 1 >= stop_after:    # end the run early WITHOUT changing the lr schedule
                break
        for h_ in hooks:
            h_.remove()
        model.load_state_dict(best_state)
        ev = load_pool(w)
        lpe = torch.log_softmax(torch.from_numpy(logits_of(model, inputs(w)['ppi'], inputs(w)['fs'])), 1).numpy()
        pv = logits_of(model, src_in['ppi'][val_rows], src_in['fs'][val_rows]).argmax(1)
        pis = (np.bincount(Y, minlength=N)[:N] + 1e-6)
        pis = pis / pis.sum()
        f1 = f1_priors(lpe, ev['lab'], pis, pv, src['lab'][val_rows], p_src, N)
        uni = np.full(N, 1.0 / N)
        f1u = f1_priors(lpe, ev['lab'], uni, pv, src['lab'][val_rows], p_src, N)
        f1.update({'bbse_unif_s': f1u['bbse'], 'src_frozen_unif_s': f1u['src_frozen']})
        pc = per_class_f1(ev['lab'], (lpe + np.log(np.clip(p_src, 1e-12, None))[None, :]).argmax(1), N)
        prev['per_week'][w] = dict(f1=f1, static=macro_f1(ev['lab'], ev['pred'], N), bank=int(len(Y)), hist=hist,
                                   train_sec=round(time.time() - t0, 1),
                                   per_app_f1_src_frozen_unif_s=[None if np.isnan(x) else float(x) for x in pc],
                                   bank_per_app=np.bincount(Y, minlength=N)[:N].tolist())
        prev.update(head=method, K=K, S=S, seed=seed, hp=hp, batch=BATCH, stop=stop, guard=guard, tag=tag, gem_pmax=gem_pmax,
                    labels_per_week=float(np.mean([v['obtained'] for v in log.values()])))
        os.makedirs(OUT, exist_ok=True)
        json.dump(prev, open(op, 'w'), indent=1)
        print(method, w, 'bank', len(Y), 'epochs', len(hist), f1, f"{time.time() - t0:.0f}s", flush=True)
    done = [w for w in fq if w in prev['per_week']]
    if len(done) == len(fq):
        prev['fq_by_prior'] = {p: float(np.mean([prev['per_week'][w]['f1'][p] for w in fq])) for p in prev['per_week'][fq[0]]['f1']}
        prev['static_fq_same_rows'] = float(np.mean([prev['per_week'][w]['static'] for w in fq]))
        json.dump(prev, open(op, 'w'), indent=1)
        print('FQ', prev['fq_by_prior'], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--build_pool', action='store_true')
    ap.add_argument('--supply', action='store_true')
    ap.add_argument('--refit', action='store_true')
    ap.add_argument('--net', choices=['ft', 'scratch'])
    ap.add_argument('--K', type=int, default=5)
    ap.add_argument('--S', type=int, default=1)
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--weeks', default=None)
    ap.add_argument('--n_jobs', type=int, default=4)
    ap.add_argument('--stop', default='acc', choices=['acc', 'balacc'],
                    help='early stopping / checkpoint metric on the 10%% bank split')
    ap.add_argument('--guard', action='store_true', help='skip non-finite-loss steps + clip grad norm 1.0')
    ap.add_argument('--diag', action='store_true', help='log train loss / non-finite steps / grad norm per epoch')
    ap.add_argument('--epochs', type=int, default=None, help='override max epochs (diagnostics)')
    ap.add_argument('--tag', default='', help='output-file suffix for variants')
    ap.add_argument('--lr', type=float, default=None, help='override learning rate')
    ap.add_argument('--stop_after', type=int, default=None, help='end after N epochs, schedule unchanged (controls)')
    ap.add_argument('--schedule', choices=['even', 'tv', 'conf', 'oracle', 'weekly', 'causal', 'random', 'p26energy', 'p26cred', 'p26ks'])
    ap.add_argument('--draw', type=int, default=0, help='--schedule random: draw index')
    ap.add_argument('--n_rec', type=int, default=8)
    ap.add_argument('--sched_summary', action='store_true', help='collect the --schedule runs -> repair/schedules_summary.json')
    ap.add_argument('--src_cap', default='150', help="--refit: source rows per app in the bank (int or 'all'; N40 ablation)")
    ap.add_argument('--gem_pmax', type=float, default=None, help='project the GeM exponent into [1, gem_pmax] after each step')
    a = ap.parse_args()
    classes, fwd, fq = meta_info()
    if a.build_pool:
        build_pool([SRC] + fwd, classes)
    if a.supply:
        supply()
    if a.sched_summary:
        sched_summary(a.K, a.S)
    if a.refit:
        run_refit(a.K, a.S, [int(s) for s in a.seeds.split(',')], a.n_jobs, a.schedule, a.n_rec, a.draw, a.src_cap)
    if a.net:
        run_net(a.net, a.K, a.S, a.seed, a.weeks.split(',') if a.weeks else None, stop=a.stop,
                guard=a.guard, diag=a.diag, epochs=a.epochs, tag=a.tag, lr=a.lr, stop_after=a.stop_after,
                gem_pmax=a.gem_pmax)
