#!/usr/bin/env python
"""Network heads on lab-recorded labels (lab-labels item 4 full-FT arms + Phase 3).

For one (method, selection config, seed) and every final-quarter week w (41-52), start from
the week-16 SOURCE checkpoint (like the cold refit head, so weeks are independent) and train
on the same bank the refit head sees: source rows (150/app, standard week-16 rows) + all
recordings from weeks <= w - lag, selected by lab_labels_grid.select (identical recordings to
the refit runs). Inputs come from results/critics_repro/lab_labels/input_cache (normalized
model inputs per dense row, npz order). Evaluation: week w's standard embedding rows (the
rows every lab-labels number uses), all-180 macro-F1, under priors none / bbse / w16_frozen.

Methods (all: class-balanced sampling, batch 256, Adam, early stopping on a 10% split of the
training bank, best-val checkpoint):
  ft       all layers, lr 1e-4, <= 8 epochs, patience 3            (repo FT recipe)
  lpft     classifier set from the cold LR refit (GPU head) on the bank's embeddings, then all
           layers, lr 1e-5, <= 4 epochs, patience 2
  lora     base frozen (BatchNorm in eval mode), rank-8 adapters (alpha 16) on every Conv1d and
           Linear of the backbone, classifier trainable, lr 1e-3, <= 8 epochs, patience 3
  scratch  same architecture, random init, lr 3e-3 cosine, <= 30 epochs, patience 5
One epoch = len(bank) balanced draws.

RUN:  python scripts/analysis/lab_labels_nettrain.py --method ft --point <grid point id> [--weeks 41,42]
      python scripts/analysis/lab_labels_nettrain.py --bench          (throughput, 1 GPU)
OUT:  results/critics_repro/lab_labels/points_net/<method>__<point id>.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
import lab_labels_grid as G                                   # noqa: E402 (sets env + paths)
import numpy as np                                            # noqa: E402
import torch                                                  # noqa: E402
import torch.nn as nn                                         # noqa: E402
import torch.nn.functional as F                               # noqa: E402

IC = G.BASE / 'input_cache'
OUT = G.BASE / 'points_net'
SRC_EXP = ROOT / 'exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16'
N = G.N
HP = {'ft': dict(lr=1e-4, epochs=8, patience=3),
      'lpft': dict(lr=1e-5, epochs=4, patience=2),
      'lora': dict(lr=1e-3, epochs=8, patience=3),
      'scratch': dict(lr=3e-3, epochs=30, patience=5)}
BASE_HP = {k: dict(v) for k, v in HP.items()}     # run() rescales epochs from these, never from HP (no compounding)
BATCH = 256

_IC = {}


def inputs(w):
    if w not in _IC:
        _IC[w] = tuple(np.load(IC / f'WEEK-2022-{w:02d}_{k}.npy', mmap_mode='r') for k in ('ppi', 'fs', 'lab'))
    return _IC[w]


def gather(parts):
    """parts: list of (week, dense row indices) -> float32 ppi, fs, int64 labels."""
    P, Fs, L = [], [], []
    for w, r in parts:
        ppi, fs, lab = inputs(w)
        o = np.argsort(r)
        rs = np.asarray(r)[o]
        inv = np.empty_like(o)
        inv[o] = np.arange(len(o))
        P.append(np.asarray(ppi[rs])[inv]); Fs.append(np.asarray(fs[rs])[inv]); L.append(np.asarray(lab[rs])[inv])
    return np.concatenate(P), np.concatenate(Fs), np.concatenate(L)


# ----------------------------------------------------------------------------- models
def load_source(device):
    sys.path.insert(0, str(ROOT / 'scripts/analysis'))
    from temporal_generalization import load_model_from_checkpoint
    return load_model_from_checkpoint(SRC_EXP / 'weights/best_model.pth', SRC_EXP / 'config.json', N, device)


def fresh_model(device, seed):
    torch.manual_seed(seed)
    m = load_source(device)
    for mod in m.modules():
        if hasattr(mod, 'reset_parameters'):
            mod.reset_parameters()
    return m


class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.scale * self.B(self.A(x))


class LoRAConv1d(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Conv1d(base.in_channels, r, base.kernel_size, stride=base.stride,
                           padding=base.padding, dilation=base.dilation, bias=False)
        self.B = nn.Conv1d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.scale * self.B(self.A(x))


def add_lora(model):
    for p in model.parameters():
        p.requires_grad = False
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if parent is model and name == 'classifier':
                continue
            if isinstance(child, nn.Linear) and child is not model.classifier:
                setattr(parent, name, LoRALinear(child))
            elif isinstance(child, nn.Conv1d) and getattr(child, 'groups', 1) == 1:
                setattr(parent, name, LoRAConv1d(child))
    for p in model.classifier.parameters():
        p.requires_grad = True
    return model


def logits_of(model, ppi, fs, device, bs=8192):
    model.eval()
    out = []
    with torch.no_grad():
        for a in range(0, len(ppi), bs):
            o = model([torch.from_numpy(ppi[a:a + bs]).to(device), torch.from_numpy(fs[a:a + bs]).to(device)])
            out.append(o['class_preds'].float().cpu())
    return torch.cat(out).numpy()


# ----------------------------------------------------------------------------- training
def train(model, method, ppi, fs, y, device, seed):
    hp = HP[method]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    nv = max(1, int(0.1 * len(y)))
    vi, ti = perm[:nv], perm[nv:]
    cnt = np.bincount(y[ti], minlength=N).astype(np.float64)
    wts = torch.from_numpy(1.0 / cnt[y[ti]])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=hp['lr'])
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp['epochs'])
             if method == 'scratch' else None)
    tp, tf, ty = (torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in (ppi[ti], fs[ti], y[ti]))
    best, best_state, bad, hist = -1.0, None, 0, []
    g = torch.Generator().manual_seed(seed)
    for ep in range(hp['epochs']):
        model.train()
        if method == 'lora':                    # keep source BatchNorm statistics
            for mod in model.modules():
                if isinstance(mod, nn.BatchNorm1d):
                    mod.eval()
        idx = torch.multinomial(wts, len(ti), replacement=True, generator=g).to(device)
        t0 = time.time()
        for a in range(0, len(idx), BATCH):
            b = idx[a:a + BATCH]
            if len(b) < 2:
                continue
            out = model([tp[b], tf[b]])
            loss = F.cross_entropy(out['class_preds'], ty[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if sched:
            sched.step()
        lv = logits_of(model, ppi[vi], fs[vi], device)
        acc = float((lv.argmax(1) == y[vi]).mean())
        vloss = float(F.cross_entropy(torch.from_numpy(lv), torch.from_numpy(y[vi])).item())
        hist.append(dict(epoch=ep + 1, val_acc=acc, val_loss=vloss, sec=round(time.time() - t0, 1)))
        if acc > best + 1e-6:
            best, bad = acc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= hp['patience']:
                break
    model.load_state_dict(best_state)
    return hist


def set_classifier_from_refit(model, ctx, spec, device):
    """LP step of LP-FT: cold LR refit (GPU head) on the bank's cached embeddings."""
    import lab_labels_gpu_head as GH
    Xs, ys = [], []
    for u, r, l in spec:
        Xs.append(np.asarray(G.emb(u)[np.sort(r)] if l is None else G.emb_dense(u)[r], np.float32))
        ys.append(G.lab(u)[np.sort(r)] if l is None else l)
    X, yb = np.vstack(Xs), np.concatenate(ys)
    # Size the head's chunked path to this GPU (24 GB cards OOM'd on the unchunked fp64 path for
    # ~2M-row banks). The chunked path is the same math (verified to 3e-16); large GPUs keep defaults.
    free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 1 << 40
    per_row = X.shape[1] * 8 + 4 * N * 8
    thr0, chunk0 = GH.CHUNK_ROWS_THRESHOLD, GH.CHUNK
    if len(yb) * per_row > 0.5 * free:
        GH.CHUNK_ROWS_THRESHOLD = 0
        GH.CHUNK = max(10_000, int(0.3 * (free - len(yb) * X.shape[1] * 4) / per_row))
    try:
        clf = GH.fit_lr_gpu(X, yb)
    finally:
        GH.CHUNK_ROWS_THRESHOLD, GH.CHUNK = thr0, chunk0
    with torch.no_grad():
        Wc = model.classifier.weight
        bc = model.classifier.bias
        cls = torch.from_numpy(clf.classes_.astype(np.int64)).to(device)
        Wc[cls] = torch.from_numpy(clf.coef_).to(Wc.dtype).to(device)
        bc[cls] = torch.from_numpy(clf.intercept_).to(bc.dtype).to(device)


# ----------------------------------------------------------------------------- priors
def f1_priors(logits, ye, ybank, val_logits, yv):
    import joint_repair_allflagged as jr
    ls = torch.log_softmax(torch.from_numpy(logits), 1).numpy()
    pis = (np.bincount(ybank, minlength=N) + 1e-6) / (len(ybank) + N * 1e-6)
    pv, pt = val_logits.argmax(1), logits.argmax(1)
    C = np.zeros((N, N))
    np.add.at(C, (pv, yv), 1.0)
    col = C.sum(0, keepdims=True); col[col == 0] = 1.0
    C /= col
    mu = np.bincount(pt, minlength=N) / max(len(pt), 1)
    pvp = np.bincount(yv, minlength=N) / max(len(yv), 1)
    w = np.linalg.lstsq(C + 1e-3 * np.eye(N), mu, rcond=None)[0]
    bb = np.clip(w, 0, None) * pvp
    bb = bb / bb.sum() if bb.sum() > 0 else pvp
    p16 = np.bincount(G.lab(G.REF), minlength=N).astype(float); p16 /= p16.sum()
    out = {}
    for name, pt_ in (('none', None), ('bbse', bb), ('w16_frozen', p16)):
        adj = ls if pt_ is None else ls + np.log(np.clip(pt_, 1e-12, None)) - np.log(pis)
        out[name] = float(jr.macro_f1_all(ye, adj.argmax(1), np.arange(N)))
    # Training uses class-balanced sampling, so the network's implicit source prior is uniform, not the
    # bank counts used above (the refit's convention). Same target priors, uniform source prior:
    for name, pt_ in (('bbse_unif_s', bb), ('w16_frozen_unif_s', p16)):
        out[name] = float(jr.macro_f1_all(ye, (ls + np.log(np.clip(pt_, 1e-12, None))).argmax(1), np.arange(N)))
    return out


# ----------------------------------------------------------------------------- driver
def run_tag(method, epoch_mult, no_es=False, weeks=None):
    tag = method if epoch_mult == 1.0 else f"{method}_ep{int(round(BASE_HP[method]['epochs'] * epoch_mult))}"
    wtag = '' if weeks is None or list(weeks) == list(G.FQ_WEEKS) else f'_w{min(weeks)}-{max(weeks)}'
    return tag + ('_noes' if no_es else '') + wtag


def run(method, pid, weeks, device, epoch_mult=1.0, no_es=False):
    pts = G.build_grid()
    entry = pts[pid]
    cfg, seed = entry['cfg'], entry['seed']
    tag = run_tag(method, epoch_mult, no_es, weeks)
    HP[method] = dict(BASE_HP[method], epochs=int(round(BASE_HP[method]['epochs'] * epoch_mult)))
    if no_es:              # run the full schedule (cosine fully annealed); best-val checkpoint is still restored
        HP[method]['patience'] = HP[method]['epochs'] + 1
    out = OUT / f'{tag}__{pid}.json'
    if out.exists():
        print('exists', out); return
    part = OUT / f'.partial_{tag}__{pid}.json'          # per-week resume after preemption
    done = json.load(open(part)) if part.exists() else {'per_week': {}, 'stats': {}}
    ctx = G.Ctx(pool='dense')
    rec, wlog = G.select(ctx, cfg, seed, G.ALL_WEEKS)
    e16 = G.eidx_dense(G.REF)
    vp, vf, vy = gather([(G.REF, e16[ctx.val_rows])])
    per_week, stats = done['per_week'], done['stats']
    t_all = time.time()
    for w in weeks:
        if str(w) in per_week:
            continue
        t0 = time.time()
        spec, held = G.bank_spec(ctx, cfg, rec, w)
        parts = [(u, e16[r] if l is None else r) for u, r, l in spec]   # source rows -> dense ids
        ppi, fs, y = gather(parts)
        if method == 'scratch':
            model = fresh_model(device, seed)
        else:
            model = load_source(device)
        if method == 'lora':
            model = add_lora(model)
        if method == 'lpft':
            set_classifier_from_refit(model, ctx, spec, device)
        model = model.to(device)
        hist = train(model, method, ppi, fs, y, device, seed)
        ev = G.eidx_dense(w)
        ev = ev[~np.isin(ev, held)]
        ep, ef, ey = gather([(w, ev)])
        f1 = f1_priors(logits_of(model, ep, ef, device), ey, y, logits_of(model, vp, vf, device), vy)
        per_week[str(w)] = f1
        stats[str(w)] = dict(bank=int(len(y)), epochs=len(hist),
                             best_epoch=int(np.argmax([h['val_acc'] for h in hist]) + 1),
                             sec=round(time.time() - t0, 1), hist=hist)
        print(f'[{method} {pid[:50]} w{w}] bank={len(y)} F1 none={f1["none"]:.4f} bbse={f1["bbse"]:.4f} '
              f'epochs={len(hist)} ({time.time() - t0:.0f}s)', flush=True)
        del model
        torch.cuda.empty_cache()
        OUT.mkdir(parents=True, exist_ok=True)
        json.dump({'per_week': per_week, 'stats': stats}, open(str(part) + '.tmp', 'w'))
        os.replace(str(part) + '.tmp', part)
    keys = [k for k in per_week[str(weeks[0])] if all(k in per_week[str(w)] for w in weeks)]
    fq_w = [w for w in weeks if w >= G.FQ_START]
    fq = {k: float(np.mean([per_week[str(w)][k] for w in fq_w])) for k in keys} if fq_w else None
    mean_all = {k: float(np.mean([per_week[str(w)][k] for w in weeks])) for k in keys}   # mean weekly F1, all run weeks
    res = dict(method=tag, base_method=method, epoch_mult=epoch_mult, no_early_stop=no_es, id=pid, config=cfg, seed=seed, weeks=weeks, fq_by_prior=fq, mean_by_prior=mean_all,
               per_week_by_prior=per_week, train_stats=stats, hp=HP[method], batch=BATCH,
               labels_per_week=sum(v['obtained'] for v in wlog.values()) / len(G.ALL_WEEKS),
               pool='dense', head_impl=f'network {method} from week-16 source checkpoint',
               wall_seconds=round(time.time() - t_all, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f'.{tag}__{pid}.tmp'
    json.dump(res, open(tmp, 'w'), indent=1)
    os.replace(tmp, out)
    if part.exists():
        part.unlink()
    m = fq or mean_all
    print(f'[{method} {pid}] {"FQ" if fq else "mean wk" + str(min(weeks)) + "-" + str(max(weeks))} '
          f'none={m["none"]:.4f} bbse={m["bbse"]:.4f} -> {out}', flush=True)


def bench(device):
    """Training throughput (samples/s) per method on real inputs, for the GPU-hour estimate."""
    ppi, fs, y = gather([(45, np.arange(200_000))])
    res = {}
    for method in ('ft', 'lpft', 'lora', 'scratch'):
        model = fresh_model(device, 0) if method == 'scratch' else load_source(device)
        if method == 'lora':
            model = add_lora(model)
        model = model.to(device).train()
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        tp, tf, ty = (torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in (ppi, fs, y))
        idx = torch.randint(0, len(y), (BATCH * 300,), device=device)
        for warm in (True, False):
            if not warm:
                torch.cuda.synchronize(); t0 = time.time()
            for a in range(0, (60 if warm else 300) * BATCH, BATCH):
                b = idx[a:a + BATCH]
                out = model([tp[b], tf[b]])
                loss = F.cross_entropy(out['class_preds'], ty[b])
                opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize()
        res[method] = BATCH * 300 / (time.time() - t0)
        print(f'[bench] {method}: {res[method]:,.0f} train samples/s (batch {BATCH})', flush=True)
    t0 = time.time(); logits_of(model, ppi, fs, device); torch.cuda.synchronize()
    res['eval_samples_per_s'] = len(y) / (time.time() - t0)
    json.dump(res, open(G.BASE / 'nettrain_bench.json', 'w'), indent=1)
    print('[bench]', res, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=sorted(HP))
    ap.add_argument('--point')
    ap.add_argument('--weeks', default=','.join(str(w) for w in G.FQ_WEEKS))
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--task_file', help='json list of [method, point id]; run entries task, task+stride, ...')
    ap.add_argument('--task', type=int, default=0)
    ap.add_argument('--epoch_mult', type=float, default=1.0, help='undertraining check: scale max epochs')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--no_early_stop', action='store_true', help='train every epoch of the schedule (keep best-val checkpoint)')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.bench:
        bench(dev)
    elif a.task_file:
        tasks = json.load(open(a.task_file))
        wk = [int(x) for x in a.weeks.split(',')]
        for t in tasks[a.task::a.stride]:                   # [method, pid] or [method, pid, epoch_mult]
            method, pid = t[0], t[1]
            em = float(t[2]) if len(t) > 2 else a.epoch_mult
            if not (OUT / f'{run_tag(method, em, a.no_early_stop, wk)}__{pid}.json').exists():
                run(method, pid, wk, dev, em, a.no_early_stop)
    else:
        run(a.method, a.point, [int(x) for x in a.weeks.split(',')], dev, a.epoch_mult, a.no_early_stop)
