#!/usr/bin/env python
"""B12: LAME, SAR and SHOT on CESNET-QUICEXT-25 (start model = quic_data.SRC_RUN), reviewer item N10 b3.

Each method uses its paper's default hyperparameters (none tuned on target labels); episodic per week (model reset to the
source weights at the start of every week); labels select rows only and never enter adaptation.
Rows (as b5_tta_quic.py / b7_uda_quic.py): every TEST row of the 50 apps in the seeded b5 order (default_rng(42)); --order_seed
other than 42 re-permutes that order (seed replicates of the streaming methods). Evaluation rows = the repair-pool rows (p14).
  lame   LAME (Boudiaf et al., CVPR'22; reference code fiveai/LAME): output-only. Source model frozen in eval mode (source BN
         statistics); per batch of 64 (the b5 TENT batch), kNN affinity (k=5, L2-normalized penultimate features, no forced
         symmetry), Laplacian-regularized assignment, lambda 1, at most 100 iterations, relative-energy tolerance 1e-8.
         Batches are solved in parallel groups; every batch is solved independently, exactly as the sequential reference.
  sar    SAR (Niu et al., ICLR'23; reference code mr-eggplant/SAR): entropy minimization on the BN affine parameters with
         reliable-sample filtering (margin 0.4 ln C, C = 50), SAM (rho 0.05) on SGD lr 0.00025 momentum 0.9 (its batch-64 rate),
         moving-average entropy 0.9 and model reset below 0.2; BN uses batch statistics; batch 64; prediction from the first
         forward pass of each batch. Same parameters, batches and order as b5 TENT (dropout off, as b5); SAR's skipping of
         the top ResNet stage / ViT blocks has no counterpart in this backbone, so every BN layer adapts (as TENT).
  shot   SHOT-IM + pseudo-labels (Liang et al., ICML'20; reference code tim-learn/SHOT, office defaults): classifier frozen;
         feature extractor trained with entropy + diversity (ent_par 1, gent) + 0.3 x CE on self-supervised cluster
         pseudo-labels (cosine centroids, 1 refinement round, threshold 0), refreshed every epoch; 15 epochs, batch 64,
         SGD nesterov momentum 0.9, wd 1e-3, lr 1e-2 on the bottleneck (mlp_shared) and 1e-3 on the backbone, decay
         (1 + 10 p)^-0.75; train mode (BN batch statistics, dropout on). Offline (source-free UDA): adapts on the week's
         repair-pool rows (budget, as Proteus / CoTTA in b7), then predicts in eval mode. SHOT's own source-training recipe
         (label smoothing, weight-normed head) is not applied: the start model must be SRC_RUN (A5d).
  shot_ctrl  matched control for SHOT: the same optimizer, parameter groups, schedule, steps and train mode, cross-entropy on
         labeled source fit rows (b7.source_fit_rows, 10%) instead of the SHOT loss; extra training without adaptation.
Output: results/anatomy/quic/infer_<method>[_o<order_seed>|_s<seed>]/<week>.npz (b7.save format: rowkey, pred, true, classes, row).
Run (GPU): python scripts/anatomy/b12_robust_tta_quic.py --method lame|sar|shot|shot_ctrl [--seed S] [--order_seed O]
           [--weeks w1,w2] [--max_rows N]
"""
import argparse
import copy
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b7_uda_quic as B7  # noqa: E402

BS = 64


def entropy(lg):
    return -(lg.softmax(1) * lg.log_softmax(1)).sum(1)


# ---------------------------------------------------------------- LAME
def lame_groups(logits, feats, knn=5, max_steps=100):
    """fiveai/LAME laplacian_optimization + kNN_affinity, for G independent batches at once. logits (G,b,C), feats (G,b,D)."""
    import torch
    import torch.nn.functional as F
    probas = logits.softmax(-1)
    unary = -torch.log(probas + 1e-10)
    X = F.normalize(feats, p=2, dim=-1)
    G, b, _ = X.shape
    dist = torch.norm(X.unsqueeze(1) - X.unsqueeze(2), dim=-1, p=2)            # (G,b,b)
    nn_ = min(knn + 1, b)
    W = torch.zeros(G, b, b, device=X.device)
    if nn_ > 1:
        W.scatter_(-1, dist.topk(nn_, -1, largest=False).indices[..., 1:], 1.0)
    Y = (-unary).softmax(-1)
    oldE = torch.full((G,), float('inf'), device=X.device)
    active = torch.ones(G, dtype=torch.bool, device=X.device)
    for i in range(max_steps):
        pairwise = W @ Y
        Yn = (-unary + pairwise).softmax(-1)
        E = (unary * Yn - pairwise * Yn + Yn * torch.log(Yn.clip(1e-20))).sum((1, 2))
        Y = torch.where(active[:, None, None], Yn, Y)
        conv = (torch.abs(E - oldE) <= 1e-8 * torch.abs(oldE)) if i > 1 else torch.zeros_like(active)
        oldE = torch.where(active, E, oldE)
        active = active & ~conv
        if not bool(active.any()):
            break
    return Y


def run_lame(model, P, F_, dev, group=64):
    import torch
    model.eval()
    n = len(P)
    nfull = n // BS
    preds = []
    with torch.no_grad():
        for g0 in range(0, nfull, group):
            g1 = min(nfull, g0 + group)
            sl = slice(g0 * BS, g1 * BS)
            o = model([P[sl], F_[sl]])
            G = g1 - g0
            Y = lame_groups(o['class_preds'].view(G, BS, -1), o['features'].view(G, BS, -1))
            preds.append(Y.argmax(-1).reshape(-1))
        if n > nfull * BS:
            sl = slice(nfull * BS, n)
            o = model([P[sl], F_[sl]]) if n - nfull * BS > 1 else model([P[sl].repeat(2, 1, 1), F_[sl].repeat(2, 1)])
            m = n - nfull * BS
            Y = lame_groups(o['class_preds'][:m][None], o['features'][:m][None])
            preds.append(Y.argmax(-1).reshape(-1))
    return torch.cat(preds).cpu().numpy()


# ---------------------------------------------------------------- SAR
class SAM:
    """davda54/sam (as vendored by SAR), adaptive=False."""

    def __init__(self, params, lr, momentum, rho=0.05):
        import torch
        self.params = list(params)
        self.rho = rho
        self.base = torch.optim.SGD(self.params, lr=lr, momentum=momentum)
        self.old = {}

    def zero_grad(self):
        self.base.zero_grad()

    def first_step(self):
        import torch
        gs = [p.grad for p in self.params if p.grad is not None]
        gn = torch.norm(torch.stack([g.norm(p=2) for g in gs]), p=2) if gs else torch.tensor(0.)
        scale = self.rho / (gn + 1e-12)
        with torch.no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                self.old[p] = p.data.clone()
                p.add_(p.grad * scale.to(p))
        self.zero_grad()

    def second_step(self):
        with __import__('torch').no_grad():
            for p in self.params:
                if p in self.old:
                    p.data = self.old[p]
        self.base.step()
        self.zero_grad()


def configure_bn_tta(model, src_state):
    """b5 TENT configuration: source weights, eval mode, BN with batch statistics and trainable affine parameters."""
    import torch.nn as nn
    have = model.state_dict().keys()
    model.load_state_dict({k: v for k, v in src_state.items() if k in have})
    model.eval()
    model.requires_grad_(False)
    ps = []
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.track_running_stats = False
            m.running_mean = m.running_var = None
            m.train()
            m.requires_grad_(True)
            ps += [p for p in m.parameters()]
    assert ps
    return ps


class SARStepper:
    """mr-eggplant/SAR forward_and_adapt_sar + reset, one batch per step(); model reset to src_state on construction."""

    def __init__(self, model, src_state, n_classes):
        self.model = model
        self.opt = SAM(configure_bn_tta(model, src_state), lr=0.00025, momentum=0.9, rho=0.05)
        self.margin = 0.4 * math.log(n_classes)
        self.m_state, self.o_state = copy.deepcopy(model.state_dict()), copy.deepcopy(self.opt.base.state_dict())
        self.ema, self.resets = None, 0

    def step(self, p, f):
        k = len(p)
        if k == 1:
            p, f = p.repeat(2, 1, 1), f.repeat(2, 1)
        model, opt = self.model, self.opt
        opt.zero_grad()
        out = model([p, f])['class_preds']
        e1 = entropy(out)
        f1 = e1 < self.margin
        (e1[f1].mean() if bool(f1.any()) else out.sum() * 0).backward()
        opt.first_step()
        out2 = model([p, f])['class_preds']
        e2 = entropy(out2)[f1]
        f2 = e2 < self.margin
        if bool(f2.any()):
            l2 = e2[f2].mean()
            self.ema = l2.item() if self.ema is None else 0.9 * self.ema + 0.1 * l2.item()
        else:
            l2 = out2.sum() * 0
        l2.backward()
        opt.second_step()
        if self.ema is not None and self.ema < 0.2:
            model.load_state_dict(self.m_state)
            opt.base.load_state_dict(self.o_state)
            self.ema, self.resets = None, self.resets + 1
        return out[:k].argmax(1).detach()


def run_sar(model, src_state, P, F_, n_classes):
    import torch
    S = SARStepper(model, src_state, n_classes)
    preds = [S.step(P[s:s + BS], F_[s:s + BS]) for s in range(0, len(P), BS)]
    return torch.cat(preds).cpu().numpy(), S.resets


# ---------------------------------------------------------------- SHOT
def shot_groups(model, lr0=1e-2):
    import torch
    bott = list(model.mlp_shared.parameters())
    bid = {id(p) for p in bott}
    head = {id(p) for p in model.classifier.parameters()}
    back = [p for p in model.parameters() if id(p) not in bid and id(p) not in head]
    model.classifier.requires_grad_(False)
    groups = [dict(params=back, lr=lr0 * 0.1, lr0=lr0 * 0.1), dict(params=bott, lr=lr0, lr0=lr0)]
    return torch.optim.SGD(groups, momentum=0.9, weight_decay=1e-3, nesterov=True)


def shot_labels(model, P, F_, C):
    """tim-learn/SHOT obtain_label (distance cosine, threshold 0, one refinement round), on GPU."""
    import torch
    import torch.nn.functional as F
    model.eval()
    fe, lo = [], []
    with torch.no_grad():
        for s in range(0, len(P), 8192):
            o = model([P[s:s + 8192], F_[s:s + 8192]])
            fe.append(o['features'].float())
            lo.append(o['class_preds'].float())
    fea, out = torch.cat(fe), torch.cat(lo)
    fea = F.normalize(torch.cat([fea, torch.ones(len(fea), 1, device=fea.device)], 1), p=2, dim=1)
    aff = out.softmax(1)
    predict = aff.argmax(1)
    labelset = torch.nonzero(torch.bincount(predict, minlength=C) > 0).flatten()
    for r in range(2):
        if r == 1:
            aff = F.one_hot(lab, C).float()
        initc = aff.t() @ fea / (1e-8 + aff.sum(0)[:, None])
        cen = F.normalize(initc[labelset], p=2, dim=1)
        lab = labelset[(1 - fea @ cen.t()).argmin(1)]
    return lab, float((lab == predict).float().mean())


def run_shot(model, P, F_, C, seed, epochs=15, ctrl=None):
    """ctrl = (ppi, fs, y) labeled source rows on the GPU -> matched control (CE on source rows, same steps/schedule)."""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    opt = shot_groups(model)
    n = len(P)
    per_ep = -(-n // BS)
    max_iter = epochs * per_ep
    it, agree = 0, []
    g = torch.Generator(device='cpu').manual_seed(seed)
    for ep in range(epochs):
        if ctrl is None:
            mem, a = shot_labels(model, P, F_, C)
            agree.append(a)
        model.train()
        perm = torch.randperm(n, generator=g).to(P.device)
        for s in range(0, n, BS):
            ix = perm[s:s + BS]
            it += 1
            if len(ix) < 2:
                continue
            dec = (1 + 10 * it / max_iter) ** (-0.75)
            for pg in opt.param_groups:
                pg['lr'] = pg['lr0'] * dec
            if ctrl is None:
                out = model([P[ix], F_[ix]])['class_preds']
                loss = 0.3 * F.cross_entropy(out, mem[ix])
                sm = out.softmax(1)
                ent = (-sm * torch.log(sm + 1e-5)).sum(1).mean()
                msm = sm.mean(0)
                loss = loss + ent - (-msm * torch.log(msm + 1e-5)).sum()
            else:
                cp, cf, cy = ctrl
                j = torch.randint(len(cy), (len(ix),), generator=g).to(cy.device)
                loss = F.cross_entropy(model([cp[j], cf[j]])['class_preds'], cy[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return agree, it


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['lame', 'sar', 'shot', 'shot_ctrl'])
    ap.add_argument('--seed', type=int, default=0, help='SHOT / control: torch seed (shuffle, dropout)')
    ap.add_argument('--order_seed', type=int, default=42, help='stream order (42 = the b5 order)')
    ap.add_argument('--weeks', default='forward')
    ap.add_argument('--max_rows', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=15)
    a = ap.parse_args()
    fw = B7.forward_weeks()
    weeks = fw if a.weeks == 'forward' else a.weeks.split(',')
    assert all(w in fw for w in weeks), weeks
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, classes, st = B7.load_source(dev)
    C = len(classes)
    src_state = {k: v.clone() for k, v in model.state_dict().items()}
    suf = ''
    if a.method in ('lame', 'sar') and a.order_seed != 42:
        suf = f'_o{a.order_seed}'
    if a.method.startswith('shot'):
        suf = f'_s{a.seed}'
    smoke = a.max_rows or a.epochs != 15
    od = f'{B7.QD}/infer_{a.method}{suf}' + ('_SMOKE' if smoke else '')
    os.makedirs(od, exist_ok=True)
    print('method', a.method, 'source', B7.RUN, 'out', od, 'dev', dev,
          torch.cuda.get_device_name(0) if dev == 'cuda' else '', flush=True)
    ctrl = None
    if a.method == 'shot_ctrl':
        po, fo, yo = B7.source_fit_rows(classes, st, 0.1)
        ctrl = (torch.from_numpy(po).to(dev), torch.from_numpy(fo).to(dev), torch.from_numpy(yo).long().to(dev))
        print('control source rows', len(yo), flush=True)
    for w in weeks:
        if os.path.exists(f'{od}/{w}.npz'):
            print(w, 'exists, skip', flush=True)
            continue
        t0 = time.time()
        R = B7.week_rows(w, classes, st, a.max_rows)
        if a.order_seed != 42:
            o = np.random.default_rng(a.order_seed).permutation(len(R['row']))
            R = {k: (v[o] if isinstance(v, np.ndarray) else v) for k, v in R.items()}
        P, F_ = torch.from_numpy(R['ppi']).to(dev), torch.from_numpy(R['fs']).to(dev)
        tl = time.time() - t0
        model.load_state_dict(src_state)
        extra = {}
        if a.method == 'lame':
            pred = run_lame(model, P, F_, dev)
        elif a.method == 'sar':
            pred, resets = run_sar(model, src_state, P, F_, C)
            extra = dict(resets=np.int64(resets))
            model, _, _ = B7.load_source(dev)          # BN running buffers were dropped; fresh module for the next week
        else:
            ev = torch.from_numpy(R['eval']).to(dev)
            agree, steps = run_shot(model, P[ev], F_[ev], C, a.seed + 1000 * fw.index(w), a.epochs,
                                    ctrl if a.method == 'shot_ctrl' else None)
            lg = B7.predict(model, R['ppi'], R['fs'], dev)
            if not torch.isfinite(lg).all():
                print(w, 'FAILED: non-finite logits; no output', flush=True)
                continue
            pred = lg.argmax(1).numpy()
            extra = dict(steps=np.int64(steps), n_adapt=np.int64(int(R['eval'].sum())),
                         pl_agree=np.array(agree, np.float32))
        B7.save(od, w, R, np.asarray(pred), classes, **extra)
        print(w, '%s load %.0fs total %.0fs %s' % (a.method, tl, time.time() - t0,
              {k: (v.tolist() if v.size < 4 else v[[0, -1]].tolist()) for k, v in extra.items()}), flush=True)


if __name__ == '__main__':
    main()
