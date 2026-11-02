#!/usr/bin/env python
"""FAIL-FAST: is Evidential Deep Learning (EDL) relevant for MEDIC?

MEDIC refits a linear multinomial head on the frozen 600-d embeddings. EDL swaps
that head's loss so it outputs Dirichlet evidence and an explicit epistemic
uncertainty (vacuity u = K / sum(alpha)). The PROMISE: a flow whose embedding
sits far from every learned application gets high uncertainty instead of a
confident wrong label.

THE CRUX (from the error anatomy): drifted flows split into
  - collision-type (~35%): the flow lands INSIDE another application's dense
    region (eset-edf -> instagram), so softmax is CONFIDENTLY wrong. Such a flow
    is NOT far from all training data, so EDL vacuity should ALSO stay low here.
  - scatter-type   (~65%): the flow disperses into sparse space, low softmax
    confidence already. EDL should give high vacuity here, but so does entropy.

So the fail-fast asks: does EDL vacuity detect drift MATERIALLY better than plain
softmax uncertainty, ESPECIALLY on the confident collisions where the current
detector struggles? If not, EDL is not worth a full maintenance run.

Trains an EDL head and a plain softmax head on the same reference-week embeddings
(apples to apples), then compares flow-level and application-week drift-detection
AUROC. Reference / source week = 16 (never named in outputs).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
INF = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
REF = 16
K = 180
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
COLLISION_APP = 56   # eset-edf -> instagram (confident collision)
SCATTER_APP = 57     # eset-edtd (scatter)
DOCKER_APP = 49      # docker-registry -> adobe-cloud
rng = np.random.RandomState(42)


def load_week(w):
    d = np.load(INF / f'WEEK-2022-{w:02d}.npz')
    emb = d['embeddings'].astype(np.float32)
    idx = d['embedding_indices']
    lab = d['true_labels'][idx].astype(int)
    pred = d['pred_labels'][idx].astype(int)          # deployed head prediction
    sm = d['softmax'][idx].astype(np.float32)         # deployed softmax
    return emb, lab, pred, sm, d['true_labels'].astype(int), d['pred_labels'].astype(int)


def per_app_f1(true, pred):
    out = {}
    for c in np.unique(true):
        tm, pm = true == c, pred == c
        tp = np.sum(tm & pm)
        den = 2 * tp + np.sum(~tm & pm) + np.sum(tm & ~pm)
        out[int(c)] = 2 * tp / den if den > 0 else 0.0
    return out


# ---------------- heads ----------------
class LinHead(nn.Module):
    def __init__(self, d=600, k=K):
        super().__init__()
        self.fc = nn.Linear(d, k)

    def forward(self, x):
        return self.fc(x)


def edl_loss(logits, y1h, ep, anneal=10):
    """Sensoy et al. 2018: Bayes risk of cross-entropy + annealed KL to uniform."""
    evidence = Fn.softplus(logits)
    alpha = evidence + 1.0
    S = alpha.sum(1, keepdim=True)
    # expected cross-entropy (digamma form)
    ce = (y1h * (torch.digamma(S) - torch.digamma(alpha))).sum(1).mean()
    # KL(Dir(alpha_tilde) || Dir(1)); alpha_tilde removes evidence of the true class
    at = y1h + (1 - y1h) * alpha
    Sa = at.sum(1, keepdim=True)
    kl = (torch.lgamma(Sa).squeeze(1) - torch.lgamma(torch.tensor(float(K), device=logits.device))
          - torch.lgamma(at).sum(1)
          + ((at - 1) * (torch.digamma(at) - torch.digamma(Sa))).sum(1)).mean()
    lam = min(1.0, ep / anneal)
    return ce + lam * kl


def train_head(Xtr, ytr, edl=True, epochs=120):
    net = LinHead().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.tensor(Xtr, device=DEV)
    yt = torch.tensor(ytr, device=DEV)
    y1h = Fn.one_hot(yt, K).float()
    n = len(Xt)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, 2048):
            b = perm[i:i + 2048]
            opt.zero_grad()
            logits = net(Xt[b])
            if edl:
                loss = edl_loss(logits, y1h[b], ep)
            else:
                loss = Fn.cross_entropy(logits, yt[b])
            loss.backward()
            opt.step()
    return net


@torch.no_grad()
def edl_scores(net, X):
    logits = net(torch.tensor(X, device=DEV))
    evidence = Fn.softplus(logits)
    alpha = evidence + 1.0
    S = alpha.sum(1)
    p = (alpha / S.unsqueeze(1)).cpu().numpy()
    vac = (K / S).cpu().numpy()                    # epistemic uncertainty (vacuity)
    pred = p.argmax(1)
    return pred, p, vac


@torch.no_grad()
def sm_scores(net, X):
    logits = net(torch.tensor(X, device=DEV))
    p = Fn.softmax(logits, 1).cpu().numpy()
    pred = p.argmax(1)
    return pred, p


def entropy(p):
    return -(p * np.log(p + 1e-12)).sum(1)


def main():
    print(f'device={DEV}')
    # ---- reference week: train/val split ----
    emb, lab, pred_dep, sm_dep, _, _ = load_week(REF)
    mu, sd = emb.mean(0), emb.std(0) + 1e-6
    Z = (emb - mu) / sd
    n = len(Z)
    val = rng.rand(n) < 0.2
    Xtr, ytr = Z[~val], lab[~val]
    Xva, yva = Z[val], lab[val]

    print('training EDL head...'); edl = train_head(Xtr, ytr, edl=True)
    print('training softmax head...'); smh = train_head(Xtr, ytr, edl=False)

    # ---- sanity: in-distribution accuracy ----
    pe, _, vac_va = edl_scores(edl, Xva)
    ps, pva_s = sm_scores(smh, Xva)
    acc_edl = (pe == yva).mean(); acc_sm = (ps == yva).mean()
    acc_dep = (pred_dep[val] == yva).mean()
    print(f'\nID val acc: EDL {acc_edl:.3f} | softmax-LR {acc_sm:.3f} | deployed {acc_dep:.3f}')
    if acc_edl < 0.60:
        print('ABORT: EDL head cannot classify in-distribution; not a fair test.')
        return

    # ID uncertainty references (correctly classified val flows)
    id_correct = pe == yva
    vac_id = vac_va[id_correct]
    ent_id = entropy(pva_s[id_correct])

    # ---- forward weeks: collect flow-level uncertainties ----
    refF1 = per_app_f1(*(lambda d: (d['true_labels'], d['pred_labels']))(np.load(INF / f'WEEK-2022-{REF:02d}.npz')))
    rows = []            # per-flow: (week, app, mis_dep, vac, ent_lr, maxp_lr, ent_dep)
    appweek = {}         # (app,week) -> dict of uncertainty means + degraded flag
    for w in range(17, 53):
        p = INF / f'WEEK-2022-{w:02d}.npz'
        if not p.exists():
            continue
        e, la, prd, smd, tfull, pfull = load_week(w)
        Zf = (e - mu) / sd
        pe_f, _, vac_f = edl_scores(edl, Zf)
        ps_f, pv_f = sm_scores(smh, Zf)
        ent_lr = entropy(pv_f); maxp_lr = pv_f.max(1)
        ent_dep = entropy(smd)
        mis_dep = prd != la                      # deployed head wrong (drift proxy at flow level)
        for j in range(len(la)):
            rows.append((w, la[j], mis_dep[j], vac_f[j], ent_lr[j], 1 - maxp_lr[j], ent_dep[j]))
        wf1 = per_app_f1(tfull, pfull)
        for c in np.unique(la):
            deg = (c in refF1) and (refF1[c] - wf1.get(int(c), 0.0) > 0.15)
            mk = la == c
            appweek[(int(c), w)] = dict(vac=vac_f[mk].mean(), ent_lr=ent_lr[mk].mean(),
                                        ent_dep=ent_dep[mk].mean(), deg=int(deg))
    rows = np.array(rows, dtype=object)
    W = rows[:, 0].astype(int); APP = rows[:, 1].astype(int)
    MIS = rows[:, 2].astype(bool)
    VAC = rows[:, 3].astype(float); ENTLR = rows[:, 4].astype(float)
    OMX = rows[:, 5].astype(float); ENTDEP = rows[:, 6].astype(float)

    # ---- flow-level AUROC: ID-correct (neg) vs forward-misclassified (pos) ----
    def auroc(pos_scores, neg_scores):
        y = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
        s = np.r_[pos_scores, neg_scores]
        return roc_auc_score(y, s)

    mis = MIS
    print('\n=== FLOW-LEVEL drift detection AUROC (ID-correct vs forward-misclassified) ===')
    print(f'  EDL vacuity      : {auroc(VAC[mis], vac_id):.3f}')
    print(f'  softmax-LR entropy: {auroc(ENTLR[mis], ent_id):.3f}')
    print(f'  softmax-LR 1-maxp : {auroc(OMX[mis], 1 - pva_s[id_correct].max(1)):.3f}')
    print(f'  deployed entropy  : {auroc(ENTDEP[mis], entropy(sm_dep[val][id_correct])):.3f}')

    # ---- CRUX: collision vs scatter confident-wrong flows ----
    print('\n=== CRUX: median uncertainty on post-jump MISCLASSIFIED flows ===')
    print(f'{"cohort":22s} {"n":>6s} {"EDL vac":>9s} {"LR ent":>8s} {"dep ent":>8s}')
    print(f'{"ID correct (ref)":22s} {len(vac_id):>6d} {np.median(vac_id):>9.3f} '
          f'{np.median(ent_id):>8.3f} {np.median(entropy(sm_dep[val][id_correct])):>8.3f}')
    for name, app in [('collision eset-edf', COLLISION_APP), ('docker-registry', DOCKER_APP),
                      ('scatter eset-edtd', SCATTER_APP)]:
        mk = (APP == app) & MIS & (W >= 30)      # after typical onset
        if mk.sum() < 5:
            print(f'{name:22s} {int(mk.sum()):>6d}  (too few)'); continue
        print(f'{name:22s} {int(mk.sum()):>6d} {np.median(VAC[mk]):>9.3f} '
              f'{np.median(ENTLR[mk]):>8.3f} {np.median(ENTDEP[mk]):>8.3f}')

    # ---- application-week detection AUROC (the paper's real task) ----
    keys = list(appweek)
    deg = np.array([appweek[k]['deg'] for k in keys])
    if deg.sum() >= 5 and (deg == 0).sum() >= 5:
        vac_aw = np.array([appweek[k]['vac'] for k in keys])
        entlr_aw = np.array([appweek[k]['ent_lr'] for k in keys])
        entdep_aw = np.array([appweek[k]['ent_dep'] for k in keys])
        print('\n=== APPLICATION-WEEK degradation detection AUROC ===')
        print(f'  (degraded app-weeks={int(deg.sum())} / healthy={int((deg==0).sum())})')
        print(f'  EDL mean vacuity   : {roc_auc_score(deg, vac_aw):.3f}')
        print(f'  softmax-LR mean ent: {roc_auc_score(deg, entlr_aw):.3f}')
        print(f'  deployed mean ent  : {roc_auc_score(deg, entdep_aw):.3f}')
        print('  (current MEDIC BBSE-corrected residual detector ~0.90, from status docs)')

    print('\nDONE fail-fast.')


if __name__ == '__main__':
    main()
