#!/usr/bin/env python
"""
OWAD baseline port for the MEDIC maintenance benchmark (CESNET-TLS-Year22, W16 source).

Han et al., "Anomaly Detection in the Open World: Normality Shift Detection,
Explanation, and Adaptation" (NDSS 2023); reference code github.com/dongtsi/OWAD.

Port design (each OWAD module by name, mapped to 180-class classification):
  score          OWAD assumes a 1-D "normal-confidence" output. Port: the classifier's
                 max-softmax confidence under the CURRENT (possibly adapted) head.
  1. Calibrator  (paper SIV-A, Def. 3: C(f(x)) = FPR at threshold f(x) among control
                 normals; isotonic fit). For a normal-confidence score this is exactly
                 the empirical CDF of the control scores -> piecewise-linear monotone
                 ECDF interpolation (the isotonic solution on already-sorted data).
  2. ShiftDetector (SIV-B): K=10-bin histograms of calibrated control vs treatment;
                 permutation test, statistic KL(treat_hist || control_hist)
                 (reference code: scipy entropy(O,E)); 1000 rounds; fire at p<0.05.
  3. ShiftExplainer (SIV-C, Eq. 3-6): mask vectors m_c (control) and m_t (treatment)
                 in [0,1], gradient-descent on
                   L_acc (bin-wise L2 between the treatment histogram and the
                          mask-reconstructed histogram, M=50 bins; reference code
                          uses L2, paper text uses KL)
                 + L_lab (||1-m_c||_2 + ||m_t||_2)/(Nc+Nt)  [labeling overhead]
                 + L_det entropy of masks -(m log m + (1-m) log(1-m)) [determinism],
                 each term auto-calibrated by its initial magnitude then weighted
                 acc_wgt=5, ohd_wgt=10, det_wgt=1; SGD lr=20, 50 steps, masks clamped
                 to [1e-4, 1-1e-4] (all reference-code defaults from configs.yml).
                 Out-of-bound treatment samples (calibrated 0 or 1) are force-included
                 (paper SIV-C last paragraph).
  4. ShiftAdapter (SIV-D, Eq. 7-8): label the selected treatment samples (budget cap
                 below), keep control samples with m_c>0.5 weighted by m_c; parameter
                 importance Omega_i = E_{x~control, m~m_c}[ m * (d ||logits(x)||^2 /
                 d theta_i)^2 ] (Eq. 8, label-free logit-norm gradients); retrain with
                   L = CE_weighted / CE_0 + reg_wgt * sum_i Omega_i (theta_i-theta_old_i)^2 / R_0
                 (reference code normalises both terms by their initial detached
                 values; reg_wgt=0.1). Only the final linear layer (600->180) is
                 updated, matching MEDIC's repair scope.
                 NOTE the one unavoidable semantic change: OWAD retrains with its
                 ORIGINAL loss L_theta, which for its zero-positive models is
                 unsupervised (AE reconstruction / next-token). A discriminative
                 classifier's original loss is cross-entropy, which needs the bought
                 labels. In OWAD the human labels only FILTER anomalies out of the
                 selected treatment set; here they supervise the update. Same budget
                 accounting (count of human-labelled samples), richer per-label
                 supervision -- if anything this favours the baseline.
  online loop    (paper SIII-A): after adaptation the kept control samples plus the
                 labelled treatment samples become the new control set.

Budget fairness: MEDIC spends 32,890 labels over weeks 17..52 (K=10 x 3,289 flagged
app-weeks). OWAD gets B=900 labels per week in which its detector fires;
36 x 900 = 32,400 <= MEDIC's budget even if it fires every week.

Eval protocol: cached frozen outputs results/inference_auditfix/week_16_vanilla_bs64/
WEEK-2022-XX.npz; embeddings exist for a 10% subsample (embedding_indices), the same
subsample MEDIC's head-refit uses. Post-adaptation predictions are recomputed for that
subsample. Samples bought for labelling in week w are excluded from week-w metrics
(held-out convention of joint_repair_discriminative.py). Verified: cached
classifier.weight/bias reproduce cached softmax on the subset to 4e-6.

Output: results/inference/baseline_owad_w16/WEEK-2022-XX.npz
        (true_labels, pred_labels, embedding_indices, labeled_mask)
        + summary.json (firing weeks, p-values, labels spent, cumulative budget,
        acc / macro-F1 vs frozen on the identical eval mask).

Run:  python scripts/baselines/owad_port.py [--weeks 17 17]   # sanity: single week
CPU-only; full run via slurm_files/run_baseline_owad.slurm (cpu-killable).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as TF

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
sys.path.insert(0, ROOT)

IN_DIR = os.path.join(ROOT, "results/inference_auditfix/week_16_vanilla_bs64")
CKPT = os.path.join(ROOT, "exps/cesnet_multimodal_each_week_train_v01/week_16/weights/best_model.pth")
OUT_DIR = os.path.join(ROOT, "results/inference/baseline_owad_w16")

SOURCE_WEEK = 16
SEED = 42
N_CLASSES = 180

# ---- OWAD hyperparameters (reference configs.yml unless noted) ----
DET_BINS = 10          # ShiftDetector.test_bin_num
DET_ROUNDS = 1000      # ShiftDetector.test_numrounds
DET_ALPHA = 0.05       # ShiftDetector.test_thres
DET_SUBSAMPLE = 20000  # per-side subsample for the permutation test (cost control)
EXP_BINS = 50          # ShiftExplainer.bbin_num (M >> K)
EXP_LR = 20.0          # ShiftExplainer.lr
EXP_STEPS = 50         # ShiftExplainer.steps
ACC_WGT, OHD_WGT, DET_WGT = 5.0, 10.0, 1.0
MASK_CLIP = 1e-4
REG_WGT = 0.1          # ShiftAdapter.reg_wgt
ADAPT_EPOCHS = 30      # head-refit epochs (model-specific; ref uses 10 for its AE)
ADAPT_BS = 1024        # ShiftAdapter.batch_size
ADAPT_LR = 1e-3        # Adam for a linear head (ref: 1e-4 for its AE)
CONTROL_CAP = 40000    # control-set size cap (ref Eval.control_num = 50000)
BUDGET_PER_FIRING = 900  # 36*900 = 32400 <= MEDIC's 32890
EPS = 1e-12


def load_week(week):
    d = np.load(os.path.join(IN_DIR, f"WEEK-2022-{week:02d}.npz"))
    idx = d["embedding_indices"]
    return (d["embeddings"].astype(np.float32), d["true_labels"][idx].astype(np.int64),
            d["pred_labels"][idx].astype(np.int64), idx)


def head_scores(W, b, emb):
    """softmax probs + max-softmax confidence under the current head."""
    with torch.no_grad():
        logits = torch.from_numpy(emb) @ W.T + b
        p = TF.softmax(logits, dim=1)
        conf, pred = p.max(dim=1)
    return conf.numpy(), pred.numpy()


def calibrate(control_scores, x):
    """OWAD Calibrator: C(s) = FPR_{T=s}(control) = empirical CDF of control scores
    (piecewise-linear monotone interpolation = the isotonic fit of Def. 3)."""
    s = np.sort(control_scores)
    cdf = np.arange(1, len(s) + 1) / len(s)
    return np.interp(x, s, cdf, left=0.0, right=1.0)


def hist_prob(vals, bins):
    h, _ = np.histogram(vals, bins=bins, range=(0.0, 1.0))
    return (h + EPS) / (h.sum() + bins * EPS)


def shift_detect(p_c, p_t, rng):
    """OWAD ShiftDetector: permutation test, statistic KL(treatment||control)."""
    nc = min(DET_SUBSAMPLE, len(p_c))
    nt = min(DET_SUBSAMPLE, len(p_t))
    c = rng.choice(p_c, nc, replace=False)
    t = rng.choice(p_t, nt, replace=False)

    def stat(a, b):
        ha, hb = hist_prob(a, DET_BINS), hist_prob(b, DET_BINS)
        return float(np.sum(ha * np.log(ha / hb)))

    obs = stat(t, c)
    pool = np.concatenate([c, t])
    cnt = 0
    for _ in range(DET_ROUNDS):
        rng.shuffle(pool)
        if stat(pool[nc:], pool[:nc]) >= obs:
            cnt += 1
    return obs, (cnt + 1) / (DET_ROUNDS + 1)


def explain(p_c, p_t):
    """OWAD ShiftExplainer (Eq. 3-6): optimise masks m_c, m_t to reconstruct the
    treatment histogram from kept-control + selected-treatment samples."""
    bin_c = np.clip((p_c * EXP_BINS).astype(np.int64), 0, EXP_BINS - 1)
    bin_t = np.clip((p_t * EXP_BINS).astype(np.int64), 0, EXP_BINS - 1)
    bc = torch.from_numpy(bin_c)
    bt = torch.from_numpy(bin_t)
    ht = torch.zeros(EXP_BINS).index_add_(0, bt, torch.ones(len(bin_t)))
    ht = ht / ht.sum()

    n = len(p_c) + len(p_t)
    m_c = torch.full((len(p_c),), 0.5, requires_grad=True)
    m_t = torch.full((len(p_t),), 0.5, requires_grad=True)
    opt = torch.optim.SGD([m_c, m_t], lr=EXP_LR)
    cali = None
    for _ in range(EXP_STEPS):
        opt.zero_grad()
        hr = (torch.zeros(EXP_BINS).index_add(0, bc, m_c)
              + torch.zeros(EXP_BINS).index_add(0, bt, m_t))
        hr = hr / (m_c.sum() + m_t.sum() + EPS)
        l_acc = ((hr - ht) ** 2).sum()                          # ref code: bin-wise L2
        l_lab = (torch.norm(1 - m_c, p=2) + torch.norm(m_t, p=2)) / n
        mm = torch.cat([m_c, m_t]).clamp(MASK_CLIP, 1 - MASK_CLIP)
        l_det = (-(mm * mm.log() + (1 - mm) * (1 - mm).log())).mean()
        if cali is None:  # reference auto-calibration by initial magnitudes
            cali = [1.0 / max(float(x), EPS) for x in (l_acc, l_lab, l_det)]
        loss = (ACC_WGT * cali[0] * l_acc + OHD_WGT * cali[1] * l_lab
                + DET_WGT * cali[2] * l_det)
        loss.backward()
        opt.step()
        with torch.no_grad():
            m_c.clamp_(MASK_CLIP, 1 - MASK_CLIP)
            m_t.clamp_(MASK_CLIP, 1 - MASK_CLIP)
    return m_c.detach().numpy(), m_t.detach().numpy()


def omega(W, b, emb_c, mask_c):
    """OWAD Eq. 8: Omega_i = E[m * (d ||logits||^2 / d theta_i)^2] over control.
    For a linear head, d||z||^2/dW = 2 z x^T, d||z||^2/db = 2 z (per sample) --
    computed in closed form."""
    with torch.no_grad():
        X = torch.from_numpy(emb_c)
        m = torch.from_numpy(mask_c)
        Z = X @ W.T + b                                   # (N, C)
        mz2 = m[:, None] * Z ** 2                         # m * z^2
        om_W = 4.0 * (mz2.T @ (X ** 2)) / len(X)          # (C, D)
        om_b = 4.0 * mz2.mean(dim=0)                      # (C,)
    # normalise so REG_WGT is scale-free across weeks
    s = max(float(om_W.max()), float(om_b.max()), EPS)
    return om_W / s, om_b / s


def adapt_head(W0, b0, emb, lab, wgt, om_W, om_b, seed):
    """OWAD ShiftAdapter Eq. 7: weighted CE + Omega-weighted consolidation,
    both terms normalised by their initial detached values (reference code)."""
    g = torch.Generator().manual_seed(seed)
    W = W0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    X = torch.from_numpy(emb)
    y = torch.from_numpy(lab)
    w = torch.from_numpy(wgt.astype(np.float32))
    opt = torch.optim.Adam([W, b], lr=ADAPT_LR)
    ce0 = reg0 = None
    for _ in range(ADAPT_EPOCHS):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), ADAPT_BS):
            j = perm[i:i + ADAPT_BS]
            opt.zero_grad()
            logits = X[j] @ W.T + b
            ce = (TF.cross_entropy(logits, y[j], reduction="none") * w[j]).sum() / (w[j].sum() + EPS)
            reg = (om_W * (W - W0) ** 2).sum() + (om_b * (b - b0) ** 2).sum()
            if ce0 is None:
                ce0 = max(float(ce.detach()), EPS)
                reg0 = 1.0  # reg starts at 0; normalise by CE scale instead
            loss = ce / ce0 + REG_WGT * reg / reg0
            loss.backward()
            opt.step()
    return W.detach(), b.detach()


def macro_f1(true, pred):
    f1 = []
    for c in np.unique(true):
        tp = np.sum((true == c) & (pred == c))
        d = 2 * tp + np.sum((true != c) & (pred == c)) + np.sum((true == c) & (pred != c))
        f1.append(2 * tp / d if d > 0 else 0.0)
    return float(np.mean(f1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", nargs=2, type=int, default=[17, 52])
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    W = sd["classifier.weight"].float()
    b = sd["classifier.bias"].float()

    rng = np.random.default_rng(SEED)
    ctl_emb, ctl_lab, _, _ = load_week(SOURCE_WEEK)
    if len(ctl_emb) > CONTROL_CAP:
        keep = rng.choice(len(ctl_emb), CONTROL_CAP, replace=False)
        ctl_emb, ctl_lab = ctl_emb[keep], ctl_lab[keep]

    summary = {"method": "OWAD port (Han et al., NDSS'23) - max-softmax score, head-only adaptation",
               "source_week": SOURCE_WEEK, "budget_per_firing": BUDGET_PER_FIRING,
               "medic_budget_reference": 32890,
               "hyperparams": {"det_bins": DET_BINS, "det_rounds": DET_ROUNDS,
                               "alpha": DET_ALPHA, "exp_bins": EXP_BINS,
                               "acc_ohd_det_wgt": [ACC_WGT, OHD_WGT, DET_WGT],
                               "reg_wgt": REG_WGT, "adapt_epochs": ADAPT_EPOCHS,
                               "control_cap": CONTROL_CAP},
               "eval_note": ("10% embedding subsample (embedding_indices), identical "
                             "flows across methods; bought samples excluded from "
                             "week-of-purchase metrics"),
               "weeks": {}}
    cumulative = 0

    for week in range(args.weeks[0], args.weeks[1] + 1):
        t0 = time.time()
        emb, lab, frozen_pred, idx = load_week(week)
        wk_rng = np.random.default_rng(SEED + week)

        s_c, _ = head_scores(W, b, ctl_emb)
        s_t, pred_t = head_scores(W, b, emb)
        p_c = calibrate(s_c, s_c)
        p_t = calibrate(s_c, s_t)

        obs, pval = shift_detect(p_c, p_t, wk_rng)
        fired = bool(pval < DET_ALPHA)
        labeled_mask = np.zeros(len(emb), dtype=bool)
        n_bought = 0

        if fired:
            m_c, m_t = explain(p_c, p_t)
            # out-of-bound treatment samples force-included (paper SIV-C)
            oob = (s_t < s_c.min()) | (s_t > s_c.max())
            order = np.argsort(-(m_t + oob.astype(np.float32)))  # oob first, then by mask
            buy = order[:BUDGET_PER_FIRING]
            labeled_mask[buy] = True
            n_bought = len(buy)
            cumulative += n_bought

            keep_c = m_c > 0.5
            X_fit = np.concatenate([ctl_emb[keep_c], emb[buy]])
            y_fit = np.concatenate([ctl_lab[keep_c], lab[buy]])
            w_fit = np.concatenate([m_c[keep_c], np.ones(n_bought, dtype=np.float32)])
            om_W, om_b = omega(W, b, ctl_emb, m_c)
            W, b = adapt_head(W, b, X_fit, y_fit, w_fit, om_W, om_b, SEED + week)

            # online control update (paper SIII-A): kept control + bought treatment
            ctl_emb = np.concatenate([ctl_emb[keep_c], emb[buy]])
            ctl_lab = np.concatenate([ctl_lab[keep_c], lab[buy]])
            if len(ctl_emb) > CONTROL_CAP:
                keep = wk_rng.choice(len(ctl_emb), CONTROL_CAP, replace=False)
                ctl_emb, ctl_lab = ctl_emb[keep], ctl_lab[keep]

            _, pred_t = head_scores(W, b, emb)  # post-adaptation predictions

        np.savez(os.path.join(OUT_DIR, f"WEEK-2022-{week:02d}.npz"),
                 true_labels=lab, pred_labels=pred_t,
                 embedding_indices=idx, labeled_mask=labeled_mask)

        ev = ~labeled_mask
        acc = float((pred_t[ev] == lab[ev]).mean())
        mf1 = macro_f1(lab[ev], pred_t[ev])
        acc_fr = float((frozen_pred[ev] == lab[ev]).mean())
        mf1_fr = macro_f1(lab[ev], frozen_pred[ev])
        summary["weeks"][f"{week:02d}"] = {
            "fired": fired, "p_value": round(pval, 5), "kl_stat": round(obs, 5),
            "labels_spent": n_bought, "cumulative_labels": cumulative,
            "acc": round(acc, 4), "macro_f1": round(mf1, 4),
            "acc_frozen": round(acc_fr, 4), "macro_f1_frozen": round(mf1_fr, 4),
            "control_size": int(len(ctl_emb)), "seconds": round(time.time() - t0, 1)}
        print(f"[wk {week}] fired={fired} p={pval:.4f} labels={n_bought} "
              f"cum={cumulative} acc {acc_fr:.4f}->{acc:.4f} "
              f"macroF1 {mf1_fr:.4f}->{mf1:.4f} ({time.time()-t0:.0f}s)", flush=True)

        with open(os.path.join(OUT_DIR, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)

    print("done; cumulative labels:", cumulative)


if __name__ == "__main__":
    main()
