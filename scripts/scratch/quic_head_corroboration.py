#!/usr/bin/env python
"""QUIC corroboration of mechanism v2 (weekly-refit multinomial LR head on
frozen embeddings) beyond CESNET-TLS.

Protocol (simplified mirror of the TLS mechanism-v2 protocol):
  * Source: CESNET-QUIC22 week 44 (frozen model), eval weeks 45-47.
  * Inference npz: results/inference_auditfix/WEEK-2022-44_vanilla_bs64/
    (true_labels/pred_labels/softmax full; embeddings = 10% subsample via
    embedding_indices, 600-d, 102 classes).
  * Degraded GT per class-week: f1_ref (per-class F1 of the frozen model on
    the source week-44 test data) - f1_w; degraded = drop > 0.15 and
    week support >= 30 (TLS constants), computed on the FULL arrays.
  * Label-free flags = BBSE-corrected entropy residual r_corr > THR_TLS
    (the TLS week-16 calibrated operating point, transferred as-is — no
    QUIC-side recalibration) OR region-death (predicted region healthy in
    ref [>=20 samples] but < 20 samples in week w). Both are label-free.
  * Oracle flags = all degraded classes (ceiling).
  * Head: multinomial LR (lbfgs, class_weight='balanced', C=1) trained on
    [source-week embedded samples per class, cap 150] + [K=10 current-week
    embedded shots per flagged class, true labels, held out of eval;
    adaptive n_shots = min(K, n_emb_c // 2)].
  * Eval: week-w embedded subsample minus held-out shots; macro-F1 over
    classes present (>=1 true sample) in the eval mask. Baselines on the
    SAME mask: deployed frozen softmax argmax (pred_labels) and
    source-prototype NCM.
  * Seeds {1, 2} for the shot/cap draws; report mean.

Output: results/quic_head/quic_head_corroboration.json + stdout table.
"""
import json
import os
import sys

import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts/analysis"))

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

import precision_isolation_ablation as pia  # tracked module, imported read-only

INF_DIR = os.path.join(ROOT, "results/inference_auditfix/WEEK-2022-44_vanilla_bs64")
OUT_DIR = os.path.join(ROOT, "results/quic_head")
REF_WEEK = 44
EVAL_WEEKS = [45, 46, 47]
K = 10
SEEDS = [1, 2]
SRC_CAP = 150
DELTA_DEG = 0.15          # TLS constant
N_MIN = 30                # TLS constant (week support gate for degraded GT)
THR_TLS = 0.21595234348064105  # TLS week-16 monitor operating point, transferred
N_MIN_REGION = 20         # region-death / residual-scorable gate (TLS constant)


def load_week(week):
    d = np.load(os.path.join(INF_DIR, f"WEEK-2022-{week}.npz"))
    return (d["true_labels"].astype(np.int64), d["pred_labels"].astype(np.int64),
            d["softmax"], d["embeddings"].astype(np.float64),
            d["embedding_indices"].astype(np.int64))


def r_corr_scores(pred, soft, ref, num_classes):
    """BBSE-corrected entropy residual per class (NaN where not scorable).
    Copy of the r_corr branch of precision_isolation_ablation.score_arrays
    (MFWDD omitted — not needed here)."""
    C, C_T_pinv = ref["C"], ref["C_T_pinv"]
    ref_region_H, cell_H = ref["ref_region_H"], ref["cell_H"]
    H = pia.entropy_rows(soft)
    p_bbse, _ = pia.estimate_label_dist(pred, num_classes, C_T_pinv)
    r_corr = np.full(num_classes, np.nan)
    for c in range(num_classes):
        rmask = pred == c
        if rmask.sum() < N_MIN_REGION or np.isnan(ref_region_H[c]):
            continue
        obs = H[rmask].mean()
        mass = p_bbse * C[:, c]
        valid = (mass > 0) & ~np.isnan(cell_H[:, c])
        if valid.sum() > 0 and mass[valid].sum() > 0:
            w = mass[valid] / mass[valid].sum()
            r_corr[c] = obs - float(np.dot(w, cell_H[valid, c]))
        else:
            r_corr[c] = obs - ref_region_H[c]
    return r_corr


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"[load] reference week {REF_WEEK}")
    rt, rp, rs, re_, rei = load_week(REF_WEEK)
    num_classes = rs.shape[1]
    print(f"  num_classes={num_classes}  n_full={len(rt)}  n_emb={len(rei)}")

    ref = pia.build_reference(rt, rp, rs, re_, rei, num_classes)
    f1_ref = ref["f1_ref"]
    ref_region_count = np.bincount(rp, minlength=num_classes)

    src_emb = re_
    src_lab = rt[rei]

    # source prototypes for NCM
    protos = np.full((num_classes, src_emb.shape[1]), np.nan)
    for c in range(num_classes):
        m = src_lab == c
        if m.sum() > 0:
            protos[c] = src_emb[m].mean(axis=0)
    valid_protos = ~np.isnan(protos[:, 0])
    vidx = np.where(valid_protos)[0]
    P = protos[vidx]
    pp = (P * P).sum(axis=1)

    def ncm_predict(X):
        d2 = -2.0 * X @ P.T + pp[None, :]
        return vidx[d2.argmin(axis=1)]

    src_idx_by_class = {c: np.where(src_lab == c)[0] for c in range(num_classes)
                        if (src_lab == c).sum() > 0}

    results = {"config": dict(inf_dir=INF_DIR, ref_week=REF_WEEK,
                              eval_weeks=EVAL_WEEKS, K=K, seeds=SEEDS,
                              src_cap=SRC_CAP, delta_deg=DELTA_DEG, n_min=N_MIN,
                              thr_tls=THR_TLS, n_min_region=N_MIN_REGION,
                              num_classes=num_classes),
               "weeks": {}}

    for w in EVAL_WEEKS:
        print(f"[week {w}] loading")
        wt, wp, ws, we, wei = load_week(w)
        f1_w = pia.per_class_f1(wt, wp, num_classes)
        support_w = np.bincount(wt, minlength=num_classes)

        degraded = np.zeros(num_classes, bool)
        ok = ~np.isnan(f1_ref) & ~np.isnan(f1_w)
        degraded[ok] = ((f1_ref[ok] - f1_w[ok]) > DELTA_DEG) & (support_w[ok] >= N_MIN)

        # label-free flags
        rc = r_corr_scores(wp, ws, ref, num_classes)
        week_region_count = np.bincount(wp, minlength=num_classes)
        region_death = (ref_region_count >= N_MIN_REGION) & \
                       (week_region_count < N_MIN_REGION)
        flags_lf = ((~np.isnan(rc)) & (rc > THR_TLS)) | region_death

        deg_set = set(np.where(degraded)[0].tolist())
        lf_set = set(np.where(flags_lf)[0].tolist())
        print(f"  degraded={len(deg_set)}  lf_flags={len(lf_set)} "
              f"(residual={int(((~np.isnan(rc)) & (rc > THR_TLS)).sum())}, "
              f"region_death={int(region_death.sum())})  "
              f"lf∩deg={len(lf_set & deg_set)}")

        emb_lab = wt[wei]
        emb_pred_deployed = wp[wei]
        idx_by_class = {c: np.where(emb_lab == c)[0] for c in range(num_classes)}

        wk = {"n_degraded": len(deg_set), "n_flag_lf": len(lf_set),
              "n_flag_residual": int(((~np.isnan(rc)) & (rc > THR_TLS)).sum()),
              "n_flag_region_death": int(region_death.sum()),
              "n_lf_and_degraded": len(lf_set & deg_set),
              "modes": {}}

        for mode, flags in [("labelfree", sorted(lf_set)),
                            ("oracle", sorted(deg_set))]:
            per_seed = []
            for seed in SEEDS:
                rng = np.random.RandomState(seed)
                held = []
                labels_spent = 0
                n_repaired = 0
                for c in flags:
                    idx_c = idx_by_class.get(c, np.array([], int))
                    n_shots = min(K, len(idx_c) // 2)
                    if n_shots == 0:
                        continue
                    pick = rng.choice(idx_c, n_shots, replace=False)
                    held.append(pick)
                    labels_spent += n_shots
                    n_repaired += 1
                held = np.concatenate(held) if held else np.array([], int)

                # training set: capped source pool + current-week shots
                Xtr, ytr = [], []
                for c, idx_c in src_idx_by_class.items():
                    take = idx_c if len(idx_c) <= SRC_CAP else \
                        rng.choice(idx_c, SRC_CAP, replace=False)
                    Xtr.append(src_emb[take])
                    ytr.append(np.full(len(take), c))
                if len(held) > 0:
                    Xtr.append(we[held])
                    ytr.append(emb_lab[held])
                Xtr = np.concatenate(Xtr)
                ytr = np.concatenate(ytr)

                clf = LogisticRegression(solver="lbfgs", C=1.0,
                                         class_weight="balanced", max_iter=1000)
                clf.fit(Xtr, ytr)

                mask = np.ones(len(emb_lab), bool)
                mask[held] = False
                y_eval = emb_lab[mask]
                present = np.unique(y_eval)
                head_pred = clf.predict(we[mask])
                ncm_pred = ncm_predict(we[mask])
                dep_pred = emb_pred_deployed[mask]

                # v3-style selective routing: deployed softmax by default,
                # head where either head- or deployed-predicted class is flagged
                flag_arr = np.zeros(num_classes, bool)
                flag_arr[list(flags)] = True
                route = flag_arr[dep_pred] | flag_arr[head_pred]
                routed_pred = np.where(route, head_pred, dep_pred)

                f1_head = f1_score(y_eval, head_pred, labels=present,
                                   average="macro", zero_division=0)
                f1_dep = f1_score(y_eval, dep_pred, labels=present,
                                  average="macro", zero_division=0)
                f1_ncm = f1_score(y_eval, ncm_pred, labels=present,
                                  average="macro", zero_division=0)
                f1_routed = f1_score(y_eval, routed_pred, labels=present,
                                     average="macro", zero_division=0)

                # decomposition: degraded vs stable classes (present only)
                deg_present = [c for c in present if c in deg_set]
                stab_present = [c for c in present if c not in deg_set]

                def grp(pred, cls):
                    if not cls:
                        return float("nan")
                    return float(f1_score(y_eval, pred, labels=cls,
                                          average="macro", zero_division=0))

                rec = dict(seed=seed, f1_head=float(f1_head),
                           f1_deployed=float(f1_dep),
                           f1_ncm=float(f1_ncm),
                           f1_routed=float(f1_routed),
                           f1_head_deg=grp(head_pred, deg_present),
                           f1_deployed_deg=grp(dep_pred, deg_present),
                           f1_routed_deg=grp(routed_pred, deg_present),
                           f1_head_stab=grp(head_pred, stab_present),
                           f1_deployed_stab=grp(dep_pred, stab_present),
                           f1_routed_stab=grp(routed_pred, stab_present),
                           labels_spent=int(labels_spent),
                           n_repaired=int(n_repaired),
                           n_eval=int(mask.sum()),
                           n_present=int(len(present)),
                           n_deg_present=len(deg_present))
                per_seed.append(rec)
                print(f"  [{mode} seed {seed}] head={f1_head:.4f} "
                      f"routed={f1_routed:.4f} deployed={f1_dep:.4f} "
                      f"ncm={f1_ncm:.4f} | deg: head={rec['f1_head_deg']:.4f} "
                      f"dep={rec['f1_deployed_deg']:.4f} "
                      f"routed={rec['f1_routed_deg']:.4f} | stab: "
                      f"head={rec['f1_head_stab']:.4f} "
                      f"dep={rec['f1_deployed_stab']:.4f} "
                      f"routed={rec['f1_routed_stab']:.4f} | "
                      f"labels={labels_spent} repaired={n_repaired}/{len(flags)}")
            wk["modes"][mode] = {
                "per_seed": per_seed,
                "mean": {k: float(np.mean([s[k] for s in per_seed]))
                         for k in ("f1_head", "f1_deployed", "f1_ncm",
                                   "f1_routed", "f1_head_deg",
                                   "f1_deployed_deg", "f1_routed_deg",
                                   "f1_head_stab", "f1_deployed_stab",
                                   "f1_routed_stab",
                                   "labels_spent", "n_repaired")}}
        results["weeks"][str(w)] = wk

    out = os.path.join(OUT_DIR, "quic_head_corroboration.json")
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"[done] wrote {out}")

    # summary table
    print("\nweek | deployed | head(LF) | routed(LF) | head(orc) | routed(orc) "
          "| NCM | deg | LF-flag | labels(LF/orc)")
    for w in EVAL_WEEKS:
        wk = results["weeks"][str(w)]
        lf, orc = wk["modes"]["labelfree"]["mean"], wk["modes"]["oracle"]["mean"]
        print(f"{w} | {lf['f1_deployed']:.4f} | {lf['f1_head']:.4f} | "
              f"{lf['f1_routed']:.4f} | {orc['f1_head']:.4f} | "
              f"{orc['f1_routed']:.4f} | {lf['f1_ncm']:.4f} | "
              f"{wk['n_degraded']} | {wk['n_flag_lf']} | "
              f"{lf['labels_spent']:.0f}/{orc['labels_spent']:.0f}")
    print("\nDEGRADED-class macro-F1 (deployed -> head / routed):")
    for w in EVAL_WEEKS:
        wk = results["weeks"][str(w)]
        lf, orc = wk["modes"]["labelfree"]["mean"], wk["modes"]["oracle"]["mean"]
        print(f"{w} LF:  {lf['f1_deployed_deg']:.4f} -> head {lf['f1_head_deg']:.4f}"
              f" / routed {lf['f1_routed_deg']:.4f} | stable: "
              f"{lf['f1_deployed_stab']:.4f} -> head {lf['f1_head_stab']:.4f}"
              f" / routed {lf['f1_routed_stab']:.4f}")
        print(f"{w} ORC: {orc['f1_deployed_deg']:.4f} -> head {orc['f1_head_deg']:.4f}"
              f" / routed {orc['f1_routed_deg']:.4f} | stable: "
              f"{orc['f1_deployed_stab']:.4f} -> head {orc['f1_head_stab']:.4f}"
              f" / routed {orc['f1_routed_stab']:.4f}")


if __name__ == "__main__":
    main()
