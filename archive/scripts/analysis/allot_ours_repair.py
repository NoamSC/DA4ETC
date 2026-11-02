"""
PASS B of the Allot "ours" pipeline: detector-v5 flags + paid-bank weekly
multinomial LR head on frozen embeddings.

Mirrors the CESNET headline configuration (slurm_files/run_disc_detv5.slurm ->
joint_repair_discriminative.py --decision multinomial --bank paid --fast
--shots current --holdout --K 10 --head_cap 150 --flags <v5>):

  * one multinomial LogisticRegression head (raw 600-d frozen embeddings,
    class_weight='balanced', C=1, lbfgs; warm-started across windows, max_iter
    200 first / 30 after) refit each window on the PAID BANK =
      - the labeled source/reference window (cap 150 rows per class), plus
      - K=10 paid shots per PREVIOUSLY v5-flagged class-window (deterministic
        per (class, window): the SAME shots every later window), plus
      - adaptive-K current shots for every currently-flagged class with >=15
        current samples (kc = min(10, max(5, Ntrue-10))), HELD OUT of eval;
  * the head REPLACES the deployed decision (no routing -- the detv5 config);
  * 2 seeds (1, 2) averaged, as in the CESNET run.

Embeddings for the full eval sample are recomputed on the fly (identical rows;
true labels asserted against the stored panel npz). Per window we save the
per-class F1 of the head and of the deployed model on the same eval mask
(minus held-out shots) plus the label budget.

Outputs -> results/allot_maintenance/ours/<panel>/window_XX.npz (skip-existing,
atomic) + a summary json.
"""

# --- repo path bootstrap ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import os
import json
import argparse

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from data_utils.allot_multimodal_dataloader import create_allot_multimodal_loader
from data_utils.allot_timeline import list_chunks_sorted, make_windows, WINDOW_FRAC
from run_allot_inference import load_allot_model

PANEL_REF = {'early_eq': 1, 'quarter_eq': 13}
KVAL = 10
HEAD_CAP = 150
EVICT_CAP = 20      # source-bank cap for a currently-drifted (flagged) class (eviction)
SEEDS = [1, 2]
MIN_CURRENT = 15


def per_class_f1(true, pred, K):
    f1 = np.full(K, np.nan)
    for c in range(K):
        tm = true == c
        if tm.sum() == 0:
            continue
        pm = pred == c
        tp = np.sum(tm & pm)
        d = 2 * tp + np.sum(~tm & pm) + np.sum(tm & ~pm)
        f1[c] = (2 * tp / d) if d > 0 else 0.0
    return f1


def forward_window(model, files, panel_map, norm_stats, args):
    loader = create_allot_multimodal_loader(
        files=[str(f) for f in files], label_mapping=panel_map,
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        data_sample_frac=args.data_sample_frac, seed=args.seed,
        normalization_stats=norm_stats, drop_last=False,
    )
    trues, preds, embs = [], [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = [x.to(args.device) for x in inputs]
            out = model(inputs)
            trues.append(labels.numpy())
            preds.append(out['class_preds'].argmax(1).cpu().numpy())
            embs.append(out['features'].cpu().numpy())
    return (np.concatenate(trues).astype(np.int64),
            np.concatenate(preds).astype(np.int64),
            np.concatenate(embs).astype(np.float32))


def main():
    global KVAL
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', choices=list(PANEL_REF), required=True)
    ap.add_argument('--signals-root', default='results/allot_maintenance/signals')
    ap.add_argument('--flags', default=None,
                    help='default: results/allot_maintenance/flags/<panel>_flags.npz')
    # DECOUPLED operating points: the detector serves two roles with opposite cost
    # asymmetries, so they get different thresholds.
    #   --train-flags-key (WHERE to buy labels + retrain the head): high RECALL (v5),
    #     cost = label budget. Catches every degraded class so the head sees its shots.
    #   --route-flags-key (WHEN to override the deployed model): high PRECISION (v4),
    #     cost = accuracy. Only overrides deployed where a tight criterion fires, so
    #     over-flagged healthy classes keep the (strong) deployed prediction.
    # This "buy broadly, deploy conservatively" split gives ~0 healthy harm AND the
    # degraded recovery (validated by the v2/v3/v4/v5 reroute sweep on saved preds).
    ap.add_argument('--train-flags-key', default='flags_v5')
    ap.add_argument('--route-flags-key', default='flags_v4')
    ap.add_argument('--flags-key', default=None,
                    help="if set, use this single flag set for BOTH train and route "
                         "(overrides --train/route-flags-key; for ablations).")
    ap.add_argument('--no-evict', action='store_true',
                    help="disable source-bank eviction of drifted classes (ablation).")
    ap.add_argument('--use-paid', action='store_true',
                    help="accumulate K shots from every past flagged window into the head "
                         "bank (CESNET --bank paid). OFF by default on Allot: healthy-window "
                         "false-alarm flags pollute the bank with pre-drift-mode shots and "
                         "block recovery. Default = evicted-source + current shots only.")
    ap.add_argument('--K', type=int, default=KVAL,
                    help="current shots labeled per flagged class per window (budget knob).")
    ap.add_argument('--out-root', default='results/allot_maintenance/ours')
    ap.add_argument('--window-frac', type=float, default=WINDOW_FRAC)
    ap.add_argument('--batch_size', type=int, default=512)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--data_sample_frac', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    # reproducibility across GPU archs (A100 defaults to TF32 matmul)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    KVAL = args.K

    ref = PANEL_REF[args.panel]
    exp = _root / 'exps/allot_multimodal' / args.panel
    sig_dir = _root / args.signals_root / args.panel
    out_dir = _root / args.out_root / args.panel
    out_dir.mkdir(parents=True, exist_ok=True)

    panel_map = {int(k): int(v) for k, v in
                 json.load(open(exp / 'label_mapping.json')).items()}
    K = len(panel_map)
    model = load_allot_model(exp, K, args.device)
    norm_stats = exp / 'normalization_stats.npz'

    fz = np.load(args.flags or
                 _root / f'results/allot_maintenance/flags/{args.panel}_flags.npz')
    train_key = args.flags_key or args.train_flags_key
    route_key = args.flags_key or args.route_flags_key
    flags = fz[train_key]            # WHERE to buy labels / train the head (high recall)
    route_flags = fz[route_key]      # WHEN to override deployed (high precision)
    print(f'train flags={train_key} ({int(flags.sum())} cells), '
          f'route flags={route_key} ({int(route_flags.sum())} cells)', flush=True)
    fwins = [int(x) for x in fz['windows']]
    frow = {w: i for i, w in enumerate(fwins)}
    flagged_windows = {c: [w for w in fwins if flags[frow[w], c]] for c in range(K)}

    rz = np.load(sig_dir / 'ref_stats.npz', allow_pickle=True)
    bank_lab = rz['bank_lab'].astype(int)
    bank_emb = rz['bank_emb'].astype(np.float32)

    # per-window sample stores (shots material)
    stores = {}
    for w in fwins:
        z = np.load(sig_dir / f'window_{w:02d}.npz', allow_pickle=True)
        stores[w] = dict(rows=z['samp_rows'].astype(int),
                         lab=z['samp_lab'].astype(int),
                         emb=z['samp_emb'].astype(np.float32),
                         Ntrue=z['Ntrue'].astype(int))

    windows = make_windows(list_chunks_sorted(), args.window_frac)
    summary = []
    total_labels = 0

    for w in fwins:
        out_path = out_dir / f'window_{w:02d}.npz'
        if out_path.exists():
            print(f'window {w:02d}: exists, skipping')
            z = np.load(out_path, allow_pickle=True)
            total_labels += int(z['labels_bought'])
            continue

        t_idx = frow[w]
        flagged = [c for c in range(K) if flags[t_idx, c]]
        st = stores[w]
        repairable = [c for c in flagged if st['Ntrue'][c] >= MIN_CURRENT]

        print(f'window {w:02d}: flagged={len(flagged)} repairable={len(repairable)} '
              f'- forward pass...', flush=True)
        true, dep_pred, emb = forward_window(model, windows[w], panel_map,
                                             norm_stats, args)
        zref = np.load(exp / 'inference' / f'window_{w:02d}.npz', allow_pickle=True)
        assert np.array_equal(zref['true_labels'].astype(int), true), \
            f'true-label identity failed on window {w:02d}'

        # PAID bank (off by default). Accumulating K shots from every PAST flagged
        # window backfires on Allot: v5 over-flags healthy windows, so a class's paid
        # bank fills with HEALTHY-mode false-alarm shots that (like the un-evicted
        # source) drown the ~10 fresh drifted current shots and pin the head to the
        # pre-drift mode -> ~0 recovery (the harm is largest on the FIRST degraded
        # windows, whose paid bank is entirely healthy-mode -- confirmed empirically).
        # The validated recipe is evicted-source + CURRENT-window shots only, which
        # recovers +0.07..+0.14 (label-sweep diagnostic). --use-paid re-enables it.
        paid_X, paid_y = [], []
        if args.use_paid:
            for cc in range(K):
                for u in flagged_windows[cc]:
                    if u >= w:
                        break
                    su = stores[u]
                    ii = np.where(su['lab'] == cc)[0]
                    if len(ii) == 0:
                        continue
                    r2 = np.random.RandomState((cc * 1000 + u) % (2 ** 31))
                    take = ii[r2.choice(len(ii), min(KVAL, len(ii)), replace=False)]
                    paid_X.append(su['emb'][take])
                    paid_y.append(np.full(len(take), cc))

        fl_mask = route_flags[t_idx].astype(bool)   # ROUTING = high-precision (route) flags
        # EVICTION: a class flagged THIS window has drifted, so its healthy source-week
        # samples encode the PRE-drift mode. Capping them to EVICT_CAP (~ the fresh paid+
        # current shot mass) stops ~150 stale healthy rows from out-voting ~10-20 fresh
        # drifted shots -> the head can actually learn the post-drift mode (Allot's drift
        # is feature-level and strong; without this the head just reproduces deployed).
        evict = set(flagged) if not args.no_evict else set()
        f1_route_seeds, f1_repl_seeds, f1_dep_seeds = [], [], []
        seed0 = {}
        labels_bought = 0
        for si, seed in enumerate(SEEDS):
            rng = np.random.default_rng(seed)
            held = np.zeros(len(true), bool)
            Xb, yb = [], []
            for cc in np.unique(bank_lab):
                ii = np.where(bank_lab == cc)[0]
                cap = EVICT_CAP if cc in evict else HEAD_CAP
                ii = ii[rng.choice(len(ii), min(cap, len(ii)), replace=False)]
                Xb.append(bank_emb[ii])
                yb.append(np.full(len(ii), cc))
            Xb.extend(paid_X)
            yb.extend(paid_y)
            n_bought = 0
            for c in repairable:
                ci = np.where(st['lab'] == c)[0]
                kc = min(KVAL, max(5, int(st['Ntrue'][c]) - 10))
                kc = min(kc, len(ci))
                if kc == 0:
                    continue
                sidx = ci[rng.choice(len(ci), kc, replace=False)]
                held[st['rows'][sidx]] = True
                Xb.append(st['emb'][sidx])
                yb.append(np.full(kc, c))
                n_bought += kc
            if si == 0:
                labels_bought = n_bought
            Xb = np.vstack(Xb)
            yb = np.concatenate(yb)

            # FRESH, fully-converged fit each window (max_iter=300, no warm-start).
            # Allot's per-window drift is strong AND eviction changes the bank
            # composition every window, so the CESNET `--fast` warm-start (30 iters
            # from the previous window's optimum) UNDERFITS -> the head fails to learn
            # the new post-drift mode (verified: warm-start-30 gave ~0 degraded
            # recovery; a fresh max_iter=300 head recovers +0.07..+0.14, matching the
            # frozen-head upper bound from the label-sweep diagnostic).
            clf = LogisticRegression(max_iter=300, C=1.0, class_weight='balanced',
                                     solver='lbfgs', n_jobs=-1).fit(Xb, yb)

            head_pred = clf.predict(emb)
            # ROUTING (deployed-by-default, head-on-flagged; CESNET --route replace
            # mode): use the head only where the sample's deployed-predicted OR
            # head-predicted class is currently flagged -> deployed performance on
            # the healthy bulk, head recovery on the degraded/teleported regions.
            routed = dep_pred.copy()
            use_head = fl_mask[dep_pred] | fl_mask[head_pred]
            routed[use_head] = head_pred[use_head]
            em = ~held
            f1_route_seeds.append(per_class_f1(true[em], routed[em], K))
            f1_repl_seeds.append(per_class_f1(true[em], head_pred[em], K))
            f1_dep_seeds.append(per_class_f1(true[em], dep_pred[em], K))
            if si == 0:
                seed0 = dict(head_pred=head_pred.astype(np.int16),
                             routed=routed.astype(np.int16),
                             held=held)

        f1_ours = np.nanmean(np.stack(f1_route_seeds), 0)          # PRIMARY = routed
        f1_ours_replace = np.nanmean(np.stack(f1_repl_seeds), 0)   # head-everywhere
        f1_dep = np.nanmean(np.stack(f1_dep_seeds), 0)
        total_labels += labels_bought
        nt = np.bincount(true, minlength=K)[:K]
        tmp = str(out_path) + '.tmp.npz'
        np.savez_compressed(tmp, window=w, f1_ours=f1_ours,
                            f1_ours_replace=f1_ours_replace, f1_deployed_em=f1_dep,
                            Ntrue=nt, flagged=np.array(flagged, int),
                            repairable=np.array(repairable, int),
                            labels_bought=labels_bought,
                            true_labels=true.astype(np.int16),
                            dep_pred=dep_pred.astype(np.int16),
                            head_pred_seed0=seed0['head_pred'],
                            routed_seed0=seed0['routed'],
                            held_seed0=seed0['held'])
        os.replace(tmp, out_path)
        f1ref = rz['f1_ref']
        pres = (nt >= 30) & np.isfinite(f1ref) & (f1ref > 0)
        print(f'  [win {w:2d}] flagged={len(flagged):3d} rep={len(repairable):3d} '
              f'bought={labels_bought:4d} | presF1 dep {np.nanmean(f1_dep[pres]):.4f} '
              f'-> ours(route) {np.nanmean(f1_ours[pres]):.4f} '
              f'(d{np.nanmean(f1_ours[pres]) - np.nanmean(f1_dep[pres]):+.4f}) '
              f'| replace {np.nanmean(f1_ours_replace[pres]):.4f}',
              flush=True)
        summary.append(dict(window=w, flagged=len(flagged),
                            repairable=len(repairable),
                            labels_bought=int(labels_bought)))
        del emb, true, dep_pred

    with open(out_dir / 'summary.json', 'w') as f:
        json.dump(dict(panel=args.panel, train_flags=train_key, route_flags=route_key,
                       K_shots=KVAL, head_cap=HEAD_CAP, seeds=SEEDS,
                       total_labels_bought=int(total_labels),
                       windows=summary), f, indent=2)
    print(f'Done. total labels bought (this run + skipped existing): {total_labels}')


if __name__ == '__main__':
    main()
