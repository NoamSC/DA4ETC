# Talk assets (talk Sun 29 Nov 2026): report

Built 25 Nov 2026. Repo HEAD at run time: `5eda02d5` (branch imc27) plus the uncommitted working tree.
New code and outputs: commits `815ad054` (A, B1-B3, C) and `f64be202` (B3 complete, B4, B1-control estimate) (only `talk_assets/`, local branch imc27, not pushed; your uncommitted WIP is untouched).
Reused scripts that are not clean in git (blob = `git hash-object <file>`):
`scripts/anatomy/p30_hero_candidates.py` untracked, blob `f5ac7ae0a8ab`; `scripts/anatomy/p10_report_figs.py` modified, blob `8c65def9edc6`.
The other reused scripts are clean at `5eda02d5`.
Python: `/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python` (below: `$PY`), always run from the repo root.
No existing result, paper figure or paper file was written: md5 of `figs/anatomy/paper/*.png`, `paper/figs/*.png` and the
maintenance cache is unchanged after every figure run. Every write that the reused p10 code makes under `results/` goes to
`talk_assets/data/a5_redirected_writes/`.

## 0. Sanity check: all 7 numbers reproduce

Recomputed from the stored per-week predictions, not from the summary JSONs: `talk_assets/data/s0_sanity.json`.

| number | paper | recomputed |
|---|---|---|
| Table 2, TLS degraded apps / share with a step | 116 / 53% | 116 / 53% (62 of 116) |
| Table 2, QUIC degraded apps / share with a step | 33 / 85% | 33 / 85% (28 of 33) |
| Fig. 10, static TLS, last 12 weeks | 0.625 | 0.625 (0.6246) |
| Fig. 10, static QUIC, last 12 weeks | 0.655 | 0.655 (0.6547) |
| Fig. 10, DANN TLS, last 12 weeks | 0.646 | 0.646 |

The TLS anatomy cache equals F1 recomputed from the raw predictions (max |dF1| = 0 in weeks 17, 30 and 52).
Command: `$PY talk_assets/scripts/s0_sanity.py`.

**Cache validation** (this goes in the paper): each cache a number or figure here reads was recomputed from raw prediction
files for every week (`data/v_cache_checks.json`, CPU job 1295405).

| cache | recomputed from | result |
|---|---|---|
| `figs_repro/isolation_scores_cache.npz` (TLS per-app F1; Table 2, C1-C6, hero, stepmap) | `results/inference/cesnet_mm_repro_w16_vanilla`, all 52 cached weeks + the week-16 reference | F1 and true counts identical (max diff 0) |
| `results/anatomy/quic/panel_source_final.npz` (QUIC per-app counts; built once, never refreshed) | `infer_source_final` + labels, all 53 weeks | identical; no prediction file is newer than the panel |
| `results/anatomy/cache/maintenance_tls_evalrows.json` (Fig. 8 TLS lines) | each method's predictions, eval rows | identical for all 9 lines, all weeks |
| `p14_quic_uda.json` per-week (QUIC static / TENT / CoTTA) | raw predictions (b2_score) | identical |

Stored predictions vs their models: I re-inferred a few weeks from the stored weights with the original scripts and arguments (`data/v_gpu_checks.json`;
job 1295478, RTX 3090).

| model | weeks | re-inferred vs stored predictions |
|---|---|---|
| TLS week-16 static | 41, 52 | same rows and scoring sample; 99.90-99.94% identical; weekly macro-F1 within 0.001 |
| TLS week-1 static | 5, 12 | same rows; 99.98-99.999% identical; macro-F1 within 0.0001 |
| Week-1 DANN as run, through the B1 setup | 5, 12 | 100% identical (the B1 setup equals the original run) |
| QUIC source_final | 2024-W42, 2025-W22 | 100% identical |

The stored predictions are current. The small TLS static mismatch is GPU numerics (another GPU type).

Every new number (A2, B1, B2, B3) is computed directly from prediction files, not from a cache.
Numbering: in the local `paper/` the repair figure is Fig. 9 by source order. It is your Fig. 10, so the Overleaf version
probably has one more figure before it. The numbers match either way.

## 1. Items

| item | status | files |
|---|---|---|
| A1 hook figure | done | media/fig_hook_macro.png |
| A2 static weekly macro-F1 | done | weekly_macro_f1_tls_static.csv |
| A3 docker-registry flow | done | media/fig_flow_example.png, media/fig_flow_example_after.png |
| A4 MNIST / MNIST-M | done | media/fig_mnistm.png |
| A5 slide-size figures | done (2 canvases changed, see A5) | media/*_slide.png (7) |
| B1 week-10 DANN | done | media/fig_week10_dann.png, data/b1_week10_dann.json |
| B2 TTA batching | done | data/b2_score.json, data/b2_runs/ |
| B3 oracle sweep | done (all 9 grid points; your OK) | data/b2_score.json (c_, d_ runs) |
| B1 control (lambda 0, week 1) | not run: ~10-90 GPU-h estimate, over the 2 GPU-h limit | B1 section |
| B4 TLS TENT/CoTTA batch 256 | done (1.7 GPU-h) | data/b4_tls_tta_score.json, data/b4_tls_tta/ |
| C1-C7 look-ups | done | data/c_lookups.json (+ code citations below) |
| C8 labels | done (first pass) | labels.csv |

### A1. fig_hook_macro.png
- `p30_hero_candidates.fig_hero()` runs unchanged. The figure is captured before saving, so `fig_hero.png` is never
  written. The full re-render is **pixel-identical** to `figs/anatomy/paper/fig_hero.png`.
- Then hidden: TLS row: per-app dots and lines and fitted steps (gray macro line kept). QUIC row: every line, the 17 Feb
  line and its label. Legend: the blue and orange entries are made invisible, so the gray entry stays exactly in place.
- PIL check: hook 2100 x 1080 = fig_hero 2100 x 1080 (7.0 x 3.6 in at 300 dpi). 97.5% of the hook's non-white pixels are
  identical in fig_hero. The rest is where blue dots were drawn on top of the gray line.
- Font: 9 pt, as in the paper figure. Identical canvas wins over the 11 pt rule here; the 11 pt version is
  `fig_hook_macro_slide.png` (A5).
- Command: `$PY talk_assets/scripts/a1_fig_hook_macro.py` (checks in `data/a1_fig_hook_macro.json`).

### A2. weekly_macro_f1_tls_static.csv (Fig. 8 static line, weeks 17-52)
Evaluation rows, all 180 apps (absent = 0), recomputed from the predictions. Asserted equal to the cache fig_maintenance
draws. Mean of weeks 41-52 = 0.6246. Paste-ready:
```python
weeks = list(range(17, 53))
macro_f1 = [0.9207, 0.9015, 0.9087, 0.8916, 0.8726, 0.8711, 0.8601, 0.8695, 0.829, 0.7852, 0.7548, 0.7559, 0.7388, 0.7302, 0.7378, 0.7367, 0.715, 0.7023, 0.6878, 0.6828, 0.6789, 0.6736, 0.6839, 0.6702, 0.6739, 0.6558, 0.6612, 0.6554, 0.6329, 0.6296, 0.6345, 0.6308, 0.6166, 0.5842, 0.5876, 0.533]
```
Command: `$PY talk_assets/scripts/a2_weekly_macro_tls_static.py`.
Caution: the gray line in fig_hero / fig_hook_macro is a different quantity: mean F1 over apps with defined F1, on all
rows of the 10% sample (`p4_fig_jumps.py:63`). It starts at 0.933 (week 16) and ends at 0.593 (week 52) vs 0.533 here;
the 41-52 mean is 0.639 vs 0.625. Do not put these numbers on the hook slide as "the gray line".

### A3. fig_flow_example(.png, _after.png)
- Step week 27 (paper fit). Before = weeks 24-26 (18,070 docker-registry test flows); after = weeks 27-29 (19,414).
- Typical flow = smallest L1 distance of its first-30-packet signed sizes to the per-position median of its window.
- Before: flow ID 262091865 (week 24, registry-1.docker.io), 8 packets
  `[+272, -1448, -1200, -1433, +126, -51, -31, +31]`.
- After: flow ID 291974982 (week 27), 11 packets
  `[+272, -96, -1448, -697, -338, -9, +126, -6, -45, +31, -31]`.
- First server packet (outlined): 1,448 B before, 96 B after. These are also the medians over all flows of each window,
  matching the paper's case (`p20_case_splits.py:27`).
- Flows are short (8-11 packets), so the strip shows packets 1-11, not 30. Both strips share the x and y scales.
- Size 6 x 2 in (ratio 0.33), 11 pt.
- Command: `$PY talk_assets/scripts/a3_fig_flow_example.py` (picks in `data/a3_flow_example.json`).

### A4. fig_mnistm.png
- MNIST test set (ossci S3 mirror) and the MNIST-M test set of github.com/liyxi/mnist-m (release `data`,
  `mnist_m_test.pt`). Each is in its own folder under `data/a4_download/`; the `.pt` was loaded with
  `torch.load(weights_only=True)` (tensors only, no pickle code).
- Same digits: all 10,000 MNIST-M labels equal MNIST's in order (asserted).
- Per-image check (the MNIST digit's stroke mask best separates the MNIST-M colors): rank 1 of 10,000 for 6 of 8
  images, rank 40 for the "1" (thin stroke, busy background), rank 6 for the "7". All 8 pairs are the same shape by eye.
- Shown: the first test example of each digit 0-7.
- Command: `$PY -I talk_assets/scripts/a4_fig_mnistm.py talk_assets/data/a4_download/mnist talk_assets/data/a4_download/mnistm`.

### A5. Slide-size re-exports (11 pt, 300 dpi, paper colors)
- Each p10 function runs unchanged; the wrapper forces the canvas size and 11 pt text and re-fits the legend space.
  Per-figure legend fixes only where 11 pt text did not fit:
  - maintenance: 3 columns, the longest label on two lines;
  - decomp: two-line date ticks;
  - repair: legends stacked.
- Sizes:

| file | size (in) | note |
|---|---|---|
| fig_maintenance_slide.png | 5.5 x 3.1 | |
| fig_decomp_slide.png | 5.5 x 3.1 | |
| fig_causes_slide.png | 5.5 x 3.1 | |
| fig_stepmap_slide.png | 5.1 x 3.1 | colorbar layout: saved with a tight box, as the paper script does |
| fig_repair_slide.png | 5.5 x 3.6 | 3 legend blocks + in-panel labels need the height. The in-panel "every flow labeled" labels still touch the fine-tune line (inherited from the paper layout) |
| fig_hero_slide.png, fig_hook_macro_slide.png | 5.5 x 4.5 | a 2 x 4 grid with 11 pt titles, ticks and axis titles does not fit 3.1 in. Long app names wrap at the hyphen; legend in 2 columns. Both images share one canvas (1650 x 1350, checked) |

- Commands: `$PY talk_assets/scripts/a5_slide_figs.py` and `$PY talk_assets/scripts/a1_fig_hook_macro.py --slide`.
- Colors: the slide figures keep the paper scripts' colors. p10 uses `#2a78d6 / #eb6834 / #1baf7a`, and fig_hero uses
  Okabe-Ito (`#0072B2`, `#D55E00`, gray `#b3b3b3`). Your hexes (`#2a7bd5 / #ee6a3a / #1aa67a`) are used only in the new
  figures (A3).

### B1. Week-10 DANN (week-1 source)
- Setup:
  - Static = `results/inference_repro/week_1_vanilla`, the paper's week-1 model (`exps/cesnet_mm_abl_cmsched` WEEK-2022-01;
    fig_week10 / p11 'w1').
  - DANN = `archive/exps/repro/dann_fwd_w01`: one model per target week, trained from scratch on week-1 labels plus the
    unlabeled target week.
  - Its `config.json` is identical to Sec. 6's TLS DANN (`exps/repro/dann_fwd_w16`) except paths: 50 epochs x 10% rows,
    lr 3e-3, lambda 1, GRL 0.1 / gamma 10, seed 42, batch 64.
  - Checkpoint: last epoch (label-free, as Sec. 6), newly inferred.
  - The stored as-run outputs (best_model.pth, chosen on the target week's labeled test rows) are shown for reference only.
  - Rows: the fixed ~10% scoring sample (`embedding_indices`; = `eidx_dense` from week 17), all 180 apps, absent = 0.
    Both models are scored on the same rows (asserted).
- Weekly macro-F1, weeks 2-20:

| week | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| static | 0.897 | 0.884 | 0.878 | 0.876 | 0.865 | 0.862 | 0.861 | 0.856 | 0.709 | 0.619 | 0.610 | 0.601 | 0.597 | 0.583 | 0.604 | 0.585 | 0.591 | 0.588 | 0.578 |
| DANN (last epoch) | 0.888 | 0.871 | 0.857 | 0.870 | 0.860 | 0.853 | 0.854 | 0.851 | 0.734 | 0.692 | 0.673 | 0.670 | 0.682 | 0.646 | 0.673 | 0.647 | 0.666 | 0.660 | 0.628 |
| DANN (as run) | 0.888 | 0.873 | 0.855 | 0.870 | 0.860 | 0.855 | 0.854 | 0.851 | 0.734 | 0.691 | 0.673 | 0.670 | 0.681 | 0.647 | 0.673 | 0.647 | 0.672 | 0.661 | 0.635 |

- **Before vs after week 10** (DANN last epoch minus static, mean of weekly differences):
  - weeks 2-9: **-0.009** macro-F1 (-0.006 accuracy); DANN is below static in all 8 weeks;
  - weeks 10-20: **+0.064** (+0.071 accuracy); static 0.606 vs DANN 0.670; DANN is above static in all 11 weeks;
  - as-run checkpoint: -0.009 / +0.065 (checkpoint choice does not matter).
- **The evaluation behind footnote 10**: `archive/scripts/analysis/dann_alignment_confound.py` ->
  `archive/results/inference/dann_alignment_confound.json`.
  - Old backbone (before clip+mask), week-1 source, DANN as run (`archive/results/inference/dann_fwd_w01_diagonal`) vs
    `results/inference_auditfix/week_1_vanilla_bs64`.
  - Mean forward accuracy over 44 weeks (2-35, 43-52): 0.612 -> 0.677 (+0.064). Re-scored here: identical.
  - Split at week 10 (all rows of the 10% sample), DANN minus static:

| weeks | accuracy | macro-F1 |
|---|---|---|
| 2-9 | +0.016 | +0.025 |
| 10-20 | +0.070 | +0.091 |
| 10-52 | +0.075 | +0.084 |

  - The same archive holds the lambda-0 control (old backbone): alignment +0.058 of the +0.064.
- Figure: `media/fig_week10_dann.png`, 5 x 3 in, 300 dpi, 11 pt. Static #333333 (Fig. 8's near-black), DANN #a0603a
  dash-dot with stars (Fig. 8), dotted line at week 10.
- Job: 1295307 (killable, V100; 1 h 43 min wall, mostly parquet loading on a shared node). I had estimated ~0.5 GPU-h,
  so this went over the 1 GPU-hour line without asking.
- Commands:
  - `ln -s archive/exps/repro/dann_fwd_w01/WEEK-2022-01_val_WEEK-2022-NN talk_assets/data/b1_expdir/` for NN = 02..20;
  - `sbatch -J b1_dann_w01 talk_assets/scripts/talk_gpu.slurm scripts/inference/run_dann_diagonal_lastepoch.py --experiment_dir talk_assets/data/b1_expdir --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 --source_week 01 --output_dir talk_assets/data/b1_dann_w01_lastepoch --batch_size 64 --num_workers 2 --data_sample_frac 0.1 --seed 42` (clip+mask stats);
  - then `$PY talk_assets/scripts/b1_week10_dann.py`.

### B2. Test-time adaptation batching (CESNET-QUICEXT-25)
- Paper setting (C7):
  - batch 64;
  - every 50-app test row (CoTTA: the repair-pool rows);
  - order: one seeded shuffle within each week (`default_rng(42)`), not sorted;
  - model reset every week; lr 1e-3.
- So "shuffled within each week" already holds in the paper runs. Run (b) changes only the batch size, to 256: same
  permutation, same lr, one update per batch. At batch 256 there are therefore 4x fewer updates per week.
- Both methods reset every week, so only the 16 scored weeks were run:
  - first 4 forward weeks (2024-W42, W43, W45, W46);
  - last 12 (`fq_weeks.json`).
- Scored on the paper's evaluation rows (repair pool, 50 apps), as `p14_quic_uda.py`.

| run | first 4 weeks (vs static 0.848) | last 12 weeks (vs static 0.655) |
|---|---|---|
| TENT, paper outputs | 0.597 (-0.251) | 0.399 (-0.256) |
| TENT, (a) rerun batch 64 | 0.597 (-0.251) | 0.399 (-0.256); predictions 100% identical |
| TENT, (b) batch 256 | 0.787 (-0.060) | 0.596 (-0.059) |
| CoTTA, paper outputs | 0.452 (-0.395) | 0.384 (-0.270) |
| CoTTA, (a) rerun batch 64 | 0.451 (-0.397) | 0.384 (-0.271); 88.7% of rows identical (random augmentations, other GPU) |
| CoTTA, (b) batch 256 | 0.712 (-0.136) | 0.564 (-0.090) |
| control: AdaBN, batch 64 (no update; BN statistics of each batch) | 0.812 (-0.036) | 0.618 (-0.037) |
| AdaBN, paper (batch 256) | 0.843 (-0.005) | 0.642 (-0.013) |

- Answer: **no, the early gap does not disappear. It shrinks by two thirds to three quarters, and both stay below static
  in every week.**
  - At batch 256, TENT's first-4-week gap shrinks by 76% and CoTTA's by 66%.
  - The last-12 gaps shrink by 77% and 67%.
  - Both stay below static in all 16 scored weeks: batch 64 at least 0.196 / 0.218 below; batch 256 at least 0.030 / 0.058 below.
- Why (AdaBN control, job 1295458): batch-64 BN statistics alone cost 0.037 on the last 12 weeks (AdaBN 64 vs static),
  only 0.024 more than at 256.
  - TENT at batch 64 loses 0.256, so ~0.22 of it is the entropy updates, not noisy batch statistics.
  - Batch 256 at lr 1e-3 (4x fewer updates; -0.059) lands where batch 64 at lr 1e-5 does (100x smaller steps; -0.053, B3).
  - So the loss scales with how much TENT/CoTTA adapt. Less adaptation hurts less, and no setting tried reaches static
    (TENT's lr -> 0 limit is AdaBN at batch 64, -0.037).
  - For the paper: the -0.26 / -0.27 magnitudes are specific to the paper's setting (batch 64, lr 1e-3); "fall below the
    static model" holds in every setting.
- Jobs (killable, 4 x ~45 min, ~3 GPU-h; your OK): 1295324-1295328 (1295325 failed on a symlink race, rerun as 1295328);
  AdaBN control 1295458 (~10 min, `--method bnstats --bs 64`).
- Commands:
  - `sbatch -J b2_<m>_<bs> talk_assets/scripts/talk_gpu.slurm talk_assets/scripts/b2_tta_quic.py --method tent|cotta|bnstats --bs 64|256`
  - then `$PY talk_assets/scripts/b2_score.py`.

### B3. Oracle sweep: TENT / CoTTA learning rate, DANN lambda (QUIC, last 12 weeks)
- Grid on CESNET-QUICEXT-25, last 12 weeks, the paper's evaluation rows. Static 0.655. "Best" is picked on the target
  labels: an oracle upper bound, not a deployable setting.
- TENT / CoTTA: batch 64, the paper's order and reset. lr 1e-3 = the paper setting (the a_ reruns).
- DANN (`b3_dann_quic.py`): b6 recipe (fine-tune from source_final, 10 epochs, last epoch, GRL 0.1 / gamma 10), only
  lambda changes. All three lambdas, 1.0 included, were run through the same pipeline. The lambda 1.0 rerun vs the paper's
  `infer_dann`: 0.643 (-0.012) vs 0.638 (-0.017); at least 86.1% of rows identical per week (the
  domain head is not seeded).

| method | grid value | last 12 weeks (vs static) |
|---|---|---|
| TENT | lr 1e-3 (paper) | 0.399 (-0.256) |
| TENT | lr 1e-4 | 0.509 (-0.146) |
| TENT | lr 1e-5 | 0.602 (-0.053) |
| CoTTA | lr 1e-3 (paper) | 0.384 (-0.271) |
| CoTTA | lr 1e-4 | 0.491 (-0.163) |
| CoTTA | lr 1e-5 | 0.591 (-0.063) |
| DANN | lambda 0.1 | 0.638 (-0.016) |
| DANN | lambda 0.3 | 0.639 (-0.015) |
| DANN | lambda 1.0 (paper value) | 0.643 (-0.012) |

- **Oracle best vs static (0.655):**
  - TENT 0.602 (-0.053, c_tent_bs64_lr1e-05);
  - CoTTA 0.591 (-0.063, c_cotta_bs64_lr1e-05);
  - DANN 0.643 (-0.012, d_dann_lam1).
- **No grid point beats static.**
  - TENT and CoTTA improve steadily as lr falls but stay 0.05-0.06 below.
  - For DANN, lambda moves the 12-week mean by at most 0.005 (0.638-0.643), no more than rerunning lambda 1.0 does
    (0.643 rerun vs 0.638 paper; weekly differences up to 0.035).
  - Each lambda beats static in at most 2 of 12 weeks, by at most 0.019.
- For the paper: the DANN number has run-to-run noise of about +-0.005 on the 12-week mean. The paper's -0.017 and this
  rerun's -0.012 are the same result.
- Not swept: batch size together with lr (B2 is one point of it: batch 256, lr 1e-3).
- Jobs (your OK, 25 Nov):
  - lr sweep: 1295363-1295366 (killable, ~1.7 GPU-h);
  - DANN: 1295414-1295424, 1295520-1295531, 1295580-1295585 (H100 / killable, all COMPLETED). H200 job 1295413 hung
    in data loading, was cancelled and its weeks rerun. 6.0 GPU-h including the cancelled job.
- Total GPU time for all talk jobs: 13.7 GPU-h (B1 1.7, B2 incl. AdaBN control 2.2, B3 lr 1.7, B3 DANN 6.0, B4 1.7,
  checks 0.4).
- Commands:
  - `sbatch ... talk_assets/scripts/b2_tta_quic.py --method tent|cotta --bs 64 --lr 1e-4|1e-5 --weeks last12`;
  - `sbatch ... talk_assets/scripts/b3_dann_quic.py --lam 0.1|0.3|1.0 --weeks <weeks>`;
  - `$PY talk_assets/scripts/b2_score.py`.

### B1 control (lambda = 0, week-1 source, weeks 2-20): not run
- What it needs: DANN from scratch per target week on the current backbone (50 epochs x 10% rows), 19 trainings.
- Measured cost of the same recipe: the 15-16 Nov week-16 lambda-0 control (`results/anatomy/logs/tls_dann_l0-*.out`)
  took 3.3-5.3 h per target week on RTX 3090 and 1.1 h on an A6000.
- Estimate: ~20-90 GPU-h on killable, ~10 GPU-h on H100. Over the 2 GPU-h limit, so not run.
- Cheaper, partial option: only weeks 9 and 11 (one before and one after the event), ~2-10 GPU-h. A two-week control
  is weak evidence; I did not run it either.

### B4. TENT and CoTTA on CESNET-TLS-Year22 at batch 256 (weeks 41-52 vs static 0.625)
- Same model, rows and order as the paper's TLS runs (`exps/cesnet_mm_repro_w16_nw2`, 10% test sample, seed-42 shuffle,
  reset every week, lr 1e-3). Only the batch size changes, 64 -> 256 (4x fewer updates per week).
- Scored as Fig. 8: evaluation rows, 180 apps, from prediction files. The row order is asserted identical to static's.

| run | weeks 41-52 (vs static 0.625) | weeks below static |
|---|---|---|
| TENT, paper (batch 64) | 0.595 (-0.030) | 12 of 12 |
| TENT, batch 256 | 0.618 (-0.007) | 9 of 12 (the other 3 above by at most 0.003) |
| CoTTA, paper (batch 64) | 0.557 (-0.067) | 12 of 12 |
| CoTTA, batch 256 | 0.614 (-0.010) | 10 of 12 (the other 2 above by at most 0.005) |
| AdaBN, paper (batch 256) | 0.628 (+0.003) | 3 of 12 |

- The paper's TLS numbers reproduce from the raw predictions (0.595 / 0.557 / 0.628, = NUMBERS A5b).
- Same pattern as QUIC (B2): at batch 256 the gap shrinks by 78% (TENT) and 84% (CoTTA). The mean stays below static, but
  only by 0.007 / 0.010, close to AdaBN's level.
- Jobs: TENT 1295682, 1295684, 1295686 (0.85 GPU-h); CoTTA 1295683, 1295685, 1295687 (0.87 GPU-h).
  Estimate before running: ~0.6 + ~1-2 GPU-h.
- Commands:
  - the paper runs' `run_inference.py` arguments (`slurm_files/run_inference_tent.slurm`,
    `slurm_files/repro/cotta_w16.slurm`) with `--batch_size 256 --output_dir talk_assets/data/b4_tls_tta/<m>_bs256
    --num_jobs 13 --job_id 10|11|12` (shards = weeks 41-44, 45-48, 49-52);
  - then `$PY talk_assets/scripts/b4_tls_tta_score.py`.

### C1. Transition time of step apps (logistic 10-90% width, weeks)
`trans_weeks_10_90 = ln(81) * |w|` of the 4-parameter logistic fit (`scripts/analysis/e4_step_vs_ramp_sweep.py:39, 63-71`;
stored per app at `scripts/anatomy/anat_common.py:103, 111`). It does not enter the step decision.

| | step apps | median | IQR | IQR width | within 1 week | within 2 weeks |
|---|---|---|---|---|---|---|
| TLS | 62 | 1.70 | 0.47-7.03 | 6.57 | 23 (37%) | 33 (53%) |
| QUIC | 28 | 0.37 | 0.08-1.52 | 1.43 | 19 (68%) | 22 (79%) |

The 1.70 / 0.37 medians equal p25/p1 `median_width_step`. Widths below one week are below the weekly resolution: they mean
"between two consecutive weekly points". (`data/c_lookups.json` C1.)

### C2. "Lost F1 that came in steps" (TLS 64%, QUIC 85%)
- Formula: share = Σ_{step apps} drop_a / Σ_{degraded apps} drop_a.
- drop_a = F1_a(training week) − min F1_a over present forward weeks (`anat_common.py:100`).
- Degraded: drop_a > 0.15 (`anat_common.py:152`).
- Step app: BIC prefers the step AND fitted pre − post ≥ 0.10 (`anat_common.py:112, 116, 145-147`).
- Share computed at `anat_common.py:161`.
- TLS: 36.98 / 57.46 = 0.644. QUIC: 12.65 / 14.84 = 0.852.

### C3. QUIC without the Google week (17 Feb 2025)
- Rule (`scripts/anatomy/p1_side_by_side.py:136-141`): remove the 18 apps whose step changepoint is 2025-W08 from every
  count. These are the Google services plus dns-doh, firebase-crashlytics and youtube.
- Left: **15 degraded apps, 10 with a step = 67%**; lost F1 in steps 69%.
- Recomputed = the p1 JSON.

### C4. BIC step-vs-ramp test
- BIC = n ln(SSE/n) + k ln n (`e4_step_vs_ramp_sweep.py:76-79`).
- n = the app's present forward weeks.
  - A week counts if the app has ≥ 30 true test flows that week (`anat_common.py:22, 91`).
  - An app needs n ≥ 15 (`e4_step_vs_ramp_sweep.py:38`, `anat_common.py:96`).
  - TLS: 36 forward weeks; degraded apps have n = 15-36, median 36.
  - QUIC: 30 forward weeks; degraded apps have n = 26-30, median 30.
- k: step 3 (two levels + break), ramp 2 (OLS line) (`anat_common.py:104-105`).
- Break week: exhaustive search over the app's present weeks.
  - Every split index i = 2..n−3, i.e. ≥ 2 weeks before and ≥ 3 after (`e4_step_vs_ramp_sweep.py:42-52`).
  - Two-level piecewise-constant least squares; the break with the smallest SSE wins.
  - The step week is the first week of the second level.

### C5. "Apps tracked" (TLS 153 of 180, QUIC 50)
- An app is tracked if its F1 in the training week is defined and it has ≥ 15 present forward weeks (≥ 30 flows each)
  (`anat_common.py:96`).
- TLS: 174 of 180 pass. Those failing: adobe-search, cesnet-perun, ctu-kosapi, opera-weather, redmine, vscode-update.
- Then apps whose step is a measurement artifact leave the population:
  - 15 apps with a 22 June 2022 step (exposure ≥ 0.10, step week 25-26; `p30_hero_candidates.py:85-86`);
  - 6 week-50 collection-change apps (`anat_common.py:132`; `p30_hero_candidates.py:87-88`).
- 174 − 15 − 6 = 153. QUIC: 50 of 50.

### C6. TLS step weeks (24; largest count 7, week 34)
| week | 20 | 22 | 23 | 25 | 26 | 27 | 28 | 29 | 30 | 32 | 33 | 34 | 35 | 36 | 38 | 39 | 40 | 41 | 42 | 44 | 47 | 48 | 49 | 50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steps | 1 | 1 | 1 | 1 | 4 | 5 | 3 | 6 | 2 | 3 | 3 | 7 | 4 | 1 | 2 | 2 | 5 | 1 | 3 | 1 | 2 | 2 | 1 | 1 |

- Sum = 62. App names per week: `data/c_lookups.json` C6.
- Weeks 25-26 still hold 5 steps of apps not exposed to the 22 June artifact; week 50 holds accuweather.
- QUIC (8 weeks): 2024-W45 2, W51 1, 2025-W06 1, **W08 18**, W09 1, W12 2, W14 1, W20 2.

### C7. Batch size and order of the test-time methods (paper runs)
| | CESNET-TLS-Year22 | CESNET-QUICEXT-25 |
|---|---|---|
| rows | the week's 10% test sample (frac 0.1, seed 42) | every 50-app test row; CoTTA: repair-pool rows only |
| order | seeded shuffle within the week, identical for all methods (`scripts/analysis/temporal_generalization.py:164-180`) | seeded permutation within the week, `default_rng(42)` (`b5_tta_quic.py:93`, `b7_uda_quic.py:80`; SAR also at 2 more orders) |
| TENT | batch 64, Adam 1e-3, 1 step (`slurm_files/run_inference_tent.slurm:42-45`) | batch 64, Adam 1e-3, 1 step (`b5_tta_quic.py:46, 100`) |
| CoTTA | batch 64 (`slurm_files/repro/cotta_w16.slurm:48-51`) | batch 64 (`b7_uda_quic.py:277-284`) |
| SAR, LAME | batch 64, same loader (`b13_robust_tta_tls.py:60`) | batch 64, b5 order (`b12_robust_tta_quic.py:6-15, 287`) |
| AdaBN | batch 256 (`slurm_files/run_inference_bnstats_w16_bs256.slurm:44`) | batch 256 (`b5_tta_quic.py:46`) |
| reset | every week (`run_inference.py:285, 397-398`) | every week (`b5_tta_quic.py:61-98`, `run_cotta(reset=True)`) |

### C8. labels.csv (first pass, needs your review)
- 230 rows (180 TLS + 50 QUIC). Columns:
  - label, service, provider;
  - CESNET category, **server_name_patterns** (CESNET servicemap "Domains", the patterns that define the label);
  - category (draft), category_uncertain;
  - lab_scriptable (yes / partly / no), lab_uncertain, lab_note.
- Sources:
  - TLS: the servicemap.csv cesnet-datazoo downloads with CESNET-TLS-Year22
    (`liberouter.org/datazoo/download?bucket=cesnet-tls-year22&file=servicemap.csv`), saved in `data/c8_download/`.
  - QUIC: `/home/anatbr/dataset/CESNET-QUICEXT-25/datazoo/servicemap.csv`, the map the paper's labels were rebuilt with.
  - Both match the label sets exactly.
- Draft counts:

| category | TLS | QUIC |
|---|---|---|
| user-facing | 85 | 25 |
| background | 54 | 9 |
| OS/telemetry/update | 26 | 4 |
| third-party | 15 | 12 |

| lab_scriptable | TLS | QUIC |
|---|---|---|
| yes | 98 | 38 |
| partly | 75 | 12 |
| no | 7 | 0 |

- 25 category guesses and 94 lab guesses are flagged uncertain.
- Rules are in the script docstring: defaults by CESNET category, then per-tag overrides.
- Command: `$PY -I talk_assets/scripts/c8_labels.py`.

## 2. Numbers to put on slides
- **B1:** week-1 model. Before the week-10 exporter update (weeks 2-9), DANN is 0.009 macro-F1 *below* static. After it
  (weeks 10-20), DANN is 0.064 above (0.670 vs 0.606), in every week.
- **B2:** QUIC, last 12 weeks.
  - TENT / CoTTA fall 0.26 / 0.27 below static at the paper's batch 64.
  - At batch 256 they fall 0.06 / 0.09 below, still below static in every week.
  - Batch-64 BN statistics alone (AdaBN) cost 0.04.
- **B3:** best of each grid, picked on target labels: TENT 0.602 (lr 1e-5), CoTTA 0.591 (lr 1e-5), DANN 0.643
  (lambda 1.0) vs static 0.655. None beats static; DANN's lambda changes it by at most 0.005.
  - DANN by lambda: 0.1 -> 0.638 (-0.016); 0.3 -> 0.639 (-0.015); 1.0 -> 0.643 (-0.012). The paper's lambda-1 run is
    0.638 (-0.017).
- **B4 (TLS, weeks 41-52, static 0.625):** at batch 256, TENT 0.618 (-0.007) and CoTTA 0.614 (-0.010). At the paper's
  batch 64: 0.595 (-0.030) and 0.557 (-0.067). Smaller gap, still below static on average (9 and 10 of 12 weeks).
- **B1 control (lambda 0, week 1):** not run, ~10-90 GPU-h. The only lambda-0 evidence for week 1 is the old backbone:
  alignment +0.058 of +0.064 accuracy.
- **C1:** steps are fast.
  - Median transition 1.7 weeks on TLS (IQR 0.5-7.0) and 0.4 weeks on QUIC (IQR 0.1-1.5).
  - 23 of 62 TLS and 19 of 28 QUIC step apps finish within one week.
- **C2:** "lost F1 that came in steps" = Σ F1 drop of step apps ÷ Σ F1 drop of all degraded apps: 64% TLS, 85% QUIC.
- **C3:** QUIC without the 17 Feb Google week: 10 of 15 degraded apps step (67%); 69% of the lost F1.

## 3. Open problems and contradictions with the paper
1. **Sec. 6, TENT/CoTTA magnitude (contradicts the paper's numbers, not its claim).**
   - The paper's QUIC gaps (-0.256 / -0.270) hold only for its setting (batch 64, lr 1e-3).
   - With 4x larger batches (-0.059 / -0.090) or lr 1e-5 (-0.053 / -0.063), most of the gap goes.
   - "Fall below the static model" holds in every setting and every week.
   - TLS shows the same (B4): -0.030 / -0.067 at batch 64 become -0.007 / -0.010 at batch 256.
   - Suggest: state batch size and lr in Sec. 6, or add the batch-256 / lr rows as a sensitivity line. On TLS at batch
     256, TENT and CoTTA come within 0.01 of static.
2. **Footnote 10:**
   - It rests on an archived old-backbone accuracy evaluation.
   - On the current backbone and metric the same pattern holds (B1: -0.009 before week 10, +0.064 after), so the footnote
     can cite current numbers.
   - Open: there is no lambda-0 control on the current backbone. On the old backbone, alignment was +0.058 of +0.064.
     The below-static weeks before week 10 argue against a generic advantage of retraining.
3. **Hero gray line ≠ Fig. 8 static line** (different definitions; A2). Don't mix their numbers on one slide.
4. **C1 caveat:**
   - The TLS median of 1.7 weeks supports "typically within two weeks", but only 33 of 62 (53%) TLS step apps finish
     within two weeks; the IQR reaches 7 weeks.
   - QUIC is faster.
5. **Deviations from the brief:**
   - Slide canvases: hero and hook 5.5 x 4.5 in, repair 5.5 x 3.6, stepmap 5.1 x 3.1 (A5).
   - fig_hook_macro stays at 9 pt (identical canvas).
   - Colors are the paper scripts' hexes, not yours (A5).
   - A3 shows ~11 packets (the flows are short).
   - B1 ran 1.7 h without asking (estimate 0.5 h).
6. **B3 is an oracle** (grid picked on target labels): an upper bound for these methods, not a deployable setting.
   - DANN on QUIC has run-to-run noise: the lambda 1.0 rerun gives 0.643 vs the paper's 0.638, with 86-89% of
     predictions identical per week.
   - Report it as about -0.01 to -0.02, or average seeds, if the paper needs a single DANN digit.
7. **Not checked:** whether the Overleaf paper's figure numbering matches (the local `paper/` puts repair at Fig. 9).
