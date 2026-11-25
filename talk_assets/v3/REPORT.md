# Talk assets v3 (talk Sun 29 Nov 2026)

Commit: `b4f30567` (talk_assets/v3; local branch imc27, not pushed). Repo HEAD before: `9964be76`.

Setup for every item: mm-CESNET-v2, training weeks CESNET-TLS-Year22 week 16 and CESNET-QUICEXT-25 2024-W41.

Scoring, as in the paper's figures:
- **TLS model-level macro-F1:** the fixed ~10% evaluation rows (`lab_labels_grid.eidx_dense`), all 180 apps, absent app = 0.
- **QUIC model-level macro-F1:** the repair-pool rows (source `embedding_indices`), all 50 apps, absent app = 0.
- **QUIC per-app F1:** the full test split, as Table 2 and the per-app figures.

Ground rules followed:
- No number in the paper was changed; every reused number is re-derived from prediction files and checked against the
  paper's data.
- Nothing under `paper/`, `figs/` or `results/` was written. New models live in `talk_assets/v3/exps/`.
- Python: `$PY` = `/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python`; run from the repo root.
- SLURM wrappers: `talk_assets/scripts/talk_{gpu,cpu}.slurm`.

Status:

| item | status | data |
|---|---|---|
| A oracle | done | `data/maint_tls.csv`, `data/maint_quic.csv`, `data/a_maint_summary.json` |
| B Google W08 apps | done | `data/google_w08_apps.csv`, `data/b_google_w08_apps.json` |
| C Google flow | done, **disagrees with the expectation; stopped (see C)** | `data/c_google_flow.json`, `data/c_google_flow_paperwindow.json` |
| D DANN lambda | done | `data/d_dann_lambda.json`, `.csv` |
| E lambda-0 control | done (weeks 2, 8, 9, 11, 12; reduced scope, see E) | `data/e_dann_l0.json` |
| F TLS TENT/CoTTA batch 256 | done | `data/f_tls_tta_bs256.json`, `data/f_tta_batch.csv` |
| G Certificate Transparency | done (inconclusive, see G) | `data/g_ct_check.json`, `data/g_ct_summary.json`, `data/g_ct_issuers_by_week.csv` |
| I what does not work | done | `data/what_does_not_work.csv` |
| H solution ladder | done | `data/solution_ladder.csv`, `data/h_solution_ladder.json` |

Quick-look PNGs: `quicklook/`.

---
## A. Weekly oracle for the adaptation figure
**Protocol (both datasets): same-week oracle.** The model scored on week w is trained on week w's train split, with every
flow labeled. Its checkpoint is chosen on a held-out part of that train split, never on test rows, and it is scored on
week w's test split, on the figure's evaluation rows. This is the paper's protocol for the dashed line, now run for every
week (weekly, not every 2 weeks).

*TLS (CESNET-TLS-Year22, weeks 17-52).*
- Recipe: `slurm_files/lab_labels/weekly_retrain_valtrain.slurm`, `scripts/train/train_week_valfromtrain.py`.
  - 100 epochs x 10% rows, lr 3e-3 cosine, batch 64, seed 42, clip+mask stats.
  - Checkpoint on a 5% split of the week's train.parquet (seed 12345).
- Models: the paper's own runs in `exps/repro/weekly_retrain_valtrain/WEEK-2022-NN`, trained 15-16 Nov for the pending
  Fig. 8 update. All configs are identical (checked) and all exited 0, **except week 33**.
  - Week 33's run crashed at epoch 71 (shared-memory error, exit 134) and was never rerun, so its best_model was chosen from
    epochs 1-71 only.
  - Retrained with the identical recipe into `talk_assets/v3/exps/` (`scripts/a_tls_retrain_week.slurm`, job 1296298;
    6.5 h, exit 0 at epoch 100); inference job 1298775.
  - Its value, **0.912**, replaced the interpolation placeholder used meanwhile (0.918, the mean of weeks 32 and 34). No
    interpolated rows remain (`interpolated` is False everywhere).
- Inference: `scripts/a_tls_oracle_infer.py` calls `scripts/inference/run_retrain_curves.py` unchanged, restricted to the
  same-week pairs (10% test sample, seed 42, batch 64); jobs 1296311-1296315 (2.5 GPU-h).
- Weeks 41-52 use the paper's stored predictions (`results/inference_repro/valtrain/weekly_retrain_diagonal`). My
  re-inference of them matches: >= 99.97% identical predictions, weekly macro-F1 within 0.0002.

*QUIC (CESNET-QUICEXT-25, the 30 forward weeks).*
- Weekly retraining = `scripts/anatomy/b1_train_source.py --tag retrain` (`scripts/anatomy/slurm/b1_retrain_{fq,year}.slurm`):
  100 epochs x 10% rows, Adam 3e-3, checkpoint by accuracy on a 10% split of the week's train split.
- Models and predictions already existed for all 30 weeks (`results/anatomy/quic/retrain_<w>`, `infer_retrain_<w>`):
  the final quarter from 28 Oct, the rest from 16 Nov.
- Same recipe checked: same arguments, epochs, optimizer and selection rule.
- No new training; scored with p14's rows and alignment.

*QUIC fine-tuning with every flow labeled (A.2), the paper's 0.847 reference.*
- `scripts/anatomy/b1_repair.py` ft, K = max: fine-tune `source_final` on every labeled flow of the recording pool.
  - Recordings come from earlier weeks, accumulated with a one-week lag; frozen source prior (`src_frozen_unif_s`).
  - Last 12 weeks: the paper's 3-seed files. The 17 earlier weeks are new: `scripts/a_quic_ft_allweeks.py` (b1_repair
    unchanged, output redirected), seeds 0-2, jobs 1296317-1296319 (4.4 GPU-h).
- 2024-W42 has no earlier recordings, so the line starts at 2024-W43.
- Rerun check of 2025-W10 per seed: 0.848 / 0.849 / 0.846 vs stored 0.856 / 0.847 / 0.844 (training noise; 3-seed mean
  0.848 vs 0.849).

*Export.* `scripts/a_export_maint.py` (CPU) recomputes every line from prediction files (no cache):
- `data/maint_tls.csv` (week, method, macro_f1, interpolated): 36 weeks; Proteus 35 (week 17 diverged, as in the paper);
  oracle 36 weeks.
- `data/maint_quic.csv` (week, method, macro_f1): 30 weeks; oracle_finetune 29.
- `data/a_maint_summary.json`: checks and means.
- Quick look: `quicklook/a_maint.png`.

**Sanity checks.**
- Every existing line equals the data behind the paper's figure, week by week (max difference 0 on both datasets).
  - TLS: `results/anatomy/cache/maintenance_tls_evalrows.json`, itself checked against prediction files.
  - QUIC: `results/anatomy/paper/p14_quic_uda.json`, same weeks per method.
- TLS oracle, weeks 41-52: **0.9161 = paper 0.916** (corrected_anchor.json, asserted per week).
- QUIC weekly retraining, last 12 weeks: **0.654** (= results/anatomy/paper/p31_retrain_anchor.json;
  asserted per week against quic/repair/anchors.json).
- QUIC fine-tune, every labeled flow, last 12 weeks: **0.847 = paper 0.847**.

**Result (mean macro-F1).**

| line | TLS weeks 41-52 | TLS weeks 17-52 | QUIC last 12 | QUIC all 30 weeks |
|---|---|---|---|---|
| static | 0.625 | - | 0.655 | - |
| oracle (weekly retraining, same week) | 0.916 | 0.919 | 0.654 | 0.653 |
| oracle_finetune (QUIC only) | - | - | 0.847 | 0.838 (29 weeks) |

Other lines over the last 12 weeks (= the paper):

| | AdaBN | TENT | CoTTA | Self-training | UniAlign | DroidEvolver++ | Proteus | DANN |
|---|---|---|---|---|---|---|---|---|
| TLS | 0.628 | 0.595 | 0.557 | 0.602 | 0.559 | 0.154 | 0.567 | 0.646 |
| QUIC | 0.642 | 0.399 | 0.384 | 0.635 | 0.654 | 0.366 | 0.363 | 0.638 |

**TLS oracle line.**
- 0.89-0.94 every week from week 17 to 51 (as high in May as in December; lowest week 50, 0.893).
- Week 52 drops to 0.815, which the paper's 41-52 data already contains.
- So the gap to static grows from 0.007 (week 17) to 0.28 (week 52) only because the static model decays.

**QUIC: the weekly-retraining "oracle" is NOT an upper bound. Do not plot it as one.**
- With the TLS protocol it scores 0.61-0.71 on its own training week, below static (0.82-0.86) in every week before
  2025-W08, and only ties static afterwards (last 12: 0.654 vs 0.655).
- Reason: its 100-epoch from-scratch recipe is the one that under-trained the first QUIC source. Validation macro-F1 was
  0.63 at that budget, against 0.887 for `source_final`, which needed ~540 epochs (NUMBERS QS2).
- The meaningful QUIC reference with every flow labeled is the fine-tune line: 0.78-0.88 every week. It dips to 0.756 in
  2025-W08 because of the one-week lag: the change is not in its labels until W09, where it recovers to 0.842.
- Not changed: the paper's numbers (0.916, 0.847; the 0.654 QUIC anchor in NUMBERS).

---
## B. Weekly F1 of the 18 apps that step in 2025-W08
**Run.** No new model run.
- `scripts/b_google_w08_apps.py` reads the QUIC per-app panel `results/anatomy/quic/panel_source_final.npz`.
  - That is per-app confusion counts of the static model over the full test split of every week.
  - It was re-validated today against the raw predictions for all 53 weeks.
- Step fits: the paper's (`p30_hero_candidates.quic_anatomy` = `anat_common.fit_all` + gate). The script asserts they
  reproduce Table 2.
- Output `data/google_w08_apps.csv`: app, week, f1, precision, recall, n_flows, in_fit (n_flows >= 30 and a forward week),
  week_role, step_week.
- Rows: 18 apps x 31 weeks, the training week 2024-W41 plus the 30 forward weeks. The outage weeks 2024-W44, 2024-W50 and
  2025-W11 are not scored.

**Sanity.**
- The 18 apps are exactly the gated step apps with step week 2025-W08 (= p1's `QUIC_cluster_apps`).
- The panel F1 equals, week by week, the series the paper's hero figure plots.

**Result** (fitted levels before / after the step; F1 in W07 and W08):

| app | F1 training week | fitted before | fitted after | F1 W07 | F1 W08 | recall W08 | precision W08 | flows W08 |
|---|---|---|---|---|---|---|---|---|
| dns-doh | 0.975 | 0.978 | 0.590 | 0.983 | 0.619 | 0.687 | 0.563 | 7,738 |
| firebase-crashlytics | 0.944 | 0.956 | 0.744 | 0.943 | 0.351 | 0.787 | 0.226 | 3,076 |
| google-ads | 0.934 | 0.936 | 0.493 | 0.954 | 0.630 | 0.674 | 0.591 | 75,092 |
| google-authentication | 0.898 | 0.896 | 0.533 | 0.896 | 0.607 | 0.452 | 0.923 | 11,177 |
| google-autofill | 0.939 | 0.945 | 0.635 | 0.972 | 0.596 | 0.450 | 0.884 | 1,225 |
| google-calendar | 0.926 | 0.921 | 0.041 | 0.923 | 0.099 | 0.065 | 0.214 | 33,076 |
| google-docs | 0.754 | 0.759 | 0.605 | 0.774 | 0.586 | 0.434 | 0.902 | 1,332 |
| google-drive | 0.569 | 0.537 | 0.380 | 0.496 | 0.435 | 0.318 | 0.688 | 721 |
| google-fonts | 0.766 | 0.744 | 0.453 | 0.807 | 0.502 | 0.429 | 0.604 | 14,464 |
| google-gstatic | 0.876 | 0.886 | 0.339 | 0.903 | 0.387 | 0.623 | 0.281 | 25,924 |
| google-imasdk | 0.595 | 0.511 | 0.065 | 0.509 | 0.090 | 0.050 | 0.466 | 1,087 |
| google-photos | 0.904 | 0.896 | 0.114 | 0.797 | 0.222 | 0.129 | 0.784 | 620 |
| google-play | 0.968 | 0.952 | 0.805 | 0.924 | 0.834 | 0.798 | 0.874 | 19,885 |
| google-safebrowsing | 0.935 | 0.935 | 0.734 | 0.922 | 0.724 | 0.629 | 0.853 | 2,498 |
| google-translate | 0.735 | 0.729 | 0.414 | 0.732 | 0.470 | 0.335 | 0.786 | 942 |
| google-usercontent | 0.907 | 0.917 | 0.513 | 0.933 | 0.459 | 0.314 | 0.855 | 27,200 |
| google-www | 0.912 | 0.889 | 0.508 | 0.891 | 0.623 | 0.654 | 0.594 | 35,276 |
| youtube | 0.930 | 0.926 | 0.719 | 0.922 | 0.722 | 0.702 | 0.743 | 85,305 |

- Most apps lose recall at W08.
- firebase-crashlytics and google-gstatic mainly lose precision (other apps' changed flows land in them).

Quick look: `quicklook/b_google_w08_apps.png`.

---
## C. Google's typical flow before vs after 17 Feb 2025
**Run.** Both scripts read the test split of CESNET-QUICEXT-25 (the rows the paper scores). Flows: the 18 apps of B, served
by Google (DST_ASN 15169), as the paper's p13 / p8. Full handshake = no `pre_shared_key` extension (41); resumed = with it.
Signed per-packet sizes (+ client->server, - server->client) of the first 30 packets come from PPI.
1. `scripts/c_google_flow.py`, the requested windows 2025-W05..W07 vs 2025-W08..W10 (week files), job 1296323. Output
   `data/c_google_flow.json`:
   - per-position medians (full and resumed) and the index of the first server packet;
   - one typical flow per window (smallest L1 distance to the median; ties: lowest ROWKEY), same fields as
     `data/a3_flow_example.json`.
   - Sanity, asserted: per week, flow counts and median server bytes in the first 10 packets equal
     `results/anatomy/paper/p13_google_weekly.json` exactly.
2. `scripts/c2_google_flow_paperwindow.py`, the paper's own window (p8: Mon-Fri 10-14 Feb vs 17-21 Feb 2025, UTC days),
   jobs 1296370 / 1296372. Output `data/c_google_flow_paperwindow.json`.
   - Sanity, asserted: all Google full handshakes reproduce the paper exactly (median server bytes in the first 10
     packets 6,163 -> 5,404 B; 470,906 / 556,932 flows; NUMBERS A3 / p8).
   - A first run was off by 1 B because `TIME_FIRST` is stored in Europe/Prague time and I had taken local days; p8
     uses UTC days.

**Result: disagrees with the expected "~800 B shorter" on the requested windows. Stopped here.**

| window | group | flows (pre / post) | median server bytes in the first 10 packets | change |
|---|---|---|---|---|
| W05-W07 vs W08-W10 (requested) | 18 apps, full | 766,202 / 787,943 | 6,515 -> 6,725 | **+210** |
| W05-W07 vs W08-W10 (requested) | 18 apps, resumed | 420,807 / 192,138 | 2,368 -> 2,360 | -8 |
| Mon-Fri 10-14 vs 17-21 Feb (paper) | all Google, full | 470,906 / 556,932 | 6,163 -> 5,404 | -759 (= paper) |
| Mon-Fri 10-14 vs 17-21 Feb (paper) | 18 apps, full | 203,402 / 233,706 | 6,766 -> 6,230 | -536 |
| Mon-Fri 10-14 vs 17-21 Feb (paper) | 18 apps, resumed | 71,207 / 63,791 | 2,360 -> 2,360 | 0 |

Why the requested windows show no drop:
- The 18 apps' weekly medians (= p13) are W05 6,303 / W06 6,441 / **W07 6,955**, then W08 6,583 / W09 6,725 / W10 6,749 B.
- The drop is only W07 -> W08. The three-week windows mix it with week-to-week movement before and after: the paper notes
  the full-size datagram count rose from late December and fell back in W08. They also add weekends and a changing app mix.
- The paper's Mon-Fri window around 17 Feb shows the drop cleanly.

What changed, on the paper window (18 apps, full handshakes):
- Full-size (>= 1,000 B) server packets among the first 10: mean 5.21 -> 4.51.
  - Before: mostly 6 (39% of flows), 4 (30%) or 5 (21%).
  - After: 5 (34%), 3 (30%), 4 (16%).
- So many flows carry one full-size datagram fewer.
- The size of the last, partial server packet also changes: 121 B and 731 B appear, 875-877 B disappear.
- Resumed handshakes (no certificate) are unchanged: mean 1.45 -> 1.49 full-size packets, same last-packet sizes.
- Quick look: `quicklook/c_google_fullsize_hist.png` (full-size packet counts), `quicklook/c_google_flow.png` (medians).

**Caution for the slide: a single "typical flow" does not show the change.** The flow closest to the per-position median
looks the same before and after, except its last partial packet grows:

| | packets 1-8 (signed bytes) | flow |
|---|---|---|
| before, 10 Feb | +1200, -1200, +1200, -1200, -1200, -1200, -1200, **-162** | google-ads, ROWKEY 7127187027267329680 |
| after, 20 Feb | +1200, -1200, +1200, -1200, -1200, -1200, -1200, **-727** | google-calendar, ROWKEY 1592240806595729028 |

- The requested windows give the same picture: 161 -> 728 B, google-ads W06 -> youtube W09.
- The median total shrinks because the distribution moves between modes (one 1,200-B datagram fewer in many flows). A
  per-position median and its closest flow cannot show a mode shift.
- The first server packet is packet 2 in all full-handshake medians and packet 3 in resumed ones.
- The server's first flight before the client's second packet is a single datagram (1,200 B) in both periods. The change
  is in the server packets after the client's second packet.
- Suggestion: on the slide, show the full-size packet histogram (or the server-bytes modes, e.g. 8,100 -> 6,700 B), not one
  flow.
- I did not take C further, per your rule.

---
## D. DANN lambda sweep on CESNET-QUICEXT-25 (last 12 weeks; static 0.655)
**Run** (25 Nov):
- `talk_assets/scripts/b3_dann_quic.py --lam L` runs the paper's `b6_dann_quic.py` + `b1_infer.py` unchanged:
  - fine-tune from source_final, labeled 2024-W41 fit rows + the week's unlabeled train split;
  - GRL 0.1 / gamma 10, Adam 1e-4, 10 epochs x 10% rows, last epoch.
- Only lambda changes. Each lambda has its own output root, because b6 names every run `dann_<week>`.
- Lambda 1.0 was rerun through the same path; the paper's `infer_dann` is not reused, so all points share one pipeline.
- Scoring: `talk_assets/scripts/b2_score.py` (prediction files; p14's rows and alignment). Export:
  `scripts/d_f_export.py` -> `data/d_dann_lambda.json` (same structure as b2_score.json: per_week, summary, rerun_agreement)
  and `.csv`.
- Jobs: H100 / killable 1295414-1295424, 1295520-1295531, 1295580-1295585. A hung H200 job (1295413) was cancelled and
  its weeks rerun. 6.0 GPU-h.

| run | last-12 macro-F1 | vs static |
|---|---|---|
| static | 0.655 | - |
| DANN lambda 0.1 | 0.638 | -0.016 |
| DANN lambda 0.3 | 0.639 | -0.015 |
| DANN lambda 1.0 (rerun) | 0.643 | -0.012 |
| DANN lambda 1.0 (the paper's run) | 0.638 | -0.017 |

**Sanity.** The paper's DANN reproduces at 0.638 from its prediction files.
- The lambda-1.0 rerun moves the 12-week mean by +0.005; per week it agrees on 86-89% of rows and moves by up to 0.035.
- That is training noise: the domain classifier is unseeded. It is as large as the differences between lambdas.
- So lambda makes no measurable difference. No lambda beats static on average; each beats it in at most 2 of 12 weeks.

---
## E. Lambda = 0 control for the week-10 result (week-1 model, weeks 2-20)
**Run.** `scripts/e_tls_dann_l0_w01.slurm`: an exact clone of the job that trained B1's week-1 DANN
(`archive/slurm_files/repro/dann_fwd_w01.slurm`) with only `--lambda_dann 1.0 -> 0.0`.
- From scratch on week-1 labels; the target week's unlabeled flows still pass through the network and its BatchNorm, but
  the domain classifier gets no loss.
- 50 epochs x 10% rows, lr 3e-3 cosine, seed 42.
- Last-epoch inference with the B1 arguments (`run_dann_diagonal_lastepoch.py`); scoring `scripts/e_score.py` -> `data/e_dann_l0.json`, `.csv`.
- Jobs: training 1296329_2 (H100), 1296378_{8,9,11,12} (killable); inference 1296613, 1297511-1297512. ~15 GPU-h.
- **Reduced scope:** all of weeks 2-20 would have cost ~40-70 GPU-h, so I ran a matched subset: weeks 2, 8, 9 before the
  week-10 exporter change and 11, 12 after it.

**Sanity.**
- Same rows as B1 (asserted).
- Static and DANN values equal B1's.
- My B1 inference setup reproduces the stored week-1 DANN outputs 100% (see the validation section).

**Result** (macro-F1 on the fixed ~10% scoring sample, all 180 apps):

| week | static | DANN (lambda 1) | lambda 0 |
|---|---|---|---|
| 2 | 0.897 | 0.888 | 0.888 |
| 8 | 0.861 | 0.854 | 0.856 |
| 9 | 0.856 | 0.851 | 0.852 |
| 11 | 0.619 | 0.692 | 0.605 |
| 12 | 0.610 | 0.673 | 0.593 |

| | DANN - static | retraining (lambda 0 - static) | alignment (DANN - lambda 0) |
|---|---|---|---|
| before week 10 (2, 8, 9) | -0.007 | -0.006 | -0.001 |
| after week 10 (11, 12) | **+0.068** | -0.015 | **+0.083** |

**Answer: alignment, not retraining.**
- After the exporter update, retraining without the adversarial loss is slightly worse than the static model.
- All of DANN's gain comes from aligning the training week with the shifted target week.
- Before the update, alignment adds nothing.
- This reproduces the old-backbone control behind footnote 10 (alignment +0.058 of +0.064 accuracy) on the current backbone
  and with macro-F1.
- Caveat: 5 of 19 weeks.

---
## F. TENT / CoTTA on CESNET-TLS-Year22 at batch 256 (weeks 41-52; static 0.625)
**Run** (25 Nov):
- The paper runs' exact arguments (`slurm_files/run_inference_tent.slurm`, `slurm_files/repro/cotta_w16.slurm`) with only
  `--batch_size 64 -> 256`.
- Same model, same 10% sample, same seeded shuffle (row order asserted identical), lr 1e-3, reset every week.
- Jobs 1295682-1295687 (1.7 GPU-h).
- Scoring: `talk_assets/scripts/b4_tls_tta_score.py`. Export `data/f_tls_tta_bs256.json`, `data/f_tta_batch.csv`.

| dataset | run | last-12 macro-F1 | vs static | weeks below static |
|---|---|---|---|---|
| TLS | TENT batch 64 (paper) | 0.595 | -0.030 | 12 of 12 |
| TLS | TENT batch 256 | 0.618 | -0.007 | 9 of 12 |
| TLS | CoTTA batch 64 (paper) | 0.557 | -0.067 | 12 of 12 |
| TLS | CoTTA batch 256 | 0.614 | -0.010 | 10 of 12 |
| QUIC | TENT batch 64 (paper) / 256 | 0.399 / 0.596 | -0.256 / -0.059 | 16 of 16 / 16 of 16 (scored weeks) |
| QUIC | CoTTA batch 64 (paper) / 256 | 0.384 / 0.564 | -0.270 / -0.090 | 16 of 16 / 16 of 16 |

**Sanity.** The paper's TLS values reproduce from prediction files: TENT 0.595, CoTTA 0.557 (= Fig. 8 / NUMBERS A5b).

**Answer.** Yes, the gap shrinks on TLS as on QUIC: by 78% (TENT) and 84% (CoTTA). The mean stays below static.
- QUIC control (AdaBN at batch 64, 25 Nov): batch-64 BN statistics alone cost only 0.037.
- Most of the loss is the entropy / teacher updates, so less adaptation (fewer updates or a smaller lr) hurts less.

---
## G. Certificate Transparency check (crt.sh)
**Run.** `scripts/g_ct_check.py` reads crt.sh JSON (`https://crt.sh/?q=<name>&output=json`, downloaded 25 Nov 2026 into
`data/g_ct_download/`).
- Names: www.google.com, \*.gstatic.com, \*.googleusercontent.com, \*.googlevideo.com.
- Not usable:
  - \*.googleapis.com: crt.sh answered 502/504 three times;
  - \*.google.com and \*.youtube.com: crt.sh returned only 2006-2017 records (its result cap).
- Certificates are kept only when they carry the name exactly. crt.sh also returns lookalikes such as
  www.google.com--com.com, which has a Let's Encrypt R11 certificate.
- Leaf certificates of 10 and 17 Feb: downloaded (`https://crt.sh/?d=<id>`) and parsed.
- Intermediates: from Google's repository, https://pki.goog/repo/certs/wr2.der and https://pki.goog/repo/certs/we2.der.

**What CT shows (Nov 2024 - May 2025).**
1. **Same intermediates throughout.** Every certificate is issued by Google Trust Services WR2 (RSA intermediate) or WE2
   (ECDSA intermediate). No new intermediate appears around 10-17 Feb.
2. **Weekly Monday batches.** Google issues these names every Monday at ~08:35-08:55 UTC: 3, 10, 17 and 24 Feb. The
   17 Feb batch was issued at 08:37-08:39 UTC, ~20 min before the change seen in the traffic (~09:00 UTC, p8). But the
   batches of 3 and 10 Feb changed nothing in the traffic, so issuance alone does not explain 17 Feb. There is one
   irregularity: 2025-W09 (24 Feb - 2 Mar) has a 3x larger batch for all four names, a week after the change.
3. **The 17 Feb certificates equal the 10 Feb ones.** Each name has four variants per week: RSA or EC leaf key, under WR2
   or WE2.

   | name | intermediate | leaf key | precert DER 10 Feb | 17 Feb |
   |---|---|---|---|---|
   | www.google.com | WR2 | RSA-2048 | 1,074 B | 1,074 B |
   | www.google.com | WR2 | EC P-256 | 871 B | 872 B |
   | www.google.com | WE2 | RSA-2048 | 883 B | 881 B |
   | www.google.com | WE2 | EC P-256 | 678 B | 679 B |

   \*.gstatic.com is identical in pattern (1,107 / 904 / 914 / 711 B on both dates). The number of names (SANs) is also
   unchanged (1 and 3). Example certificates: https://crt.sh/?id=16651193552 (10 Feb), https://crt.sh/?id=16796284776
   (17 Feb). All ids are in `data/g_ct_summary.json`.

**Reading.**
- CT shows **no change in the certificates or intermediates Google had issued** around 10-17 Feb.
- CT does not record which chain a server sends, nor when a certificate is deployed. So it can neither confirm nor rule
  out a change in serving.
- One such change matches the size: serving the WE2 chain instead of the WR2 chain shortens leaf + intermediate by
  **831 B** for either leaf key (WR2 is 1,295 B, WE2 657 B; the leaf signature shrinks by ~193 B).
  - That is close to the observed 6,163 -> 5,404 B (-759 B) drop in the first 10 server packets of all Google full
    handshakes (paper, p8).
  - It is a consistent hypothesis, not evidence.
  - A historical TLS scan of a Google QUIC/TLS endpoint before and after 17 Feb 2025 (e.g. Censys) could test it; I did
    not have access to one.
- Caveat: WE2 exists in more than one version (the pki.goog copy is signed by GlobalSign ECC Root CA - R4), and which
  version is served is also invisible in CT.

---
## H. Solution ladder: from naive weekly retraining to the paper's 88%
**Run.** No new run, except CESNET-QUICEXT-25 fine-tuning at 5x1, which Fig. "repair" does not have: its QUIC fine-tune line
starts at 25x1.
- That cell: `scripts/h_quic_ft.py` calls the paper's `b1_repair.run_net('ft', K=5)` unchanged (same recordings and
  hyperparameters as its fine-tune points); 3 seeds, jobs 1297156-1297158. Result: 0.688 without the correction, **0.585 with it** (3 seeds, std 0.002 / 0.003).
  - The correction HURTS the fine-tuned network at 5x1. Every variant is below 'none': training-week prior 0.585, bank-count
    prior 0.605, BBSE 0.545.
  - At 25x1 and 100x1 the paper's correction helps (0.641 -> 0.700, 0.617 -> 0.729).
  - Likely reason (not tested): 8 epochs at lr 1e-4 on ~5,600 source + ~250 new labels a week barely move the network away
    from the static model, which already encodes the training week's skewed mix. Applying that mix again double-counts it.
    The last layer refit on the same labels starts fresh and does need the correction (0.593 -> 0.701).
  - Not a paper number: the paper's QUIC fine-tune line starts at 25x1.
  - Rerun noise: my wrapper reruns the paper's fine-tune 25x1 (seed 0, weeks 2025-W10 / W22). With the correction:
    0.642 / 0.732 vs stored 0.685 / 0.727. Without: 0.664 / 0.600 vs 0.644 / 0.599. Single weeks move by up to 0.04 run to
    run (early stopping); 12-week 3-seed means vary <= 0.005. The -0.10 effect at 5x1 is far beyond that noise.
  - Best QUIC 5x1 cell: the last layer with the correction (0.701).
- Everything else comes from the files behind Fig. "repair", Fig. "prior" and NUMBERS D3: `scripts/h_solution_ladder.py`
  -> `data/solution_ladder.csv`.
  - Columns: dataset, config, budget, correction, macro_f1, std, gap_closed, plus minus_static, labels_per_week, n_seeds,
    source (file and key of every value).
- Setup = Fig. "repair":
  - lab sessions of every app, equal split, recorded in week t-1 for week t, accumulated;
  - 3 seeds = 3 recording draws, shared by all retraining schemes at a budget;
  - last-12-week macro-F1 on the paper's evaluation rows; mean (std over seeds).
- "Training-week prior" = the paper's application-mix correction: TLS `w16_frozen`; QUIC `src_frozen_unif_s`.
- Gap closed (TLS) = (F1 - 0.6246) / (0.9161 - 0.6246), the paper's exact anchors. The rounded 0.625 / 0.916 change no
  value by more than 0.2 points.

**Sanity: reproduces the paper.**
- TLS: last layer 5x1 0.770; from scratch 1000x1 0.869 (84%); from scratch 1000x4 0.880 (88%).
- QUIC: last layer 5x1 0.701; from scratch 5x1 0.463; fine-tune max 0.847; trigger 0.689.
- TLS fine-tune 5x1 = 0.782 = the R1 table. NUMBERS R6's 0.785 comes from a separate wrapper run (R6: within 0.0006 per seed).
  The figure files give 0.782.

**The ladder (CESNET-TLS-Year22; static 0.625, weekly retraining with every flow labeled 0.916).**

| step | config | budget | correction | macro-F1 (std) | gap closed |
|---|---|---|---|---|---|
| 0 | static model, no update | - | - | 0.625 | 0% |
| 1 | naive: train from scratch every week on lab labels | 5x1 (~890/wk) | none | 0.606 (0.002) | **-6%** (below static) |
| 2 | + application-mix correction | 5x1 | training-week prior | 0.645 (0.003) | 7% |
| 3 | + start from the static model: retrain the last layer only | 5x1 | training-week prior | 0.770 (0.000) | 50% |
| 4 | + fine-tune the whole network | 5x1 | training-week prior | 0.782 (0.002) | 54% |
| 5 | + more flows per session | 25x1 (~4.4k/wk) | training-week prior | 0.804 (0.001) | 61% |
| 6 | | 100x1 (~17k/wk) | training-week prior | 0.818 (0.000) | 66% |
| 7 | + at ~100k labels/wk, from scratch overtakes fine-tuning | 1000x1 (~94k/wk) | training-week prior | 0.869 (0.001) | 84% |
| 8 | + four sessions per app | 1000x4 (~196k/wk) | training-week prior | **0.880 (0.001)** | **88%** |

Every cell, with and without the correction (TLS; macro-F1 / gap closed):

| budget | from scratch, none | from scratch, prior | last layer, none | last layer, prior | fine-tune, none | fine-tune, prior |
|---|---|---|---|---|---|---|
| 5x1 (~890/wk) | 0.606 / -6% | 0.645 / 7% | 0.732 / 37% | 0.770 / 50% | 0.747 / 42% | 0.782 / 54% |
| 25x1 (~4.4k/wk) | 0.684 / 20% | 0.729 / 36% | 0.732 / 37% | 0.776 / 52% | 0.758 / 46% | 0.804 / 61% |
| 100x1 (~17k/wk) | 0.749 / 43% | 0.792 / 57% | 0.750 / 43% | 0.791 / 57% | 0.774 / 51% | 0.818 / 66% |
| 1000x1 (~94k/wk) | 0.856 / 79% | 0.869 / 84% | 0.802 / 61% | 0.823 / 68% | 0.845 / 75% | 0.857 / 80% |
| 1000x4 (~196k/wk) | 0.876 / 86% | 0.880 / 88% | - | - | - | - |

Reading:
- The correction is worth +0.035 to +0.046 up to ~17k labels/wk, and +0.004 to +0.021 at ~100k/wk and above.
- Starting from the static model is the biggest single step at a realistic budget: +0.125 (from scratch 0.645 -> last layer
  0.770).
- From scratch only wins once labels are plentiful (~100k/wk).
- All std <= 0.003.

**CESNET-QUICEXT-25 (static 0.655; no gap closed, because QUIC has no ceiling above its own references, see A).**

| budget | from scratch, none / prior | last layer, none / prior | fine-tune, none / prior |
|---|---|---|---|
| 5x1 (~250/wk) | 0.359 / 0.463 | 0.593 / 0.701 | 0.688 / **0.585** (see note) |
| 25x1 (~1.1k/wk) | 0.392 / 0.495 | 0.569 / 0.693 | 0.641 / 0.700 |
| 100x1 (~3.8k/wk) | 0.439 / 0.532 | 0.563 / 0.687 | 0.617 / 0.729 |
| max x1 (~77k/wk) | 0.755 / 0.819 | 0.702 / 0.803 | 0.782 / 0.847 |

- On QUIC the correction matters more: +0.06 to +0.12.
- From scratch stays below static up to 100x1.
- Fine-tuning beats from scratch at every budget (as the paper says).
- At 5x1, fine-tuning is best WITHOUT the correction (0.688). With the correction the last layer is best (0.701).

**Fig. "prior", exact values** (last layer; `results/anatomy/paper/p7_bbse_heldout.json`, the file Fig. "prior" plots). The
head is refit on a disjoint source split, so these differ slightly from the ladder by design (NUMBERS R5). Columns are
macro-F1, std over 3 seeds, except QUIC 77k (1 seed).

| dataset, budget | none | estimated (BBSE) | training week | true mix (oracle) |
|---|---|---|---|---|
| TLS 900/wk | 0.732 (0.002) | 0.762 (0.001) | 0.770 (0.000) | 0.780 (0.001) |
| TLS 17k/wk | 0.750 (0.003) | 0.786 (0.001) | 0.791 (0.002) | 0.802 (0.002) |
| TLS 100k/wk | 0.802 (0.001) | 0.818 (0.001) | 0.823 (0.001) | 0.834 (0.001) |
| QUIC 250/wk | 0.604 (0.007) | 0.683 (0.004) | 0.712 (0.003) | 0.711 (0.002) |
| QUIC 77k/wk (1 seed) | 0.702 | 0.799 | 0.803 | 0.801 |

TLS gap closed for these rows is in the CSV (e.g. 900/wk: 37% / 47% / 50% / 53%).

**QUIC detector trigger** (last layer, 5 flows/app, training-week prior; NUMBERS D3, `schedules_summary.json`):

| schedule | recording weeks | total labels (30 weeks) | last-12 macro-F1 (std) | whole year |
|---|---|---|---|---|
| record every week | 29 | 7,133 | 0.701 (0.002) | 0.761 |
| record only when the trigger fires (2024-W42, W46, 2025-W08, W09, W13) | 5 | 1,241 (17%) | 0.689 (0.002) | 0.754 |
| even calendar, same number of weeks | 5 | 1,237 | 0.675 (0.004) | 0.747 |
| static | 0 | 0 | 0.655 | 0.755 |

With 17% of the labels, the trigger keeps 74% of weekly recording's gain over static on the last 12 weeks. That is +0.035
of +0.047, against +0.020 for the same budget spread evenly.
- Over the whole year it is only level with static (0.754 vs 0.755), against 0.761 for weekly recording. It records nothing
  between 2024-W46 and 2025-W08, so by then its labels are three months old.
- On TLS the trigger never fires (D2).

---
## I. What does not work
`scripts/i_not_working.py` -> `data/what_does_not_work.csv`, one row per idea: area, dataset, idea, result, value, reference,
reference_value, source.
- Values are read from this report's verified data (A, B2/B3/D/F, H) or copied from docs/NUMBERS.md, the paper's number
  source, whose sections name the producing result file.
- Last-12-week macro-F1 unless stated. Static: TLS 0.625, QUIC 0.655.

**1. Detecting which applications change, without labels: flags arrive with the step, not before, and are mostly wrong.**
- Share-shift detector (TLS, top 18 apps/wk):
  - only 15% of flags fall on apps that stepped within 4 weeks (chance 5%);
  - in the 3 weeks before a step it flags at chance (TLS 24% vs 27%; QUIC 39% vs 45%).
- Confidence-drop detector: precision 23% (chance 5%). Its lead before a step is only slightly above chance (33% vs 21%),
  and its median lag is 0 weeks. (NUMBERS D1)
- Stronger scores are no better: energy, conformal credibility and packet-size KS reach precision 20% / 17% / 13% (TLS),
  against 23% for the confidence drop. (D4)
- Which apps will later step cannot be predicted from how fragile they are to padding: AUC 0.56 TLS, 0.47 QUIC (n.s.). (A3d)

**2. Using detection to decide what or when to label.**
- Label only the apps a label-free detector flags (~138/wk): 0.744 vs 0.770 for recording every app. It loses at every
  budget, by 0.021-0.027. (R1)
- Even WITH hindsight, giving more labels to the apps that stepped does not help: -0.001 to -0.005 vs the equal split
  (last layer and fine-tune).
  Giving them all the labels costs 0.054-0.068. Boosting shift-flagged apps: 0.000 to -0.003. (R6)
- When to record (TLS): recording in the weeks a detector ranks highest is no better than an even calendar.
  - 9 recording weeks: tv 0.722, confidence 0.700, vs even 0.741.
  - The energy trigger fires in the measurement-artifact weeks: 0.733 vs 0.741.
  - The causal confidence trigger never fires on TLS (0.590, only the first recording). (D3, D4)
- *Partly works on QUIC.* With 17% of the labels the trigger reaches 0.689 vs 0.701 for weekly recording (static 0.655). Over
  the whole year it is level with static (0.754 vs 0.755). (H)

**3. Adapting without labels.**

| method | TLS | QUIC |
|---|---|---|
| static | 0.625 | 0.655 |
| AdaBN | 0.628 | 0.642 |
| TENT | 0.595 | 0.399 |
| CoTTA | 0.557 | 0.384 |
| Self-training | 0.602 | 0.635 |
| UniAlign | 0.559 | 0.654 |
| DroidEvolver++ | 0.154 | 0.366 |
| Proteus | 0.567 | 0.363 |
| DANN | 0.646* | 0.638 |
| LAME / SAR / SHOT | -0.011 / -0.004 (vs static; SHOT not run) | 0.619 / 0.597 / 0.230 |

\* DANN is the only method above static on TLS (+0.021). It retrains from scratch and has no lambda-0 control at week 16, so
the paper does not count it as adaptation. On the week-1 model its gain appears only after the week-10 exporter change (B1;
control in E).
- Tuned on target labels (oracle grid), still below static on QUIC: TENT 0.602, CoTTA 0.591, DANN 0.643 (B3/D).
- 4x larger batches: still below static (QUIC 0.596 / 0.564; TLS 0.618 / 0.614) (B2/F).
- Every method lowers the F1 of applications that never changed (NUMBERS A5, QS2).

**4. Labeled repair recipes that fail.**
- Training from scratch every week on a lab budget:
  - TLS 5 flows/app, no correction: 0.606, below static (H, step 1);
  - QUIC 5/25/100 flows/app, with correction: 0.463 / 0.495 / 0.532, all below static.
- QUIC weekly retraining with every flow labeled, with the TLS recipe: 0.654 = static (A).
- Partial retraining instead of full fine-tuning (post-fusion block, and LoRA, LP-FT, last layer): block -0.003 to -0.010.
  None beats full fine-tuning. (R6)
- Estimating the application mix (BBSE) instead of using the training-week mix: TLS 0.762 vs 0.770; QUIC 0.683 vs 0.712.
  It never wins in any seed or setting. (R5, Fig. prior)
- More flows from the same single session per app saturates: 0.797 (last layer) / 0.868 (from scratch) at ~245k labels/wk,
  vs 0.880 with four sessions at 196k. (R1)
- Recording every 2 / 4 / 8 weeks instead of weekly: -0.011 / -0.029 / -0.056 (R3).
- Allocating lab labels by the model's predicted class (BBSE-proportional): 0.666 vs 0.770 for the equal split. (R2)
- The application-mix correction on a fine-tuned QUIC network at 5 flows/app: 0.585 vs 0.688 without it. It helps at 25x1
  and above, and for the last layer (H).
- Weak labels from destination IPs instead of a lab: 63% of the gap (0.808) vs 88% (0.880) at matched labels. IP labels
  vanish for 33% of server-side step apps. (R9)

---
## Numbers to put on slides
- **A (oracle):**
  - TLS: weekly retraining with every flow labeled scores 0.89-0.94 every week through week 51 (0.815 in week 52); weeks
    41-52 = 0.916 (= paper). The static model falls from 0.92 to 0.53.
  - QUIC: the same protocol only ties static (0.654 vs 0.655). Use fine-tuning on every labeled flow instead: 0.78-0.88
    every week, 0.847 over the last 12 (= paper).
- **B (Google, 2025-W08):** 18 apps, all stepping in the same week. google-calendar 0.92 -> 0.04, google-photos 0.90 -> 0.11,
  google-ads 0.94 -> 0.49 (fitted levels).
- **C (Google flow):**
  - On the paper's window, Google's full handshakes lose 759 B in the first 10 server packets; the 18 apps lose 536 B.
  - Resumed handshakes don't change.
  - On three-week windows the drop is not visible (+210 B).
  - Show the shift between modes (full-size packets 5.21 -> 4.51 per flow), not one "typical" flow.
- **D (DANN lambda, QUIC):** 0.638 / 0.639 / 0.643 for lambda 0.1 / 0.3 / 1.0, all below static 0.655. Lambda doesn't matter.
- **E (week-10 control):** after the exporter update DANN gains +0.068 over static. Alignment accounts for +0.083; retraining
  alone loses 0.015. Before the update, alignment adds nothing.
- **F (batch 256):**
  - TLS: TENT 0.595 -> 0.618, CoTTA 0.557 -> 0.614 (static 0.625).
  - QUIC: TENT 0.399 -> 0.596, CoTTA 0.384 -> 0.564 (static 0.655).
  - Still below static.
- **G (certificates):** Google's 17 Feb certificates equal the 10 Feb ones. Only a change in the served chain (WR2 -> WE2,
  831 B shorter) would match the size, and CT cannot show that.
- **H (ladder, TLS gap closed):** -6% (naive from scratch) -> 7% (+ correction) -> 50% (+ start from the static model, last
  layer) -> 54% (+ fine-tune) -> 61% / 66% (25 / 100 flows) -> 84% (from scratch at ~94k labels/wk) -> 88% (4 sessions per app).
- **H (QUIC trigger):** recording only when the trigger fires uses 17% of the labels and keeps 74% of the gain over static
  (0.689 vs 0.701; static 0.655).
- **I (does not work):**
  - Detectors flag in the step week, not before (shift: at chance before a step). On TLS 77-87% of their flags are wrong
    (QUIC 60-70%).
  - Targeting labels, even with hindsight, never beats recording every app equally.
  - No unsupervised method beats static, even tuned on target labels.
