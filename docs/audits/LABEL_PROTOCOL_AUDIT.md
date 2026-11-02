# Label-protocol audit: Table II, Table III, Figs. kchoice_cost / kchoice_apps / wf

Date: 2026-10-22. Scope: commit 575d12b paper (`paper/sections/F - experimental_results.tex`) vs the
code and JSONs that produced it. Phase 1 only: read-only, no jobs run, no code changed.

**Rule audited.** After ECH the only way to get a labeled flow is to run a known app X and record it.
A labeled flow may be chosen only by its TRUE app ("give me K flows of app X"). Choosing by the model's
prediction, or "label this random live flow", is not available to an operator.

**Selection classes.** TRUE-app = rows filtered on true label == c, then sampled. PREDICTED = rows
filtered on predicted label == c. RANDOM = uniform over the week's rows. ALL = every training flow of
the week (retrain oracle). none = no target-week labels (source-week labels are fine).

**Figure numbering.** In the local source build, `fig:kchoice_cost` = Fig. 11, `fig:kchoice_apps` = Fig. 12
and `fig:wf` = Fig. 13. The review's "Figs. 12-13, Fig. 14" are one higher, presumably from the Overleaf
build. This file names figures by label.

**Two caveats that apply to every TRUE-app row below.**
1. *Diversity.* The CESNET TRUE-app arms draw K flows uniformly from all clients, ASNs and days of app c
   in the week sample. A lab session (one client, one ASN, one day) is far less diverse. Phase 2 measures this.
2. *Lag 0.* Every repair arm trains on labels from the week it is scored on (held out of eval):
   `flat_perapp_repair.prep` (:129-131), `repair_core.prep_flat` (:314-318), `eval_split` shots in
   `prep_targeted` (:284-290), and FS-Net `fsnet_medic_maintenance.py` (:178-195).

---

## 1. Verdict on the review's five findings

| # | Review claim | Verdict | Evidence |
|---|---|---|---|
| 1 | All-apps (MM) = `flat_bbse_pred`, selects by PREDICTED class | **Confirmed** | `flat_bbse_repair.py:118` `key = pred_by_week[u] if by_pred else l_u`; every MM all-apps caller passes `by_pred=True`: `wide_allocation_ablation_repro.py:85`, `wide_bbse_kcurve_repro.py:34`, `regen_medic_softmax_K5_repro.py:156`, `wide_apps_per_budget_repro.py:34`, `wide_highbudget_fq_repro.py:38`, `kchoice_apps_updated_repro.py:43`, `w1_wide_bbse_repro.py:34` (appendix Week-1). Allocation also masked by true presence `bincount(l_u)>0` (:116). |
| 2 | "No detector, uniform" 0.753 = `rc.prep_flat`, RANDOM | **Confirmed** | `repair_core.py:307-318` `srng.choice(len(e_u), budget)` over the whole week; called from `k5_detector_value_clean_repro.py:56` with B=305. |
| 3 | Degraded-apps (MM) TRUE-app, but true labels gate decisions | **Confirmed, and wider than reported** | TRUE-app via `bank_idx[(u,cc)]` (`repair_core.py:271-275`) and `eval_split` (:196). True-label uses: `is_flagged` needs `Ntrue>=30` (:131); `eval_split` needs `(lab_e==c).sum()>=15` and sizes shots from the true count `min(K,max(5,n-10))` (:192,197); the BBSE threshold is count-matched over candidates filtered by `Nt>=30` (`tau0p22_K2_ablation_repro.py:80-81`); and tau=0.22 comes from `THR=0.21595`, the 1%-FPR quantile of R_corr over "healthy" classes in weeks 17-20, where healthy = target-week TRUE F1 drop <=0.05 (`precision_isolation_ablation.py:300-311`, `figs/isolation_w16/isolation_metrics_fwd.json`). The detector score itself is label-free (`rmask = pred == c`, :221). |
| 4 | "Equal weight per app" 0.718 = `FP._perapp_buy`, TRUE-app ~5/app | **Confirmed** | `flat_perapp_repair.py:101-118`: `round(900/n_present)` per app over apps present (by true label) in the week sample. Skipping absent apps only, so it already satisfies the "no gates" rule. Lab-feasible apart from caveats 1-2. |
| 5 | Old backbone: true-class all-apps 0.663 vs predicted 0.727 | **Confirmed** | `paper/PAPER_MASTER.md:83`. Same gap on the new backbone: `flat_bbse` 0.706 vs `flat_bbse_pred` 0.786 (below). |

## 2. Part (a): numbers from the two JSONs

`results/critics_repro/wide_allocation_ablation_repro.json` (new MM backbone, W16, FQ 41-52, B=900/wk):

| arm | selection | allocation | FQ | whole |
|---|---|---|---|---|
| flat_bbse_pred (paper MEDIC-all-apps) | PREDICTED | ∝ BBSE estimate | 0.7856 | 0.8085 |
| flat_bbse | TRUE-app | ∝ BBSE estimate | 0.7063 | 0.7630 |
| flat_src_pred (paper "held fixed") | PREDICTED | ∝ week-16 dist | 0.7794 | 0.8056 |
| flat_src | TRUE-app | ∝ week-16 dist | 0.7413 | 0.7883 |
| flat_perapp (paper "equal weight") | TRUE-app | equal per app | 0.7178 | 0.7609 |

`results/critics_k5/k5_detector_value_clean_repro.json` (tau 0.22):

| K | narrow FQ (TRUE-app) | uniform FQ (RANDOM, same budget) | labels/wk | Δ |
|---|---|---|---|---|
| 5 (shipped) | 0.7569 | 0.7532 | 305 | +0.004 |
| 2 | 0.7345 | 0.7012 | 122 | +0.033 |

Both JSONs exist; nothing needs regenerating.

## 3. Provenance and selection, every labeled cell

Feasible? = can an operator who can only record known apps reproduce the arm as run.
"Sel. yes / gates no" = flows chosen by true app, but some decision uses target-week true labels.

### Table II (`tab:maint`)

| paper location | number | script:function/arm | selection | other true-label use | feasible for a lab? |
|---|---|---|---|---|---|
| Static, MM | .727/.625 | `run_inference.py` vanilla → `results/inference/cesnet_mm_repro_w16_vanilla` | none | none | Yes |
| Static, FS | .645/.534 | `fsnet_medic_maintenance.py:199-209` "deployed" (`results/critics/backbone_fsnet_maintenance_bootstrap.json`) | none | none. But scored on rows minus MEDIC's bought flows; FS baselines are scored on the full 10% sample, where static = .657/.547 (`fsnet_table3_baselines.py:20`) | Yes (row mismatch, §5) |
| Retrain weekly, MM | .930/.935 | weekly retrain `--train_data_frac 1.0` → `results/inference_repro/weekly_retrain_diagonal`; `compute_oracle_bootstrap_std.py` | ALL | `best_model.pth` chosen by val acc on that week's `test.parquet` 10%/seed 42 = the scored rows (`trainer.py:448`, `train_per_week_cesnet.py:113`) | No (oracle anchor) |
| Retrain weekly, FS | .878/.879 | `fsnet_weekly_retrain.slurm` → `results/inference/fsnet_weekly_retrain_diagonal`; anchor JSON producer NOT FOUND | RANDOM 25% of week (`--train_data_frac 0.25`) | early stop + best ckpt on that week's test 25%/seed 42, a superset of the eval rows (`train_fsnet_cesnet.py:220-260`) | No (oracle anchor) |
| MFWDD, MM | .718/.635/+3% | `mm_mfwdd_fullretrain_score.py` (fires wk 17,19,24,27,29) | ALL at fire weeks | trigger keeps only classes with Ntrue>=30 (`compute_empty_maint_cells.py:156-158`); threshold from whole year (look-ahead). **Old backbone** (`exps/cesnet_multimodal_each_week_train_v01`, anchors 0.573/0.806) placed against new anchors | No |
| MFWDD, FS | .679/.562/+8% | `fsnet_mfwdd_fullretrain_score.py` (fires wk 17,21) | RANDOM 25% at fire weeks | **drift signal groups target embeddings by TRUE label** with Ntrue>=30 (`fsnet_mfwdd_row.py:73,87-88`) | No |
| AdaBN / TENT / CoTTA, MM+FS | see table | `run_inference.py` / `run_fsnet_inference.py` | none | none | Yes |
| **DANN, MM** | .740/.641 | `train_per_week_cesnet.py --val_week TGT` (`repro/dann_fwd_w16.slurm:52`) + `run_dann_diagonal_inference.py` loads `best_model.pth` | none for training | **checkpoint = epoch with best accuracy on target-week labeled test 10%/seed 42 = the scored rows** (`trainer.py:448-458`) | **No as run** (needs last-epoch control) |
| **DANN, FS** | .669/.559 | `train_fsnet_cesnet.py` (`fsnet_dann_train.slurm`) | none for training | **early stop + best ckpt on target-week labeled test** (`train_fsnet_cesnet.py:220-225,252-260`) | **No as run** |
| Self-training, DroidEvolver++, UniAlign, MM+FS | see table | `netttt_selftrain.py`, `droidevolver_pp*.py`, `unialign*_train.py` | none | none (true labels for logging only; DE++ buffers from week-16 labels) | Yes |
| Proteus, MM | .634/.512/−36% | `proteus_cesnet_maintenance.py` (`slurm_files/proteus_maintenance.slurm`) → `results/inference/proteus_w16` | none | none. **Old backbone** (`v01`, legacy norm). The new-backbone run (`results/inference_repro/proteus_w16`) has only 23/36 weeks | Yes (wrong backbone, §5) |
| Proteus, FS | .523/.424 | `proteus_fsnet_maintenance.py` → `proteus_fsnet_row.json` | none | none | Yes |
| Open-set repair, MM | .665/.598, ~100/wk | `openset_triggered_maintenance.py` + `rc.prep_targeted`, K=2 | TRUE-app | OSR candidates need Ntrue>=30; one global top-n threshold over all 36 weeks (non-causal), count-matched to BBSE flags (:107-117); eval_split gates (:192,197) | Sel. yes / gates no |
| Open-set repair, FS | .654/.568, 895/wk | `fsnet_wetried_repairs.py` openset_narrow, K=24 | TRUE-app (:150) | buyable needs true count >=15 (:119-121); global count-matched threshold (:130-135); shot size from true count (:152) | Sel. yes / gates no |
| Prototype repair, MM | .680/.623, ~100/wk | `prototype_fewshot_maintenance.py`, K=2 | TRUE-app | is_flagged Ntrue>=30; eval_split gates | Sel. yes / gates no |
| Prototype repair, FS | .652/.565, 900/wk | `fsnet_wetried_repairs.py` prototype_narrow, K=24 | TRUE-app (:150) | true count >=15 (:119-121); shot size (:152) | Sel. yes / gates no |
| **MEDIC all apps, MM** | **.808/.786, 900 (5)** | `wide_allocation_ablation_repro.py` arm `flat_bbse_pred` | **PREDICTED** | allocation masked by true presence (`flat_bbse_repair.py:116`) | **No** |
| MEDIC all apps, FS | .696/.647, 1,020 (5.7) | `fsnet_medic_maintenance.py:run_seed` medic_wide (`backbone_fsnet_maintenance_bootstrap.json`, Jul 17 run) | TRUE-app, 10 per class (:189-195) | class gate true count >=15, shot size from true count (:191-192); no prior correction | Sel. yes / gates no. **Different recipe from MM all-apps** |
| MEDIC degraded apps, MM | .788/.757, 305 (1.7) | `k5_bbse_ablation_repro.py` "full" via `AB.pack_targeted` + `medic_worker_bbseprior` | TRUE-app | Ntrue>=30 flag gate; >=15 shot gate + true-count shot size; threshold count-matched over Nt>=30 candidates; tau 0.22 = THR calibrated on true F1 (weeks 17-20) | Sel. yes / gates no |
| **MEDIC degraded apps, FS** | **.715/.656, 221 (1.2)** | `fsnet_medic_maintenance.py` medic_narrow, `FSNET_K=5` (`backbone_fsnet_maintenance_K5.json`) | TRUE-app (:180-185) | **prior correction uses the TRUE current-week class prior** `pri=np.bincount(lab)` (:168-170, applied :218): an oracle, not BBSE; >=15 shot gate + true-count shot size. Detector tau is label-free (source-week bootstrap, :270-279) | **No as run** (oracle prior) |

### Table III (`tab:ablation`), MM

| paper location | number | script:function/arm | selection | other true-label use | feasible for a lab? |
|---|---|---|---|---|---|
| degraded apps (full) | 0.757 | `k5_bbse_ablation_repro.py` full | TRUE-app | as MM degraded-apps row above | Sel. yes / gates no |
| K=1 | 0.715 | same, K=1 | TRUE-app | same | Sel. yes / gates no |
| no distribution correction | 0.721 | same, `medic_worker` use_prior=False | TRUE-app | same | Sel. yes / gates no |
| RLLS both stages | 0.745 | same, RLLS panel at tau 0.22 + RLLS prior | TRUE-app | same (Nt from BBSE panel) | Sel. yes / gates no |
| windowed 5 wk | 0.748 | `AB.pack_targeted_windowed` | TRUE-app | same. **Runs at K=10, not K=5**: `pack_targeted_windowed` calls `prep_targeted` without K (`tau0p22_K2_ablation_repro.py:131-140`) | Sel. yes / gates no (wrong K, §5) |
| warm-started | 0.748 | `AB.run_warm` | TRUE-app | same | Sel. yes / gates no |
| **no detector, uniform** | **0.753** | `k5_detector_value_clean_repro.py` → `rc.prep_flat` B=305 | **RANDOM** | none | **No** |
| **all apps (anchor)** | **0.786** | `flat_bbse_pred` | **PREDICTED** | true-presence mask | **No** |
| **dist. held fixed at ref week** | **0.779** | `flat_src_pred` | **PREDICTED** | true-presence mask (week-16 proportions are source labels, fine) | **No** |
| equal weight per app | 0.718 | `flat_perapp` | TRUE-app | none beyond skipping absent apps | **Yes** |
| **full-network FT** | **0.698** | `budget_matched_finetune_bal.py` → `score_budget_ft_priors.py` UNIFORM (`budget_ft_prior_comparison_repro.json`), new backbone via `BMF_*` env in `tab_ablation_ftarm.slurm` | **RANDOM** 900/wk (`budget_matched_finetune.build_bank_rows:150-157`) | early stop on a val split of the bought bank (fine) | **No** |

### Figures

| paper location | series | script:function/arm | selection | other true-label use | feasible for a lab? |
|---|---|---|---|---|---|
| `fig:kchoice_cost` (`fig_kchoice_retrain_combined_repro.py --paper`) | MEDIC degraded apps, K=1..25 | `k2_bbse_kcurve_repro.py` → `medic_k_crossover_bbse_repro.json:narrow` | TRUE-app | count-matched threshold over Nt>=30 candidates; x (labels/wk) counts only apps with >=15 true | Sel. yes / gates no |
| `fig:kchoice_cost` | **MEDIC all apps, budget curve** | `wide_bbse_kcurve_repro.py:34` | **PREDICTED** | true-presence mask | **No** |
| `fig:kchoice_cost` | retrain from scratch vs budget | `scripts/critics/retrain_budget_curve.py:108-113` | TRUE-app, N per class | none | Yes |
| `fig:kchoice_cost` | full-network FT curve | `ft_budget_curve_cell.py:105-107` | TRUE-app, N per class | none. Note: Table III's FT row (0.698) is RANDOM, so the two FT numbers use different selection | Yes |
| `fig:kchoice_cost` | open-set / prototype points | as Table II | TRUE-app | as Table II | Sel. yes / gates no |
| `fig:kchoice_cost`, `fig:kchoice_apps` | weekly-retrain star | hardcoded 0.935 | ALL | — | No (anchor) |
| `fig:kchoice_apps` (written by `fig_narrow_threshold_curve_repro.py:163-166`) | degraded-apps K-lines | `narrow_kthreshold_sweep_repro.py`, `narrow_bigk_highthr_repro.py` | TRUE-app | each "threshold" = hindsight count-match to m×2,522 flags over the whole year, over Nt>=30 candidates; x = flagged apps with >=15 true / mean true apps present | Sel. yes / gates no |
| `fig:kchoice_apps` | **all-apps budget points** | `wide_apps_per_budget_repro.py:34` | **PREDICTED** | x = distinct true apps among bought rows | **No** |
| `fig:wf` (paper PNG = `fig_wf_maintenance_papercfg.py` output, md5-identical; `fig_wf_maintenance_v3.py` is stale) | MEDIC degraded apps | `wf_medic_papercfg_repro.py:narrow_seed` | TRUE-app (:86) | >=15 gate and true-count shot size, but never bind (all 102 sites have >=85 rows per snapshot); tau from day-0 | **Yes** |
| `fig:wf` | **MEDIC all apps** | `wf_flat_vs_targeted.py:run_flat` (:209-245) | **RANDOM** over rows of websites with >=30 true traces | pool gated by true count (:219-221) | **No**. Also not the CESNET all-apps recipe (no prior, random not ∝BBSE) |
| `fig:wf` | retrain every snapshot | `train_wf_temporal.py`, 70% split | ALL | — | No (anchor) |
| `fig:wf` | static, DANN, TENT, CoTTA, Self-training, DE++, UniAlign | `wf_*` inference dirs | none | none found | Yes |

Out of the requested scope but same defect: appendix `fig:maint_w1` all-apps (`w1_wide_bbse_repro.py:34`) is PREDICTED.

## 4. Rows that must change

Infeasible selection (re-run with TRUE-app labels):
1. **MEDIC all apps, MM**: Table II .808/.786 (+52%), Table III anchor 0.786, the `fig:kchoice_cost` all-apps curve, the `fig:kchoice_apps` all-apps points, appendix `fig:maint_w1`. Honest values already in hand at B=900: `flat_bbse` (TRUE-app ∝BBSE) 0.706 FQ, `flat_src` 0.741, `flat_perapp` 0.718. All are below degraded-apps 0.757 and far below 0.786.
2. **Table III "distribution held fixed"** 0.779 (`flat_src_pred`, PREDICTED). TRUE-app twin `flat_src` = 0.741.
3. **Table III "no detector, uniform"** 0.753 (RANDOM). Needs a TRUE-app uniform-per-app arm at 305/wk (~1.7/app); not yet run.
4. **Table III full-network FT** 0.698 (RANDOM 900/wk). Re-run TRUE-app at matched budget, or read it off the TRUE-app FT curve (that curve uses FQ weeks 41,44,47,50,52 only).
5. **WF MEDIC all apps** (`fig:wf`, RANDOM). Re-run TRUE-app.

True labels used in a decision (re-run label-free):

6. **MEDIC degraded apps, FS** .715/.656: oracle true current-week prior. Re-run with BBSE prior.
7. **DANN, MM and FS**: checkpoint picked on labeled target test rows. Re-score MM from `model_weights_epoch_50.pth` (GPU inference). FS has no fallback checkpoint and needs a retrain with source-only validation.
8. **MFWDD, FS**: the drift signal groups by true label. Re-run grouping by predicted label.
9. **Degraded-apps gates** (MM Table II/III, open-set, prototype, kchoice curves): `Ntrue>=30` flag gate, `>=15` shot gate, true-count shot size, threshold count-matched over true-filtered candidates, THR calibrated on true F1. Replace with a label-free tau and no gates (Phase 2).

Text that inherits these numbers: Sec. F "recovers 33-52% ... 0.13-0.39%", the "all apps once the budget is large enough" guidance in `app:kchoice`, and any abstract/intro gap-closed figures built on all-apps.

## 5. Other provenance defects found (not label selection)

- **MM MFWDD and MM Proteus are old-backbone numbers** (`exps/cesnet_multimodal_each_week_train_v01`) placed against new-backbone anchors. MFWDD's own JSON gives +27% against its own anchors; the paper prints +3%. Proteus on the 23 new-backbone weeks scores FQ 0.572 vs 0.479 old, so −36% overstates negative transfer. The tex comment for MM MFWDD (0.694/0.586/+6%) is also stale.
- **FS all-apps and FS degraded-apps come from different runs** (Jul 17 bootstrap vs Aug 8 K5). The K5 run's own all-apps is 0.703/0.658, so the paper's degraded (.656) > all-apps (.647) ordering is a run-mixing artifact.
- **FS static (.645/.534) is scored on different rows from the FS baselines.** On equal rows static = .657/.547, and AdaBN, TENT, Self-training and UniAlign all fall below it, although the table shows +1..+3%.
- **FS ± uses a weekly-score bootstrap**, about 20× wider than the MM per-flow bootstrap. MM open-set/prototype ± (0.012/0.011) is a third method; producer of `table5_error_bars_extra_repro.json` NOT FOUND.
- **Table III "windowed 5 wk" runs at K=10**, not K=5 (see the Table III row).
- **Label counts:** FS retrain trains on 25% of the week (~2.07M/wk), not 8.28M. MM open-set/prototype "~100/wk" is 5,016/52; over the real 36-week horizon it is ~139/wk. The source of the MM MFWDD "~960k" was NOT FOUND.
- **`fig:kchoice_cost`:** the retrain and FT curves use 5 FQ weeks, the other series 41-52. The oracle star sits at 5.32M/wk vs Table II's 8.28M. The FT curve gets within ~6× of MEDIC (0.785 at 4,463/wk), so "orders of magnitude" holds only for from-scratch retrain.
- **`fig:wf` text:** "about eleven labeled flows per website" is 1,070/102 = 10.5. "Roughly a third" holds measured from day 14 (day-0 point is NaN). WF all-apps ends at 0.631 vs degraded-apps 0.629.
- **Degraded-apps label count (found during Phase 2 validation).** The paper's 305/wk counts only the current-week shots
  (`eval_split`, gated at >=15 true flows). The bank used by every later week draws `min(K, n)` flows from every flagged
  (week, app) with no gate (`repair_core.py:270-275`), so 323 flagged pairs (13%) with <15 pool flows still get labels: ~14% more
  labels than reported, going to rare apps where macro-F1 gains most. Because the current-week and bank shots are separate random
  draws, the code labels 21,866 distinct flows over 36 weeks (607/wk). A re-implementation that applies the gate to the bank too
  scores -0.014 lower on the validation weeks; mirroring the shipped rule brings it to -0.004 (noise).
- **Weekly-retrain oracle checkpoints** (MM and FS) are selected on the scored rows. This makes the anchor slightly optimistic; not a lab-protocol issue for an oracle, but worth one sentence.

## 6. Phase 2 readiness (read-only check)

The metadata join looks exact. `test.parquet` carries `ID, SRC_IP, DST_ASN, TLS_JA3, TIME_FIRST, APP`. The
loader filters `APP in label_mapping`, then `df.sample(frac=0.1, random_state=RandomState(42).randint(0, 2**31-1))`
(`data_utils/cesnet_dataloader.py:128-149`). The npz `true_labels` length equals 10% of the test rows (e.g. wk17:
428,269 / 4,282,693), and `embedding_indices` indexes into that sample. Re-reading only the metadata columns,
applying the same filter and sample, and indexing by `embedding_indices` should give the repair rows. Phase 2
will assert `APP == true_labels` on every row before using it.

## 7. Fix list (Phase 2b, approved 2026-10-22; each item proposed first, runs only after user OK)

| # | fix | compute | status |
|---|---|---|---|
| F1 | DANN, MM: re-score with a checkpoint chosen without target labels (last epoch `model_weights_epoch_50.pth`, or a label-free criterion) | GPU inference | DONE 2026-10-30 (P1): label-free .743/.646 vs as-run .740/.641 (eval rows); no inflation |
| F2 | DANN, FS-Net: retrain with source-only validation / last epoch, re-score | GPU train+infer | SKIPPED (user 2026-11-01): report FS DANN as run; MM label-free check moved DANN +0.003/+0.005 |
| F3 | FS-Net degraded-apps: replace the true current-week prior with BBSE, rerun | CPU | NOT NEEDED: degraded-apps arm dropped |
| F4 | FS-Net MFWDD: drift signal grouped by predicted label (no true labels), rerun | CPU (+GPU retrains at new fire weeks) | NOT NEEDED for FS (MFWDD out of FS appendix scope); MM trigger: P6 (label-free causal trigger computed 2026-11-01) |
| F5 | Tor all-apps: the CESNET recipe with true-app labels, rerun | CPU | NOT NEEDED as written (MEDIC all-apps row replaced; Tor has no session fields) |
| F6 | MM MFWDD and MM Proteus on the new backbone (Proteus repro has 23/36 weeks) | GPU | MFWDD half done (J-2); Proteus half = P3 RUNNING 2026-11-01 |
| F7 | FS-Net all-apps + degraded-apps from one run; static scored on the baselines' rows | CPU | static half DONE 2026-11-01 (P4: FS static 0.657/0.547 on the baselines rows); MEDIC half not needed |
| F8 | Table III windowed ablation at K=5 | CPU | NOT NEEDED: replaced by recipe table K |
| F9 | Degraded-apps label count: report the labels the arm actually trains on (bank is ungated; two draws per (week, app)) | text/CPU | DONE in lab-labels reports (distinct labels/wk; shipped 607 shown alongside). Paper text not touched |
| F10 | Gap closed: corrected anchor (checkpoint on a train split) and ONE row set for static and retrain. Paper mixes static on eval rows (0.625) with retrain on all rows (0.935); consistent eval-row anchor = 0.916 (corrected) / 0.920 (old). Paper-formula gap closed understates by ~6% relative | GPU (done) | DONE: corrected_anchor.json; lab-labels reports use 0.6246 / 0.9161 |
| P2 | All-apps / degraded-apps with lab-style labels (Phase 2 grid) | CPU | IN PROGRESS |
