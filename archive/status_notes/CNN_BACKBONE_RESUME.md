# CNN-backbone maintenance-strategies campaign — PAUSED 2026-07-12 ~00:30

All SLURM jobs were cancelled at the user's request (disk/shm + submit-quota issues
to be fixed by admin in the morning). Queue snapshot at cancel time:
`$CLAUDE_JOB_DIR/tmp/queue_before_cancel.txt` (63 records).

Goal: `figs/repair/fig_maintenance_strategies_cnn.png` — the maintenance-strategies
figure (Deployed / Retrain weekly / Retrain 6-monthly / DANN / CoTTA / Ours) on
CESNET-TLS-Year22 with the ConfigurableCNN flowpic backbone (exps/cesnet_cnn
WEEK-2022-01 and WEEK-2022-16 sources). Plot script:
`scripts/analysis/fig_maintenance_strategies_cnn.py` (handles missing curves).

## State of each stage

| Stage | State |
|---|---|
| Source models (w01, w16) | DONE, current checkpoints complete (30 epochs, May 31 11:39/13:00) — do NOT retrain |
| Frozen inference (Deployed) | **STALE — being redone.** Old dirs quarantined: `results/inference/cesnet-tls-year22/cnn/train_week_01_stale_splice` (SPLICED: weeks ≤21 from an older, since-deleted w01 model; weeks ≥22 + the 6 regenerated files from the current one) and `train_week_16_stale_model` (consistent but from a checkpoint that was later overwritten at 13:00). Regen job 656020 was cancelled mid-run — some fresh npz may exist in `train_week_{01,16}` |
| Isolation caches | STALE (built from spliced data): `figs/isolation_w16_cnn_stale`, `figs/isolation_cnn_stale`. Rebuild after regen |
| Detector flags + Ours repair | STALE (logs `*discdetv5cnn_655494*`, `*discdetv5w1cnn_655495*`, flags `flags_v5_week{16,1}_cnn.npz`) — rerun after caches; new logs will sort later so the fig picks them up |
| Weekly retrain models | 25/53 complete (epoch_30 exists). Incomplete: 0,2–15,22,23,24,32,34–43,46 — 30 of them crashed on /dev/shm (fixed: `--num_workers 0` now in slurm); resume from checkpoints |
| Weekly retrain + 6-month inference | Partial (skip-existing fills gaps): `results/inference/cesnet-tls-year22/cnn/{weekly_retrain_diagonal,retrain_w27_fwd,retrain_w42_fwd}` |
| DANN trainings | w16 (exps/cesnet_tls_dann_fwd_w16_cnn_v01): most of 17–52 trained/mid-run; failed-OOM targets 21–25,33–38,41 → retry with `--mem=64G`. w01 (…w01_cnn_v01): targets 2–52; failed-OOM 12–17,20 (+NODE_FAIL 8–11,19 — verify) → retry with 64G. All resume from checkpoints |
| DANN diagonal inference | Not started (was queued as 655611) |
| CoTTA | Partial, VALID (atomic writes, current checkpoints): `cotta_bs256_train_week_16` ~40+/53, `cotta_bs256_train_week_01` ~20/53. Resubmit; skip-existing fills gaps |

## Resume procedure (in order)

0. **Corruption scan first** (cancellation can corrupt in-flight writes):
   - npz CRC scan over `results/inference/cesnet-tls-year22/cnn/**/*.npz`
     (np.load + read every array). Delete corrupt + any `*.tmp`.
   - checkpoint scan: torch.load every `exps/cesnet_cnn/*/weights/*.pth` and
     `exps/cesnet_tls_dann_fwd_w{16,01}_cnn_v01/*/weights/*.pth`; delete corrupt
     epoch files (resume then restarts from the previous epoch), delete corrupt
     best_model.pth only if an epoch checkpoint exists.
1. `sbatch slurm_files/run_cnn_inference.slurm`            # regen Deployed, both sources (skip-existing)
2. `sbatch --dependency=afterok:<1> slurm_files/run_cnn_isolation_cache.slurm`   # caches (stale dirs already moved aside)
3. `sbatch --dependency=afterok:<2> slurm_files/run_cnn_flags_and_repair.slurm`  # flags + Ours, both regimes
4. `sbatch --array=0,2,3,4,5,6,7,8,9,10,11,12,13,14,15,22,23,24,32,34,35,36,37,38,39,40,41,42,43,46%24 slurm_files/run_cnn_train_allweeks.slurm`
5. `sbatch --mem=64G --array=21,22,23,24,25,33,34,35,36,37,38,41 slurm_files/run_cnn_dann_fwd_w16.slurm`
   `sbatch --mem=64G --array=12,13,14,15,16,17,20 slurm_files/run_cnn_dann_fwd_w01.slurm`
   (plus any other targets the scan finds without a finished best_model — arrays resume)
6. `sbatch slurm_files/run_cnn_cotta.slurm`                # fills CoTTA gaps
7. After (4): `sbatch slurm_files/run_cnn_retrain_curves.slurm`  # skip-existing gap fill
8. After (5): `sbatch slurm_files/run_cnn_dann_diagonal.slurm`
9. `python scripts/analysis/fig_maintenance_strategies_cnn.py`

## Root causes already fixed
- `/dev/shm` exhaustion (30 training FAILs): `--num_workers 0` added to run_cnn_train_allweeks.slurm.
- DANN OOM-kills at 32G (19 tasks): resubmit with `--mem=64G`.
- Non-atomic npz writes in run_week1_inference.py: patched (tmp+rename).
- The May-31 model splice came from `--override` in the old run_cnn_train.slurm on requeue;
  run_cnn_train_allweeks.slurm deliberately has no `--override`.
