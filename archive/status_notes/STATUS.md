# STATUS — Allot maintenance figure (ours vs retrain vs deployed)

Last updated: 2026-07-04 (monitoring session)
Task: #38 finish Allot ours-vs-baseline maintenance figure.
Target figure: `figs/repair/fig_maintenance_strategies_allot.{png,pdf}` via
`scripts/analysis/fig_maintenance_strategies_allot.py`.
Deliverable on completion: the figure + `REPORT.md`.

## Live job set (as of this update)

| Job | Name | State | Role |
|-----|------|-------|------|
| 639097_0/_1 | allot_ours_rep | RUNNING (~14h wall) | **v4 "ours" pass B** (paid-bank LR head) for early_eq / quarter_eq. Progressing (~win 8/50). One of the two inputs to the figure. |
| 639108_0..3 | allot_rt_eval | RUNNING (20h wall, dep-free) | **Immediate retrain eval** (copy of run_allot_retrain_eval.slurm, `--exclude=n-301`). Sparse pairs + mid-timeline eval over the ~20 already-DONE retrain models. Skip-safe for missing 45/49. The unblocker — produces essentially the full sparse retrain curve now. |
| 638832_[...] | allot_rt_eval | PENDING (Dependency) | Pre-existing dependent eval. Now **redundant but harmless** (skip-existing); leaving it. |
| 638030_45 | allot_rt_train | RUNNING ~9h/10h | **DOOMED** — window-45 retrain, ~43% at 9h, 10h wall, `train_allot_window.py` does NOT resume mid-training. Will hit wall before DONE. Do not wait on it. |
| 638030_49 | allot_rt_train | RUNNING ~9h/10h | **DOOMED** — window-49 retrain, same situation as 45. |
| 638076_10 | allot_rt_train | RUNNING ~9h/10h | window-10 fill; same 10h-wall / no-resume limitation. Not part of the sparse eval pairs. |

## Plan

**Build the figure on 639097 (v4 ours) + 639108 (immediate eval).**
- Accept the **2 missing late retrain points** and disclose in REPORT.md:
  - early_eq: `45:46`, `49:50`
  - quarter_eq: `45:46`, `49:50`
  These are the only pairs whose train-side retrain model (windows 45, 49) never reached DONE. The sparse curve tolerates missing points by design.
- **Do NOT resubmit windows 45/49 training** — they cannot finish inside the 10h wall (no mid-training resume), so re-running just repeats the timeout.

### Retrain model DONE state (train-side windows)
Present: 01 02 03 04 05 06 07 08 09 11 12 13 17 25 26 29 32 33 37 41.
Missing: **45, 49** (→ the two dropped late pairs). Mid-timeline windows 26 & 32 are present.

## Framing / decisions for REPORT.md
- **v4-vs-v5 operating-point decision** — record which detector/head operating point (v4 vs v5) is used for the headline curve and why.
- **"Does no harm, modest recovery"** — closed-world honest framing (per-window deltas so far are small positive with occasional tiny negatives, e.g. win7 d-0.0018).
- Disclose the 2 missing late retrain points explicitly.

## Not my scope this cycle
- Orchestrator runs the **critic review** (task #39) and finalizes the **paper skeleton** separately once the figure lands.
