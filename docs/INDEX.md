# docs/ — active working documents

Current, paper-relevant status/results/notes. Superseded material (pre-MEDIC
framing, Allot-only, completed one-off handoffs) lives in `archive/status_notes/`.
`README.md` and `CLAUDE.md` remain in the repo root.

## status/ — project & benchmark state
- **UDA_BENCHMARK_STATUS.md** — UDA/TTA benchmark protocol, forward-only tables, and audit history. Referenced by several scripts. The live benchmark dashboard.

## results/ — experiment writeups
- **AUROC_EXPERIMENT_RESULTS.md** — Sec. V-C AUROC/FAR detection result (BBSE-corrected residual vs naive/feature estimators).
- **PRECISION_ISOLATION_ABLATION.md** — Sec. VI per-application isolation ablation (bleed at matched recall) on CESNET.
- **QUIC_W44_RESULTS.md** — CESNET-QUIC22 secondary-dataset results (drift + AdaBN/TENT/CoTTA); paper's shorter-horizon corroboration.
- **WF_TEMPORALDRIFT_SUMMARY.md** — Tor website-fingerprinting (Proteus) third-dataset port; reproduces the CESNET/MEDIC story (Ours +0.14 by day 270).
- **DOCKER_DRIFT_FINDINGS.md** — docker-registry teleportation root cause (packet re-framing + JA3 flip); feeds the paper case study.
- **DOCKER_DRIFT_FOLLOWUP.md** — quick-reference companion to DOCKER_DRIFT_FINDINGS (where things are + follow-ups).

## paper/ — material feeding main.tex
- **UDA_METHODS.md** — clean methods+hyperparameter reference for every UDA/TTA baseline; source for the negative-transfer tables.
- **PAPER_CRITIC_ROUND.md** — multi-critic review round on main.tex with fixes and deferred recipes.

## audits/ — integrity logs
- **BUG_AUDIT_REPORT.md** — multi-critic reliability audit of main.tex.
- **AUDIT_FIXES_LOG.md** — running log of paper-integrity fixes applied against BUG_AUDIT_REPORT.

> Note: experiment-generated reports (critic writeups, per-run analyses) stay next
> to their outputs under `results/critics/`, `results/allot_maintenance/`, etc. —
> they are not collected here.
