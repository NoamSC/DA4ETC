# CLAUDE.md

Code and analysis for the IMC '27 paper "Apps Don't Drift, They Jump: The Anatomy of Encrypted Traffic Classifier Decay"
(CESNET-TLS-Year22 + CESNET-QUICEXT-25; lab-label repair is a short case study).

## Read first: the only sources of truth (edit in place, never copy)
- `docs/STATUS.md` - status, TODO, decisions, jobs. Update `last_heartbeat` (UTC) on every turn.
- `docs/NUMBERS.md` - every paper number with its source, plus the protocol (weeks, metric, anchors, label rule).
- `docs/REPO_MAP.md` - datasets, data -> script -> output, caches, layout.
- `docs/IMC27_TASK.md` - the frozen brief: budgets, approvals, rules.
Evidence behind NUMBERS: `docs/results/`, `docs/audits/LABEL_PROTOCOL_AUDIT.md`, `docs/drift_case_studies/`.
Superseded material: `archive/<original path>` (archive/README.md).

## Rules
- Python: `/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python`; run from the repo root; login shell is tcsh.
- Anything longer than a few minutes runs via SLURM. GPU -> `killable` + `--gres=gpu:1`; CPU-only -> `cpu-killable`, no `--gres`.
  Wrappers: `scripts/anatomy/slurm/anat_{gpu,cpu}.slurm`.
- No new status/plan/numbers files: update STATUS.md / NUMBERS.md. One script -> one output file.
- Superseded files go to `archive/<original path>` with `git mv`; never delete outputs.
- Do not edit `paper/` (Overleaf sync) unless asked. Paper figures are PNG only.
