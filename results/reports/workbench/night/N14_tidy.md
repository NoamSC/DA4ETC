# N14 tidy (2026-11-15)

Nothing deleted. 23 moves, each one line in archive/MOVES.tsv (old, new, 2026-11-15, method + reason). Nothing committed.
The only staged change is `git mv normalization_stats.npz`. docs/REPO_MAP.md: one line added at the top ("Tidied 2026-11-15, see archive/MOVES.tsv").
No moved item had a row in REPO_MAP.

## Moved (count per area)
| area | n | what -> where | why |
|---|---|---|---|
| repo root, tracked | 1 | normalization_stats.npz -> archive/normalization_stats.npz (git mv) | same md5 as /home/anatbr/dataset/CESNET-TLS-Year22_v2/normalization_stats.npz. Every loader resolves `dataset_root/` or `week_dir.parent/` + CESNET_NORM_STATS, so nothing reads the repo-root copy |
| repo root `__pycache__/` | 15 | stale .pyc -> archive/__pycache__/ (plot_paper_figures collided: saved as `.root_2026-11-15.pyc`) | bytecode for modules no longer at the root. config.cpython-38.pyc kept because config.py is live |
| repo root junk | 2 | .ipynb_checkpoints/ -> archive/.ipynb_checkpoints/; source/ (empty, Jan 2026) -> archive/source/ | checkpoints of notebooks that are not in the repo; empty dir with no references |
| figs/ | 1 | figs/.ipynb_checkpoints/ (empty) -> archive/figs/.ipynb_checkpoints/ | junk |
| results/reports/ | 3 | paper_digest/, quic25/, quic25.zip -> archive/results/reports/ | 10 Nov digest and QUIC report, replaced by the Overleaf paper and the workbench. The only references are dated lines in STATUS.md history |

## Left in place, and why
- results/reports/overleaf/ has the older zips NOAM_IMC_14Nov.zip and NOAM_IMC_acmart_14Nov.zip (11.6 MB). The prompt says not to touch overleaf/, so the author decides.
- results/reports/skeleton_acmart/: workbench/drafts/BRIEF.md line 17 cites it as the claims plan. results/reports/submission_kit/: still live (CHECKLIST, appendices draft).
- results/smoke_tf/ and exps/smoke_tf*: Transformer-backbone smoke test (14 Nov). It waits on the author's phase-2 decision.
- figs_repro/ (including its .pdf twins): it holds the panel caches and is the output dir for live scripts/viz. Several viz scripts write the .pdf twins.
- figs/{critics,finding,isolation*,lab_labels,repair,tsne_hero,wf_temporal} and the 3 top-level PNGs: each is referenced by paper/, NUMBERS.md, scripts/analysis or scripts/viz.
- logs/: 107 files from 1-15 Nov, all from the IMC '27 work, and claude_watchdog_imc27.log is written live. None predates the IMC work.
- Empty dirs with an archive counterpart that already exists (moving them is impossible, removing them counts as deletion): notebooks/ (contents are in archive/notebooks/) and training/domain_adaptation_methods/ (contents are in archive/training/). Both can be removed with rmdir if the author agrees.
- Per-package __pycache__/ (scripts/*, models, training, data_utils, tests, workbench): live and regenerated on import, gitignored. Running jobs import from them.
- Empty exps/cesnet_cnn/*/{weights,plots} and exps/cesnet_multimodal_each_week_train_v01/week_6/*: under exps/, which holds model dirs that scripts load. .claude/worktrees/ (empty, Claude state). .vscode/ (the author's IDE config, gitignored). data/ (protected).
- I found no editor/OS junk (.DS_Store, *~, *.swp, .nfs*, core, *.orig/*.bak) outside archive/.

## Possibly broken references
- docs/STATUS.md lines 77 and 358-359 (dated history) point to results/reports/paper_digest/DIGEST.pdf and results/reports/quic25/. Both now live under archive/ at the same paths. They are history entries and the item is DONE, so nothing is broken. STATUS.md is not mine to edit.
- Checked: every scripts/*.py path in slurm_files/, scripts/anatomy/slurm/, .claude/skills and docs/*.md exists. Every path in REPO_MAP and NUMBERS exists, apart from placeholders (WEEK-2022-NN, `.../`). The hard-coded paths in scripts/anatomy, scripts/analysis and the workbench builders resolve, and figs/fig_jumps.png in build_workbench.py is relative to paper/. No dangling references.
