# archive/

Everything that does not serve the current paper (IMC '27, "Apps Don't Drift, They Jump"), moved here on 2026-11-02.
Nothing was deleted. Each item sits at `archive/<its original path>` (e.g. `scripts/analysis/x.py` ->
`archive/scripts/analysis/x.py`), so old docs and commands still make sense if you prepend `archive/`.

- Tracked files were moved with `git mv`: their history follows them (`git log --follow archive/<path>`).
- Untracked content (inference outputs, checkpoints, logs, figure caches) was moved with `mv` and is ignored by git
  (`/archive/**` in .gitignore).
- `MOVES.tsv` lists every move: source, destination, method (git-mv | mv), time.
- To restore an item: `git mv archive/<path> <path>` (tracked) or `mv archive/<path> <path>` (untracked).

Pre-existing content (archived before 2026-11-02): `cotta/`, `tent/` (vendored upstream code, not run), `status_notes/`
(superseded status/handoff notes), and one-off scripts at this folder's top level: `plot_feature_drift*.py`,
`plot_tsne_temporal.py`, `plot_week1_temporal.py` (superseded by viz scripts now in `archive/scripts/viz/`),
`plot_paper_figures.py`, `plot_bbse_per_class.py`, `plot_error_histograms.py`, `plot_macro_f1.py`, `plot_cm_diffs.py`,
`plot_label_shift.py`, `fix_npz_embeddings.py`, `test_sld_em*.py`, `test_inference_sanity.py`. Not maintained; paths and
imports may be stale.
