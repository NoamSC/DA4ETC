# paper/

- `main.tex` / `main.pdf` — **the paper** (from-scratch rewrite, 2026-07-11).
  Lean IEEEtran conference skeleton: sections are empty for manual writing;
  each carries a `% NOTES` block with the facts/numbers/equation from
  `summary_for_prof`, and the three key figures are placed live.
- `summary_for_prof.tex/.pdf` — the 2-page advisor summary the rewrite is
  based on. Keep in sync if headline numbers change.
- `labeling_cost_table.tex` — standalone "big table" (two-regime labeling
  cost, final numbers) ready to `\input` into main.tex.
- `sota_benchmark_section.md` — results-state ground truth for the UDA/TTA
  benchmark numbers (referenced from CLAUDE.md).
- `litrature/` — related-work PDFs (named by citation key) +
  `SUMMARIES.md` (34 per-paper notes with `\bibitem` keys).
- `IEEEtran.cls`, `build_pdf.sh` — build with `sh paper/build_pdf.sh [name]`
  (default `main`; aux files go to `build/`, PDF lands next to the source).
- `build/` — pdflatex aux output (gitignored, regenerable).
- `archive/` — superseded generations (v12 skeleton, skeleton_v2, critic-loop
  iterations, frozen figure bundle). See `archive/README.md`.
