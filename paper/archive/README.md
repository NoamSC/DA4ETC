# Archive: previous paper generations

Superseded by the from-scratch rewrite started 2026-07-11 (`paper/main.tex`).
Kept for reference; nothing here is meant to be rebuilt.

- `main_v12_skeleton.tex/.pdf` — the v12 structure skeleton ("The Illusion of
  Continuous Drift", IEEEtran conference, plan-blocks per section) and its last
  build. Was `paper/main.tex` until 2026-07-11.
- `skeleton_v2.tex/.pdf` — an earlier, shorter skeleton variant.
- `iterations/` — iter0–iter7 PDFs from the critic-loop revision passes over
  the v12 skeleton (see `CRITIC_LOG.md`).
- `CRITIC_LOG.md` — per-iteration critic findings + dispositions for the v12 loop.
- `PAPER_REVISION_TODO.md` — advisor-comment TODO list for the v12 skeleton
  (overnight run 2026-06-21; mostly done).
- `paper_figs/` — frozen figure snapshot bundled for the v12 skeleton /
  Overleaf export (live figures are generated into the repo-root `figs/`).
- `paper_overleaf_bundle.zip` — self-contained Overleaf export of the v12
  skeleton (2026-06-20).

Note: the archived `.tex` files' `\graphicspath` assumes their old location
(`paper/`), so recompiling them from here needs path tweaks — use the
committed PDFs instead.
