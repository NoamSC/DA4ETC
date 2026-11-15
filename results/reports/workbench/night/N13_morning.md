# N13: morning deliverable: night findings on the review page, and a full-draft compile (night run, 15 Nov)

Nothing in paper/, docs/ or drafts/ was edited. The review page was rebuilt but not published.

## 1. Review page (results/reports/workbench/build_workbench.py -> index.html)
- New collapsible section **"Night findings (15 Nov)"** (`id="night"`, open by default), the first section on the page, before "0. Abstract". It has three panels (`.slot`, so the page's Minimize/Expand controls work on them):
  - **NB, Morning brief**: the lines of docs/STATUS.md from the line starting `MORNING BRIEF` to the line starting `NIGHT RUN 15 Nov`, rendered as a list. It is read at build time, so a rebuild picks up whatever the orchestrator appends.
  - **N28, Proposed edits to the approved text**: the full content of night/N28_approved_text_edits.md. It has one foldable group per `## ` section, with a severity count in each group's summary. Each `### ` edit is a block with a severity badge (must fix = red, should fix = amber, optional = blue, plus a matching left border) and the location. Below that, **Current** and **Proposed** sit side by side (all labeled variants, e.g. [W50 kept] / [W50 removed]; insertions show "Insertion: no current text"), then the reason. The parse finds 50 edits: 10 must fix, 29 should fix, 11 optional, which matches the header of N28. Sections G and H and the dropped findings render as plain Markdown.
  - **NI, Night reports**: all `night/N*.md` (30 at build time, including this one), in numeric order. Each row shows the id, the title line and the first bullet (the first paragraph if the report has no bullet, cut at 320 characters), and expands to the full report.
- Code added: `md_inline` / `md2html` (a dependency-free Markdown subset: headings, nested `-`/`1.` lists with indented continuation lines, pipe tables, fenced and inline code, bold, `---`), plus `morning_brief`, `edit_html`, `n28_html`, `night_index` and `night_html`. `main()` changed by one line: `body.insert(0, night_html())`. The CSS uses only the page's existing tokens (`--rew/--rev/--new/--muted/--rule/--bg/--mono`), so light and dark mode follow the existing `:root` rules. On narrow screens (under 700 px) current and proposed stack into one column, and tables scroll inside their own box.
- Checks: rebuild OK. A tag-balance parse finds 0 new errors. The one mismatch (an implicit `</li>` inside a tex2html `enumerate`) was there before this change. Scripts: only the existing jszip CDN script and the inline script. The night section is about 455 KB of the 700 KB page (N28 appears twice: once as edit blocks, once in the index). No visual browser check: the snap Firefox cannot start on this host (home directory quota).

## 2. Full-draft compile (scratch)
Build: `/tmp/claude-997578/-home-anatbr-students-noamshakedc-da4etc/68369564-1c32-55eb-8827-ca9b30ece4e2/scratchpad/build_fulldraft.py` -> PDF `/tmp/claude-997578/-home-anatbr-students-noamshakedc-da4etc/68369564-1c32-55eb-8827-ca9b30ece4e2/scratchpad/fulldraft_night/main.pdf`
- Assembly:
  - Copied paper/, which keeps the abstract and Secs. 1-5 as approved.
  - Replaced `\input` D/F/G with drafts 06, 07, 08 and 09. The NDSS Conclusion and the old "Use of AI Disclosure" in main.tex were replaced by draft 10; draft 12's "Generative AI" takes the place of the disclosure.
  - After `\appendix`: drafts 11 and 12, which replace the NDSS appendices A-D.
  - Converting the drafts: `% PARA` lines stripped, the `\appendix` in 11 dropped, and `\TabMedic` expanded inline from tabp_paper_tables.tex.
  - Figures: 8 copied from figs/anatomy/paper (fig_maintenance, fig_medic, fig_repair, fig_detector, fig_week10, fig_june22, fig_adaptation, fig_prior).
  - new_refs.bib appended to refs_downloaded.bib.
  - TinyTeX: pdflatex, bibtex, pdflatex, pdflatex.
- **Pages: 23 in total. The body ends on page 14**: the References heading sits at y=642/792 in the left column of p.14, and the Conclusion fills about 85% of that column. The body is about **0.4 page over the 13-page limit**. Section start pages:

| section | page |
|---|---|
| 1 Introduction | 1 |
| 2 Background | 2 |
| 3 Data and Method | 2 |
| 4 Anatomy | 3 |
| 5 Why | 5 |
| 6 Adaptation | 7 |
| 7 MEDIC | 9 |
| 8 Limitations | 12 |
| 9 Related Work | 13 |
| 10 Conclusion | 14 |

  - References: pp. 14-17. Appendices A-F: pp. 18-22. Ethics: p. 22. Open Science and Generative AI: p. 23.
- **Undefined references: 0. Undefined citations: 0.** The labels app:measurement, app:robustness and app:cases now resolve. **LaTeX errors: 0** after the three scratch-only fixes below. There are 4 overfull hboxes of 3-10 pt (two of them in 08_limitations l.12-17 and 09_related l.21-27).
- Errors in the sources (fixed only in the scratch copy; the orchestrator or the author should fix them for real):
  - drafts/new_refs.bib: `&amp;` in apruzzese2023sok and alan2016android (an HTML entity, which is a LaTeX error). U+2032 `′` in `series`/`collection` of juarez2014critical and alan2016android ("Unicode character not set up").
  - drafts/07_medic.tex l.147: `\missing{... redraw fig_repair}` has a bare `_` ("Missing $ inserted"). In the scratch build, `\missing` and `\needcite` print their argument detokenized.
- **Markers left: 7 `\missing`, 1 `\needcite`.**
  - 07_medic.tex: QUIC from scratch with every pool flow (one seed); QUIC from scratch at 5/25/100 flows.
  - 12_mandatory_appendices.tex: author's decision on weight release; IRB status; artifact URL; license; total GPU/CPU hours.
  - 06_adaptation.tex: `\needcite{LAME ...; SAR ...; SHOT ...}`.
- `\missing`, `\needcite` and `\pend` are not defined in paper/main.tex. The scratch build defines them with `\providecommand`. When the drafts are merged into Overleaf, these definitions, or the resolved text, are needed.
