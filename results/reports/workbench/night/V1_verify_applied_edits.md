# V1: verification of the approved text edits applied to paper/ (15 Nov)

Read-only check. Nothing in paper/ was changed. Scripts and build copies are in the session scratchpad (`verify_build/verify.py`,
`wdiff.py`, `build.sh`). The applier (`apply_edits.py`) was not used as a reference.

**Verdict: 34 of 34 items applied (23 VERBATIM, 11 MODIFIED-AS-APPROVED, 0 MISSING, 0 DIFFERENT). No unapproved change. Bib merge
correct. Compile: 0 errors, 0 undefined citations, 20 pages.** Four points need the author: see "Needs a decision".

## Method
- BEFORE = `archive/paper/*.2026-11-15_before_approved_edits.*`. These match `git HEAD`, except for main.tex `\input{sections/05 - why}`,
  which was already in BEFORE. AFTER = `paper/`. D-MEDIC, F and G are unchanged against HEAD.
- Whitespace was normalized on both sides.
- The expected final text was rebuilt independently from the N28 `latex` blocks plus the author's changes (review DB collection
  `decisions`, APPROVED_15Nov sections 1, 2, 4, 5).
- Pass criterion for each item: the final text occurs exactly once in AFTER, the Current text occurs 0 times in AFTER, and the Current
  text occurred once in BEFORE.
- Edits that share a sentence were checked as the combined final sentence:
  - A-2 includes the week-50 change to 53--85.
  - The week-50 plural and "about half" changes were checked as one sentence.
- Diff mapping: difflib over word tokens, BEFORE vs AFTER, per file. It found 86 changed spans. Each span had to fall inside an
  expected final text, or across two adjacent ones (one span, C-2/C-3).

## Items

| item | file | status | evidence |
|---|---|---|---|
| A-1 | main | VERBATIM | final x1, Current 0 in AFTER / 1 in BEFORE; 3 spans |
| A-2 | main | MODIFIED-AS-APPROVED (author: "and could be masquerading"; W50 53--85) | x1 / 0 / 1; 2 spans |
| A-3 | main | VERBATIM | x1 / 0 / 1; 2 spans |
| A-4 | main | VERBATIM, option (a) | x1 / 0 / 1; 2 spans |
| A-5 | main | VERBATIM | x1 / 0 / 1; 1 span |
| B-1 | intro | MODIFIED-AS-APPROVED (author: "54--88\% of the degradation, depending on the recording budget") | x1 / 0 / 1; 6 spans |
| B-2 | intro | VERBATIM | x1 / 0 / 1; 1 span |
| B-3 | intro | VERBATIM | x1 / 0 / 1; 2 spans |
| B-4 | intro | VERBATIM | x1 / 0 / 1; 7 spans |
| B-5 | intro | VERBATIM | x1 / 0 / 1; 3 spans |
| B-6 | intro | VERBATIM | x1 / 0 / 1; 4 spans (same line as B-11, both present) |
| B-7 | intro | VERBATIM, as proposed in N28 | x1 / 0 / 1; 3 spans |
| B-8 | intro | VERBATIM | x1 / 0 / 1; 1 span |
| B-9 | intro | VERBATIM | x1 / 0 / 1; 3 spans |
| B-10 | intro | VERBATIM | x1 / 0 / 1; 2 spans |
| B-11 | intro | VERBATIM | x1 / 0 / 1; 1 span |
| C-1 | background | VERBATIM | x1 / 0 / 1; 3 spans |
| C-2 | background | VERBATIM | x1 / 0 / 1; 5 spans |
| C-3 | background | VERBATIM | x1 / 0 / 1; 4 spans (+1 span straddling C-2/C-3) |
| C-4 | background | VERBATIM | x1 / 0 / 1; 3 spans |
| C-5 | background | VERBATIM | x1 / 0 / 1; 1 span |
| C-6 | background | MODIFIED-AS-APPROVED ("drifted") | x1 / 0 / 1; 1 span |
| D-1 | data | VERBATIM (`sec:feb17`) | x1 / 0 / 1; 1 span |
| D-2 | data | VERBATIM | x1 / 0 / 1; 4 spans |
| D-3 | data | VERBATIM, both replacements | x1,1 / 0,0 / 1,1; 2 spans |
| D-4 | data | VERBATIM | x1 / 0 / 1; 2 spans |
| W50 co-jump 3.18 -> 2.97 | why | MODIFIED-AS-APPROVED | x1 / 0 / 1; 1 span |
| W50 "artifacts ... do not touch" + "about half" | anatomy | MODIFIED-AS-APPROVED | x1 / 0 / 1; 3 spans |
| W50 table caption "artifacts" | anatomy | MODIFIED-AS-APPROVED | x1 / 0 / 1; 1 span |
| W50 fig_causes caption "artifacts" | why | MODIFIED-AS-APPROVED | x1 / 0 / 1; 1 span |
| W50 Sec. 4 table body = `\TabAnatomy` | anatomy | MODIFIED-AS-APPROVED | body equals tabp_paper_tables.tex token for token (153/116/53%/64%; matches NUMBERS A9c); old body gone; 4 spans |
| S5.1 header | why | MODIFIED-AS-APPROVED | x1 / 0 / 1; 3 spans |
| S5.1 "client fingerprint and server network" | why | MODIFIED-AS-APPROVED | x1 / 0 / 1; 2 spans |
| S5.1 server-size sentence + footnote | why | MODIFIED-AS-APPROVED | x1; 1 span (insertion) |

## Unapproved changes
None. All 86 changed spans map to an approved item. There are no new duplicate sentences across the six files.

## Side damage
- **Clean:**
  - Paragraph counts are identical in all six files, so no blank line was lost.
  - Braces are balanced.
  - No changed line contains an unescaped `%`.
  - The changes in counts of `\%`, `{}`, `\cite{` and `\footnote{` are exactly those the edits imply: C-1 drops one `\%`, C-3 adds one
    `\cite`, and S5.1 adds one footnote. The counts of `\&` and `~` are unchanged.
- **Residual-term grep (AFTER):**
  - No "56--85", "3.18", "at least half", singular "measurement artifact", "shifted" or "input drift" remains.
  - "simulation" remains only at main.tex l.143 (old NDSS conclusion; out of scope).
- **Cosmetic:** the applier collapsed each replaced region onto one source line, so lines run up to 1,109 characters. This does not
  change content.
- **Bib:**
  - BEFORE is preserved as an exact prefix. 40 entries were appended (39 from new_refs.bib + allix2016androzoo), with no duplicate keys
    and no keys removed.
  - rescorla2026ech is `@techreport`, type RFC, number 9849, with full author names, matching N8's corrected BibTeX.
  - Both `&amp;` (apruzzese2023sok, alan2016android) are now `\&`.
  - No other bib change. The other N8 metadata fixes (he2024dream, kolcun2021revisiting, azizi2026maintaining, DOIs, en dashes) were
    not in the approved scope and were not applied.
- **Abstract:** 209 words. IMC recommends at most 200.

## Compile
TinyTeX (`build_overleaf.py` toolchain) ran pdflatex, bibtex, pdflatex and pdflatex on copies of BEFORE and AFTER in the scratchpad.

| | BEFORE | AFTER |
|---|---|---|
| errors (`!`) | 0 | 0 |
| bibtex | exit 0 (only empty-address/month-string warnings) | exit 0 (same warnings, plus allix2016androzoo has no address) |
| pages | 19 | 20 |
| undefined citations | 0 | 0 |
| undefined references | app:cases, app:measurement, app:robustness, sec:anatomy | same, **+ tab:features** |

- **tab:features is not damage from the edits.**
  - Its label and table are in main.tex's old NDSS appendix (l.317-320, unchanged).
  - In the AFTER build, that table float is never output: it is absent from the PDF, its label is not in the aux, and the log shows
    "You have called \balance in second column".
  - The edits change the page breaks, and the float is dropped at the end of the document.
  - It goes away when that appendix is replaced. Until then, a `\clearpage` before the table would place it.
- One new overfull hbox (3.7pt) in "F - experimental_results" l.20-49 (unchanged text). It is reflow from the new citation numbers.
- `sec:feb17` (D-1) and every new `\cite` key resolve.

## Needs a decision (not failures of the apply)
1. **88% wording is inconsistent across the paper.**
   - The abstract (A-4 a) and Intro l.28 (B-7 as proposed) say "a few recorded flows ... about half ... up to 88\% when most flows
     are labeled".
   - Contribution 3 (B-1, author) says "54--88\% ..., depending on the recording budget".
   - The author's B-1 note objects to "most flows". APPROVED section 6 proposes a matching B-7. The 197-word consolidated abstract
     (ABS row, scratchpad abs.json) carries the same fix and would also bring the abstract under 200 words. Both await the author's OK
     and were correctly not applied.
2. **Approved on the review page but not applied.** E-1..E-6, F-1 and F-2 were approved at 15:58-16:04 UTC, at or after the apply
   (15:58:54 UTC). E-5 and E-6 carry notes ("write simpler", "make shorter"). Before applying:
   - E-4 [W50 removed] reads "about half or more", but the applied week-50 text reads "about half".
   - E-1 [W50 removed] changes the same caption that was just made plural.
   - F-2 rewrites the footnote that now holds 2.97x.
3. **The approved header claims "Most Lost F1".** The class now holds 48% of the step loss on TLS without week 50 (NUMBERS A9c).
   N28's dropped-findings list flagged "Most" as unsupported.
4. **Abstract length.** 209 words, more than 200 (see item 1).
