# V2: approved E/F edits applied to Secs. 4-5 (15 Nov)

Files edited: `paper/sections/04 - anatomy.tex`, `paper/sections/05 - why.tex`.
Pre-edit copies: `archive/paper/sections/{04 - anatomy,05 - why}.2026-11-15_before_EF_edits.tex`.
Not applied: F-6 and F-7 (declined), F-16 (declined), and F-17 (sentence kept as it is).

## 1. Items and final text

Matching was whitespace-insensitive and required exactly one match. The author's week-50 edit this afternoon had already changed the
N28 "Current" text of E-1 (caption), E-4, F-2 and F-15: "artifact" became "artifacts", "at least half" became "about half", and
3.18x became 2.97x. For these four items I matched the present sentence and applied the [W50 removed] proposal.

| item | final text (as now in paper/) |
|---|---|
| E-1 | Caption: "... CESNET-TLS-Year22 without the applications whose step falls on one of the two measurement artifacts (Appendix~\ref{app:measurement})." Row: `apps tracked & 153 & 50`. The numbers were already the p12 week-50-excluded values (153/116/53/9/64/24), so only the label changed. The label is also changed in `scripts/anatomy/p12_paper_tables.py`; the regenerated `tabp_paper_tables.tex` differs only in that line. |
| E-2 | "Most transitions are short, yet because the steps fall in many different weeks, the macro-F1 over all applications declines steadily (Fig.~\ref{fig:jumps})." |
| E-3 | "... most of its steps fall on the same applications as those of mm-CESNET-v2 \cite{luxemburk2023encrypted}, about half of them within a week of its steps." |
| E-4 | "... across a range of cutoffs about half or more of the degraded applications have one." This applies because it is true without week 50: across cutoffs 0.10-0.25 the share is 48-62% (A9c, recomputed here). "Most" in the untouched subset also still holds: among apps with 22 June exposure < 0.10, 29/52 = 56% step (24/47 = 51% also without the weeks 25-26 steps). |
| E-5 | New sentence + footnote after the shuffled-weeks footnote (rewrite, §2). |
| E-6 | New sentence + footnote after "The same holds on CESNET-QUICEXT-25." (rewrite, §2). |
| F-1 | "... reduces to the set of TLS extensions that the release records, and the server by its destination ASN." |
| F-2 | "...(Sec.~\ref{sec:finding}); outside that week, too few steps remain to test whether applications on the same network have their steps together.\footnote{... $2.97\times$ as often as expected by chance on CESNET-TLS-Year22.}" (2.97x = A9c, week 50 excluded) |
| F-3 | "The CESNET-QUICEXT-25 traffic itself \cite{mucke2025waiting}, measured without the model, dates the change to a single hour on Monday 17 February 2025 (Fig.~\ref{fig:feb17hourly})." |
| F-4 | New sentence (rewrite, §2). Pairs with D-1, which is already in 03 - data.tex and points to sec:feb17. |
| F-5 | Header "\subsection{Data-Collection Changes Differ from Jumps}" + the [W50 removed] paragraph, verbatim. |
| F-8 | "... compared between the first and last three weeks after training, ... to unchanged client fingerprints and server networks." |
| F-9 | "On CESNET-QUICEXT-25, nearly all of the loss in this class falls on full handshakes. Comparing ... none on resumed ones." |
| F-10 | "This is mostly not label-distribution drift: ..." |
| F-11 | "... so the size of its last, partial datagram mostly took values ..." |
| F-12 | "Its client packet sizes are unchanged, but its server packets change: the first one shrinks to a small fraction of its size (Fig.~\ref{fig:cases}, bottom)." |
| F-13 | "The loss follows this change in the server's first reply: ..." |
| F-14 | "``chrome-remotedesktop'' and ``adobe-updater'' change with the same client fingerprints and server networks, and ``xiaomi-tracking'' moves to a new server network; ``nvidiagfe-services'', in contrast, loses precision only for a few weeks, while ``outlook'''s flows are assigned to it." |
| F-15 | Caption: "same client fingerprint and server network, collateral, ...". The caption already said "artifacts". No redraw needed: the fig_causes legend (p10) already reads "same client & network". |
| F-17 | The sentence is unchanged. The author's note ("quote application names throughout") applied in Sec. 5: 11 names (§4). |

## 2. Rewrites

**E-5 ("write simpler")**
```latex
The rule also rarely finds a step in a steady decline with the application's own week-to-week noise, and steps do not revert: almost no application with a step regains half of its loss by the last week.\footnote{On each degraded application's fitted ramp plus its own residuals, the rule finds a step in 8--9\% of CESNET-TLS-Year22 and 8\% of CESNET-QUICEXT-25 applications (at most 23\% and 32\% when the residuals keep the shape of a step), against 53\% and 85\% in the data; weighting each week by its sampling noise gives 53\% and 88\%. Applications with a step that regain at least half of their loss: 3 of 62 and 0 of 28.}
```
- The prose avoids "ramp", because the next sentence is the one that defines it.

**E-6 ("make shorter")**
```latex
On CESNET-TLS-Year22, the steps also hold on the clients seen both before and after each step, so they are not a change in who uses the network.\footnote{On these clients' flows, 51\% of degraded applications have a step, against 53\% on all flows thinned to the same size, and each application loses about as much F1 as on all flows ($r=0.96$). Without the busiest 1\% of client addresses, which carry most flows: 44\% against 48\%.}
```
- The footnote drops the unthinned all-flows figure and keeps the matched control.

**F-4 ("not Japanese, another national backbone from another country"; \cite{cho2000mawi} kept)**
```latex
On another national backbone, in another country \cite{cho2000mawi}, the full handshakes of the servers we identify as Google's do not change through 21 February.
```

## 3. Reruns without week 50 (NUMBERS-block text for the orchestrator)

Neither script read `EXCL_W50`, so a plain rerun would have reproduced the old numbers. I added the p10 stepmap / p25 `A9_w50mech`
exclusion to both scripts: `if EXCL_W50: cluster |= w50_steps(gated fits)`. The cluster is now 21 = 15 (22 June) + 6 (week 50).
Old JSONs are in `archive/results/anatomy/paper/p2{1,2}_*.2026-11-15_with_w50.json` (MOVES.tsv rows added). Both runs reproduce
p25 A9_w50mech: 116 degraded, 62 step. QUIC is unchanged.

```
A1r (2026-11-15, rerun V2 without week 50: EXCL_W50 default; scripts/anatomy/p22_reversion_rampnull.py, CPU job 1210573 ->
results/anatomy/paper/p22_reversion_rampnull.json; pre-W50 copy archive/results/anatomy/paper/p22_reversion_rampnull.2026-11-15_with_w50.json):
TLS w/o both artifacts 116 degraded / 62 step (= A9c). REVERSION: no step app back within 0.05 of its pre-step F1 at series end; 3 of 62
win back >= half the step (obalky-knih, sumava-camdata, unpkg), QUIC 0 of 28. RAMP NULL (gated rule, 500 runs): best-model residuals
7.6% (block-4) / 8.9% (AR1) TLS, 7.8% / 7.6% QUIC; most conservative (block-4, all residuals) 22.5% / 31.7%; vs observed 53% / 85%;
p = 0.002 (floor) in every variant. HETEROSCEDASTIC (binomial weights): step share 53 -> 53% (62/116), lost F1 in steps 64 -> 65%; QUIC
85 -> 88%, 85 -> 87%. Paper footnote (Sec. 4, E-5): 8--9% / 8%, at most 23% / 32%, 53% / 85%, weighted 53% / 88%, 3 of 62 / 0 of 28.
A1p (2026-11-15, rerun V2 without week 50; scripts/anatomy/p21_client_panel.py, CPU job 1210574 -> results/anatomy/paper/p21_client_panel.json;
pre-W50 copy archive/results/anatomy/paper/p21_client_panel.2026-11-15_with_w50.json; variant panel_any, set wo_jun22 = w/o both artifacts):
116 degraded, 62 step on all flows; step share on panel flows 57/111 = 51% vs 52% all flows (same apps) vs 53% all flows thinned to panel
size (10 seeds); shuffled control 9% (p 0.003); lost F1 in steps 63% panel vs 63% all vs 64% thinned; 50 of 52 apps stepping on both do
so within one week; per-app drop panel vs all r 0.96 (n 116), median 0.132 vs 0.131. Without the top 1% source codes (73% of flows):
44% vs 47% all (same apps) vs 48% thinned. Paper footnote (Sec. 4, E-6): 51% vs 53%, r 0.96, 44% vs 48%.
```

## 4. Application-name quoting (coordinator's F-17 instruction)

The class names come from `load_label_mapping(Path(.../CESNET-TLS-Year22_v2))` (180 names) and `results/anatomy/quic/classes50.json`
(50 names). Matching was case-sensitive on whole tokens, with hyphenated names as one token. The scan skipped comments, math,
\label/\ref/\cite/\includegraphics/\input arguments, file names, already-quoted names and `% PARA` lines. No ambiguous general-sense
hits were found ("Google", "Cloudflare" and "TLS" are capitalized and do not match).

- **Applied in `05 - why.tex` (11):** docker-registry 3, firefox-settings 2, google-ads 1, chrome-remotedesktop 1, adobe-updater 1,
  xiaomi-tracking 1, nvidiagfe-services 1, outlook 1. Possessives are written as ``name'''s.
- **Not applied: the bulk rewrite was denied by the permission classifier.** These files are outside the two files I was cleared to
  edit. The orchestrator or the author must apply them. Archive copies are already made:
  `archive/paper/sections/D - MEDIC.2026-11-15_before_quoting.tex` and
  `archive/results/reports/workbench/drafts/11_appendix.night_V2.tex`.
  - `paper/sections/D - MEDIC.tex` (7): firefox-settings 4 (l.198, 200 x2, 204), snapchat 3 (l.198, 201, 204).
  - `results/reports/workbench/drafts/11_appendix.tex` (21):
    - l.118 footnote: sumava-camdata, obalky-knih, unpkg, docker-registry.
    - case table l.154-159: chrome-remotedesktop, adobe-updater, xiaomi-tracking, nvidiagfe-services, eset-edtd, opera-weather.
    - run-in headers (`\textbf{name.}`): chrome-remotedesktop l.165, adobe-updater l.172, xiaomi-tracking l.181, nvidiagfe-services
      l.189.
    - prose: google-www l.169, microsoft-weather l.178, xiaomi-accounts l.186, outlook l.191, eset-edtd l.195, microsoft-diagnostic
      l.197, opera-weather l.200.
  - Skipped: main.tex l.37 `github.com/...` (a comment URL).
  - No hits in the main.tex prose, sections B/C/03/04/F/G, or drafts 06-10 and 12.
  - The scanner is `/tmp/claude-997578/-home-anatbr-students-noamshakedc-da4etc/68369564-1c32-55eb-8827-ca9b30ece4e2/scratchpad/ef/quote.py`
    (`scan|apply - <files>`).

## 5. Compile and verification

**Compile.** A copy of paper/ was built in
`/tmp/claude-997578/-home-anatbr-students-noamshakedc-da4etc/68369564-1c32-55eb-8827-ca9b30ece4e2/scratchpad/ef_build/` with the build_overleaf TinyTeX
(pdflatex, bibtex, pdflatex x2).
- 0 errors and 0 undefined citations. 19 pages; the baseline was 20.
- Undefined refs: app:measurement (6), app:cases, app:robustness and sec:anatomy (F - experimental_results l.135). All of these are
  also undefined in the baseline built from the pre-edit copies.
- New, but pre-existing in kind: `fig:fingerprint` (3) is undefined, while `tab:features` now resolves.
  - The last appendix float in main.tex is never shipped out: the baseline loses Table tab:features, and the edited layout loses Fig.
    fig:fingerprint instead.
  - Fix in main.tex: add `\clearpage` before `\end{document}`. I did not apply it (main.tex is out of scope).

**Verification.** `.../scratchpad/ef/verify.py`
- Every applied item's final text occurs exactly once.
- Each item's matched Current text is gone, and so is N28's original Current block (n/a for inserts).
- A word-level diff of the before/after copies of 04 and 05 gives 55 changed spans. Every span maps to E-1a/b, E-2..E-6, F-1..F-5,
  F-8..F-15 or F-17 quoting. **0 unapproved changes.**
- Side effect: replaced passages are now single long source lines (the line wrapping was joined). The text is unaffected.

**Review page.** `build_workbench.py` ran without error and wrote `results/reports/workbench/index.html`. It was not published. No
slot anchor broke: its slots anchor only in sections B and C.

## 6. Open items for the author (not changed)

1. **88% wording is inconsistent.**
   - Abstract (main.tex l.96): "labeling most flows closes up to 88\%".
   - Intro l.24 (task said l.28): "up to 88\% when most flows are labeled".
   - Contribution 3 (l.32): "closes 54--88\% of the degradation, depending on the recording budget".
   - Pick one framing ("up to 88%" vs "54--88%") and one object ("gap to weekly retraining" vs "degradation").
2. **Sec. 5.1 header** "Most Lost F1 Keeps the Same Client Fingerprints and Server Networks" overclaims: the class holds 48%
   (CESNET-TLS-Year22 w/o artifacts) and 49% (CESNET-QUICEXT-25). True alternatives:
   - "The Largest Share of Lost F1 Keeps the Same Client Fingerprints and Server Networks" (48% vs 23% collateral, 19% moves);
   - "About Half of the Lost F1 Keeps the Same Client Fingerprints and Server Networks".
3. **Sec. 3 still says "a Japanese backbone, MAWI"** (03 - data.tex l.11), while F-4 now says "another national backbone, in another
   country". Apply the same change there if the author wants "Japanese" gone everywhere.
4. **The fig_causes caption** still reads "without the steps caused by the measurement artifacts". The Table tab:anatomy caption now
   reads "without the applications whose step falls on one of the two measurement artifacts". Align them if wanted.
5. **TabCauses (p12)** still labels the class "same clients and servers". It is not used in paper/ (Fig. causes is), so it was left
   alone.
6. **Quoting not applied** in D - MEDIC.tex and drafts/11_appendix.tex (§4). The appendix run-in headers would become
   `\textbf{``name''.}`.
7. **docs/** were not touched (night rule). The orchestrator should merge the §3 A1r/A1p rows and note the p21/p22 code change (W50
   exclusion) in REPO_MAP/STATUS.
