# N1: fact-check of the abstract and Sections 1-5 (night run, 15 Nov 2026)

Scope: paper/main.tex (abstract), paper/sections/{B - introduction, C - background, 03 - data, 04 - anatomy, 05 - why}.tex, read-only.
Checked against docs/NUMBERS.md (QS2, A1, A2, A2r, A3, A3c, A7b/c, A8, A9, R1) and the result files named there
(p1_side_by_side, p2_taxonomy, p6_cojump, p4_fig_jumps, a5_collateral_decomp, p20_case_splits, case studies), and the cited works.
Every QUIC number in the text matches QS2 (source_final). No stale QS, A5c or first-run QUIC number appears in the prose. The only
first-run leftover is the app choice in Fig. jumps (item 1). TLS numbers match the corrected A9 / "w/o 22 Jun" columns.

## wrong
- **Fig. jumps, QUIC panel** (B - introduction, caption "Each application loses F1 in a single step in its own week"). openx is plotted, but on
  source_final openx is not degraded. p4_fig_jumps.json: openx drop 0.089, fitted step 0.87 -> 0.83 at 2025-W09, and A7b marks it REJECT.
  It was picked on the first-run model (A4: openx 2025-W07, drop 0.34). Also, google-calendar shares its week with 17 other apps.
  Fix: in scripts/anatomy/p4_fig_jumps.py, set QUIC_APPS `openx` -> `uber` (gated step 2025-W14, drop 0.55, p2_taxonomy QUIC_per_app)
  and rerun p4. Caption: "Each application loses F1 in a single step."
- **C - background**: "Two state-of-the-art models lost 33--41\% accuracy over two years of ISP traffic \cite{malekghaini2022data}".
  In the paper (Sec. IV, Table III), 33% and 40.75% are the average decays of two *parts* (flow time-series, TLS header) of *one* model,
  UW Tripartite. The full model decays 35.7-41.1% over 07-2019 -> 06-2021. Fix: "A state-of-the-art model lost 36--41\% of its
  accuracy over two years of ISP traffic \cite{malekghaini2022data}".
- **C - background**: "driven by specific events such as a certificate change and holiday boundaries \cite{hynek2024cesnet}". In the
  Year22 paper, the certificate change belongs to CESNET-QUIC22. The Year22 events it lists are a new peering link (week 6), holidays
  (weeks 27, 33, 44, 49) and the exporter update (week 10). Fix: "driven by specific events such as a new peering link, holidays, and an
  update of the flow exporter \cite{hynek2024cesnet}".
- **C - background**: "a third finds the drift concentrates in a minority of applications, with about a third of applications never
  drifting \cite{cesnetdrift2025}". The paper (SUMMARIES.md) finds 83 of 159 classes drifted at least once, which is a majority, and
  54 never drifted. Fix: "a third finds that about half of the applications drift at least once and about a third never drift
  \cite{cesnetdrift2025}".
- **05 - why, Sec. 5.3**: "and across the year, applications on the same network have their steps in the same week more often than chance".
  p6_cojump.json gives QUIC 1.59x (p 0.0004) with 2025-W08, but only 1.50x (p 0.53) without it. The excess is the one Google week.
  Fix: "On CESNET-QUICEXT-25, the week that holds most steps holds only Google services (Sec.~\ref{sec:finding}); outside that week, too
  few steps remain to test whether applications on the same network have their steps together." The footnote should then give only
  the TLS ratio.
- **05 - why, intro**: "which on CESNET-QUICEXT-25 reduces to the set of TLS extensions since the release has no client addresses".
  The cause is wrong. The release records only the TLS extension types and lengths (QUIC_TLS_EXT_TYPE/LEN, Zenodo record 17249078).
  The missing client addresses rule out a same-client test, but they do not explain the fingerprint. Fix: "which on CESNET-QUICEXT-25
  reduces to the set of TLS extensions, the only handshake fields the release records".
- **05 - why, Sec. 5.4**: "dates the change to a single hour on Monday 17 February 2025 \cite{mucke2025waiting}". This cites the dataset
  paper for our own finding, and the footnote says "We found no public record of this change". Fix: drop the citation here (the dataset
  is cited in Sec. 3).

## overclaim
- **Abstract**: "we analyze a full year of TLS and QUIC backbone traffic". The QUIC analysis covers 2024-W41..2025-W22: the source plus
  30 forward weeks, about 8 months (NUMBERS Part A). Fix: "we analyze a year of TLS traffic and eight months of QUIC traffic from two
  public national-backbone datasets".
- **Abstract**: "that accumulate over time, masquerading as continuous global drift". On QUIC, the all-app macro-F1 itself steps,
  0.839 -> 0.701 in 2025-W08 (QS2 A1; A1 caveat "smooth holds for TLS only"). Fix: "that fall in different weeks and, on TLS, add up to
  what looks like a gradual global drift".
- **B - introduction**: "each application's features hold steady for months and then drift abruptly: its packet sizes and timings change,
  and it moves to a new region of the model's feature space and stays there". We measure F1, not features, and 44% of degraded TLS apps
  are ramps (A1, 56%). Packet changes are shown only in case studies. Fix: "most degraded applications hold their F1 for months and then
  lose it in a single week without recovering; in every case we examine, the application's packets changed."
- **B - introduction**: "Most degraded applications that do not share a provider make this jump at least once, each in its own week". No
  analysis conditions on provider. "Each in its own week" also contradicts Sec. 5.3 (TLS same-network 3.18x) and QUIC W08 (18 of 28).
  Fix: "Most degraded applications make this jump, in different weeks unless they share servers, while at any given week most
  applications hold still".
- **B - introduction**: "they do not repair the applications that jumped and lower the accuracy of those that did not". On TLS, DANN
  gains +0.053 [+0.026, +0.083] on jumped apps (A5). On QUIC, UniAlign (-0.000 [-0.005, +0.006]) and self-training (-0.002, CI spans
  0) do not lower never-changed apps (QS2). Fix: "they recover little on the applications that jumped, and most of them lower the F1 of
  those that did not."
- **B - introduction**, contributions: "The first per-application anatomy of ETC model decay" and "MEDIC, the first method that keeps an
  ETC model accurate without SNI labels". cesnetdrift2025 and jancicka2024noms (Sec. 2) analyze drift per application on the same data.
  Both lab-recorded datasets and MEDIC rely on lab labels, so MEDIC is not the first non-SNI labeling. Fix: "A per-application anatomy of
  ETC model decay." and "MEDIC, a method that keeps an ETC model accurate without SNI labels." "The first year-long comparison"
  (item 2) has no evidence in the repo: drop "first" or add \needcite.
- **C - background**: "our experiments show that an operator can still keep a model accurate by generating labels". The lab sessions are
  emulated from the dataset (R1). Fix: "our simulations show that ...".
- **04 - anatomy, Sec. 4.2**: "Each transition is short, yet because each application's step falls in its own week". The median 10-90%
  width is 1.7 weeks on TLS (p1 TLS_wo_cluster median_width_step 1.70), and same-network apps share weeks (Sec. 5.3). Fix: "Most
  transitions take less than two weeks, yet because the steps fall in many different weeks, ...".
- **04 - anatomy, Sec. 4.3**: "most of its steps fall on the same applications, in the same weeks, as those of mm-CESNET-v2". p9 overlap:
  62 of FS-Net's 88 step apps are shared, 46 within +-1 week (52%) and 38 in the same week (43%). Fix: "most of its steps fall on the same
  applications, about half within a week of those of mm-CESNET-v2".
- **05 - why, Sec. 5.1**: "The largest share of the loss, on both datasets, falls on flows whose clients and servers did not change". On
  QUIC, 14 of the 15 same-client apps are 2025-W08 Google apps. Without W08 the class carries 9%, and client updates (+mixed) carry 40%
  (p2_taxonomy QUIC_wo_W08). Fix: add "; on CESNET-QUICEXT-25 this share comes almost entirely from the Google step of
  Sec.~\ref{sec:feb17}."
- **05 - why, Sec. 5.1**: "the loss in this class is confined to full handshakes", and two sentences later "nearly all". QS2 A2 gives 98%.
  Fix: "On CESNET-QUICEXT-25, nearly all of the loss in this class falls on full handshakes." Then delete the repeated clause
  ", and full handshakes carry nearly all of the class's recall loss".
- **05 - why, Sec. 5.2**: "This is not label-distribution drift: ... changes in volume explain only a small part of this loss".
  a5_collateral_decomp.md: volume share 13-14% against the training week, but 30% against the three weeks before the step. The file
  dates from 23 Oct, uses all 31 TLS collateral apps (before the A9 correction) and is not in NUMBERS beyond A2's note. Fix: "This is
  mostly not label-distribution drift: ...", and add a NUMBERS line for the 0.13-0.30 range.
- **05 - why, Sec. 5.4**: "took values that the model had seen in training only for other Google applications, or not at all". A3c:
  34.5% of POST flows still have a last-datagram size seen for their own app. Fix: "mostly took values that the model had seen in
  training only for other Google applications, or not at all".
- **05 - why, Sec. 5.5**: "This change in the server's first reply accounts for the loss". The split is correlational: 36 large-reply flows
  (F1 0.97) vs 499 small (0.02) in W27 (A7c), and old-reply flows are earlier in the week. Fix: "The loss follows this change in the
  server's first reply: ...".
- **05 - why, Sec. 5.5**: "Its client packets are unchanged". The case study shows client packet counts 13 -> 16, and position 5 switches
  from client to server. Fix: "Its client packet sizes are unchanged".
- **05 - why, Sec. 5.6**: "Changes in how the data is collected affect every application they touch in the same week, unlike the jumps
  above". The QUIC jump also hits 18 apps in one week, and "every application they touch" is circular. See the next item for the rewrite.

## unsupported / internal consistency
- **03 - data**: "A third, unlabeled trace ... MAWI ... serves only to check whether one CESNET-QUICEXT-25 event also reached another
  network (Sec.~\ref{sec:why})". Sec. 5 never mentions MAWI. Fix: add to Sec. 5.4, after "do not change.": "The same change did not
  reach the Google servers seen from a Japanese backbone link \cite{cho2000mawi} through 21 February." (A3, m1_mawi_flight). Or delete
  the Sec. 3 sentence and the MAWI table row.
- **05 - why, Sec. 5.6 vs Table anatomy / Fig. causes / Sec. 4.3**: Sec. 5.6 describes only the exporter update before the training week,
  which is excluded. The table, figure and Sec. 4.3 remove steps caused by "the measurement artifact", the 22 June event inside the test
  period, which the main text never introduces. Fix (whole paragraph): "Changes in how the data is collected differ from these jumps:
  they change the inputs of every application on the affected links at once. An update of the flow exporter before the training week of
  CESNET-TLS-Year22 \cite{hynek2024cesnet} lowered the F1 of nearly every application in one week, so we use only traffic from after
  it. A later measurement artifact in the dataset causes a cluster of steps in one week; we remove those steps from
  Table~\ref{tab:anatomy} and Fig.~\ref{fig:causes} and analyze both changes in Appendix~\ref{app:measurement}."
- **05 - why, Sec. 5.5**: "nvidiagfe-services has a temporary dip" is listed under "Case Studies of Individual Jumps", but a jump is
  non-reverting (Sec. 1). Fix: move it to Sec. 5.2 as "nvidiagfe-services loses precision for five weeks while outlook's flows are
  assigned to it (Appendix~\ref{app:cases})". Then drop it from the list here.
- **05 - why, Sec. 5.1**: "compared between the first and last weeks of the year". A2r uses weeks 17-19 vs 50-52 (QUIC 2024-W42..W45
  vs 2025-W20..W22). Fix: "compared between the first and last three weeks after training".
- **04 - anatomy, Table anatomy**: the caption "without the steps caused by the measurement artifact" undersells the change. p1
  TLS_wo_cluster removes 15 apps entirely, so eligible apps fall from 174 to 159. The row "apps tracked over the year" is not a year on
  QUIC. Fix: caption "... CESNET-TLS-Year22 without the 15 applications whose step falls on the measurement artifact
  (Appendix~\ref{app:measurement})."; row "apps tracked".
- **03 - data**: "CESNET-QUICEXT-25 covers 50 applications \cite{mucke2025waiting}". Neither the cited paper nor the release states 50;
  the count comes from the authors' server-name map. Fix: "the dataset authors' map from server name to application covers 50
  applications" (merge with the next sentence). Also write "public release carries no labels", since the official labels came by
  request (ANATOMY_RESULTS B1).
- **Undefined labels**: app:measurement, app:robustness and app:cases are referenced in 04/05 but defined nowhere in paper/. They
  compile as "??" until the appendix (drafts/11_appendix.tex) is merged.

## style (BRIEF rules)
- Abstract: "masquerading" is an analogy, and "Unexpectedly" is a charged / takeaway word. Fix: delete "Unexpectedly,". The abstract
  never says "jump" and uses "sudden, localized performance drops" (one term per concept). Fix: "individual applications jump: their
  F1 falls in a single step (56--85\% of degraded applications)".
- B - introduction: "addressing input drift" -> "addressing feature drift" (one term per concept).
- C - background: "to a shifted target distribution" -> "to a drifted target distribution" (drift, never shift).
- 03 - data: "Because applications that step in the same week" uses "step" as a verb. Fix: "Because applications whose steps fall in
  the same week".
- 05 - why, Sec. 5.2: "For example, when the traffic of ``docker-registry'' changed" is an illustrative example. Fix: "When the traffic
  of docker-registry changed (Sec.~\ref{sec:cases}), many of its flows went to zotero, whose step in the same week is classed as
  collateral." App names are also quoted here but plain elsewhere: use plain names throughout.
- 05 - why, header "Example Jump: Google Services Jump with a Change in Server Handshakes" -> "Google Services Jump with a Change in
  Server Handshakes".
- 05 - why, Sec. 5.5 prose numbers ("about 1,450~B to about 100~B") are already in Fig. cases (bottom). Fix: "the first one shrinks to a
  small fraction of its size (Fig.~\ref{fig:cases}, bottom)".
- Fig. jumps panel titles (drawn by p4) contain "(trained on week 16)" and "(trained on 2024-W41)". These are training-week details in
  the figure and internal shorthand; drop them when rerunning p4.

Outside scope, noticed: the main.tex conclusion still describes the old MEDIC ("refits only the classifier's final layer", "33--52\%",
"flags the applications"). This contradicts BRIEF and R1/R6.
