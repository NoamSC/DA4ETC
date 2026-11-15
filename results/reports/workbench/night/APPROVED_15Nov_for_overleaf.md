# Approved by the author on 15 Nov (morning) -- apply in Overleaf

Each item quotes the current text in the Overleaf baseline (results/reports/overleaf/baseline/NOAM_IMC_15Nov_sent_to_overleaf.zip,
same as paper/) and gives the replacement. Figures/tables: re-upload the listed files from figs/anatomy/paper/ to Overleaf figs/.

## 1. Week-50 collection change excluded (author: "yes, exclude if you are positive")
Evidence: NUMBERS A9c; night/N22_collection_scan.md, N27_w50_collection.md. Six steps excluded (facebook-graph, instagram,
whatsapp, seznam-search, opera-autoupdate, github); accuweather kept (no collection mechanism found).

- main.tex, abstract: "sudden, localized performance drops (56--85\% of degraded applications)"
  -> "sudden, localized performance drops (53--85\% of degraded applications)"
- 05 - why.tex, footnote on co-jumps: "$3.18\times$" -> "$2.97\times$"
- 04 - anatomy.tex, robustness paragraph: "Among the applications that the measurement artifact (Appendix~\ref{app:measurement})
  does not touch" -> "Among the applications that the measurement artifacts (Appendix~\ref{app:measurement}) do not touch";
  and "across a range of cutoffs at least half of the degraded applications have one" -> "across a range of cutoffs about half of
  the degraded applications have one" (at cutoff 0.10 the share is 48%).
- 04 - anatomy.tex footnote (l.21, "... by the measurement artifact (Appendix~\ref{app:measurement}).") -> "... by the measurement
  artifacts (Appendix~\ref{app:measurement})." (plural: 22 June and the December collection change)
- 05 - why.tex, fig_causes caption: "CESNET-TLS-Year22 without the steps caused by the measurement artifact" -> "... caused by the
  measurement artifacts"
- Table \TabAnatomy (Sec. 4): regenerated in figs/anatomy/paper/tabp_paper_tables.tex (column "w/o artifacts": 153 eligible /
  116 degraded / 53% step / 64% of lost F1). Paste the new table body into 04 - anatomy.tex.
- Re-upload: fig_causes.png, fig_stepmap.png, fig_steps.png, fig_stepweeks.png (week-50 steps hatched as artifacts).
- Appendix (draft, not yet in Overleaf): add the week-50 change next to 22 June (drafts/11_appendix.tex already has it).

## 2. Sec. 5.1 renamed (author: "you may")
Evidence: NUMBERS A2x (N11), A2s (N31: server packet sizes account for the loss in 21 of 24 TLS apps of this class).

- 05 - why.tex header: "\subsection{Most Steps Occur Without a Client or Server Change}"
  -> "\subsection{Most Lost F1 Keeps the Same Client Fingerprints and Server Networks}"
- 05 - why.tex: "The largest share of the loss, on both datasets, falls on flows whose clients and servers did not change"
  -> "The largest share of the loss, on both datasets, falls on flows whose client fingerprint and server network did not change"
- 05 - why.tex, after "...yet the model no longer recognizes their flows." add:
  "In most of these applications the server's packets change size at the step, and this change accounts for the loss.\footnote{Setting
  only the server's packet sizes of flows before the step to their values after it reproduces most of the loss in 21 of 24 testable
  applications on CESNET-TLS-Year22; on CESNET-QUICEXT-25 the server's packet sizes move in all 15 such applications.}"
- fig_causes legend now reads "same client & network" (re-upload fig_causes.png, item 1).
- Note: docker-registry is the exception where order and flow statistics also change; S5-10's "accounts for the loss" stays
  supported by the same-week split, but avoid generalizing from it.

## 3. MEDIC headline (author: "it is still an upper bound; each lab chooses its budget, we tell it how to invest it")
No change to approved text ("up to 88%" stays). Drafts of Sec. 7 to be framed as: a budget curve; per budget, how to spend it
(fine-tune at small budgets, train from scratch only at large ones); 88% is the upper end. Proposed on the review page.

## 4. Edits A-1..A-5, B-1..B-3 (author, 15 Nov afternoon, via the review page)
Abstract (main.tex): A-1, A-2 (author's wording), A-3, A-4 (a), A-5 approved, but together they make 209 words (> 200).
Consolidated version for the author's OK (197 words) is shown on the review page, row "ABS", with a word diff:
- A-1: "a full year of TLS and QUIC backbone traffic" -> "a year of TLS and eight months of QUIC traffic"
- (trim) "across the entire traffic distribution." -> "across all traffic."
- A-2: "(56--85\% of degraded applications) that accumulate over time, masquerading as continuous global drift."
  -> "(53--85\% of degraded applications) that accumulate over time, and could be masquerading as continuous global drift."
- A-3: "Without labels or an effective label-free method, operators must record" -> "Without SNI labels or an effective label-free
  method, operators can record"
- A-4 (with the B-1 note applied, "most flows" removed): "..., closing up to 88\% of the gap to weekly retraining on ground-truth
  labels in simulation." -> "..., closing 54--88\% of the gap to weekly retraining in emulation, depending on the recording budget."
  (54% = five flows per application with fine-tuning, NUMBERS R1; 88% = the largest budget, R7)
- A-5: "Unexpectedly, conventional explanations" -> "Conventional explanations"

Introduction (B - introduction.tex):
- B-1 (author: "closes 55%-88% of the degradation"; the measured low end is 54%):
  "\item \textbf{MEDIC, the first method that keeps an ETC model accurate without SNI labels.} It records every application in a lab
  each week and retrains the model, closing up to 88\% of the gap to weekly retraining on ground-truth labels in simulation
  (Secs.~\ref{sec:method},~\ref{sec:results})."
  -> "\item \textbf{MEDIC, a maintenance method that replaces SNI labels with weekly lab recordings.} It records every application in a
  lab each week and retrains the model; in an emulation on a year of TLS traffic, it closes 54--88\% of the degradation, depending
  on the recording budget (Secs.~\ref{sec:method},~\ref{sec:results})."
- B-2: add \cite{rescorla2026ech,mucke2026discovering} to the ECH sentence (needs the new_refs.bib merge; fix the RFC author field).
- B-3: "Without it, obtaining ground-truth labels means conducting controlled experiments" -> "Without it, the most direct source of
  ground-truth labels is controlled experiments"

## 5. Edits B-4..B-11, C-1..C-6, D-1..D-4 approved as proposed (author, 15 Nov afternoon)

Where an edit has [W50 kept]/[W50 removed] versions, use the W50-removed one (week 50 is excluded). Full blocks, verbatim from night/N28_approved_text_edits.md:

### B-4 · should fix · l.19-21
**Current**
```latex
When the traffic is examined one application at a time, each application's features hold steady for months and then drift abruptly: its packet sizes and timings change, and it moves to a new region of the model's feature space and stays there.
```
**Proposed**
```latex
When the traffic is examined one application at a time, most degraded applications hold their F1 for months and then lose it abruptly, when their traffic moves to a form the model no longer recognizes, and they do not recover.
```
Reason:
- We measure F1, not position in feature space.
- 44% of degraded TLS applications are ramps (A1).
- "Do not recover" holds: 3 of 68 TLS step applications and 0 of 28 QUIC ones win back half their loss (A1r).

Sources: N1, N23.

### B-5 · should fix · l.22
**Current**
```latex
Most degraded applications that do not share a provider make this jump at least once, each in its own week, while at any given week most applications hold still (Sec.~\ref{sec:finding}); Sec.~\ref{sec:why} examines why applications jump.
```
**Proposed**
```latex
Most degraded applications make this jump, on CESNET-TLS-Year22 in many different weeks, while at any given week most applications hold still (Sec.~\ref{sec:finding}); Sec.~\ref{sec:why} examines why applications jump.
```
Reason:
- No analysis conditions on provider.
- "Each in its own week" contradicts Sec. 5.3 (applications on a shared network have their steps together, 3.18x chance; A9).
- On QUIC, one week holds 18 of 28 steps (QS2 A1).

Source: N1.

### B-6 · should fix · l.24
**Current**
```latex
These methods assume a smooth drift shared by all applications, while the drift we observe is sudden and confined to individual applications; they do not repair the applications that jumped and lower the accuracy of those that did not.
```
**Proposed**
```latex
These methods assume a smooth drift shared by all applications, while the drift we observe is sudden and confined to individual applications; they recover little on the applications that jumped, and most of them lower the F1 of those that did not.
```
Reason:
- TLS DANN gains +0.053 on applications that jumped (A5).
- On CESNET-QUICEXT-25, UniAlign and self-training leave applications that never changed at about zero (QS2).

Source: N1.

### B-7 · should fix · l.28
**Current**
```latex
In a simulation on a year of TLS traffic, MEDIC closes up to 88\% of the gap between a static model and weekly retraining on ground-truth labels (Sec.~\ref{sec:results}).
```
**Proposed**
```latex
In an emulation on a year of TLS traffic, MEDIC closes about half of the gap between a static model and weekly retraining with every flow labeled when it records a few flows per application, and up to 88\% when most flows are labeled (Sec.~\ref{sec:results}).
```
Reason: same as A-4. Lab labels are also ground truth, so the anchor is named "with every flow labeled". Sources: N24 (R7),
N16 item 2, N17 (R8).

### B-8 · should fix · l.32 (contribution 1, header)
**Current**
```latex
\item \textbf{The first per-application anatomy of ETC model decay.}
```
**Proposed**
```latex
\item \textbf{A per-application anatomy of ETC model decay.}
```
To keep "first", use: `\textbf{The first year-long test, application by application, of whether ETC model decay is sudden or gradual.}`
Reason: luxemburk2023encrypted (TMA '23, already cited) traced a one-week, per-service QUIC drop to a certificate change.
cesnetdrift2025 and jancicka2024noms analyze drift per application on CESNET-TLS-Year22. Sources: N21, N1.

### B-9 · should fix · l.34-35
**Current**
```latex
We trace these jumps to changes in the applications' own traffic and to shared infrastructure, rather than mainly to client updates or server migrations (Secs.~\ref{sec:finding},~\ref{sec:why}).
```
**Proposed**
```latex
Client updates and server moves explain only a small share of the lost F1, and applications on a shared server network tend to jump in the same week (Secs.~\ref{sec:finding},~\ref{sec:why}).
```
Reason: steps that share an ASN and a week are a correlation, so "trace to shared infrastructure" claims a cause we do not show. What
Sec. 5 measures is that client and server moves carry a small share (18% TLS, A9; 15% QUIC, QS2 A2) and that steps co-occur on shared
networks. Sources: N3 (S10-1), N10.

### B-10 · should fix · l.36 (contribution 2, header)
**Current**
```latex
\item \textbf{The first year-long comparison of unsupervised adaptation methods for ETC.}
```
**Proposed**
```latex
\item \textbf{A long-term comparison of unsupervised adaptation methods for ETC on public backbone traffic.}
```
Reason: "first" holds only with qualifiers.
- chen2025drift covers 10 months with one method.
- Proteus covers 270 days of Tor traffic.
- Two public GitHub drafts reach the same message on these two datasets.
- The QUIC evaluation spans 30 weeks, not a year.

To keep "first": "The first comparison of unsupervised adaptation methods over a year of public backbone ETC traffic". Source: N21.

### B-11 · optional · l.24
**Current**
```latex
Domain adaptation (DA) is the standard approach for addressing input drift by realigning a labeled source to an unlabeled target.
```
**Proposed**
```latex
Domain adaptation (DA) is the standard approach for addressing feature drift by realigning a labeled source to an unlabeled target.
```
Reason: one term per concept. Source: N1.

---

### C-1 · must fix · l.17-20
**Current**
```latex
Two state-of-the-art models lost 33--41\% accuracy over two years of ISP traffic \cite{malekghaini2022data}, and smartphone-application recognition fell from about 70\% to 40\% accuracy over six months \cite{taylor2018appscanner}.
```
**Proposed**
```latex
A state-of-the-art model lost over a third of its accuracy over two years of ISP traffic \cite{malekghaini2022data}, and smartphone-application recognition fell from about 70\% to 40\% accuracy over six months \cite{taylor2018appscanner}.
```
Reason: 33% and 41% are two parts (flow time series, TLS header) of one model. The full model loses 36-41% (cited paper, Table III).
Sources: N1, N8 #4.

### C-2 · must fix · l.20-24
**Current**
```latex
Three studies document it on CESNET-TLS-Year22, one of the two datasets we study: one tracks it over the year, driven by specific events such as a certificate change and holiday boundaries \cite{hynek2024cesnet}; a second finds that feature drift is heterogeneous across applications rather than global, with some applications remaining stable while others show recurring weekly variation \cite{jancicka2024noms}; a third finds the drift concentrates in a minority of applications, with about a third of applications never drifting \cite{cesnetdrift2025}.
```
**Proposed**
```latex
Three studies document it on CESNET-TLS-Year22, one of the two datasets we study: one tracks it over the year, driven by specific events such as a re-established peering link, an update of the flow exporter, and holidays \cite{hynek2024cesnet}; a second finds that feature drift is heterogeneous across applications rather than global, with some applications remaining stable while others show recurring weekly variation \cite{jancicka2024noms}; a third finds that about half of the applications drift at least once and about a third never drift \cite{cesnetdrift2025}.
```
Reason:
- The certificate change belongs to CESNET-QUIC22. The Year22 paper names a week-6 peering link, the week-10 exporter update and
  holidays.
- cesnetdrift2025 finds that 83 of 159 classes drift, which is a majority.

Sources: N1, N8 #1-2.

### C-3 · must fix · l.24
**Current**
```latex
Whether an application's decline is sudden or gradual, why applications change, and whether the pattern holds beyond TLS have not been measured.
```
**Proposed**
```latex
A sudden drop of one provider's services on QUIC has been traced to a certificate change \cite{luxemburk2023encrypted}, but whether each application's decline over a year is sudden or gradual, and why applications change, has not been measured.
```
Reason: luxemburk2023encrypted (TMA '23, already cited for mm-CESNET-v2) measured a sudden per-service drop on QUIC and its cause. That
contradicts all three clauses as written. Source: N21.

### C-4 · should fix · l.33-35
**Current**
```latex
Without SNI labels, which ECH encrypts \cite{shamsimukhametov2024ech}, and without an effective label-free alternative, our experiments show that an operator can still keep a model accurate by generating labels: running known applications and recording their traffic (Sec.~\ref{sec:results}).
```
**Proposed**
```latex
Without SNI labels, which ECH encrypts \cite{shamsimukhametov2024ech}, and without a label-free alternative that covers every application, our emulation indicates that an operator can still keep a model accurate by generating labels: running known applications and recording their traffic (Sec.~\ref{sec:results}).
```
Reason:
- The lab sessions are emulated from the dataset's labeled flows (R1).
- Destination-IP labels are a partial label-free alternative (N19).

Sources: N1, N16 item 5, N19.

### C-5 · optional · l.39-40
**Current**
```latex
A lab that records applications under conditions close to deployment is therefore a practical source of labels for maintaining a model.
```
**Proposed**
```latex
A lab that records applications under conditions close to deployment is therefore a practical source of labels for maintaining a model, at the small weekly budgets a lab can sustain.
```
Reason: five flows per application per week is 15-39 device-hours for all TLS applications. The 88% budget is thousands (R7).
Sources: N24, N16 item 5.

### C-6 · optional · l.26-28
**Current**
```latex
Domain adaptation (DA) adapts a model trained on a labeled source distribution to a shifted target distribution using only unlabeled target data \cite{ganin2016dann}; its test-time variants adapt the model during inference \cite{li2018adabn,wang2021tent,wang2022cotta}.
```
**Proposed**: replace "shifted" with "drifted" (drift, never shift). Source: N1.

---

### D-1 · must fix · l.14-15 (pair with F-4)
**Current**
```latex
A third, unlabeled trace from a Japanese backbone, MAWI \cite{cho2000mawi}, serves only to check whether one CESNET-QUICEXT-25 event also reached another network (Sec.~\ref{sec:why}).
```
**Proposed (with F-4)**
```latex
A third, unlabeled trace from a Japanese backbone, MAWI \cite{cho2000mawi}, serves only to check whether one CESNET-QUICEXT-25 event also reached another network (Sec.~\ref{sec:feb17}).
```
If you reject F-4, delete this sentence and the MAWI row of Table~\ref{tab:datasets}.
Reason: Sec. 5 never mentions MAWI, so this pointer leads nowhere. The check exists (NUMBERS A3, m1_mawi_flight). Source: N1.

### D-2 · should fix · l.11-14
**Current**
```latex
CESNET-TLS-Year22 labels 180 applications by their TLS server names \cite{hynek2024cesnet}, and CESNET-QUICEXT-25 covers 50 applications \cite{mucke2025waiting}. The CESNET-QUICEXT-25 release carries no labels, so we label each flow with the dataset authors' map from server name to application, which reproduces their official labels.
```
**Proposed**
```latex
CESNET-TLS-Year22 labels 180 applications by their TLS server names \cite{hynek2024cesnet}. The public CESNET-QUICEXT-25 release \cite{mucke2025waiting} carries no labels, so we label each flow with the dataset authors' map from server name to 50 applications, which reproduces their official labels.
```
Reason: neither the cited paper nor the release states 50 applications. The count comes from the authors' map, and the official labels
came on request. Source: N1.

### D-3 · optional · l.18 and l.34 (Table tab:datasets)
**Current**
```latex
\caption{Traffic datasets by time span and labels.}
```
```latex
AndroZoo malware \cite{chen2023continuous} & 3\,yr & benign/mal. & yes & malware detection \\
```
**Proposed**
```latex
\caption{Long-term labeled datasets by time span and labels.}
```
```latex
AndroZoo malware \cite{allix2016androzoo,chen2023continuous} & 3\,yr & benign/mal. & yes & malware detection \\
```
Reason: AndroZoo is Allix et al. (MSR '16), and the two malware rows are app binaries, not traffic. This needs a new bib entry
(section H). Source: N8 #10.

### D-4 · optional · l.56-57
**Current**
```latex
Because applications that step in the same week may share one cause, our confidence intervals come from a bootstrap that resamples step weeks, keeping applications that step together in the same draw.
```
**Proposed**
```latex
Because applications whose steps fall in the same week may share one cause, our confidence intervals come from a bootstrap that resamples step weeks, keeping applications whose steps fall together in the same draw.
```
Reason: "step" is a noun only. Source: N1.

---

## 6. Consistency adjustments to the items above (orchestrator; author rule 15 Nov: "emulation", never "simulation"; no "most flows")
- B-7 as approved still says "up to 88\% when most flows are labeled". Use instead, matching B-1 and the abstract:
  "In an emulation on a year of TLS traffic, MEDIC closes 54--88\% of the gap between a static model and weekly retraining with
  every flow labeled, depending on the recording budget (Sec.~\ref{sec:results})."
- "simulation" in the approved text occurs in: abstract (A-4 fixes it), Intro l.28 (B-7 fixes it), Intro contribution 3 (B-1 fixes
  it). main.tex l.143 ("advanced traffic simulation") is in the old NDSS conclusion that the new Sec. 10 replaces; it means synthetic
  traffic, not our emulation, and goes away with that section.
- Drafts: Sec. 10 (S10-2b) changed from "in simulation" to "in emulation"; no other draft uses "simulation".
