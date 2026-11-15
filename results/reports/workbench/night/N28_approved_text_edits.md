# N28: proposed edits to the approved text (abstract, Secs. 1-5)

For the author, to accept or reject one at a time in Overleaf. Nothing in paper/ was changed. Overleaf baseline
(results/reports/overleaf/baseline/NOAM_IMC_15Nov_sent_to_overleaf.zip) = paper/ for all six files (checked by diff).

- **Current** is copied verbatim from paper/ (source line breaks joined with single spaces). Search Overleaf for a short piece of it.
- Severity: **must fix** = wrong or unsupported; **should fix** = overclaim or internal inconsistency; **optional** = robustness
  addition or style.
- Each finding was rechecked against docs/NUMBERS.md before it went in. Findings that did not survive are listed at the end.
- 50 edits: 10 must fix, 29 should fix (E-4 and F-15 only under a condition), 11 optional.

**Week 50 (N22; N27 still running, job p25_w50a).** The scan found a collection change in TLS week 50 (after the 12-13 Dec gap).
Seven step applications fall in that week. Edits whose number or wording depends on whether you remove those steps have two versions:
**[W50 kept]** (current numbers) and **[W50 removed]**. The W50-removed numbers come from N22 (p23_collection_scan.json,
`tls_anatomy_wo_collection`). Check them against N27 before you use them. The affected edits are A-2, E-1, E-4, F-2 (footnote), F-5
and F-16. The intro's "most degraded applications" holds in both versions (53% at its lowest).

---

## A. Abstract (paper/main.tex)

### A-1 · should fix · main.tex l.95
**Current**
```latex
To uncover why models decay, we analyze a full year of TLS and QUIC backbone traffic from two public national-backbone datasets.
```
**Proposed**
```latex
To uncover why models decay, we analyze a year of TLS and eight months of QUIC traffic from two public national-backbone datasets.
```
Reason: the QUIC analysis covers 2024-W41 plus 30 forward weeks, through 2025-W22 (NUMBERS Part A protocol). Source: N1.

### A-2 · should fix · main.tex l.95 · W50
**Current**
```latex
Instead, individual applications experience sudden, localized performance drops (56--85\% of degraded applications) that accumulate over time, masquerading as continuous global drift.
```
**Proposed [W50 kept]**
```latex
Instead, individual applications experience sudden, localized performance drops (56--85\% of degraded applications) that accumulate over time and, on TLS, appear as continuous global drift.
```
**Proposed [W50 removed]**: the same sentence with `(53--85\% of degraded applications)`.
Reason: on CESNET-QUICEXT-25 the macro-F1 over all applications itself steps in 2025-W08 (QS2 A1; A1 caveat), and "masquerading" is
an analogy. Sources: N1, N22.

### A-3 · should fix · main.tex l.96
**Current**
```latex
Without labels or an effective label-free method, operators must record known applications in a lab.
```
**Proposed**
```latex
Without SNI labels or an effective label-free method, operators can record known applications in a lab.
```
Reason: the lab is not the only source of labels. Destination-IP labels from the last labeled week stay precise for most TLS
applications, and retraining weekly on them closes part of the gap (45-63%; N19, not yet in NUMBERS). Sources: N16 item 4, N19.

### A-4 · should fix · main.tex l.96
**Current**
```latex
We present MEDIC (Maintenance of Encrypted-traffic classifiers by Direct In-lab Capture), which records every application weekly and retrains the model, closing up to 88\% of the gap to weekly retraining on ground-truth labels in simulation.
```
**Proposed (a), keeps 88%**
```latex
We present MEDIC (Maintenance of Encrypted-traffic classifiers by Direct In-lab Capture), which records every application weekly and retrains the model; in emulation, a few recorded flows per application close about half of the gap to weekly retraining, and labeling most flows closes up to 88\%.
```
**Proposed (b), realistic budget only**
```latex
We present MEDIC (Maintenance of Encrypted-traffic classifiers by Direct In-lab Capture), which records every application weekly and retrains the model, closing about half of the gap to weekly retraining in emulation with a few recorded flows per application.
```
Reason:
- The 88% budget labels 71% of the recording pool, and its sessions span a median of 317 clients (NUMBERS R7). It is an upper bound on
  label volume, not a lab session.
- Five flows per application is a real lab session and closes about half the gap: 54% (R1), and 49.8% when only clients that were
  never recorded are scored (R8).
- "simulation" -> "emulation" matches Sec. 7.

Word count: 195 now; 209 with A-1, A-2, A-3, A-5 and (a); 202 with (b). IMC recommends at most 200. Sources: N24, N16, N17.

### A-5 · optional · main.tex l.95
**Current**
```latex
Unexpectedly, conventional explanations such as client updates or server migrations account for only a small fraction of these drops.
```
**Proposed**
```latex
Conventional explanations such as client updates or server migrations account for only a small fraction of these drops.
```
Reason: "Unexpectedly" is a takeaway word. Source: N1.

---

## B. Introduction (paper/sections/B - introduction.tex)

### B-1 · must fix · l.37-38 (contribution 3)
**Current**
```latex
\item \textbf{MEDIC, the first method that keeps an ETC model accurate without SNI labels.} It records every application in a lab each week and retrains the model, closing up to 88\% of the gap to weekly retraining on ground-truth labels in simulation (Secs.~\ref{sec:method},~\ref{sec:results}).
```
**Proposed**
```latex
\item \textbf{MEDIC, a maintenance method that replaces SNI labels with weekly lab recordings.} It records every application in a lab each week and retrains the model; in an emulation on a year of TLS traffic, a few recorded flows per application close about half of the gap to weekly retraining with every flow labeled, and labeling most flows closes up to 88\% (Secs.~\ref{sec:method},~\ref{sec:results}).
```
Reason: the "first" claim does not hold.
- Label-free methods claim to keep a model accurate without SNI labels.
- Website and app fingerprinting already retrain on traffic they record themselves.
- azizi2026maintaining retrains weekly on lab labels.

The 88% figure needs the same caveat as A-4. Sources: N21, N1, N16, N24.

### B-2 · should fix · l.14-16
**Current**
```latex
The Encrypted Client Hello (ECH), a recent extension to TLS~1.3, encrypts that field as well, removing the SNI that this automatic labeling depends on \cite{shamsimukhametov2024ech}.
```
**Proposed**
```latex
The Encrypted Client Hello (ECH), a recent extension to TLS~1.3, encrypts that field as well, removing the SNI that this automatic labeling depends on \cite{shamsimukhametov2024ech,rescorla2026ech,mucke2026discovering}.
```
Reason: the ECH premise rests on a single paper. RFC 9849 standardizes ECH, and an IMC '26 study finds it deployed beyond Cloudflare.
This needs the bib merge (section H). Sources: N7 (must-cite), N8 (verified).

### B-3 · should fix · l.17
**Current**
```latex
Without it, obtaining ground-truth labels means conducting controlled experiments in which traffic is generated by specific, explicitly identified applications.
```
**Proposed**
```latex
Without it, the most direct source of ground-truth labels is controlled experiments in which traffic is generated by specific, explicitly identified applications.
```
Reason: destination maps still label part of the traffic. Sources: N16 item 3, N19.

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

## C. Background (paper/sections/C - background.tex)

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

## D. Sec. 3 Data and Method (paper/sections/03 - data.tex)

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

## E. Sec. 4 The Anatomy of Decay (paper/sections/04 - anatomy.tex)

### E-1 · should fix · l.20-21, l.28 (Table tab:anatomy) · W50
**Current**
```latex
\caption{Applications that lose more than 0.15 F1, and how many of them lose it in one step. CESNET-TLS-Year22 without the steps caused by the measurement artifact (Appendix~\ref{app:measurement}).}
```
```latex
apps tracked over the year & 159 & 50 \\
```
**Proposed [W50 kept]**
```latex
\caption{Applications that lose more than 0.15 F1, and how many of them lose it in one step. CESNET-TLS-Year22 without the applications whose step falls on the measurement artifact (Appendix~\ref{app:measurement}).}
```
```latex
apps tracked & 159 & 50 \\
```
**Proposed [W50 removed]**:
- Caption: "... whose step falls on one of the two measurement artifacts (Appendix~\ref{app:measurement})."
- TLS column: apps tracked 152, losing > 0.15 F1 115, one step 53\%, by chance 9\%, lost F1 in steps 64\%, weeks with a step 23
  (N22; confirm with N27).
- Regenerate the table with scripts/anatomy/p12_paper_tables.py; do not edit the numbers by hand.

Reason: removing the artifact steps removes 15 applications from the table (174 -> 159 eligible, A1). The QUIC column covers 30
weeks, not a year. Sources: N1, N22.

### E-2 · should fix · l.48-49
**Current**
```latex
Each transition is short, yet because each application's step falls in its own week, the macro-F1 over all applications declines steadily (Fig.~\ref{fig:jumps}).
```
**Proposed**
```latex
Most transitions are short, yet because the steps fall in many different weeks, the macro-F1 over all applications declines steadily (Fig.~\ref{fig:jumps}).
```
Reason: the median 10-90% transition width is 1.7 weeks, so not every transition is short (A1). Applications on a shared network have
their steps in the same week (Sec. 5.3). Source: N1.

### E-3 · should fix · l.66-68
**Current**
```latex
On CESNET-TLS-Year22, a different architecture, FS-Net \cite{liu2019fsnet}, also has a step on most of its degraded applications, and most of its steps fall on the same applications, in the same weeks, as those of mm-CESNET-v2 \cite{luxemburk2023encrypted}.
```
**Proposed**
```latex
On CESNET-TLS-Year22, a different architecture, FS-Net \cite{liu2019fsnet}, also has a step on most of its degraded applications, and most of its steps fall on the same applications as those of mm-CESNET-v2 \cite{luxemburk2023encrypted}, about half of them within a week of its steps.
```
Reason: FS-Net has 88 step applications. 62 are shared with mm-CESNET-v2, 46 fall within one week (52%) and 38 in the same week (43%)
(A1, FS-Net overlap). Source: N1.

### E-4 · should fix only if W50 removed · l.68-70 · W50
**Current**
```latex
Among the applications that the measurement artifact (Appendix~\ref{app:measurement}) does not touch, most degraded ones also have a step, and across a range of cutoffs at least half of the degraded applications have one.
```
**[W50 kept]**: no change (A9: 50-64% across cutoffs).
**Proposed [W50 removed]**
```latex
Among the applications that the measurement artifacts (Appendix~\ref{app:measurement}) do not touch, most degraded ones also have a step, and across a range of cutoffs about half or more of the degraded applications have one.
```
Reason: without the week-50 steps, the share across cutoffs is 48-62% (N22). The share in the untouched subset without week 50 is
pending N27; if it falls below half, change "most" to "about half". Source: N22.

### E-5 · optional · insert after l.15 ("...put in random order.\footnote{...}"), before "Fig.~\ref{fig:examples} shows both shapes"
**Proposed (new sentence)**
```latex
Steps are also not an artifact of fitting a gradual decline, and they do not revert: when each degraded application's fitted ramp is given back its own week-to-week noise, the rule finds far fewer steps than in the data, and almost no application with a step regains half of its loss by the last week.\footnote{Under this ramp null the rule finds a step in 9--10\% of CESNET-TLS-Year22 and 8\% of CESNET-QUICEXT-25 applications (at most 23\% and 32\% when the noise keeps the step's own shape), against 56\% and 85\% observed; weighting each week by its sampling noise gives 53\% and 88\%. Applications with a step that regain at least half of their loss: 3 of 68 and 0 of 28.}
```
Reason: answers the reviewer point that the shuffled null is weak, and supports "stays there" (A1r). The 56% in the footnote becomes
53% if W50 is removed; the ramp null has not been rerun without week 50. Source: N23.

### E-6 · optional · insert after l.70-71 ("The same holds on CESNET-QUICEXT-25.")
**Proposed (new sentence)**
```latex
On CESNET-TLS-Year22, the steps are also not a change in who uses the network: keeping only clients seen both before and after each application's step, the same applications have their steps in the same weeks and lose as much F1 as on all flows.\footnote{On this fixed-client panel 51\% of degraded applications have a step, against 55\% on all flows and 54\% on all flows thinned to the panel's size; per application, the loss on the panel and on all flows correlate at 0.96. Without the busiest 1\% of client addresses, which carry most flows, 44\% against 48\%.}
```
Reason: rules out user churn as the source of the steps (A1p). Source: N18.

---

## F. Sec. 5 Why Applications Jump (paper/sections/05 - why.tex)

### F-1 · must fix · l.5-7
**Current**
```latex
We describe the client by the TLS fingerprint of its handshake, which on CESNET-QUICEXT-25 reduces to the set of TLS extensions since the release has no client addresses, and the server by its destination ASN.
```
**Proposed**
```latex
We describe the client by the TLS fingerprint of its handshake, which on CESNET-QUICEXT-25 reduces to the set of TLS extensions that the release records, and the server by its destination ASN.
```
Reason: the stated cause is wrong. The fingerprint is coarse because the release records only TLS extension types and lengths (Zenodo
record 17249078), not because client addresses are missing. Source: N1.

### F-2 · must fix · l.48-49 (sentence and its footnote) · W50 in the footnote
**Current**
```latex
On CESNET-QUICEXT-25, the week that holds most steps holds only Google services (Sec.~\ref{sec:finding}), and across the year, applications on the same network have their steps in the same week more often than chance.\footnote{Applications on a shared network have their steps in the same week $3.18\times$ as often as expected by chance on CESNET-TLS-Year22 and $1.59\times$ on CESNET-QUICEXT-25.}
```
**Proposed**
```latex
On CESNET-QUICEXT-25, the week that holds most steps holds only Google services (Sec.~\ref{sec:finding}); outside that week, too few steps remain to test whether applications on the same network have their steps together.\footnote{Applications on a shared network have their steps in the same week $3.18\times$ as often as expected by chance on CESNET-TLS-Year22.}
```
Reason: on QUIC the 1.59x comes entirely from 2025-W08. Without that week it is 1.50x with p 0.53 (p6_cojump.json, rechecked).
[W50 removed]: the TLS ratio is pending N27. Three Meta applications share week 50. The closest existing variant, without
boundary-pinned and 22 June steps, is 2.95x (A0, p6). Source: N1.

### F-3 · must fix · l.62-63
**Current**
```latex
The traffic itself, measured without the model, dates the change to a single hour on Monday 17 February 2025 \cite{mucke2025waiting} (Fig.~\ref{fig:feb17hourly}).
```
**Proposed**
```latex
The CESNET-QUICEXT-25 traffic itself \cite{mucke2025waiting}, measured without the model, dates the change to a single hour on Monday 17 February 2025 (Fig.~\ref{fig:feb17hourly}).
```
Reason: the citation reads as the source of the dating, which is our measurement. The cited paper uses only July 2024 and April 2025
data, and the footnote says there is no public record of the change. Sources: N1, N8 #5.

### F-4 · must fix · insert after l.65-66 ("...and the bytes the clients send do not change.") (pair with D-1)
**Proposed (new sentence)**
```latex
On a Japanese backbone link \cite{cho2000mawi}, the full handshakes of the servers we identify as Google's do not change through 21 February.
```
Reason: Sec. 3 promises this check (NUMBERS A3: MAWI flight change -10 B, no mode moves through 21 Feb; the servers are identified by
heuristics at the operator level). Source: N1.

### F-5 · must fix · l.108-112 (header + paragraph) · W50
**Current**
```latex
\subsection{Data-Collection Changes Affect Many Applications in the Same Week}
```
```latex
Changes in how the data is collected affect every application they touch in the same week, unlike the jumps above. An update of the flow exporter before the training week of CESNET-TLS-Year22 \cite{hynek2024cesnet} lowered the F1 of nearly every application in one week; we analyze it in Appendix~\ref{app:measurement} and use only traffic from after it.
```
**Proposed header**
```latex
\subsection{Data-Collection Changes Differ from Jumps}
```
**Proposed paragraph [W50 kept]**
```latex
Changes in how the data is collected differ from these jumps: they change the inputs of every application on the affected links at once. An update of the flow exporter before the training week of CESNET-TLS-Year22 \cite{hynek2024cesnet} lowered the F1 of nearly every application in one week, so we use only traffic from after it. A later measurement artifact in the dataset causes a cluster of steps in one week; we set those steps apart (Table~\ref{tab:anatomy}, Fig.~\ref{fig:causes}) and analyze both changes in Appendix~\ref{app:measurement}.
```
**Proposed paragraph [W50 removed]**
```latex
Changes in how the data is collected differ from these jumps: they change the inputs of every application on the affected links at once. An update of the flow exporter before the training week of CESNET-TLS-Year22 \cite{hynek2024cesnet} lowered the F1 of nearly every application in one week, so we use only traffic from after it. Two later measurement artifacts in the dataset each cause a cluster of steps in one week, and we set those steps apart (Table~\ref{tab:anatomy}, Fig.~\ref{fig:causes}). A scan of every week for changes in fields that depend on the capture rather than on the applications finds no other cluster of steps, in either dataset, that coincides with such a change (Appendix~\ref{app:measurement}).
```
Reason:
- Table tab:anatomy, Fig. causes and Sec. 4.3 remove "the measurement artifact", which the main text never introduces. This section
  describes only the exporter update before the training week, which is excluded anyway.
- The old header and first sentence also describe the QUIC jump (18 applications in one week), so they do not set collection changes
  apart.

Sources: N1, N22 (the scan: other step weeks 5 of 68 vs 4.3 expected, p 0.43; 2025-W08 moves no exporter field).

### F-6 · should fix · l.12 (header 5.1)
**Current**
```latex
\subsection{Most Steps Occur Without a Client or Server Change}
```
**Proposed**
```latex
\subsection{Steps Rarely Coincide with a New Client Fingerprint or Server Network}
```
Reason:
- "Most Steps" is not a count: the class holds 25 of 68 TLS step applications.
- "Without a server change" is contradicted: within the class, the server's packet sizes move in 18 of 23 TLS and 15 of 15 QUIC
  applications, against 6-17% at placebo weeks (A2x).
- The docker-registry and Google cases in this same section also show server-side changes.

Sources: N11, N10.

### F-7 · should fix · l.14-15
**Current**
```latex
The largest share of the loss, on both datasets, falls on flows whose clients and servers did not change (Fig.~\ref{fig:causes}).
```
**Proposed**
```latex
The largest share of the loss, on both datasets, falls on flows whose client fingerprint and server network did not change (Fig.~\ref{fig:causes}); on CESNET-QUICEXT-25 this share comes almost entirely from the Google step of Sec.~\ref{sec:feb17}.\footnote{Splitting each application's loss among the causes instead of assigning it to the largest one, this class and collateral carry about equal shares on CESNET-TLS-Year22, and this class stays the largest on CESNET-QUICEXT-25.}
```
Reason:
- What stays unchanged is the fingerprint and the ASN, not the server (A2x).
- 14 of the 15 QUIC applications in the class have their step in 2025-W08; without that week the class carries 9% (N1).
- On TLS, the class leads only under the rule that assigns each loss to its largest cause: 41.5% vs 40% under the continuous split
  (A2x).

Sources: N1, N11.

### F-8 · should fix · l.19-21
**Current**
```latex
In contrast, the applications that lose F1 gradually rather than in a step, compared between the first and last weeks of the year, lose most of their F1 to client updates, server moves and collateral on CESNET-TLS-Year22, and a smaller share than the steps to unchanged clients and servers.
```
**Proposed**
```latex
In contrast, the applications that lose F1 gradually rather than in a step, compared between the first and last three weeks after training, lose most of their F1 to client updates, server moves and collateral on CESNET-TLS-Year22, and a smaller share than the steps to unchanged client fingerprints and server networks.
```
Reason: A2r compares weeks 17-19 with weeks 50-52; the class name is changed to match F-7. Source: N1.

### F-9 · should fix · l.24-26
**Current**
```latex
On CESNET-QUICEXT-25, the loss in this class is confined to full handshakes. Comparing the same applications' full and resumed handshakes, the typical application loses much of its recall on full handshakes and none on resumed ones, and full handshakes carry nearly all of the class's recall loss.
```
**Proposed**
```latex
On CESNET-QUICEXT-25, nearly all of the loss in this class falls on full handshakes. Comparing the same applications' full and resumed handshakes, the typical application loses much of its recall on full handshakes and none on resumed ones.
```
Reason: full handshakes carry 98% of the loss, not all of it (QS2 A2), and the last clause repeats the first sentence. Source: N1.

### F-10 · should fix · l.39-41
**Current**
```latex
This is not label-distribution drift: on CESNET-TLS-Year22, changes in volume explain only a small part of this loss, and correcting for the true application mix lifts these applications' precision only slightly.
```
**Proposed**
```latex
This is mostly not label-distribution drift: on CESNET-TLS-Year22, changes in volume explain only a small part of this loss, and correcting for the true application mix lifts these applications' precision only slightly.
```
Reason: volume explains 13-14% of this loss relative to the training week, but about 30% relative to the three weeks before the step
(a5_collateral_decomp, computed before the A9 correction). Source: N1.

### F-11 · should fix · l.56-59
**Current**
```latex
In that week, the handshake flight that Google's servers send became shorter by about one datagram and a fraction of one, so the size of its last, partial datagram took values that the model had seen in training only for other Google applications, or not at all.
```
**Proposed**
```latex
In that week, the handshake flight that Google's servers send became shorter by about one datagram and a fraction of one, so the size of its last, partial datagram mostly took values that the model had seen in training only for other Google applications, or not at all.
```
Reason: 34.5% of flows after the step keep a last-datagram size seen in training for their own application (A3c). Source: N1.

### F-12 · should fix · l.88-89
**Current**
```latex
Its client packets are unchanged, but its server packets change: the first one shrinks from about 1,450~B to about 100~B (Fig.~\ref{fig:cases}, bottom).
```
**Proposed**
```latex
Its client packet sizes are unchanged, but its server packets change: the first one shrinks to a small fraction of its size (Fig.~\ref{fig:cases}, bottom).
```
Reason: the client packet count changes (median 13 -> 16; c_tls_docker-registry.md). The byte sizes are already in the figure
(numbers live in figures). Source: N1.

### F-13 · should fix · l.89-91
**Current**
```latex
This change in the server's first reply accounts for the loss: in the week of the step, flows that still carry the old reply are recognized, and flows with the new one are not.
```
**Proposed**
```latex
The loss follows this change in the server's first reply: in the week of the step, flows that still carry the old reply are recognized, and flows with the new one are not.
```
Reason: the split is a correlation: 36 old-reply flows score F1 0.97 and 499 new-reply flows score 0.02 (A7c), and the old-reply flows
come earlier in the week. Source: N1.

### F-14 · should fix · l.104-106
**Current**
```latex
chrome-remotedesktop and adobe-updater change with the same clients and servers, xiaomi-tracking moves to a new server network, and nvidiagfe-services has a temporary dip because outlook's flows are assigned to it.
```
**Proposed**
```latex
chrome-remotedesktop and adobe-updater change with the same client fingerprints and server networks, and xiaomi-tracking moves to a new server network; nvidiagfe-services, in contrast, loses precision only for a few weeks, while outlook's flows are assigned to it.
```
Reason: a temporary dip is not a jump, which Sec. 1 defines as non-reverting. Source: N1.

### F-15 · should fix if F-6/F-7 accepted · l.30-32 (Fig. causes caption) · W50
**Current**
```latex
\caption{Share of the F1 lost in steps by cause: same clients and servers, collateral, client or server move, and unexplained. Rows: CESNET-TLS-Year22, CESNET-TLS-Year22 without the steps caused by the measurement artifact (Appendix~\ref{app:measurement}), and CESNET-QUICEXT-25.}
```
**Proposed**
```latex
\caption{Share of the F1 lost in steps by cause: same client fingerprint and server network, collateral, client or server move, and unexplained. Rows: CESNET-TLS-Year22, CESNET-TLS-Year22 without the steps caused by the measurement artifact (Appendix~\ref{app:measurement}), and CESNET-QUICEXT-25.}
```
- [W50 removed]: "...caused by the measurement artifacts...".
- The legend must match: change 'same clients & servers' in scripts/anatomy/p10_report_figs.py (l.102), then redraw fig_causes.
- For [W50 removed], the TLS row also needs p2 rerun without the week-50 steps (N27).

Sources: N11, N22.

### F-16 · optional · l.15-16 (extends the sentence; recommended with F-6)
**Current**
```latex
The same client fingerprints reach the same server networks, yet the model no longer recognizes their flows.
```
**Proposed**
```latex
The same client fingerprints reach the same server networks, yet the model no longer recognizes their flows: in most of these applications the server's packets change size at the step, or the flows move to new addresses within the same network.\footnote{Server packet sizes separate the flows after the step from those before it in 18 of 23 such applications on CESNET-TLS-Year22 and in all 15 on CESNET-QUICEXT-25, against 16--17\% and 6--9\% of applications at random weeks; on CESNET-TLS-Year22, 6 of 25 move to a new /24 within the same network.}
```
Reason: says what does change inside the class. The result replicates on both halves of the TLS applications and is calibrated against
placebo weeks (A2x). Do not claim "only the server changed": that did not replicate. Source: N11.

### F-17 · optional · l.41-42
**Current**
```latex
For example, when the traffic of ``docker-registry'' changed (Sec.~\ref{sec:cases}), many of its flows went to ``zotero'', whose step in the same week is classed as collateral.
```
**Proposed**
```latex
When the traffic of docker-registry changed (Sec.~\ref{sec:cases}), many of its flows went to zotero, whose step in the same week is classed as collateral.
```
Reason: avoids an illustrative example, and application names are unquoted everywhere else. Source: N1.

### F-18 · optional · l.53
**Current**
```latex
\subsection{Example Jump: Google Services Jump with a Change in Server Handshakes}
```
**Proposed**
```latex
\subsection{Google Services Jump with a Change in Server Handshakes}
```
Reason: a header should be a professional statement. Source: N1.

---

## G. Figures to re-upload to Overleaf (figs/)

Checked by md5 against the Overleaf baseline zip. Take the files from figs/anatomy/paper/.

| file | why | text change |
|---|---|---|
| fig_jumps.png | openx (not degraded on the final QUIC model) replaced by uber (2025-W14); training week removed from titles; axis titles (N15, N20) | none; caption still fits |
| fig_examples.png | x-axis titles (N20) | none |
| fig_stepmap.png | x-axis titles (N20) | none |
| fig_decomp.png | x-axis title (N20) | none |
| fig_causes.png | legend no longer clipped (N20) | none; redraw again if F-15 or [W50 removed] is accepted |

fig_cases.png and fig_feb17_hourly.png are identical to Overleaf; no upload needed. If [W50 removed] is accepted, regenerate the
table tab:anatomy (p12) and fig_causes after N27.

## H. Bibliography

1. **Merge new_refs.bib.** Upload results/reports/workbench/drafts/new_refs.bib to Overleaf and change main.tex l.173 to
   `\bibliography{refs_downloaded,new_refs}`, or append the file to refs_downloaded.bib.
   - B-2 needs rescorla2026ech and mucke2026discovering.
   - The Sec. 6-10 drafts cite 34 keys that exist only there (N8).
   - All 39 entries were verified as real (N8).
2. **Metadata fixes.** The exact BibTeX is in N8, "Corrected BibTeX".
   - rescorla2026ech: change @book to @techreport (RFC 9849) and fix the authors to "Rescorla, Eric and Oku, Kazuho and Sullivan, Nick
     and Wood, Christopher A.".
   - he2024dream: now published at CCS '25 (DOI 10.1145/3719027.3744792, pp. 978-992).
   - kolcun2021revisiting: published at TMA '21.
   - azizi2026maintaining: last author is "Gharakheili, Hassan Habibi".
   - Add the missing DOIs: cesnetdrift2025 10.48550/arXiv.2512.23762; deng2026proteus 10.14722/ndss.2026.230059; li2025revisiting
     10.14722/ndss.2025.240830; han2023owad 10.14722/ndss.2023.24830.
   - Cosmetic: the Unicode en dashes in `pages` fields of the Crossref-derived entries should be `--`.
3. **New entry, only if D-3 is accepted.** It is not in either bib; verify the DOI first.
   ```bibtex
   @inproceedings{allix2016androzoo, title={{AndroZoo}: Collecting Millions of {Android} Apps for the Research Community},
     author={Allix, Kevin and Bissyand{\'e}, Tegawend{\'e} F. and Klein, Jacques and Le Traon, Yves},
     booktitle={Proceedings of the 13th International Conference on Mining Software Repositories (MSR)}, publisher={ACM},
     year={2016}, pages={468--471}, doi={10.1145/2901739.2903508} }
   ```
4. **Optional.** Cite the dataset itself (luxemburk2025quicext, Zenodo 10.5281/zenodo.17249078; entry in N8) next to
   mucke2025waiting in Sec. 3.

## Findings dropped after checking, or not text edits

- **Fig. 1 caption (N1):** no change. With uber, the four QUIC steps fall in four different weeks (N15).
- **google-ads hostname split, Sec. 5.4 (N1/N9):** still holds on the final model (QS2 A3: changed hostnames 0.98 -> 0.62, unchanged
  0.97 -> 0.95). No change, even though google-ads is now classed collateral.
- **Taylor reject option (N8 #12):** the body numbers match. No change.
- **N11 header "Most Lost F1 Keeps ...":** "Most" is not supported (41.5-50%). F-6 uses N11's second option.
- **N16 "protocol" instead of "method" (Intro P4):** kept "method", the author's term.
- **N16 "candidate source" (Background):** N24 shows small budgets are practical in a lab. Downgraded to C-5, with a budget qualifier.
- **N1 undefined labels (app:measurement, app:robustness, app:cases):** not a text edit. They resolve when drafts/11_appendix.tex is
  merged.
- **N26 padding fragility, N9 robustness-table cell:** these belong in Limitations or the appendix (unapproved text; N29).
- **Outside scope:** the main.tex Conclusion (l.112 onward) still describes the NDSS MEDIC (last-layer refit, 33-52%), and D/F/G are
  still `\input`. Replace them with drafts/10_conclusion.tex and the new Secs. 6-9 when merging.
