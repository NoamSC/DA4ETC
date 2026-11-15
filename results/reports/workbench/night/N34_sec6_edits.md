# N34: Sec. 6 as minimal edits to "Examining Existing Global Adaptation Methods"

For the author, to accept or reject one at a time. Nothing in paper/ or in the drafts was changed.

- Base text: paper/sections/F - experimental_results.tex l.4-120, from the subsection heading to the line before
  "\subsection{When Global Adaptation Helps}". Every sentence not listed below stays word for word.
- **Current** is copied verbatim from that file (source line breaks joined with single spaces, except the table and the figure).
- Severity: **must fix** = wrong, stale or unsupported by docs/NUMBERS.md; **should fix** = overclaim, inconsistency or a writing rule;
  **optional** = addition.
- Numbers: TLS from NUMBERS A5b (eval rows, weeks 41-52) and A5 (never-changed apps), validity from A5d; QUIC from QS2 (A5c on
  source_final, never-changed p15) and A5d; LAME/SAR/SHOT from A5e. The prose stays number-free; the figure carries the numbers.
- Merge note (not an edit): with S6E-1 the subsection becomes a section, so l.1-2 (`\section{Experimental Results}`,
  `\label{sec:results}`) above it must go. `sec:results` belongs to the MEDIC results (drafts/07_medic.tex). The next subsection,
  "When Global Adaptation Helps" (`app:week10`), is outside this list.

## Sec. 6 (paper/sections/F - experimental_results.tex)

### S6E-1 · must fix · F - experimental_results.tex l.4-6
**Current**
```latex
\subsection{Examining Existing Global Adaptation Methods} \label{sec:adaptation} \label{sec:res_maint}
```
**Proposed**
```latex
\section{Unsupervised Adaptation Does Not Repair Model Degradation}
\label{sec:adaptation}
```
Reason: the author's heading. `sec:res_maint` is dropped: its only use is the old MEDIC footnote in main.tex l.237, which goes with the
MEDIC merge. Source: author, 15 Nov.

### S6E-2 · must fix · F - experimental_results.tex l.7-12
**Current**
```latex
We evaluate four global adaptation methods on the year-long TLS dataset. Three of the four adapt at test time without labels: AdaBN~\cite{li2018adabn} recalibrates the network's normalization statistics; TENT~\cite{wang2021tent} additionally tunes those layers' scale and shift by minimizing prediction entropy (Sec.~\ref{sec:detection}); and CoTTA~\cite{wang2022cotta} updates all parameters.
```
**Proposed**
```latex
We evaluate eight unsupervised adaptation methods on CESNET-TLS-Year22 and CESNET-QUICEXT-25. Three of them adapt at test time without labels: AdaBN~\cite{li2018adabn} recalibrates the network's normalization statistics; TENT~\cite{wang2021tent} additionally tunes those layers' scale and bias by minimizing prediction entropy; and CoTTA~\cite{wang2022cotta} updates all parameters.
```
Reason:
- The section runs eight methods on both datasets (fig_maintenance, NUMBERS A5b and QS2), not four on TLS.
- Full dataset names; "shift" -> "bias" (drift, never shift).
- `sec:detection` is in the old MEDIC section (D - MEDIC.tex l.111), which the new Sec. 7 replaces; no draft defines it.
Source: NUMBERS A5b, QS2 (A5c).

### S6E-3 · should fix · F - experimental_results.tex l.12-14
**Current**
```latex
The fourth, DANN~\cite{ganin2016dann}, retrains each week, aligning the reference week with the new unlabeled traffic using the reference week's labels.
```
**Proposed**
```latex
A fourth, DANN~\cite{ganin2016dann}, retrains each week, aligning the training week with the new unlabeled traffic using the training week's labels.
```
Reason: with eight methods, DANN is no longer "the fourth". One term per concept: Secs. 4-5 say "training week". Source: N4.

### S6E-4 · must fix · F - experimental_results.tex l.14-15
**Current**
```latex
Each strategy is scored on the same flows, and a method that acquires labels is not scored on the flows it acquired that week.
```
**Proposed**
```latex
Each method is scored on the same flows as the static model and uses no label from the weeks it adapts to, in training or in choosing a checkpoint. We count a difference as adaptation only when the method starts from the static model and adds no training on labeled flows, or when a matched control with the same start, training budget and checkpoint rule, but no adaptation, is run.
```
Reason: no method in this section acquires labels (that clause was for the MEDIC rows of the old table). The A5d validity rule must be
stated so that the flags below make sense. The wording lets Proteus fail the rule (it adds labeled training each week), as A5d does.
"DANN as run" (checkpoint chosen on the scored rows) is excluded. Source: NUMBERS A5d; N2 (MED, S6-1).

### S6E-4b · must fix · F - experimental_results.tex l.14-15 (clearer rewrite of S6E-4, which you declined as unclear)
**Current**
```latex
Each strategy is scored on the same flows, and a method that acquires labels is not scored on the flows it acquired that week.
```
**Proposed**
```latex
Every method is scored on the same flows as the static model and never sees labels from the weeks it adapts to. We count a method's gain as adaptation only if it starts from the static model and trains on no new labels, or if we also ran the same method without its adaptation step and the gain survives.
```
Reason: same content as S6E-4, in plain words. Source: NUMBERS A5d.

### S6E-5 · must fix · F - experimental_results.tex l.15-18
**Current**
```latex
Table~\ref{tab:maint} reports macro-$F_1$ over the whole year and the final quarter, together with the static-to-weekly-retrain gap recovered (static model 0\%, weekly retrain 100\%); Fig.~\ref{fig:maint} shows the week-by-week trajectories.
```
**Proposed**
```latex
Fig.~\ref{fig:maint} shows the weekly macro-F1 of each method.
```
Reason: the table goes (S6E-16). Its anchors are stale (weekly retraining 0.930/0.935 is the old checkpoint picked on the test week;
the corrected anchor is 0.916). "macro-F1" as spelled in Secs. 3-4. Source: NUMBERS A5b, Protocol.

### S6E-6 · must fix · F - experimental_results.tex l.20-22
**Current**
```latex
Among the zero-label rows, the test-time methods TENT and CoTTA tie or hurt the static model\footnote{Sorting each batch by application rather than shuffling collapses TENT and CoTTA further, so batch composition does not explain it.}.
```
**Proposed**
```latex
On both datasets, the test-time methods TENT and CoTTA fall below the static model.
```
Reason:
- "zero-label rows" are table rows (S6E-16).
- "tie" is wrong: both are below static on both datasets (TLS 0.595 and 0.557 vs 0.625; QUIC 0.399 and 0.384 vs 0.655).
- The sorted-batch result is not in NUMBERS and was not rerun on the current models; the footnote is cut.
Source: NUMBERS A5b, QS2 (A5c).

### S6E-7 · must fix · F - experimental_results.tex l.23-28
**Current**
```latex
AdaBN, which makes no learning update, stays close to it, and DANN barely moves, tracking the static model week by week\footnote{DANN's one clear gain comes from a single evaluation whose window crosses the week-10 measurement event, where every application's features drifted at once; that globally-drifted regime is the one case global alignment helps, and it is analyzed in Appendix~\ref{app:week10}}.
```
**Proposed**
```latex
AdaBN, which makes no learning update, stays close to it, and DANN barely moves, tracking the static model week by week. On CESNET-TLS-Year22, DANN trains from scratch rather than from the static model, and we did not run its control without the adversarial loss, so we do not count its small gain there as adaptation.
```
Reason:
- The main sentence holds: AdaBN TLS 0.628 vs 0.625, QUIC 0.642 vs 0.655; DANN TLS 0.646, QUIC 0.638.
- The footnote rests on the week-1 DANN control, which is archived (old backbone, forward accuracy). It is dropped, as the brief requires.
  It also uses internal shorthand ("week-10").
- A5d flags TLS DANN: it starts from scratch and has no lambda-0 control. On QUIC it is valid (adversarial loss -0.005 vs lambda 0).
Source: NUMBERS A5b, A5d, QS2 (A5c); N2 (HIGH, S6-3).

### S6E-8 · should fix · F - experimental_results.tex l.28-30
**Current**
```latex
Self-training \cite{chen2025drift} does worse, it trains on pseudo-labels only for the flows the model is already confident about, but a drifted application is exactly where the model is least confident, so those flows never get pseudo-labeled.
```
**Proposed**
```latex
Self-training \cite{chen2025drift} does worse. It trains on pseudo-labels only for the flows the model is already confident about, but a drifted application is where the model can be least confident, so those flows may never get pseudo-labeled.
```
Reason: we did not measure the model's confidence on drifted applications or which flows get pseudo-labeled, so "exactly" and
"never" overclaim the mechanism. Also fixes the comma splice. "Does worse" holds on both datasets (TLS 0.602, QUIC 0.635, both
below AdaBN and DANN). Source: NUMBERS A5b, QS2; BRIEF (no overclaimed mechanisms).

### S6E-9 · must fix · F - experimental_results.tex l.31-33
**Current**
```latex
Self-training therefore reinforces the applications that did not move and fails to adapt to the ones that did, and the retrained boundaries can push further into the moved applications' regions.
```
**Proposed**
```latex
Its matched control, the same fine-tuning on labeled flows of the training week, stays level with the static model on both datasets, so the loss comes from the adaptation.
```
Reason: "reinforces the applications that did not move" is contradicted on TLS, where self-training lowers never-changed apps
(mean dF1 -0.026, A5). The boundary clause was not measured. The control result is what A5d supports: TLS 0.622 vs static 0.625
(self-training 0.602); QUIC 0.654 vs 0.655 (self-training 0.635). Source: NUMBERS A5, A5d, QS2.

### S6E-10 · should fix · F - experimental_results.tex l.34-37
**Current**
```latex
DroidEvolver++ \cite{xu2019droidevolver,kan2021investigating} does worse still, because a jumped application comes to resemble a different one more than its own former self, so its self-labeled updates reinforce the error and its online-model pool degrades from the first week
```
**Proposed**
```latex
DroidEvolver++ \cite{xu2019droidevolver,kan2021investigating} does worse still: its self-labeled updates reinforce the errors on drifted applications, and its online-model pool degrades from the first week
```
Reason: that a jumped application "comes to resemble a different one more than its own former self" was not measured. That the updates
cause the collapse is measured (the frozen-pool control, S6E-11). "Does worse still" holds: TLS 0.154, QUIC 0.366. Source: NUMBERS
A5b, A5d, QS2.

### S6E-11 · should fix · F - experimental_results.tex l.37-42 (footnote)
**Current**
```latex
\footnote{We run it at its published thresholds and also vary the aging bar and the pseudo-label acceptance criteria, and none helps. With self-updating disabled the same pool stays near the static model all year. We infer that the damage comes from the self-labeled updates, whose labels on drifted flows are correct under a third of the time.}.
```
**Proposed**
```latex
\footnote{With self-updating disabled, the same pool stays far above the updated pool on both datasets, though below the static model, so the damage comes from the self-labeled updates.}.
```
Reason:
- "near the static model" is not right: on the same rows the frozen pool scores 0.572 vs 0.634 static (TLS) and 0.632 vs 0.655 (QUIC);
  the updated pool scores 0.157 and 0.366.
- "correct under a third of the time" is not in NUMBERS. It is the overall pseudo-label accuracy (0.278) of the July sweep, not the
  accuracy on drifted flows.
- The threshold sweep (job 692643) is not in NUMBERS, and its outputs are archived (archive/results/inference_repro/de_config_sweep_*).
  **Author:** restore its first sentence if you accept the archived sweep.
Source: NUMBERS A5d (TLS and QUIC DroidEvolver++ rows); N2 (LOW, S6-2).

### S6E-12 · must fix · F - experimental_results.tex l.42-45
**Current**
```latex
Robustness acquired at training time, as UniAlign \cite{wang2026unialign} acquires it, gains little here: it may cover only the variation the training week already contains, so a jump that happens afterward can fall outside it.
```
**Proposed**
```latex
Robustness acquired at training time, as UniAlign \cite{wang2026unialign} acquires it, does not help here: it may cover only the variation the training week already contains, so a jump that happens afterward can fall outside it. On CESNET-TLS-Year22, UniAlign trains from scratch rather than from the static model and falls below it, and its control, the same recipe without the alignment loss, shows that both the recipe and the alignment lower it. On CESNET-QUICEXT-25, it starts from the static model and stays level with both the static model and its control.
```
Reason: UniAlign gains nothing. TLS: 0.559 vs 0.625; its alpha-0 control is 0.591, so the from-scratch recipe costs -0.034 and the
alignment a further -0.033. QUIC: 0.654 vs 0.655, control 0.653. A5d requires the TLS flag (start differs) to be stated. Source:
NUMBERS A5b, A5d, QS2.

### S6E-13 · must fix · F - experimental_results.tex insert after l.45 ("...can fall outside it.")
**Proposed**
```latex
Continuous unsupervised fine-tuning, as in Proteus \cite{deng2026proteus}, falls below the static model on both datasets. On CESNET-TLS-Year22, it also trains on labeled flows of the training week every week, and we did not run its control without adaptation; on CESNET-QUICEXT-25, it falls below that control as well.
```
Reason: Proteus is in the figure and the old table but not in the text. A5d flags it on TLS (100 epochs a week with week-16 labeled
rows, no source-only control). TLS 0.567 vs 0.625; QUIC 0.363 vs its same-steps source-only control 0.590 vs static 0.655. Source:
NUMBERS A5b, A5d, QS2.

### S6E-14 · must fix · F - experimental_results.tex l.45-48
**Current**
```latex
Detection-triggered retraining (MFWDD \cite{mfwdd2024}) does help, timing five full retrains over the year by a global feature-drift signal to recover $3\%$ of the gap, but at the cost of retraining the whole model from scratch each time.
```
**Proposed**
```latex
On CESNET-QUICEXT-25, where every method meets this rule, neither a method nor its control beats the static model, and every method falls with the static model in the week the Google services jump (Sec.~\ref{sec:feb17}).
```
Reason:
- MFWDD is not in NUMBERS: "3%" comes from the old table, whose own comment gives +6% for the reproducible run. It retrains on labeled
  flows, so it is not unsupervised adaptation. Related Work cites mfwdd2024 (STATUS).
- The QUIC result is missing from the text. Every QUIC comparison meets the A5d rule. No method or control is above static over the
  last 12 weeks (static 0.655; best method AdaBN 0.642; best control self-training 0.654). Every method drops in 2025-W08
  (fig_maintenance).
Source: NUMBERS A5d, QS2; N2 ("Checked and consistent").

### S6E-15 · should fix · F - experimental_results.tex insert after l.48, new paragraph
**Proposed**
```latex
Adaptation also lowers the F1 of applications that never changed (Appendix~\ref{app:neverchanged}). On CESNET-TLS-Year22, every method leaves them below the static model, although for UniAlign, Proteus and DANN part of this may come from their training rather than from adaptation. On CESNET-QUICEXT-25, AdaBN, TENT, CoTTA, DroidEvolver++ and Proteus lower them beyond their controls, while self-training, UniAlign and DANN lower them about as much as their controls do.
```
Reason: the approved intro (l.20) says that most of these methods "lower the F1 of those that did not" jump and points to
`sec:adaptation`. The old text never shows it.
- TLS: every never-changed mean is below 0 (A5).
- QUIC (p15): AdaBN -0.023, TENT -0.170, CoTTA -0.197 (control = static); DroidEvolver++ -0.259 vs -0.012; Proteus -0.281 vs -0.078;
  self-training -0.002 vs -0.002; UniAlign -0.000 vs -0.001; DANN -0.040 vs -0.033 / -0.042.
- `app:neverchanged` is in drafts/11_appendix.tex.
Source: NUMBERS A5, QS2, A5d.

### S6E-16 · optional · F - experimental_results.tex insert after S6E-15
**Proposed**
```latex
Output-only correction (LAME) and robust test-time adaptation (SAR), both designed to keep test-time adaptation from degrading the model, also lower these applications below the static model on both datasets, and source-free adaptation (SHOT) falls far below its matched control on CESNET-QUICEXT-25 \needcite{LAME: Boudiaf et al., CVPR 2022; SAR: Niu et al., ICLR 2023; SHOT: Liang et al., ICML 2020}.
```
Reason: three methods built to avoid this harm do not avoid it. Never-changed apps: LAME TLS -0.004 [-0.008, -0.001], QUIC -0.020
[-0.034, -0.007]; SAR TLS -0.021, QUIC -0.051. SHOT macro-F1 0.230 vs its control 0.630. TLS covers weeks 41-52 only. Needs three
bib entries (boudiaf2022lame, niu2023sar, liang2020shot): none is in refs_downloaded.bib or new_refs.bib. Source: NUMBERS A5e; N25, N29.

### S6E-17 · must fix · F - experimental_results.tex l.50-57
**Current**
```latex
We run the entire protocol on a second classifier architecture, a recurrent classifier in the style of FS-Net~\cite{liu2019fsnet}, MEDIC affects it the same way. Overall, the repair quality holds across both backbones and recovers $33$--$52\%$ of the distance between the static model and weekly retraining while paying a cumulative $0.13$--$0.39\%$ (degraded-apps to all-apps) of the 8.28M labels a single weekly retrain consumes, over the 36-week horizon (Sec.~\ref{app:kchoice} places a from-scratch retrain on the same testbed-label axis).
```
**Proposed** (delete)
```latex
```
Reason: this paragraph is about MEDIC, not adaptation. Its numbers are from the NDSS MEDIC (last-layer refit, old anchors), not R1.
FS-Net is appendix-only (Protocol). It also says "classifier". The MEDIC results are in drafts/07_medic.tex. Source: NUMBERS
Protocol, R1.

### S6E-18 · must fix · F - experimental_results.tex l.59-109 (Table tab:maint)
**Current**
```latex
\begin{table*}[t]
\caption{A year of temporal DA on encrypted-traffic classifiers.}
\label{tab:maint}
\centering\footnotesize\setlength{\tabcolsep}{4pt}
% Single-panel layout: the multimodal \cite{luxemburk2023tls} and FS-Net \cite{liu2019fsnet}
% classifiers run horizontally. Classifier-independent columns (Method, Response family,
% Handles application-distribution drift, Needs full retrain) are one column each; the four
% classifier-dependent metrics (Labels, Whole-year macro-F1, Final-quarter macro-F1, Gap
% closed) each split into two subcolumns MM (Multimodal) | FS (FS-Net). Blank FS cells mark
% the four methods run only on the multimodal backbone.
% NaN rows pending: Detection-triggered (MFWDD) -- not yet run on new backbone.
% Continuous unsup. fine-tuning (Proteus): FILLED from proteus_w16 (36/36 weeks, jobs 687400+689780, verbatim deng2026proteus code).
%   whole 0.634 / FQ 0.512, gap -26% scored vs anchors static 0.573 / retrain 0.806 (the values every multimodal JSON uses;
%   NOT the 0.625/0.840 noted below -- audit flagged those as inconsistent with the computed JSONs). Negative transfer, on-thesis.
%   Week 44 is a genuine Proteus single-class collapse (F1~0), kept honestly; it lowers whole-year ~0.017 but not FQ/gap.
% std filled (B=1000 eval-bootstrap; degraded-apps/all-apps via k2 preds). Point estimates final; corrected oracle FQ=0.935, diagonal 36/36.
% MM "Retrain weekly" std = B=1000 eval-bootstrap over the 36 full diagonal npz (results/inference_repro/weekly_retrain_diagonal),
%   same protocol as the other MM rows; point est reproduces 0.930/0.935 exactly. whole +-0.0004->0.000, FQ +-0.0008->0.001.
%   Single-seed oracle (seed 42, 100ep/wk), so no seed std -- eval-bootstrap only. Source: results/critics_repro/oracle_bootstrap_std.json.
% FS-Net "Retrain weekly" is a genuine weekly FULL-NETWORK retrain (train FS-Net from scratch per week 17-52, source recipe
%   frac=0.25/30ep, diagonal eval; job 692386, results/inference/fsnet_weekly_retrain_diagonal). Anchor = whole 0.878/FQ 0.879
%   (fsnet_fullretrain_anchor.json), REPLACING the old head-refit oracle 0.845/0.816. Every FS-Net gap-closed is re-anchored on FQ=0.879.
%   Labels 430M = same full-week train budget as the MM column. MFWDD FS ($\sim$17M) = 2 full retrains (fires wk 17,21); its FS whole/FQ/gap
%   are \PH pending the held-forward chains (job 692586). FS Proteus from proteus_fsnet_w16 (36/36); FS open-set/prototype rebudgeted to
%   K=24 ~47k ~= MEDIC - all apps (fsnet_wetried_repairs_wide.json). MM open-set/prototype still at ~5k. MFWDD MM row now the REPRODUCIBLE
%   held-forward number 0.694/0.586/+6% (compute_empty_maint_cells, fires 5x wk 17/19/24/27/29), NOT the old idealized 0.818/0.866/+78%.
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llccc rr rr rr rr@{}}
\toprule
 & \shortstack{Response\\family} & \shortstack{Corrects for\\application-\\dist.\ drift} & \shortstack{Requires\\full retrain} & \shortstack{Labels\\collected} & \multicolumn{2}{c}{\shortstack{Weekly labels\\total (per app)}} & \multicolumn{2}{c}{\shortstack{Whole-year\\macro-$F_1$}} & \multicolumn{2}{c}{\shortstack{Final-quarter\\macro-$F_1$}} & \multicolumn{2}{c}{\shortstack{Gap\\closed}} \\
\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}
Method & & & & & Multimodal & FS-Net & Multimodal & FS-Net & Multimodal & FS-Net & Multimodal & FS-Net \\
\midrule
Static model & Baseline & -- & No & -- & 0 & 0 & $0.727\pm0.001$ & $0.645\pm0.018$ & $0.625\pm0.002$ & $0.534\pm0.009$ & -- & -- \\
Retrain weekly & Retraining & Yes & Yes & per flow & 8.28M (46k) & 8.28M (46k) & $0.930\pm0.000$ & $0.878\pm0.003$ & $0.935\pm0.001$ & $0.879\pm0.008$ & 100\% & 100\% \\
Detection-triggered retrain \cite{mfwdd2024} & Detection-triggered retraining & No & Yes & per flow & $\sim$960k ($\sim$5.3k) & $\sim$330k ($\sim$1.8k) & $0.718\pm0.001$ & $0.679\pm0.019$ & $0.635\pm0.002$ & $0.562\pm0.010$ & $+3\%$ & +8\% \\
AdaBN \cite{li2018adabn} & Label-free adaptation & No & No & -- & 0 & 0 & $0.732\pm0.001$ & $0.655\pm0.018$ & $0.628\pm0.002$ & $0.544\pm0.012$ & +1\% & +3\% \\
TENT \cite{wang2021tent} & Label-free adaptation & No & No & -- & 0 & 0 & $0.709\pm0.001$ & $0.647\pm0.018$ & $0.595\pm0.002$ & $0.536\pm0.011$ & $-10\%$ & +1\% \\
CoTTA \cite{wang2022cotta} & Label-free adaptation & No & No & -- & 0 & 0 & $0.683\pm0.001$ & $0.335\pm0.036$ & $0.557\pm0.002$ & $0.200\pm0.022$ & $-22\%$ & $-97\%$ \\
DANN \cite{ganin2016dann} & Label-free adaptation & No & Yes & -- & 0 & 0 & $0.740\pm0.001$ & $0.669\pm0.017$ & $0.641\pm0.002$ & $0.559\pm0.011$ & +5\% & +7\% \\
Self-training \cite{chen2025drift} & Label-free adaptation & No & No & -- & 0 & 0 & $0.703\pm0.001$ & $0.652\pm0.018$ & $0.602\pm0.002$ & $0.542\pm0.010$ & $-7\%$ & +2\% \\
DroidEvolver++ \cite{kan2021investigating} & Label-free adaptation & No & No & -- & 0 & 0 & $0.295\pm0.001$ & $0.237\pm0.022$ & $0.154\pm0.001$ & $0.137\pm0.004$ & $-152\%$ & $-115\%$ \\
UniAlign \cite{wang2026unialign} & Label-free adaptation & No & Yes & -- & 0 & 0 & $0.658\pm0.001$ & $0.649\pm0.018$ & $0.559\pm0.002$ & $0.537\pm0.011$ & $-21\%$ & +1\% \\
Continuous unsup.\ fine-tuning \cite{deng2026proteus} & Label-free adaptation & No & No & -- & 0 & 0 & $0.634\pm0.001$ & $0.523\pm0.014$ & $0.512\pm0.001$ & $0.424\pm0.006$ & $-36\%$ & $-32\%$ \\
Open-set--triggered repair \cite{scheirer2013openset} & Open-set recognition & No & No & per app & $\sim$100 ($\sim$0.5) & 895 (5) & $0.665\pm0.012$ & $0.654\pm0.014$ & $0.598\pm0.008$ & $0.568\pm0.007$ & $-9\%$ & +10\% \\
Prototype (NCM) few-shot repair & Active learning & Yes & No & per app & $\sim$100 ($\sim$0.5) & 900 (5) & $0.680\pm0.011$ & $0.652\pm0.014$ & $0.623\pm0.008$ & $0.565\pm0.008$ & $-1\%$ & +9\% \\
\textbf{MEDIC - all apps (ours)} & Few-shot (ours) & Yes & No & per app & 900 (5) & 1,020 (5.7) & $\mathbf{0.808}\pm0.001$ & $\mathbf{0.696\pm0.008}$ & $\mathbf{0.786}\pm0.002$ & $\mathbf{0.647\pm0.006}$ & +52\% & +33\% \\
\textbf{MEDIC - degraded apps (ours)} & Few-shot (ours) & Yes & No & per app & 305 (1.7) & 221 (1.2) & $\mathbf{0.788}\pm0.001$ & $\mathbf{0.715\pm0.010}$ & $\mathbf{0.757}\pm0.002$ & $\mathbf{0.656\pm0.007}$ & +43\% & +35\% \\
\bottomrule
\end{tabular}}
\end{table*}
```
**Proposed** (delete)
```latex
```
Reason:
- Stale numbers:
  - The weekly-retraining anchor is 0.930/0.935; the corrected anchor is 0.916.
  - The Proteus FQ is 0.512; A5b gives 0.567.
  - The DANN FQ is 0.641; A5b gives 0.646.
  - UniAlign, DANN and Proteus carry no A5d flags.
  - The MEDIC and MFWDD rows are from the NDSS version.
  - There are no QUIC numbers.
- The FS-Net columns are appendix-only.
- The table reads out numbers that fig_maintenance now carries (author's rule).
Source: NUMBERS A5b, A5d, Protocol.

### S6E-19 · should fix · F - experimental_results.tex l.111-114
**Current**
```latex
\begin{tcolorbox}[mybox] \textbf{Takeaway.} On the year of TLS traffic, standard DA and prior ETC methods gain little over the static classifier. \end{tcolorbox}
```
**Proposed** (delete)
```latex
```
Reason: no takeaway sentences (BRIEF). It also says "classifier" and covers TLS only. Source: BRIEF, draft-review-patterns.

### S6E-20 · must fix · F - experimental_results.tex l.116-120 (Figure fig:maint)
**Current**
```latex
\begin{figure}[t]\centering
\includegraphics[width=\linewidth]{fig_maintenance_p2_family.png}
\caption{\textbf{Temporal DA methods on a year-long encrypted-traffic dataset.} Macro-$F_1$ per week for each temporal DA method on the multimodal classifier (Table~\ref{tab:maint}).}
\label{fig:maint}
\end{figure}
```
**Proposed**
```latex
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{fig_maintenance.png}
\caption{Weekly macro-F1 of the static model and eight unsupervised adaptation methods on each dataset. The dashed line (left, final weeks) is weekly retraining with every flow labeled.}
\label{fig:maint}
\end{figure*}
```
Reason: the old figure (8 Aug) is stale. It shows TLS only, plots MEDIC and open-set rows, has no Proteus line, and uses the old
weekly-retraining anchor. figs/anatomy/paper/fig_maintenance.png is redrawn from A5b and QS2. Its panel titles are the dataset
names, so the caption does not repeat them, and it describes only what is seen. Two panels, so figure*. Source: NUMBERS A5b, QS2;
N2 (LOW, caption).

## Figures and tables

- **fig:maint**: replace paper/figs/fig_maintenance_p2_family.png with figs/anatomy/paper/fig_maintenance.png (copy into paper/figs/;
  move the old PNG to archive/paper/figs/ with git mv). It becomes a two-column figure*.
- **tab:maint**: removed. It is still referenced outside this list, from text the new sections replace: F l.167, l.193 and l.276
  (ablations, choice of K, second task) and main.tex l.237-239 (old MEDIC footnote, which also cites `sec:res_maint`). Drop or
  repoint these when the drafts of Secs. 7-9 and the appendix are merged, or LaTeX shows "??".
