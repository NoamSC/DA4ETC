# N24: lab cost model (N10 b9) and the MEDIC budget claims (c4, c7)

## What was run
- `scripts/anatomy/p23_lab_cost.py` -> `results/anatomy/paper/p23_lab_cost.json` (CPU, SLURM job 1205503, rc 0, 6 min; earlier
  1205340/1205399/1205479 were the same script before fixes: a py3.8 dict merge, a degenerate rate statistic, two added fields).
- It replays the exact recording draws of the repair runs (seed 0; `lab_labels.record_app`, same RNG keys) and describes every
  session. Check: TLS weekly totals equal the logged runs (`points_dense_gpu/*_s0.json` per_recording_week_log) in all 36 weeks for
  all 7 budgets (asserted); QUIC equals `quic/repair/supply.json` for K=5, 100, max (asserted; K=25 has no logged total).
- Device rate: every released flow of CESNET-TLS-Year22 weeks 20/30/40 (train+test, 30.3M flows, 6.9M client-days of the 180 apps).
  Per (SRC_IP, app, day): flows and active 5-minute bins; per app, rate = flows / (5 x active bins), pooled over client-days.
  Median app 0.36 flows per minute of use (p10-p90 0.25-1.09). Use time is rounded up to 5 min, so this rate is a lower bound and
  the device-hours are an upper bound; the table also gives device-hours at 1 flow/min (scripted use). CESNET-QUICEXT-25 has no
  client addresses, so its device-hours use the TLS median rate (assumption).
- fig_repair: old PNG copied to `archive/figs/anatomy/paper/fig_repair.2026-11-15_before_N24_reflines.png`; `p10_report_figs.py`
  `ref_lines()`/`repair()`/`quic_repair()` edited (labels only); redrawn with `p10_report_figs.py repair`.

## Findings
1. **Five flows per application is a real lab session.** 180 sessions/wk (one per app); 74% (TLS) / 73% (QUIC) are one client to one
   server network on one day; median 14 device-minutes each (5 at 1 flow/min); 15-39 device-hours/wk for all of TLS, 4-11 for QUIC.
   Bank at the last scored week: 58k rows (TLS), 15k (QUIC).
2. **The 88% budget is not a lab session.** K=1000 x 4 sessions: 196,092 labels/wk = 71% of the weekly recording pool (pool = 10% of
   the 30% test split = 3% of the released week). 99% of sessions are widened to "any client, same server network, whole week";
   56% of the four sessions come back empty (an earlier session already took that network's flows), so 1.7 non-empty sessions per
   app, median 729 flows each, spanning a median 317 distinct clients (430 client-days). Median app gets 452 labels/wk (p90 4,000),
   i.e. most of what it has in the pool. Lab cost: 3,268-7,629 device-hours/wk (19-45 devices running around the clock); bank 7.05M
   rows. The diversity (hundreds of clients per app per week) is what a lab cannot easily reproduce, not only the hours.
3. Already at 17k/wk (K=100, fine-tune 66%), 73% of sessions are widened to any client (median 65 clients per session).
   One-client-one-day sessions hold up only to about 25 flows (30%).
4. QUIC "every pool flow" (K=max) = 96% of the pool, sessions span a median 43 TLS-extension fingerprints; 1,285-3,582 device-h/wk.
5. **Claims affected (c4):** fig_medic "every app, a few flows each" is true only at the smallest budgets, not for MEDIC as defined in
   S7-3 (from scratch, the 88% budget). Draft S7-6 "four recorded sessions of up to a thousand flows per application" is the request,
   not what is recorded (1.7 non-empty, hundreds of clients each). S7-2's "one client reaching one server network on one day, since a
   lab captures an application from a few devices" holds for 74% of sessions at five flows and 1% at the 88% budget.
   Verdict: b9 partially confirms "MEDIC is practical": yes at the small budgets (about half the gap); the 84-88% points are an upper
   bound of lab labels, not a lab protocol.
6. **fig_repair (c7), implemented.** The solid line is now named inside each panel ("weekly retraining, every flow labeled" left;
   "fine-tuning, every pool flow labeled" right) and dropped from the shared legend (legend now: four heads + DANN + no update).
   The redraw also picks up files already on disk: the CESNET-QUICEXT-25 from-scratch points at K=5/25/100 (3 seeds, 0.463 / 0.495 /
   0.532; files landed 15 Nov), so the y-axis lower edge moved from 0.5 to 0.45 (set to show every point). QUIC from scratch at
   K=max is still seed 0 (0.817; seeds 1-2 = jobs 1203286/1203287 running): rerun `p10_report_figs.py repair` when they land.
   No data changed.

## Proposed table (Sec. 7 or appendix; BRIEF style)
```latex
% PARA S7-T2 | plan: what each weekly label budget means for a lab: sessions, their size and spread, device time, bank | sources: results/anatomy/paper/p23_lab_cost.json (N24); NUMBERS R1, QS2 R4 | replaces: new (N10 b9)
\begin{table}[t]\centering\small
\caption{What each weekly label budget asks of a lab: labels per week, the share of the week's recording pool they cover, the
share of sessions with one client on one day, the median number of clients in a session, device-hours per week at one flow per
minute and at the measured rate, the bank at the last scored week, and macro-F1 over the last 12 weeks.}
\label{tab:labcost}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrrrrl}
\toprule
flows $\times$ sessions & labels/wk & pool & one client, one day & clients & device-h/wk & bank & macro-F1 \\
\midrule
\multicolumn{8}{l}{CESNET-TLS-Year22} \\
5 $\times$ 1 & 890 & 0.3\% & 74\% & 1 & 15--39 & 58k & 0.782 fine-tune \\
25 $\times$ 1 & 4.4k & 1.9\% & 30\% & 1 & 73--189 & 180k & 0.804 fine-tune \\
100 $\times$ 1 & 17k & 6.8\% & 6\% & 65 & 276--717 & 613k & 0.818 fine-tune \\
1000 $\times$ 1 & 94k & 36\% & 1\% & 205 & 1.6k--3.9k & 3.4M & 0.869 from scratch \\
1000 $\times$ 4 & 196k & 71\% & 1\% & 317 & 3.3k--7.6k & 7.1M & 0.880 from scratch \\
\midrule
\multicolumn{8}{l}{CESNET-QUICEXT-25} \\
5 $\times$ 1 & 246 & 0.3\% & 73\% & 1 & 4--11 & 15k & 0.701 last layer \\
100 $\times$ 1 & 3.8k & 5.2\% & 23\% & 3 & 64--177 & 119k & 0.729 fine-tune \\
all $\times$ 1 & 77k & 96\% & 0.4\% & 43 & 1.3k--3.6k & 2.3M & 0.847 fine-tune \\
\bottomrule
\end{tabular}}
\end{table}
```
Notes for the author: "clients" = median distinct clients in a non-empty session (QUIC: TLS-extension fingerprints, each many
devices); 1000 x 4 has 1.7 non-empty sessions per app (the others find their server network already recorded); QUIC device-hours
assume the TLS rate; macro-F1 = R1 (3 seeds, frozen prior; 25 x 1 fine-tune 0.8037 = 61% is from the fig_repair JSONs, not yet in R1)
and QS2 R4. Gap closed (TLS): 54 / 61 / 66 / 84 / 88%.

## Proposed paragraph (Sec. 7.3 "Realism of the Emulated Lab", after S7-11, or appendix)
```latex
% PARA S7-11b | plan: translate budgets into lab work; five flows/app = one short single-device session per app, under two device-days a week; the large budgets widen sessions to every client of a server network over the week and label most of each app's weekly flows in the sample: hundreds of clients per app, thousands of device-hours, a bank of millions; so small budgets = what a lab sustains, large = upper bound of lab labels | sources: p23_lab_cost.json (N24), Table tab:labcost | replaces: new (N10 b9)
Table~\ref{tab:labcost} translates each weekly budget into recording work. At five flows per application, a recording is what a
lab can do: one session per application, most of them from one client to one server network on one day, about a quarter of an
hour of use each, and under two device-days a week for all applications. The budgets behind the largest gains are of another
kind. There the emulation runs out of single-client sessions, widens each session to every client that reached the same server
network during the week, and labels most of each application's weekly flows in our sample. Reproducing them would take hundreds
of distinct clients per application and thousands of device-hours a week, and the bank grows to millions of flows. We therefore
read the small budgets as what a lab can sustain and the largest ones as an upper bound on what lab labels recover.
```

## Proposed wording fixes (c4; drafts/07_medic.tex, p10 medic())
- fig_medic box (`p10_report_figs.py` medic(), line `('Record', 'every app,\na few flows each')`): -> `('Record', 'every app,\nin sessions')`.
  Not implemented (fig_medic is not in my scope; one-line change + `p10_report_figs.py medic`).
- S7-6 first sentence: "With four recorded sessions of up to a thousand flows per application each week, MEDIC closes 88\% of the
  gap" -> "When most of each application's weekly flows in our sample are labeled (Table~\ref{tab:labcost}), MEDIC closes 88\% of
  the gap on CESNET-TLS-Year22 (Fig.~\ref{fig:repair}), far more than the best unsupervised method closes."
- S7-2: keep "A recording comes in sessions, one client reaching one server network on one day", but cut the reason clause
  "since a lab captures an application from a few devices rather than from all of its users" (false for the 88% budget), or end the
  sentence with "; larger budgets widen a session to more clients (Sec.~\ref{sec:results})".
- S7-12 (fewer labels): consistent; optional: "Recording five flows per application a week, about a quarter of an hour of use per
  application, and fine-tuning already closes about half of the CESNET-TLS-Year22 gap".
- fig_repair legend "from scratch, 4 sessions per app" -> "from scratch, up to 4 sessions per app" (nominal 4, 1.7 non-empty).
  Not implemented (author decision with c4).
- Author decision (c3/c4): whether the headline (abstract "up to 88%") stays as lab labels or is stated as an upper bound.

## fig_repair caption (c7; S7-F2)
"Macro-F1 over the last 12 weeks against lab labels per week (log scale) when retraining only the last layer, fine-tuning, or
training from scratch. Horizontal lines: no update (dashed), unsupervised DANN \cite{ganin2016dann} (dotted), and, solid, weekly
retraining with every flow of the week labeled, not lab labels (left), or fine-tuning on every flow of the recording pool, the
rightmost fine-tuning point (right). Left: CESNET-TLS-Year22. Right: CESNET-QUICEXT-25."
S7-5 already names the right-panel reference "fine-tuning the source model on the same flows"; no change needed there.

## NUMBERS block for the orchestrator
```
## R7. Lab cost model (N10 b9; 2026-11-15, N24)
Script scripts/anatomy/p23_lab_cost.py -> results/anatomy/paper/p23_lab_cost.json (CPU job 1205503). Replays the seed-0 recording
draws of the repair runs (TLS: exact weekly match to points_dense_gpu logs, 7 budgets x 36 weeks; QUIC: matches supply.json).
Pool = 10% of the test split = 3% of the released week (TLS 283,821 rows/wk, weeks 17-52; QUIC 80,667). Device rate: CESNET-TLS-Year22
weeks 20/30/40, all released flows, per app flows / (5 x active 5-min bins) pooled over client-days: median app 0.36 flows/min of use
(p10-p90 0.25-1.09); device-hours given at 1 flow/min and at the measured rate (an upper bound); QUIC uses the TLS rate (assumed).
| budget (K flows x S sessions/app) | labels/wk | share of pool | sessions one client one day | median clients / non-empty session | device-h/wk (1/min - measured) | bank at last scored week |
| TLS 5 x 1 | 890 | 0.3% | 74% | 1 | 15 - 39 | 58,168 |
| TLS 25 x 1 | 4,354 | 1.9% | 30% | 1 (7 client-days) | 73 - 189 | 179,842 |
| TLS 100 x 1 | 16,586 | 6.8% | 6% | 65 | 276 - 717 | 613,416 |
| TLS 1000 x 1 | 94,309 | 36% | 0.8% | 205 | 1,572 - 3,855 | 3,393,007 |
| TLS 1000 x 4 (88% headline) | 196,092 | 71% | 0.9% of non-empty | 317 | 3,268 - 7,629 | 7,053,224 |
| TLS max x 4 | 254,342 | 90% | 0.6% | 205 | 4,239 - 9,619 | 9,150,213 |
| QUIC 5 x 1 | 246 | 0.3% | 73% | 1 fingerprint | 4 - 11 | 14,634 |
| QUIC 100 x 1 | 3,819 | 5.2% | 23% | 3 | 64 - 177 | 118,517 |
| QUIC max x 1 | 77,121 | 96% | 0.4% | 43 | 1,285 - 3,582 | 2,260,669 |
- 1000 x 4: 56% of sessions empty (an earlier session took that server network's flows), 1.7 non-empty sessions per app, median
  729 flows each; 99% of sessions widened to any client; median app 452 labels/wk (p90 4,000). Five flows: median 14 device-minutes
  per session. In the full data the median app has 1 flow per client-day (p90 client-day: 5 flows).
- Paper use: five flows/app = a lab session (about half the gap); 84-88% budgets = upper bound of lab labels (sessions span hundreds
  of clients). fig_medic "a few flows each" and S7-6 "four sessions of up to a thousand flows" do not describe the 88% budget.
```
