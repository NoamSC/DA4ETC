# N19: destination weak labels as the label-free alternative after ECH (reviewer items a9 + b2)

Verdict: **partial / refutes the strong form of the premise.** Destination labels are very precise, but they cover only part of
the traffic. That coverage shrinks over the year, and it breaks at many of the anatomy's steps. Even so, an exact-IP map learned in
the training week, used to retrain weekly, closes **63%** of the gap on CESNET-TLS-Year22 with no new labels. MEDIC closes 88% at
matched labels per week. Prefix (/24) labels close only 12-25%. "Operators are left without labels" is too strong. "Without
labels that cover every application" holds.

## What ran
- `scripts/anatomy/p21_weak_labels.py` (`--build`, CPU job 1203550 -> fixed rerun 1203563; `--analyze` -> **results/anatomy/paper/p21_weak_labels.json**).
  Maps come from the training week's train split (TLS WEEK-2022-16, 8.26M flows; QUIC 2024-W41, 2.51M labeled flows). Key -> majority app.
  "unamb" (the rule used for maintenance, fixed a priori) = >= 5 training flows and a majority share >= 0.9. TLS rows = the MEDIC
  recording pool (10% of each week's test split, meta_full). QUIC rows = the p17 cache (<= 8000/app/week, flow-weighted). /24 codes
  were checked equal to p17's. The cache is at results/anatomy/p21_cache/.
- `scripts/analysis/weak_label_nettrain.py` -> results/critics_repro/lab_labels/points_weak/<run>/w<week>.json. It is MEDIC's network arm
  (lab_labels_nettrain: same week-16 source rows, bank accumulation, lag 1, HP, early stopping, class-balanced sampling, the same
  standard eval rows, the frozen week-16 prior as in R1), with one change: the labels. Each week the operator samples B weak-labeled live flows from
  the same pool, split equally over the weak classes (water-filling). B = MEDIC's labels/wk (889 = R1 ~900 row; 196,137 = the 88% row).
  Control `--labels true` uses the same rows with their SNI labels. GPU killable jobs 1203565, 1203629-1203697 (wk_*) (per-week arrays + packed
  seeds), 1205486-87 (1203696 cancelled after week 50; weeks 51-52 ran in parallel). Roughly 90 GPU-h in total, mostly the 196k scratch runs.
- Not run: QUIC maintenance. The weak labels reach only 24 of 50 QUIC apps (below), so a weakly maintained QUIC model cannot repair
  the other half by construction. Also not run: TLS 94k fine-tune (dropped for queue limits), and more than one seed at 196k.

## Findings
1. **Weak labels are precise but partial, and their coverage decays** (p21 json `tls.fq_summary`, `per_week`, final-quarter
   means over weeks 41-52, ~3.3M pool flows):

   | map (week-16) | week-16 test: coverage / precision | final quarter: coverage / precision | apps with a correct label, wk 17 -> FQ mean (of 180) |
   |---|---|---|---|
   | exact IP, unamb | 0.769 / 0.997 | 0.593 / 0.984 | 172 -> 147 |
   | /24, unamb | 0.495 / 0.997 | 0.353 / 0.979 | 133 -> 116 |
   | ASN, unamb | 0.097 / 0.9995 | 0.100 / 0.993 | 40 -> 38 |
   | exact IP, plain majority | 0.999 / 0.904 | 0.772 / 0.901 | 176 -> 156 |
   | /24, plain majority | 1.000 / 0.737 | 0.813 / 0.678 | 158 -> 136 |
   | ASN, plain majority | 1.000 / 0.341 | 0.999 / 0.342 | 66 -> 63 |

   QUIC (anonymized DST_IP_SUBNET; p21 json `quic`): the unamb subnet map covers 26 of 50 apps. Last 12 weeks: coverage 0.274,
   precision 0.995, 24 apps labeled. A plain majority map has precision 0.476. ASN: 0.074 / 0.991, 7 apps.
2. **Weak labels go missing at the model's steps more often than elsewhere** (`tls.step_link`). Of the 83 TLS step apps (a2 main),
   the exact-IP weak recall falls by more than 0.10 across the step (3 weeks pre vs post) for 19% (14 of 72 covered). The placebo, same
   windows for non-step apps, is 8% (n 7,683). For server-class steps it is 33% (9 of 27). /24: 16% vs 5% placebo. Precision
   rarely falls (IP: 1% of step apps). Destination labels disappear at server moves, but they rarely turn wrong.
3. **Maintenance on weak labels** (`maintenance`; FQ = macro-F1 over weeks 41-52, all 180 apps, same eval rows and prior as R1; static
   0.6246, weekly retrain 0.9161, DANN 0.646):

   | labels/wk | method | weak /24 | weak exact IP | MEDIC lab labels (R1) |
   |---|---|---|---|---|
   | 889 | fine-tune 16 ep (3 seeds) | 0.698 +- 0.002 (25%) | 0.756 +- 0.003 (45%) | 0.782 (54%) |
   | 889 | scratch (3 seeds) | 0.575 (-17%) | 0.651 (9%) | 0.645 (7%) |
   | 196k nominal (coverage caps it: /24 118k, IP 173k) | scratch (1 seed) | 0.659 (12%) | **0.808 (63%)** | **0.880 (88%)** |
   | same | fine-tune 8 ep (1 seed) | 0.673 (16%) | 0.793 (58%) | 0.856 (79%) |

   Gap closed in brackets. Bank label precision: /24 0.96-0.99, IP 0.986-0.989.
4. **Same rows with SNI labels (control)**: at 889, fine-tune /24 0.728 (35%) and IP 0.766 (48%). At 196k, scratch /24 0.729 (36%, 1 seed).
   Two costs separate here. The ~1-4% wrong destination labels cost 0.03 (/24, 889), 0.01 (IP, 889) and 0.070 (/24, 196k).
   What the map can select costs 0.02-0.15 more vs MEDIC (IP 889: 0.016; /24 889: 0.054; /24 196k: 0.151) (apps without a dedicated destination never get fresh labels).
5. **The weak model loses ground over the year.** Per week, MEDIC scratch 196k minus weak-IP scratch is +0.05 at week 41,
   +0.06-0.08 at weeks 42-51 and +0.11 at week 52, as the IP map's app coverage shrinks (172 -> 140 apps by week 52).

## What it means for the paper
- The premise "after ECH operators have no labels" (Background P4, S7-1, S9-4) is too strong as written. Destination maps from the last
  pre-ECH week give precise labels for the applications that have dedicated servers. A model retrained on them beats every
  unsupervised method (0.808 vs DANN 0.646). It still trails MEDIC by 0.07 at matched label volume, and the deficit grows over the year.
- This supports the paper's mechanism. Weak labels vanish at server-side steps (19-33% vs 8% placebo), and they never existed for
  applications behind shared fronts (33-64 of 180 TLS apps, about half of the QUIC apps). These are the applications where a lab is
  the only source.
- Caveat for the text: CESNET-TLS-Year22 predates ECH. Under ECH, more sites sit behind shared client-facing servers, so these numbers are
  an upper bound for the IP map.

## Proposed paper text (author's style; for S7 after the ECH premise, or the threat-to-validity paragraph)
> Without SNI, an operator can still label flows by destination, using the IP-to-application map of the last labeled week. These labels
> are precise but partial: they exist only for applications with dedicated servers, and they disappear when those servers move, often
> at the same weeks the model steps. Retraining weekly on them recovers part of the decay, but less than MEDIC at the same number of
> labels, and the difference grows over the year (Table X / Appendix Y).

and replace "leaving operators without labels" with "leaving operators without labels for every application".

## NUMBERS block (orchestrator to add, e.g. as R7)
```
## R7. Destination weak labels (reviewer a9/b2; p21_weak_labels.py -> results/anatomy/paper/p21_weak_labels.json; 2026-11-15)
Map = week-16 train split (TLS, 8.26M flows) / 2024-W41 train (QUIC); key -> majority app; unamb = >=5 flows and share >=0.9.
TLS pool rows (MEDIC recording pool), FQ means wk 41-52: exact IP unamb coverage 0.593 precision 0.984 (147 of 180 apps labeled;
172 at wk 17); /24 unamb 0.353 / 0.979 (116; 133); ASN unamb 0.100 / 0.993 (38); plain-majority /24 0.813 / 0.678, IP 0.772 / 0.901.
QUIC subnet unamb (last 12 wks): 0.274 / 0.995, 24 of 50 apps; plain majority precision 0.476.
At steps (83 TLS step apps, a2 main): IP weak recall drops >0.10 for 19% (server class 33%) vs 8% placebo; /24 16% vs 5%.
Maintenance (weak_label_nettrain.py, points_weak/; MEDIC network arm with weak labels; frozen prior; static 0.6246, retrain 0.9161):
  889/wk ft16 (3 seeds): /24 0.698 (25%), IP 0.756 (45%) vs MEDIC 0.782 (54%); scratch /24 0.575, IP 0.651 vs MEDIC 0.645.
  196k/wk nominal (coverage-capped: /24 118k, IP 173k), 1 seed: scratch /24 0.659 (12%), IP 0.808 (63%) vs MEDIC 0.880 (88%);
  ft8 /24 0.673, IP 0.793 vs MEDIC 0.856. Same rows with SNI labels: ft16 889 /24 0.728, IP 0.766; scratch 196k /24 0.729 (label error 0.070, selection 0.151).
  MEDIC - weak IP per week: +0.05 (wk 41) -> +0.11 (wk 52). QUIC maintenance not run (24 of 50 apps labelable).
```

## For the orchestrator
- Name clash: `scripts/anatomy/p21_client_panel.py` (another task) and `p21_weak_labels.py` share p21. The file names and outputs are
  distinct; renumber if wanted (weak_label_nettrain.py imports `p21_weak_labels`).
- Author decision: whether to soften the ECH premise as proposed, and whether the weak-IP baseline (63%) goes into the main repair
  figure next to DANN or into an appendix.
