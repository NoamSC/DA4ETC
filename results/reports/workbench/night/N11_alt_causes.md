# N11: alternative cause categories for the steps (p17)

Source: `results/anatomy/paper/p17_alt_causes.json` (TLS: job 1202535, 23:19; QUIC: job 1205519, `--analyze --only quic`, merged in,
TLS block byte-identical to the backup `archive/results/anatomy/paper/p17_alt_causes.tls_only_job1202535.json`).
Rules fixed before any output (docstring of `scripts/anatomy/p17_alt_causes.py`). TLS = 68 step apps without the 22 June artifact
(25 in the A2 "same clients and servers" class); dev / confirm = 34 / 34 apps (seed 0). QUIC = 26 step apps (15 in the class; 2
facebook steps skipped, no stored window). Placebos: P1 = same apps at 2 random boundaries >= 6 weeks away; P2 = 3 non-degraded apps
at each step week.

Runtime: the QUIC part did not hang on the data. Job 1202535 ran 8 workers x 8 OpenMP threads (HistGradientBoosting) and hit its 6 h limit.
With one thread per worker the QUIC part took 134 s (16 CPUs). One-line fix in the script (`OMP_NUM_THREADS=1` under `--analyze`).

## Findings

1. **Inputs in the class do move. This is above chance and replicates, so "nothing changed" is wrong.** The AUC of a pre/post classifier on the
   class's same-print, same-ASN flows, matched by (SNI, print), against the adjacent-week null:
   - TLS: some input group moves in 20 of 23 testable class apps. The server-size group (server packet sizes, first 10) moves in 18 of 23
     (dev 10/12, confirm 8/11). Placebos: 17% (P1, n 158) and 16% (P2, n 245). All step apps: 50%.
   - QUIC: all 15 class apps (all Google) move on the server-size group. Placebos: 6% (P1, n 51) and 9% (P2, n 77).
   Caveat: a recall loss on matched flows needs some input to change, so firing is near-forced. Only *which* group moved is informative.
2. **The finer split explains the TLS class beyond chance. Server-side changes dominate.**
   - TLS, 25 class apps by class mass: server sizes ("within: srv") 11 apps (40%); new /24 prefix inside the same ASN 6 (26%,
     dev 3 / confirm 3); packet order 3 (15%); client sizes 2 (9%); timing 1; new hostname 1; mixed 1.
   - Server-size or prefix apps: 17 of 25 = 67% of the class mass (dev 10/13, 72%; confirm 7/12, 61%).
   - Fire rates, step vs P1 / P2 (non-collateral): prefix contribution >= 0.05 in 21% vs 2% / 0%; same-key loss >= 0.05 in 62% vs 11% / 2.5%.
   - QUIC: 12 of 15 apps "within: srv" (80% of the class mass). The other three are packet order (2) and timing (1). New hostname, prefix and
     fine client print (extension lengths) each carry <= 1% of the QUIC step loss.
3. **"Server-only" is not supported, and the within-app control does not replicate on TLS.**
   - TLS: server sizes move while client sizes stay put in 7 of 12 dev apps but only 2 of 11 confirm apps.
   - QUIC: every group moves together in 14 of 15 apps (median step AUC srv 0.92, dir 0.83, ipt 0.86, cli 0.78; null 0.58-0.66).
   - Within-app hostname control (hostnames whose median server bytes moved >= 100 B lose >= 0.10 more recall than unmoved hostnames):
     TLS 6/16 (dev 5/9, confirm 1/7) vs placebo 10% / 7%; QUIC 5/9 vs 15% / 0%.
   - So for TLS, "the server's packets change" is replicated but "only the server changed" is not.
4. **There is no stable finer typology.** k-means on the moved-group profile gives k = 2:
   - TLS: silhouette 0.34; one server-size cluster (11 apps) and one diffuse cluster (21). In confirm the server cluster has 2 apps.
   - QUIC: 18 + 1 apps, which is degenerate.
5. **Other axes are weak on TLS and strong on QUIC.**
   - TLS: volume ratio outside [0.67, 1.5] in 39% of step apps vs 18% / 26%. Hour-of-day TVD >= 0.10: 49% vs 34% / 26%, but dev 41% vs 29% / 30%.
   - QUIC: the resumed-handshake share moves >= 0.05 in 64% vs 12% / 31%; 0-RTT 64% vs 8% / 23%; PPI_LEN = 30 share 60% vs 14% / 21%.
     This fits A3 (full handshakes changed).
   - Absorber: one class takes >= half of the lost recall in 74% (TLS) and 79% (QUIC) of non-collateral apps. That absorber has its own
     step within +-1 week in 13% (TLS) and 74% (QUIC, Google to Google) of these apps.
6. **Reviewer claim (N10 item 1/2: continuous collateral 40% > class 29%): the numbers are quoted right, but the comparison is mismatched.**
   - The 29% is only the "within" part. The continuous counterpart of the class is all recall loss on old-print, old-ASN flows:
     within + prefix + mix + hostname.

   | continuous split of step loss | precision (collateral) | same print + ASN (within / prefix) | client + endpoint |
   |---|---|---|---|
   | TLS w/o 22 Jun (68) | 40.0% | 41.5% (29.3 / 9.5) | 14.9% |
   | TLS dev (34) / confirm (34) | 46.2% / 34.4% | 40.6% / 42.4% | 12.0% / 17.4% |
   | TLS incl. 22 Jun (83) | 35.4% | 45.2% | 13.4% |
   | QUIC (26) | 33.4% | 50.4% (47.7 / 0.8) | 10.7% |

   - TLS without the artifact: a tie. The order flips between halves.
   - QUIC: the class stays largest by 17 points.
   - So the claim "largest share on both datasets" holds under the paper's pre-registered winner-take-all rule (TLS 45% vs 28%), and
     on QUIC under either rule. On TLS it does not survive the continuous rule.
   - The class also holds 25 of 68 TLS step apps (37%), so "Most Steps" in the header is not a count.

## Dev vs confirm (TLS)
These agree in both halves:
- server-size firing in the class (10/12, 8/11);
- the prefix split (3, 3);
- the same-key loss share (27%, 31%);
- the class share of the continuous loss (41%, 42%).

These do not agree:
- server-only (7/12 vs 2/11);
- the within-app hostname control (5/9 vs 1/7);
- collateral mass (39% vs 19% winner-take-all; 46% vs 34% continuous);
- the cluster structure.

QUIC confirms the direction of finding 2 (server sizes most moved), but in a single provider (Google) at one event.

## What it means for Sec. 5 (approved text in the author's Overleaf; proposals only)
The evidence is strong (replicated, placebo-calibrated) that the class is "same client fingerprint and same server network", not
"same server". I propose the following edits. The author decides.
- `paper/sections/05 - why.tex` l.12, header S5.H1. Now "Most Steps Occur Without a Client or Server Change". Proposal:
  "Most Lost F1 Keeps the Same Client Fingerprints and Server Networks", or "Steps Rarely Coincide with a New Client Fingerprint or Server
  Network". Both remove "server change", which the TLS data and the paper's own docker-registry and Google cases contradict. They also drop
  "Most Steps", which is not a count (37% of TLS step apps).
- l.14: "falls on flows whose clients and servers did not change" -> "falls on flows whose client fingerprint and server network did not change".
- After l.16 ("...no longer recognizes their flows."), add: "In most of these applications the server's packets change size at the step,
  or the flows move to new addresses inside the same network.\footnote{Server packet sizes separate the flows after the step from
  those before it in 18 of 23 applications on CESNET-TLS-Year22 and in all 15 on CESNET-QUICEXT-25, against 16--17\% and 6--9\% for
  the same test at random weeks; on CESNET-TLS-Year22, 6 of 25 applications move to a new /24 inside the same ASN.}"
- Footnote for the continuous rule (answers N10 item 2): "Splitting each application's loss among causes instead of assigning it to
  the largest one, unchanged clients and servers carry 42\% and collateral 40\% on CESNET-TLS-Year22, and 50\% and 33\% on
  CESNET-QUICEXT-25."
- The fig_causes caption and legend use "same clients and servers": rename to "same client fingerprint and server network".
  This is a label change in `scripts/anatomy/p10_report_figs.py` and does not change the numbers.
- The existing QUIC footnote (coarse client print) now has direct support. A finer QUIC client print (extension lengths) moves 1.0% of the
  QUIC step loss. Optional clause: "a finer print that adds TLS-extension lengths moves only 1\% of the loss".
- Do not claim "only the server changed" or a typology. Neither replicates.

## NUMBERS block (for the orchestrator)
```
A2x. Alternative cause categories (2026-11-15; EXPLORATORY, rules fixed 2026-11-14 in the docstring of scripts/anatomy/p17_alt_causes.py,
A2 parameters). Script p17_alt_causes.py --analyze --half (TLS, job 1202535) + --only quic (job 1205519) -> results/anatomy/paper/
p17_alt_causes.json (TLS-only backup archive/results/anatomy/paper/p17_alt_causes.tls_only_job1202535.json). TLS = 68 step apps w/o
22 Jun (dev 34 / confirm 34, seed 0); QUIC = 26 (2 facebook skipped). Placebo P1 = same apps at random weeks >= 6 away, P2 = non-degraded
apps at the step week.
- Split of the A2 same-client-and-endpoint class. TLS: 25 apps, 45% of step loss.
  - server sizes moved 11 (40% of class mass); new /24 in the same ASN 6 (26%); packet order 3 (15%); client sizes 2 (9%); other 3.
  - QUIC: 15 apps, 53%, all Google; server sizes 12 (80%), order 2, timing 1.
- Server-size group moves (AUC vs adjacent-week null). TLS: 18/23 testable class apps (dev 10/12, confirm 8/11), 50% of all step apps,
  vs P1 17% / P2 16%. QUIC: 15/15, vs 6% / 9%. Prefix contribution >= 0.05: TLS 21% vs 2% / 0%.
- Not replicated (TLS):
  - server-only (client sizes unchanged): dev 7/12, confirm 2/11;
  - within-app hostname control: dev 5/9, confirm 1/7;
  - clusters: k=2, silhouette 0.34.
- Continuous split of step loss (precision / same print+ASN / client+endpoint):
  - TLS 40.0 / 41.5 / 14.9% (dev 46 / 41 / 12, confirm 34 / 42 / 17);
  - TLS incl. 22 Jun 35 / 45 / 13%;
  - QUIC 33 / 50 / 11%.
  - Same print+ASN = within 29.3 + prefix 9.5 + mix 1.9 + hostname 0.8 (TLS).
- QUIC fine client print (TLS-extension lengths) 1.0% and new hostname 0.9% of step loss.
- QUIC step apps vs P1 / P2: resumed share moves >= 0.05 in 64% vs 12 / 31%; 0-RTT 64% vs 8 / 23%.
- Absorber with its own step within +-1 wk: TLS 13%, QUIC 74%.
```
