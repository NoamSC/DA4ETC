# N22: label-free scan for undocumented collection changes (N10 item a3, threat d4), night run 15 Nov

## What ran
- Script `scripts/anatomy/p23_collection_scan.py` -> `results/anatomy/paper/p23_collection_scan.json`. Caches:
  `results/anatomy/cache/p23/{tls_<day>,quic_<week>}.npz`. All flows (train + test), aggregates only.
- Jobs: 1205341-1205348 (TLS days, cpu-killable), 1205349-1205351 (QUIC weeks), all rc=0 except 1205342. That job crashed on
  2 March, where TLS_JA3 is all null. I fixed the cast and rebuilt days 3 Mar - 2 Apr on the login node (about 5 min). `--analyze`
  also ran locally (about 2 min, including a p1 rerun with 1000 permutations).
- Coverage: TLS 357 of 365 days. Missing in the dataset: 28-30 Jan, 12-13 Dec and 29-31 Dec. QUIC: 53 weeks, missing days 31 Oct and 11-14 Dec 2024.
- Fields, per week and per application (TLS 180, QUIC 52) or destination ASN (TLS 90, QUIC 27 with >= 300 flows/week):
  - share with PPI_LEN = 30
  - histogram exact-match share (PPI_LEN < 30)
  - histogram total / packets
  - bytes per packet (all, client, server)
  - IPv6 share and port-443 share
  - the four end-reason shares
  - mean log duration, round trips and PPI_LEN
  - flows per group (log share)
  - TLS: SYN in both directions, empty JA3. QUIC: version 1, 0-RTT, user agent, token, multiplexed.
  The dataset has no link field. ASN is the path proxy, and the exact-match share is the per-flow link proxy (A9).
- Rules (set before the output was read):
  - z = the change at a boundary over the group's robust scale of changes. Breadth = share of groups with |z| > 3.
  - A field fires when breadth > median + 5 MAD over boundaries and breadth >= 0.15.
  - A week is flagged when >= 2 fields fire across applications and at least one is an export field. The same rule over ASNs is reported separately.
  - Step coincidence uses the A1/QS2 step apps. Strict = the flagged boundary is the step boundary. Tolerant = also the week before.
  - Null: each app's changepoint is drawn uniformly over its admissible positions, 20,000 draws.

## Findings
- **Positive controls work. Every documented TLS change is flagged:**
  - W03: the 18-19 Jan link change. PPI_LEN = 30 share 0.165 -> 0.100 on 19 Jan.
  - W10-W12: the March exporter change. Exact share 1.00 -> 0.78 on 9 Mar.
  - W25-W26: 22 June. Exact share 0.78 -> 0.45, PPI_LEN = 30 share 0.09 -> 0.18 on 22-23 Jun.
  (json `tls.boundaries`, `tls.dating`)
- **The March 2022 change was three export changes, not one.**
  - 9 Mar: histograms stop matching the sequence.
  - 25 Feb - 11 Mar: TLS_JA3 is empty for all flows.
  - Until 15 Mar, all four FLOW_ENDREASON fields are 0. They are populated from 16 Mar (idle 0.19, end 0.78).
  The end reasons are model inputs (data_utils/cesnet_dataloader.py l.60). This matters only for the week-1-source panels (weeks 11-12). It does not touch the week-16 source.
- **13 May (W19) and 11 Apr (W15) are not global breaks.**
  - Breadth stays below threshold at W15, W19 and W20: exact 0.11-0.15 vs threshold 0.39; IPv6 0.06-0.16 vs 0.17.
  - Daily, the IPv6 share halves on 11 Apr (0.048 -> 0.023) and on 13 May (0.034 -> 0.022, then 0.008 by 20 May), and recovers by June. This fits partial link changes.
  - One step app is nearby: sumava-camdata, W20.
- **New: an undocumented TLS collection change in W50, after the 12-13 Dec 2022 gap.** It is flagged over ASNs (IPv6 + PPI_LEN), and over apps only IPv6 fires.
  - The IPv6 share falls 10x overnight (11 Dec 0.047 -> 14 Dec 0.004) and stays low.
  - Weekday flows fall to 0.60x of the week before (control week 0.98x). The drop is ASN-specific: AS32934 (Meta) 0.14x, AS13414 (Twitter) 0.05x, AS16625 (Akamai) 0.19x, vs Google/Microsoft 0.75x.
  - 33% of apps lose more than half their flows (control week: 1%).
  - **Seven step apps step in exactly this week:** accuweather, facebook-graph, github, instagram, opera-autoupdate, seznam-search, whatsapp. 6 of the 7 have their own IPv6 or PPI_LEN shift at the step.
  - Their F1 drop holds on IPv4-only eval rows (for example facebook-graph 0.90 -> 0.77, instagram 0.79 -> 0.58), so the cause is not the IPv6 rows themselves. It is which links or traffic remain.
  - These are the "8 apps pinned at week 50, late-December decline" of NUMBERS A1/p6. They now have a collection explanation.
- **Step coincidence, TLS** (A1 step apps, `tls.step_coincidence`):
  - All 83 step apps: 20 on flagged weeks (expected 5.4, p < 1e-4). This is the 22 June cluster.
  - Without the 22 June artifact steps (68): strict 5 hits vs 4.3 expected (p 0.43). The 5 are the unexposed W25-26 steppers. Tolerant 10 vs 6.6 (p 0.12).
  - Adding the ASN flag, which brings in W50: 12 vs 5.8 (p 0.012).
  - Flagged weeks other than week 10 and 22 June, within the window (weeks 17-52): only W50. 7 step apps vs 1.5 expected (p 0.0006).
  - Caveat: W50 is the last admissible changepoint, so the uniform null understates edge pinning.
- **TLS anatomy without the 22 June steps and without the W50 steps** (`tls_anatomy_wo_collection`, p1.variant, same rule):
  - 61 of 115 degraded = 53% step, cluster CI [38, 65], app CI [44, 62].
  - 64% of lost F1 in steps [49, 75].
  - Shuffled 9% (p 0.001). Across THR 0.10-0.25: 48-62%. 23 distinct step weeks, largest W34 (7).
  - Compared with A9 corrected: 56% [39, 67], 66%. The anatomy holds.
- **QUIC: no step cluster sits on a collection signature.**
  - Flagged weeks: 2024-W23-W25 (ramp-up, excluded), W44-W45 (outage week, end reasons shift on 3-4 Nov), W52 (Christmas: traffic fields), 2025-W02 (end reasons), W07, W13-W14 (end_other near 0 from 28 Mar: the known 27-28 Mar flag). W07 is a gradual mix and 0-RTT/token trend, with no daily break.
  - **2025-W08 (17 Feb) moves no export field.** Only round trips and multiplexed fire (`flagged_any2`). This supports the server-side reading in A3.
  - Strict coincidence, all 28 step apps: 3 vs 6.4 expected (p 0.97). Without W08 (10 apps): 3 vs 2.3 (p 0.41). The 3 are facebook-media and facebook-messenger (2024-W45, first week after the outage) and uber (2025-W14). Only end-reason fields fire at these weeks, and no ASN flag: weak.
  - The tolerant rule (21/28, p 0.0004) only counts the 2025-W07 flag as matching the W08 steps. W07 has no daily break, so it is not a collection change. Use strict.
- **Own-app check** (weak evidence, not diagnostic): of the 61 remaining TLS step apps, 16 shift their own exact-match share at the step vs 8.2 expected from their other weeks. Server-side changes also move this field (firefox-settings, a confirmed server-side case, has z -23), so it does not separate path changes from application changes.

## What it means for the claim (App. A, d4)
- **Partial confirm.** No step cluster other than 22 June sits on a global collection change, in either dataset. QUIC's 17 Feb event and the TLS step weeks outside late June and mid-December show no export-field signature.
- The scan finds one more TLS collection change (W50, after the 12-13 Dec gap). Seven step apps fall on it, so they should be treated like the 22 June steps. With them removed, the TLS step share goes from 56% to 53%.
- **Author decision:** whether to drop the W50 apps from the headline as well. The TLS headline would become "53%" and the abstract range "53-85%". If yes, p2/p6 should be rerun without these 7 apps (not done here).

## Proposed paper text (App. A, after the 22 June paragraph; number-light)
% PARA appA-scan | night N22: new
Undocumented collection changes. We scanned every week of both datasets for changes in fields that depend on the exporter or the capture
point rather than on the applications: whether a flow's packet sequence is full, whether its packet histograms match the sequence, the
IPv6 share, flow-end reasons, bytes per packet, and the volume per destination network. A collection change moves these fields for many
applications in the same week. In CESNET-TLS-Year22 the scan recovers every documented change and finds one more: after a two-day gap
in mid-December, IPv6 flows nearly disappear and several destination networks lose most of their flows. Seven applications step in that
week, and we treat them like the steps of the histogram-export artifact. No other step week in either dataset coincides with a collection
change, and the change of 17 February 2025 leaves all exporter fields unchanged.

(Optional sentence for the week-1 robustness paragraph: "The exporter change of March 2022 also started reporting flow-end reasons,
which the model takes as input, a week after the histogram change.")

## NUMBERS block (proposed, new section after A9)
## A9b. Collection-change scan, every week (N22, 2026-11-15)
Script `scripts/anatomy/p23_collection_scan.py` (jobs 1205341-51; days 3 Mar-2 Apr rebuilt locally after a JA3-null fix) ->
`results/anatomy/paper/p23_collection_scan.json`. All flows, aggregates per week x app / x destination ASN. Rule: a field fires when its
breadth (share of groups with |z| > 3) exceeds median + 5 MAD over boundaries and 0.15. Flagged = >= 2 fields across apps incl. one export
field. ASN rule reported separately.
- TLS flagged: W03 (19 Jan), W10-W12 (9 Mar histograms; JA3 empty 25 Feb-11 Mar; end reasons all 0 until 15 Mar, populated from
  16 Mar), W25-W26 (22 Jun); ASN rule adds W50. 13 May (W19) and 11 Apr (W15) are below threshold (IPv6 share halves on both days).
- W50 (after the 12-13 Dec 2022 gap): IPv6 share 0.047 -> 0.004; weekday flows 0.60x (control 0.98x); AS32934 0.14x, AS13414 0.05x,
  AS16625 0.19x; 33% of apps lose > half their flows (control 1%). Step apps at W50: 7 (accuweather, facebook-graph, github, instagram,
  opera-autoupdate, seznam-search, whatsapp); their F1 drop holds on IPv4-only rows.
- Step coincidence (strict, uniform-changepoint null, 20k draws): TLS w/o 22 Jun 5/68 on app-flagged weeks (exp 4.3, p 0.43);
  outside weeks 10 and 25-26, only W50: 7/68 (exp 1.5, p 0.0006). QUIC 3/28 (exp 6.4, p 0.97); w/o 2025-W08 3/10 (exp 2.3, p 0.41;
  end-reason-only weeks 2024-W45, 2025-W14). 2025-W08: no export field fires.
- TLS w/o 22 Jun artifact steps and w/o W50 steps (p1 rule, 22 apps removed): 61/115 = 53% [cluster CI 38, 65] step, 64% [49, 75]
  of lost F1, shuffled 9% (p 0.001), THR 0.10-0.25: 48-62%.
