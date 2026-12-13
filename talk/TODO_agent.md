**Status (13 Dec 2026): delivered.** All items ran on 25 Nov; the report is `../talk_assets/v3/REPORT.md` (commit `b4f30567`),
and the data is in `../talk_assets/v3/data/`.
- A oracle: done. TLS 0.916 = paper. On QUIC, same-week retraining only ties static (0.654), so the reference is
  fine-tuning (0.847 = paper).
- B Google W08 apps: done.
- C Google flow: done, but it disagrees with the expectation. -759 B on the paper's window; not visible on 3-week windows.
- D DANN lambda: done. 0.638 / 0.639 / 0.643, all below static 0.655.
- E lambda-0 control: done on 5 of 19 weeks. After week 10, DANN is +0.068 over static: alignment +0.083, retraining alone -0.015.
- F TLS TENT/CoTTA at batch 256: done. 0.618 / 0.614, still below static 0.625.
- G Certificate Transparency: inconclusive. The certificates and intermediates are unchanged.
- Not yet in the deck: A, D, F, and the C/E/G numbers in the notes. See README.md, "Open items".

The original brief (25 Nov) follows.

---

I'm giving a talk on this paper on Sunday 29 Nov. A few results for the slides are still missing. Please produce them in this environment, in priority order, and send each item as soon as it is done (partial zips are fine). I need item A by Friday 27 Nov.

Ground rules
- Use the paper's setup exactly: mm-CESNET-v2, the same training weeks (CESNET-TLS-Year22 week 16; CESNET-QUICEXT-25 2024-W41), the same fixed per-week ~10% sample, the same macro-F1 scoring as the paper's figures.
- Do not change any number already in the paper. If a result disagrees with the paper, report the difference and why, and stop on that item.
- Package everything as talk_assets_v3.zip: REPORT.md (one section per item: what was run, script, job IDs, result table, sanity check against the paper), data/ (CSV/JSON), scripts/. No polished figures needed; I redraw them. A quick-look PNG per item is welcome.

A. Weekly oracle for the adaptation figure (REQUIRED)
The paper's adaptation figure (Fig. "maint") shows weekly retraining with every flow labeled only for the final weeks of CESNET-TLS-Year22, and nothing on CESNET-QUICEXT-25.
1. Run weekly retraining with every flow labeled for EVERY scored week after the training week, on BOTH datasets. Use the same protocol as the paper's TLS line (state which week it trains on and which week it scores). If weekly is too slow, retrain every 2 weeks and score the weeks in between with the latest model, and say so.
2. On CESNET-QUICEXT-25 also give fine-tuning with every flow labeled per week, if cheap (the paper's QUIC reference, 0.847 over the last 12 weeks).
3. Export data/maint_tls.csv and data/maint_quic.csv with columns week, method, macro_f1 for: static, AdaBN, TENT, CoTTA, Self-training, UniAlign, DroidEvolver++, Proteus, DANN (from the existing runs behind the paper figure, do not re-run them), and oracle (+ oracle_finetune on QUIC if done).
4. Sanity: the oracle's last-12-week mean vs. the paper (TLS 0.916; QUIC 0.847 is fine-tuning, not weekly retraining). Explain any difference.

B. Weekly F1 of the 18 apps that step in 2025-W08 (for the Google example slide)
Apps: dns-doh, firebase-crashlytics, google-ads, google-authentication, google-autofill, google-calendar, google-docs, google-drive, google-fonts, google-gstatic, google-imasdk, google-photos, google-play, google-safebrowsing, google-translate, google-usercontent, google-www, youtube.
data/google_w08_apps.csv: app, week, f1, precision, recall, n_flows (static model, CESNET-QUICEXT-25, all scored weeks), plus each app's fitted step week.

C. Google's typical flow before vs. after 17 Feb 2025 (same format as data/a3_flow_example.json)
Full-handshake QUIC flows of the 18 apps above. Signed per-packet sizes (+ client->server, - server->client) of the first 30 packets: the median per position over all flows, weeks 2025-W05..W07 vs. 2025-W08..W10, plus one typical flow each (closest to the median), and the index of the first server packet. Also the same two medians for Google's resumed handshakes (expected: unchanged).

D. DANN lambda sweep on CESNET-QUICEXT-25 (still running)
Lambda 0.3 and 1.0: last-12-week macro-F1 and per-week values, same format as data/b2_score.json. (Lambda 0.1 = 0.638; static = 0.655.)

E. (optional) Lambda = 0 control for the week-10 result
Same setting as B1 (model trained on week 1 of CESNET-TLS-Year22, weeks 2-20): DANN with lambda = 0 (same retraining, no adversarial loss). Is DANN's +0.064 after week 10 (0.670 vs 0.606) alignment or just retraining?

F. (optional) TENT / CoTTA on CESNET-TLS-Year22 at batch 256
Last-12-week macro-F1, to check whether the gap to static shrinks on TLS as it does on QUIC (QUIC: TENT 0.399 -> 0.596, CoTTA 0.384 -> 0.564).

G. (optional, needs internet) Certificate Transparency check
On crt.sh, did Google's QUIC-serving certificates or chains change around 10-17 Feb 2025 (e.g., a shorter chain or a new intermediate)? This would support "Google's first server flight got ~800 B shorter on 17 Feb, 09:00 UTC". Report what you find either way, with links.
