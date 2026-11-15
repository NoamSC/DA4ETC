# N7: related-work enrichment (night run, 15 Nov 2026)

Files: `results/reports/workbench/drafts/new_refs.bib` (+35 entries, 39 total; no key or DOI duplicates of
`paper/refs_downloaded.bib`), `results/reports/workbench/drafts/09_related.tex` (revised; pre-edit copy at
`archive/results/reports/workbench/drafts/09_related.night_N7.tex`).
Verification: every entry was resolved by DOI (doi.org BibTeX, Crossref metadata) or arXiv ID (arXiv API), and its abstract was read.
The two USENIX entries come from the usenix.org pages. The evidence quote for each entry sits above it in new_refs.bib.

## Must cite (5)
1. `rescorla2026ech` (RFC 9849, Mar 2026) + `mucke2026discovering` (IMC'26: ECH deployed beyond Cloudflare, at Meta): the paper's ECH
   premise currently rests on one IEEE Access paper. Use in S9-4 (done), and propose adding both to Intro P1 after
   `shamsimukhametov2024ech` (Intro is approved, so this needs the author).
2. `azizi2026maintaining` (arXiv, Aug 2026): the closest prior work to MEDIC. It runs a two-year IoT study, retrains with newly labeled traffic,
   and finds that uniform sampling beats detector-selected labeling. This agrees with our "equal split, no detector" (S7-2, S7-8b), and
   reviewers will raise it. In S9-4 (done). Consider one clause in S7-8b too.
3. `chow2023drift` (AISec'23, "Drift Forensics"): it attributes malware drift to root causes, mostly the rise of two families. This is the nearest
   precedent for a cause anatomy and sharpens our delta (per-app steps of known classes). In S9-2 (done).
4. `arp2022dos` (USENIX Sec'22): the standard citation for temporal-snooping and sampling-bias pitfalls, which supports our time-ordered
   protocol. In S9-2 (done). It could also go in S3-3.
5. `kolcun2021revisiting` (TMA'21): IoT identification models lose accuracy within weeks on six months of test-bed traces. It is the
   traffic-side analogue of our decay. In S9-2 (done).

## Each new entry: what it shows -> where it belongs
Decay and evaluation of traffic and security models
- `arp2022dos`: pitfalls incl. temporal snooping in ML for security -> S9-2 (cited).
- `jacobs2022emperor` (CCS'22): network-security models are underspecified and fail in deployment -> S9-2 (cited).
- `apruzzese2023sok` (EuroS&P'23): ML-NIDS research ignores deployment practicalities -> S9-2 (cited).
- `akbari2025onetask` (arXiv): cross-network TLS evaluation that simulates SNI hidden in some networks; best models 30-40% -> S9-2 (cited); also Background (ECH framing).
- `kolcun2021revisiting`: IoT identification decays within weeks -> S9-2 (cited).
- `juarez2014critical` (CCS'14): WF accuracy depends on TBB version and location, with data staleness over time -> S9-2 (cited).
- `wang2016realistically` (PoPETs'16): lab WF assumes fresh training data, which a real attacker lacks -> S9-2 (cited).
- `chow2023drift`: root causes of malware drift -> S9-2 (cited).
- `xie2023rosetta` (USENIX Sec'23): ETC accuracy drops across networks because TCP mechanisms change packet-length sequences; augmentation -> S9-2, S9-3 (cited).
- `li2026colossus` (arXiv Aug 2026): post-quantum hybrid key exchange reshapes traffic, and in-domain classifiers lose reliability -> S9-2 (cited). Possible Sec. 5 hook: protocol changes that move many apps at once.
- `barbero2022transcending` (S&P'22): rejection framework against malware drift -> S9-1 (cited).
- `he2024dream` (arXiv): explanatory drift detection and adaptation with fewer labels -> S9-1 (cited).
- `alan2016android` (WiSec'16): app identification falls on an unseen device. Training data a few days old did not cost much -> optional, Background (short horizons hide decay). Not cited. Abstract seen only via a search snippet, because ACM elides it.
- `vanede2020flowprint` (NDSS'20): apps are regularly updated and share libraries/CDNs -> optional, Background or Sec. 5 (shared infrastructure). Not cited.
- `dainotti2012issues` (IEEE Network'12): changing application behavior keeps TC an open problem -> optional, Intro/Background. Not cited.

Why traffic changes (measurement)
- `kashaf2020analyzing` (IMC'20): third-party DNS/CDN/CA dependencies and their evolution 2016->2020 -> S9-2b (cited); Sec. 5 same-network steps.
- `holz2020tracking` (CCR'20): TLS 1.3 deployment and centralization -> S9-2b (cited).
- `zirngibl2021over` (IMC'21): early QUIC deployments at scale -> S9-2b (cited).
- `wickramasinghe2026mind` (IMC'26): post-quantum TLS adoption 2025-2026 -> S9-2b (cited).
- `rueth2018first` (PAM'18): first QUIC-in-the-wild study -> optional, Background on QUIC. Not cited.
- `anderson2019tls` (IMC'19): process-labeled TLS fingerprint knowledge base from end hosts -> S9-4 (cited, as a host-side label source).
- `razaghpanah2017studying` (CoNEXT'17): Lumen on-device data, with app TLS fingerprints tied to libraries and OS version -> S9-4 (cited). Could also go in S9-2b.

Adaptation without labels
- `dao2023enhancing` (LCN'23): Deep Adaptation Network for ETC transfer -> S9-3 (cited). The venue is minor, so it can be dropped.
- `bahramali2023realistic` (CCS'23, NetAugment): WF training data misses network conditions; augmentation -> S9-3 (cited).

Labels after ECH
- `rescorla2026ech`, `mucke2026discovering`: see the must-cite list -> S9-4 (cited).
- `merlach2025encrypted` (MDPI Network'25): first passive view of ECH and HTTPS-RR adoption -> S9-4 (cited).
- `gringoli2009gt` (CCR'09): kernel-probing ground truth for traces -> S9-4 (cited).
- `beltiukov2023netunicorn` (CCS'23): iterative data-collection platform for generalizable models -> S9-4 (cited). This is the closest "lab recording as a system" precedent.
- `sirinam2019triplet` (CCS'19): WF needs regularly updated training data, so it uses N-shot learning -> S9-4 (cited).
- `azizi2026maintaining`: see the must-cite list -> S9-4 (cited).
- `yin2022netshare` (SIGCOMM'22), `jiang2024netdiffusion` (POMACS'24; cites "data staleness"), `bovenzi2026lightweight` (arXiv): synthetic traffic generation -> S9-4b (cited).
- `luxemburk2025universal` (arXiv): QUIC SNI-domain pretraining motivated by ECH; notes drift between CESNET-QUIC22 weeks -> optional, Background. Not cited.

## Changes to 09_related.tex (all blocks were unapproved; each header now ends "| night N7: ...")
- S9-1: two detectors added. N3 LOW fixes applied (detectors flag inputs or distributions; "stops carrying once ECH hides the SNI").
- S9-2: split into S9-2 (decay and its explanations) and S9-2b (measurement). The N3 MED fix is applied: LEAF explains drift by features, so the
  sentence now lists what the explaining studies name and says they do not trace loss to steps of known apps. "Outside encrypted traffic" is
  now a pointer to Sec.~\ref{sec:related}.
- S9-2b: "connects such changes to a model's loss" became "measures how much of a model's loss such changes explain". Sec. 5 finds most steps
  happen without a client or server change, so "connects" overstated the link.
- S9-3: the N3 fix ("Other variants") is applied, and augmentation is added with one clause on what it models.
- S9-4: adds the IoT labeling result, the ECH standard and its deployment, and the host-side, platform and WF label sources. The class-incremental sentence moved to the new S9-4b.
- S9-5: N3 fix applied ("at least as well").
- Every \cite key resolves in refs_downloaded.bib or new_refs.bib. No \needcite, no em dashes, no numbers in prose.

## Needs the author
- Merging new_refs.bib into paper/refs_downloaded.bib (35 new keys tonight, 30 cited in 09_related.tex; 5 optional for Intro/Background).
- The RFC 9849 BibTeX is verbatim from Crossref and has a malformed author, "A. Wood, C.". It should read "Wood, C. A.". Fix it on merge.
- Six cited works are arXiv-only preprints (li2026colossus, akbari2025onetask, azizi2026maintaining, he2024dream,
  bovenzi2026lightweight, and kolcun2021revisiting, whose TMA'21 version has no DOI). Keep or drop them.
- Considered and not added: malekghaini 2023 (Computer Networks), the journal version of the already-cited malekghaini2022data. The
  TESSERACT extended version (Kan 2024, arXiv) is redundant with pendlebury2019tesseract. Also not added: Apruzzese AISec'24 (drift x adversarial),
  QUIC Hunter (PAM'24), Matousek JA3 reliability (no abstract seen), and the CESNET-QUICEXT-25 Zenodo record (its page says to cite
  mucke2025waiting, which the paper already does).
- N10 c11 (novelty vs Jančička NOMS'24 / cesnetdrift2025) belongs to the approved Background, so it was not touched here.
