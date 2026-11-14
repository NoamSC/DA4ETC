#!/usr/bin/env python3
"""Hermetic citation verifier for the MEDIC/NDSS paper.

Source of truth is the hand-written ``thebibliography`` block in paper/main.tex
(the \\bibitem list), NOT references.bib (stale). Two layers:

  LAYER 1 (hermetic, always): internal consistency.
    - every \\cite* key resolves to a \\bibitem            (undefined -> ERROR)
    - every \\bibitem is cited at least once               (unused    -> WARN)
    - no duplicate \\bibitem keys                          (dup       -> ERROR)
    - key-embedded year vs the year printed in the entry   (mismatch  -> WARN)
    - bibitem <-> SUMMARIES.md author/year agreement       (mismatch  -> WARN)

  LAYER 2 (--online, cached -> hermetic on rerun): is the paper REAL.
    - resolve each entry against arXiv + Crossref by title/id
    - fuzzy-match title, first-author surname, year
    - verdict CONFIRMED / MISMATCH:<field> / NOT-FOUND        (NOT-FOUND -> ERROR)
    - cache to paper/litrature/.citation_cache.json keyed by a hash of the raw
      entry text; a second run with no --online reads the cache and stays offline.

stdlib only. Exit code 0 = clean, 1 = hard errors found, 2 = usage/parse error.
"""
import argparse, difflib, hashlib, json, re, sys, time, unicodedata
import urllib.parse, urllib.request
from pathlib import Path

def deaccent(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s)
                   if not unicodedata.combining(c))

ROOT = Path(__file__).resolve().parents[3]          # repo root
PAPER = ROOT / "paper"
MAIN = PAPER / "main.tex"
SECTIONS = PAPER / "sections"
SUMMARIES = PAPER / "litrature" / "SUMMARIES.md"
CACHE = PAPER / "litrature" / ".citation_cache.json"

C = {"red": "\033[31m", "yel": "\033[33m", "grn": "\033[32m",
     "dim": "\033[2m", "bold": "\033[1m", "off": "\033[0m"}
def col(s, c):  # colourise only for a tty
    return f"{C[c]}{s}{C['off']}" if sys.stdout.isatty() else s

# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def strip_tex(s):
    """Best-effort LaTeX -> plain text for fuzzy matching."""
    s = re.sub(r"\\textit\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\v\{(.)\}", r"\1", s)             # \v{c} -> c
    s = re.sub(r"\\['\"^`.=~]\{?(.)\}?", r"\1", s)  # accents \'e \"o ...
    s = re.sub(r"\\[a-zA-Z]+", " ", s)              # drop remaining commands
    s = s.replace("``", '"').replace("''", '"').replace("~", " ")
    s = re.sub(r"[{}\\]", "", s)
    return re.sub(r"\s+", " ", s).strip()

def parse_bibitems(text):
    """Return list of dicts: key, raw, title, authors, venue, year, arxiv, doi."""
    m = re.search(r"\\begin\{thebibliography\}.*?\n(.*)\\end\{thebibliography\}",
                  text, re.S)
    if not m:
        sys.exit(col("ERROR: no thebibliography block in main.tex", "red"))
    body = m.group(1)
    parts = re.split(r"\\bibitem\{", body)[1:]
    items = []
    for p in parts:
        key, rest = p.split("}", 1)
        rest = rest.strip()
        title = None
        tm = re.search(r"``(.+?)''", rest, re.S)
        if tm:
            title = strip_tex(tm.group(1)).rstrip(",. ")
        authors = strip_tex(rest[:tm.start()]) if tm else ""
        vm = re.search(r"\\textit\{(.+?)\}", rest, re.S)
        venue = strip_tex(vm.group(1)) if vm else ""
        years = re.findall(r"\b(19|20)\d\d\b", rest)
        year = int((re.findall(r"\b((?:19|20)\d\d)\b", rest) or [0])[-1])
        ax = re.search(r"arXiv:(\d{4}\.\d{4,5})", rest)
        doi = re.search(r"10\.\d{4,9}/[^\s,}]+", rest)
        items.append({"key": key.strip(), "raw": rest, "title": title,
                      "authors": authors, "venue": venue, "year": year,
                      "arxiv": ax.group(1) if ax else None,
                      "doi": doi.group(0) if doi else None})
    return items

def parse_cites(files):
    """key -> set(files) for every \\cite / \\citet / \\citep occurrence."""
    pat = re.compile(r"\\[Cc]ite[tp]?\*?(?:\[[^\]]*\])*\{([^}]*)\}")
    used = {}
    for f in files:
        txt = f.read_text(encoding="utf-8", errors="ignore")
        # ignore commented-out lines
        txt = "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in txt.splitlines())
        for m in pat.finditer(txt):
            for k in m.group(1).split(","):
                k = k.strip()
                if k:
                    used.setdefault(k, set()).add(f.name)
    return used

def parse_summaries(path):
    """key -> {'year','authors_line'} from SUMMARIES.md Citation lines."""
    if not path.exists():
        return {}
    out = {}
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "**Citation:**" not in ln and "Citation:" not in ln:
            continue
        km = re.search(r"`([A-Za-z][A-Za-z0-9]+)`\s*$", ln.strip())
        if not km:
            km = re.search(r"`([A-Za-z][A-Za-z0-9]+)`", ln)
        if not km:
            continue
        yr = re.findall(r"\b((?:19|20)\d\d)\b", ln)
        out[km.group(1)] = {"year": int(yr[-1]) if yr else 0, "line": ln.strip()}
    return out

def first_surname(authors):
    """Grab a plausible first-author surname from a bibitem author string."""
    if not authors:
        return ""
    first = re.split(r",| and ", authors)[0].strip()
    toks = [t for t in first.split() if len(t) > 1 and not t.endswith(".")]
    return (toks[-1] if toks else first).lower()

# --------------------------------------------------------------------------- #
# online resolution (layer 2)
# --------------------------------------------------------------------------- #
def _get(url, timeout=15, retries=3):
    req = urllib.request.Request(url, headers={
        "User-Agent": "verify-citations/1.0 (mailto:noamshakedcohen@gmail.com)"})
    last = None
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "ignore")
        except Exception as e:            # DBLP/APIs reset connections under load
            last = e
            time.sleep(0.8 * (i + 1))
    raise last

def _ratio(a, b):
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()

def resolve_arxiv_id(axid):
    try:
        xml = _get(f"http://export.arxiv.org/api/query?id_list={axid}")
    except Exception as e:
        return None, f"arxiv-error:{e}"
    tm = re.search(r"<entry>.*?<title>(.*?)</title>", xml, re.S)
    if not tm:
        return None, "arxiv-noentry"
    aus = re.findall(r"<author>\s*<name>(.*?)</name>", xml, re.S)
    ym = re.search(r"<published>(\d{4})", xml)
    return {"title": re.sub(r"\s+", " ", tm.group(1)).strip(),
            "authors": aus, "year": int(ym.group(1)) if ym else 0,
            "src": "arxiv"}, None

def resolve_crossref(title):
    try:
        q = urllib.parse.urlencode({"query.bibliographic": title, "rows": 5})
        js = json.loads(_get(f"https://api.crossref.org/works?{q}"))
    except Exception as e:
        return None, f"crossref-error:{e}"
    best, bestr = None, 0.0
    for it in js.get("message", {}).get("items", []):
        t = (it.get("title") or [""])[0]
        r = _ratio(title, t)
        if r > bestr:
            aus = [a.get("family", "") for a in it.get("author", [])]
            dp = it.get("published-print") or it.get("published-online") or \
                 it.get("issued") or {}
            yr = (dp.get("date-parts") or [[0]])[0][0]
            best, bestr = {"title": t, "authors": aus, "year": yr or 0,
                           "src": "crossref"}, r
    return (best, None) if best else (None, "crossref-nohit")

def resolve_dblp(title):
    """DBLP indexes CS conference/journal papers (USENIX, ICLR, NeurIPS, JMLR)
    far better than Crossref — the right source for this paper's venues."""
    try:
        q = urllib.parse.urlencode({"q": title, "format": "json", "h": 5})
        js = json.loads(_get(f"https://dblp.org/search/publ/api?{q}"))
    except Exception as e:
        return None, f"dblp-error:{e}"
    hits = (js.get("result", {}).get("hits", {}) or {}).get("hit", [])
    best, bestr = None, 0.0
    for h in hits:
        info = h.get("info", {})
        t = (info.get("title") or "").rstrip(".")
        r = _ratio(title, t)
        if r > bestr:
            au = info.get("authors", {}).get("author", [])
            if isinstance(au, dict):
                au = [au]
            aus = [a.get("text", "") if isinstance(a, dict) else str(a) for a in au]
            best, bestr = {"title": t, "authors": aus,
                           "year": int(info.get("year", 0) or 0),
                           "src": "dblp"}, r
    return (best, None) if best else (None, "dblp-nohit")

def resolve_openalex(title):
    """OpenAlex has broad coverage incl. USENIX, TPAMI, and pre-2005 papers that
    Crossref/DBLP title search often miss."""
    try:
        q = urllib.parse.urlencode({"search": title, "per-page": 5,
                                    "mailto": "noamshakedcohen@gmail.com"})
        js = json.loads(_get(f"https://api.openalex.org/works?{q}"))
    except Exception as e:
        return None, f"openalex-error:{e}"
    best, bestr = None, 0.0
    for it in js.get("results", []):
        t = it.get("title") or it.get("display_name") or ""
        r = _ratio(title, t)
        if r > bestr:
            aus = [a.get("author", {}).get("display_name", "")
                   for a in it.get("authorships", [])]
            best, bestr = {"title": t, "authors": aus,
                           "year": int(it.get("publication_year") or 0),
                           "src": "openalex"}, r
    return (best, None) if best else (None, "openalex-nohit")

def _surname(name):
    if not name:
        return ""
    name = re.sub(r"\s+\d{3,4}$", "", name.strip())   # drop DBLP homonym id "Gama 0001"
    return deaccent(re.split(r"[ ,]", name.strip())[-1]).lower()

def verdict(entry, rec, tratio):
    """Compare a bibitem to a resolved record -> (status, detail).

    A record is only trusted when its title genuinely matches (>=0.85); below
    that the record is a *different* paper, so we do NOT assert author/year
    disagreements against it (those caused false 'mismatch' noise)."""
    if rec is None or tratio < 0.85:
        return "NOT-FOUND", f"best-title~{tratio:.2f}" if rec else ""
    detail = []
    esur = deaccent(first_surname(entry["authors"]))
    rsurs = {_surname(a) for a in rec["authors"] if a}
    if esur and rsurs and not any(_ratio(esur, r) >= 0.8 or esur in r or r in esur
                                  for r in rsurs):
        detail.append(f"author:{esur}!~{sorted(rsurs)[:3]}")
    if entry["year"] and rec["year"] and abs(entry["year"] - rec["year"]) > 1:
        detail.append(f"year:{entry['year']}!={rec['year']}")
    if detail:
        return "MISMATCH", ";".join(detail)
    return "CONFIRMED", f"{rec['src']} title~{tratio:.2f}"

def resolve_entry(entry):
    """Gather candidates from arXiv-id, DBLP, Crossref, arXiv-title; keep the
    best title match, then verdict against it."""
    cands = []
    if entry["arxiv"]:
        rec, _ = resolve_arxiv_id(entry["arxiv"])
        if rec:
            cands.append(rec)
    if entry["title"]:
        for fn in (resolve_dblp, resolve_openalex, resolve_crossref):
            rec, _ = fn(entry["title"])
            if rec:
                cands.append(rec)
        try:                          # arXiv title search
            q = urllib.parse.quote(entry["title"])
            xml = _get("http://export.arxiv.org/api/query?"
                       f"search_query=ti:%22{q}%22&max_results=3")
            tm = re.search(r"<entry>.*?<title>(.*?)</title>", xml, re.S)
            if tm:
                cands.append({"title": re.sub(r"\s+", " ", tm.group(1)).strip(),
                              "authors": re.findall(r"<name>(.*?)</name>", xml),
                              "year": int((re.search(r"<published>(\d{4})", xml)
                                           or re.match("", "")).group(1))
                                      if re.search(r"<published>(\d{4})", xml) else 0,
                              "src": "arxiv-ti"})
        except Exception:
            pass
    if not entry["title"]:
        return {"status": "NOT-FOUND", "detail": "no-title", "resolved": None}
    if not cands:
        return {"status": "NOT-FOUND", "detail": "no-hits", "resolved": None}
    # rank by title similarity, with a small bonus for matching the printed year
    # (breaks ties toward the right paper when titles nearly collide)
    def _score(r):
        s = _ratio(entry["title"], r["title"])
        if entry["year"] and r["year"] and abs(entry["year"] - r["year"]) <= 1:
            s += 0.06
        return s
    best = max(cands, key=_score)
    tr = _ratio(entry["title"], best["title"])
    st, dt = verdict(entry, best, tr)
    return {"status": st, "detail": dt, "resolved": best}

# --------------------------------------------------------------------------- #
def entry_hash(e):
    return hashlib.sha1(e["raw"].encode("utf-8")).hexdigest()[:12]

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--online", action="store_true",
                    help="resolve entries against arXiv+Crossref (cached afterwards)")
    ap.add_argument("--refresh", action="store_true",
                    help="ignore cache and re-resolve online (implies --online)")
    ap.add_argument("--only", help="verify a single bibitem key")
    ap.add_argument("--json", dest="as_json", action="store_true",
                    help="machine-readable JSON report to stdout")
    args = ap.parse_args()
    if args.refresh:
        args.online = True

    if not MAIN.exists():
        sys.exit(col(f"ERROR: {MAIN} not found", "red"))
    items = parse_bibitems(MAIN.read_text(encoding="utf-8", errors="ignore"))
    if args.only:
        items = [e for e in items if e["key"] == args.only]
        if not items:
            sys.exit(col(f"ERROR: no bibitem {args.only!r}", "red"))
    by_key = {}
    dups = []
    for e in items:
        if e["key"] in by_key:
            dups.append(e["key"])
        by_key[e["key"]] = e

    texfiles = [MAIN] + sorted(SECTIONS.glob("*.tex")) if SECTIONS.exists() else [MAIN]
    used = parse_cites(texfiles)
    summ = parse_summaries(SUMMARIES)

    errors, warns = [], []
    # cross-reference ------------------------------------------------------- #
    # (skipped under --only: the bibitem set is intentionally incomplete then)
    for k in (sorted(used) if not args.only else []):
        if k not in by_key:
            errors.append(("undefined-cite", k,
                           f"cited in {sorted(used[k])} but no \\bibitem"))
    for k in dups:
        errors.append(("duplicate-key", k, "defined more than once"))
    for e in items:
        if e["key"] not in used and not args.only:
            warns.append(("unused", e["key"], "defined but never \\cite'd"))
        if not e["title"]:
            warns.append(("no-title", e["key"], "could not parse a title"))
        # key-year vs printed-year
        ky = re.search(r"((?:19|20)\d\d)", e["key"])
        if ky and e["year"] and abs(int(ky.group(1)) - e["year"]) > 1:
            warns.append(("key-year", e["key"],
                          f"key says {ky.group(1)}, entry prints {e['year']}"))
        # bibitem vs SUMMARIES
        s = summ.get(e["key"])
        if s:
            if s["year"] and e["year"] and abs(s["year"] - e["year"]) > 1:
                warns.append(("summ-year", e["key"],
                              f"SUMMARIES {s['year']} vs entry {e['year']}"))
            sur = first_surname(e["authors"])
            if sur and sur not in strip_tex(s["line"]).lower():
                warns.append(("summ-author", e["key"],
                              f"first author {sur!r} not on SUMMARIES line"))

    # online ---------------------------------------------------------------- #
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    online_rows = {}
    if args.online or (not args.only and cache):
        for e in items:
            h = entry_hash(e)
            ck = e["key"]
            cached = cache.get(ck)
            # reuse cache when the entry is unchanged AND already CONFIRMED; a
            # cached NOT-FOUND/MISMATCH is re-resolved (self-healing after a
            # transient API reset) unless we're offline.
            good = (cached and cached.get("hash") == h
                    and cached.get("status") == "CONFIRMED")
            if good and not args.refresh:
                res = cached
            elif args.online:
                r = resolve_entry(e)
                res = {"hash": h, "status": r["status"], "detail": r["detail"],
                       "resolved_title": (r["resolved"] or {}).get("title", ""),
                       "checked": time.strftime("%Y-%m-%d")}
                cache[ck] = res
                CACHE.write_text(json.dumps(cache, indent=1, sort_keys=True))
                time.sleep(0.25)         # be polite to the APIs
            elif cached and cached.get("hash") == h:
                res = cached            # offline replay of a prior verdict
            else:
                continue
            online_rows[ck] = res
            if res["status"] == "NOT-FOUND":
                errors.append(("not-found", ck,
                               f"unresolvable online ({res['detail']})"))
            elif res["status"] == "MISMATCH":
                warns.append(("online-mismatch", ck, res["detail"]))

    # report ---------------------------------------------------------------- #
    if args.as_json:
        print(json.dumps({"n_bibitems": len(items), "n_cited": len(used),
                          "errors": errors, "warnings": warns,
                          "online": online_rows}, indent=2))
        return 1 if errors else 0

    print(col(f"\n  citation verification  —  {len(items)} \\bibitem, "
              f"{len(used)} distinct keys cited\n", "bold"))
    def block(title, rows, c):
        if not rows:
            return
        print(col(f"  {title} ({len(rows)})", c))
        for kind, key, msg in rows:
            print(f"    {col(kind,'dim'):<28} {col(key,c):<22} {msg}")
        print()
    block("ERRORS", errors, "red")
    block("WARNINGS", warns, "yel")
    if online_rows:
        ok = sum(1 for r in online_rows.values() if r["status"] == "CONFIRMED")
        print(col(f"  ONLINE  {ok}/{len(online_rows)} CONFIRMED  "
                  f"({'cache' if not args.online else 'live'})", "grn"))
        for k, r in sorted(online_rows.items()):
            if r["status"] != "CONFIRMED":
                print(f"    {col(r['status'],'yel'):<20} {k:<22} {r['detail']}")
        print()
    if not errors and not warns:
        print(col("  clean — no internal inconsistencies\n", "grn"))
    elif not errors:
        print(col("  no hard errors; warnings are advisory\n", "grn"))
    else:
        print(col(f"  {len(errors)} hard error(s)\n", "red"))
    if not online_rows:
        print(col("  (run with --online to verify entries are real papers)\n", "dim"))
    return 1 if errors else 0

if __name__ == "__main__":
    sys.exit(main())
