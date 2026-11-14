"""m1_mawi_fetch: resumable, parallel prefix download of MAWI samplepoint-F daily traces.

Purpose : fetch the first --bytes of each daily 14:00 JST 15-min trace (gzip pcap) so the
          gzip stream can be read from the start up to the cut (a prefix = the first minutes);
          --bytes 0 fetches the full trace. Chunks are fetched with HTTP Range in parallel and
          resumed if a part file exists; an existing shorter file is extended, not re-fetched.
Inputs  : https://mawi.wide.ad.jp/mawi/samplepoint-F/<YYYY>/<YYYYMMDD>1400.pcap.gz
Outputs : /home/anatbr/dataset/mawi/samplepoint-F/<YYYYMMDD>.pcap.gz (prefix, not in repo)
Run     : python scripts/anatomy/m1_mawi_fetch.py --bytes 2147483648 20250210 20250211 ...
          python scripts/anatomy/m1_mawi_fetch.py --bytes 0 20241113   (full trace)
"""
import argparse
import os
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "/home/anatbr/dataset/mawi/samplepoint-F"
URL = "https://mawi.wide.ad.jp/mawi/samplepoint-F/{y}/{d}1400.pcap.gz"
CHUNK = 128 * 2**20


def fetch_chunk(url, path, start, end):
    """Download bytes [start, end) of url into path, resuming from its current size."""
    for attempt in range(20):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have >= end - start:
            return
        req = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{end - 1}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(path, "ab") as f:
                shutil.copyfileobj(r, f, 1 << 20)
        except Exception as e:  # noqa: BLE001 - retry on any network error
            print("retry", os.path.basename(path), attempt, repr(e)[:80], flush=True)
            time.sleep(5 + 5 * attempt)
    raise RuntimeError(f"failed {path}")


def total_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bytes", type=int, default=2 * 2**30)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("days", nargs="+")
    a = ap.parse_args()
    os.makedirs(os.path.join(BASE, "parts"), exist_ok=True)
    jobs, plan = [], {}
    for d in a.days:
        url = URL.format(y=d[:4], d=d)
        n = total_size(url) if a.bytes == 0 else min(a.bytes, total_size(url))
        out = os.path.join(BASE, f"{d}.pcap.gz")
        have = os.path.getsize(out) if os.path.exists(out) else 0
        if have >= n:
            print(d, "present", have, flush=True)
            continue
        parts = []
        for i, s in enumerate(range(have, n, CHUNK)):
            p = os.path.join(BASE, "parts", f"{d}.{i:04d}")
            parts.append(p)
            jobs.append((url, p, s, min(s + CHUNK, n)))
        plan[d] = (n, have, parts)
        print(d, "bytes", n, "have", have, "chunks", len(parts), flush=True)
    t = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: fetch_chunk(*j), jobs))
    for d, (n, have, parts) in plan.items():
        out = os.path.join(BASE, f"{d}.pcap.gz")
        with open(out + ".tmp", "wb") as fo:
            for p in ([out] if have else []) + parts:
                with open(p, "rb") as fi:
                    shutil.copyfileobj(fi, fo, 1 << 22)
        assert os.path.getsize(out + ".tmp") == n
        os.replace(out + ".tmp", out)
        for p in parts:
            os.remove(p)
        print(d, "done", n, flush=True)
    print(f"fetched {sum(n - h for n, h, _ in plan.values()) / 2**30:.1f} GiB in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
