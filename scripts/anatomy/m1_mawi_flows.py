"""m1_mawi_flows: per-flow features from m1_mawi_extract records (UDP/443 QUIC + TCP/443).

Purpose : library + cache builder. For every new UDP/443 flow (first packet = client QUIC
          long-header datagram >= 1200 B) compute, over its first 10 packets, the server
          flight (sum of server->client UDP payload bytes), the number of server packets, the
          QUIC long-header fields MAWI keeps (MAWI strips the encrypted payload but keeps the
          QUIC header up to the packet number: type, version, CID lengths, token length, Length),
          a 0-RTT flag (client sent a 0-RTT packet = resumed with early data), the client
          Initial token length, the server SCID length, the Length of the server Initials (padded
          to the datagram size by the big operators, so NOT a ServerHello-size proxy), and fl1 =
          the server's whole long-header handshake flight (bytes before its first 1-RTT datagram),
          the first client datagram size, the largest server datagram, and the signed sizes of
          the first 10 packets (p0..p9, + server->client).
          For every new TCP/443 flow (first packet = bare SYN) with a SYN-ACK: server bytes in
          the first 10 data-bearing packets and fl1 = server data bytes before the client's next
          data packet, ClientHello segment count, first client / largest server data packet and
          p0..p9 over data packets (TCP payload from IP/TCP header lengths; MAWI keeps no payload). Server address prefix (Crypto-PAn, consistent within a day only) is
          kept as a per-day group id: IPv4 /16, IPv6 /32.
Inputs  : /home/anatbr/dataset/mawi/samplepoint-F/rec/<YYYYMMDD>.rec
Outputs : /home/anatbr/dataset/mawi/samplepoint-F/flows/<YYYYMMDD>_{udp,tcp}.parquet (cache, not in repo)
Run     : python scripts/anatomy/m1_mawi_flows.py 20250210 ...
"""
import os
import sys
import time

import numpy as np
import pandas as pd

BASE = "/home/anatbr/dataset/mawi/samplepoint-F"
DT = np.dtype([("ts", "<f8"), ("fkey", "<u8"), ("srv", "<u8"), ("proto", "u1"), ("ipver", "u1"),
               ("dir", "u1"), ("tflags", "u1"), ("l4len", "<u2"), ("ncap", "u1"), ("pad", "u1"),
               ("tseq", "<u4"), ("pl", "u1", (56,))])
NPK = 10  # packets per flow that define the server flight (CESNET-style first-10 PPI window)


def _vint(pl, off, ok):
    """Vectorised QUIC varint at per-row byte offset `off`; returns (value, new_off, ok)."""
    rows = np.arange(len(pl))
    o = np.clip(off, 0, 55)
    b0 = pl[rows, o].astype(np.int64)
    ln = 1 << (b0 >> 6)
    val = b0 & 0x3F
    for k in range(1, 8):
        m = ln > k
        val = np.where(m, (val << 8) | pl[rows, np.clip(o + k, 0, 55)], val)
    ok = ok & (off + ln <= 56)
    return val, off + ln, ok


def quic_long_header(pl, ncap):
    """Parse the QUIC long header MAWI keeps. Returns dict of arrays (-1 where not parsable)."""
    n = len(pl)
    rows = np.arange(n)
    b0 = pl[:, 0].astype(np.int64)
    ver = (pl[:, 1].astype(np.int64) << 24) | (pl[:, 2].astype(np.int64) << 16) | \
          (pl[:, 3].astype(np.int64) << 8) | pl[:, 4]
    is_long = ((b0 & 0x80) != 0) & (ncap >= 6)
    typ = (b0 >> 4) & 3
    # QUIC v2 (0x6b3343cf) rotates the type codes: Initial=1, 0-RTT=2, Handshake=3, Retry=0
    v2 = ver == 0x6B3343CF
    typ = np.where(v2, (typ + 3) & 3, typ)  # map v2 codes onto v1 codes
    dcil = pl[:, 5].astype(np.int64)
    off = 6 + dcil
    scil = np.where(off < 56, pl[rows, np.clip(off, 0, 55)], 0).astype(np.int64)
    off = off + 1 + scil
    ok = is_long & (off < ncap)
    is_init = typ == 0
    tok, off2, ok_t = _vint(pl, off, ok)
    tok = np.where(is_init, tok, 0)
    off = np.where(is_init, off2, off)
    ok = np.where(is_init, ok_t, ok)
    length, off, ok = _vint(pl, off, ok & (off < ncap))
    ok = ok & (off <= ncap)
    return {"is_long": is_long, "ver": np.where(is_long, ver, -1), "typ": np.where(is_long, typ, -1),
            "dcil": np.where(is_long, dcil, -1), "scil": np.where(is_long, scil, -1),
            "tok": np.where(ok, tok, -1), "len": np.where(ok, length, -1)}


def _group_sizes(fkey):
    keys, idx, cnt = np.unique(fkey, return_index=True, return_counts=True)
    fid = np.repeat(np.arange(len(keys)), cnt)
    pos = np.arange(len(fkey)) - np.repeat(idx, cnt)
    return keys, idx, cnt, fid, pos


def udp_flows(r):
    u = r[r["proto"] == 17]
    u = u[np.lexsort((u["ts"], u["fkey"]))]
    keys, idx, cnt, fid, pos = _group_sizes(u["fkey"])
    nf = len(keys)
    h = quic_long_header(u["pl"], u["ncap"].astype(np.int64))
    w = pos < NPK
    s2c = (u["dir"] == 1) & w
    c2s = (u["dir"] == 0) & w
    bc = lambda x: np.bincount(fid, weights=x, minlength=nf)  # noqa: E731
    first = idx
    df = pd.DataFrame({
        "ipver": u["ipver"][first],
        "grp": np.where(u["ipver"][first] == 4, u["srv"][first] >> 16, u["srv"][first] >> 32).astype(np.int64),
        "grp24": np.where(u["ipver"][first] == 4, u["srv"][first] >> 8, u["srv"][first] >> 16).astype(np.int64),
        "ts": u["ts"][first],
        "c_ver": h["ver"][first], "c_dcil": h["dcil"][first], "c_tok": h["tok"][first],
        "flight": bc(np.where(s2c, u["l4len"], 0)),
        "n_s2c": bc(s2c.astype(float)).astype(int),
        "n_c2s": bc(c2s.astype(float)).astype(int),
        "c_bytes": bc(np.where(c2s, u["l4len"], 0)),
        "zero_rtt": bc((c2s & (h["typ"] == 1)).astype(float)) > 0,
        "c_init_n": bc((c2s & (h["typ"] == 0)).astype(float)).astype(int),
    })
    # server-side per-packet header facts: first server packet and first server Initial
    sidx = np.where(u["dir"] == 1)[0]
    fs = pd.Series(sidx).groupby(fid[sidx]).first()
    df["s_typ"] = -2
    df.loc[fs.index, "s_typ"] = h["typ"][fs.values]
    df.loc[fs.index, "s_ver"] = h["ver"][fs.values]
    df.loc[fs.index, "s_scil"] = h["scil"][fs.values]
    df.loc[fs.index, "s_first_len"] = u["l4len"][fs.values]
    si = sidx[(h["typ"][sidx] == 0)]
    fi = pd.Series(si).groupby(fid[si]).first()
    df["s_init_len"] = -1
    df.loc[fi.index, "s_init_len"] = h["len"][fi.values]
    # largest server Initial in the window = the one carrying the ServerHello (the first one is
    # often a bare ACK while a multi-datagram ClientHello is still arriving)
    siw = si[w[si]]
    mx = pd.Series(h["len"][siw]).groupby(fid[siw]).max()
    df["s_init_max"] = -1
    df.loc[mx.index, "s_init_max"] = mx.values
    df["s_n_init"] = bc((s2c & (h["typ"] == 0)).astype(float)).astype(int)
    # server Handshake-packet bytes (datagrams whose first packet is Handshake) in the window
    hs = s2c & (h["typ"] == 2)
    df["s_hs_bytes"] = bc(np.where(hs, u["l4len"], 0))
    df["s_short_bytes"] = bc(np.where(s2c & ~h["is_long"], u["l4len"], 0))
    df["s_init_bytes"] = bc(np.where(s2c & (h["typ"] == 0), u["l4len"], 0))
    # server handshake flight, client-mix independent: all server datagrams whose first packet is a
    # long-header Initial/Handshake packet, sent before the server's first 1-RTT (short-header)
    # datagram, over all recorded packets (<= 30 per flow). Counts the whole ServerHello..Finished
    # flight regardless of anti-amplification pauses and of how many client packets interleave.
    # complete = a server 1-RTT datagram was seen (handshake flight ended inside the record).
    big = 10 ** 6
    is_s = u["dir"] == 1
    fs_pos = np.full(nf, big)
    np.minimum.at(fs_pos, fid[is_s], pos[is_s])
    s_short = is_s & ~h["is_long"]
    b_pos = np.full(nf, big)
    np.minimum.at(b_pos, fid[s_short], pos[s_short])
    pre = is_s & h["is_long"] & ((h["typ"] == 0) | (h["typ"] == 2)) & (pos < b_pos[fid])
    df["hs_complete"] = b_pos < big
    df["fl1"] = bc(np.where(pre, u["l4len"], 0))
    df["fl1_n"] = bc(pre.astype(float)).astype(int)
    df["c_before"] = np.where(fs_pos < big, fs_pos, -1)
    _shape_cols(df, u, fid, pos, nf, w)
    return df


def _shape_cols(df, x, fid, pos, nf, w):
    """Day-invariant size traits: first client packet size, largest server packet, and the signed
    sizes of the window packets p0..p9 (+ server->client, - client->server, 0 = absent)."""
    c = x["dir"] == 0
    cf = np.full(nf, -1)
    ci = np.where(c & w)[0]
    first_c = pd.Series(ci).groupby(fid[ci]).first()
    cf[first_c.index] = x["l4len"][first_c.values]
    df["c_first_len"] = cf
    smax = np.zeros(nf, int)
    np.maximum.at(smax, fid[~c], x["l4len"][~c].astype(int))
    df["s_max_len"] = smax
    P = np.zeros((nf, NPK), np.int16)
    sgn = np.where(c, -1, 1) * x["l4len"].astype(np.int32)
    P[fid[w], pos[w]] = sgn[w]
    for k in range(NPK):
        df[f"p{k}"] = P[:, k]


def tcp_flows(r):
    t = r[r["proto"] == 6]
    t = t[np.lexsort((t["ts"], t["fkey"]))]
    keys, idx, cnt, fid, pos = _group_sizes(t["fkey"])
    nf = len(keys)
    syn = (t["tflags"] & 0x02) != 0
    data = (~syn) & (t["l4len"] > 0)
    # position among data packets
    dpos = np.cumsum(data) - 1
    dstart = np.bincount(fid, weights=data, minlength=nf)
    off = np.concatenate([[0], np.cumsum(dstart)[:-1]])
    dp = dpos - off[fid]
    w = data & (dp < NPK)
    bc = lambda x: np.bincount(fid, weights=x, minlength=nf)  # noqa: E731
    s = t["dir"] == 1
    first = idx
    df = pd.DataFrame({
        "ipver": t["ipver"][first],
        "grp": np.where(t["ipver"][first] == 4, t["srv"][first] >> 16, t["srv"][first] >> 32).astype(np.int64),
        "grp24": np.where(t["ipver"][first] == 4, t["srv"][first] >> 8, t["srv"][first] >> 16).astype(np.int64),
        "ts": t["ts"][first],
        "synack": bc((syn & s).astype(float)) > 0,
        "flight": bc(np.where(w & s, t["l4len"], 0)),
        "n_s2c": bc((w & s).astype(float)).astype(int),
        "n_c2s": bc((w & ~s).astype(float)).astype(int),
        "c_bytes": bc(np.where(w & ~s, t["l4len"], 0)),
        "n_data": bc(data.astype(float)).astype(int),
    })
    # server first flight over TLS/TCP: server data bytes from the server's first data packet up to
    # the client's next data packet (client Finished / key exchange, sent once the server flight
    # arrived; a ClientHello split over 2 segments precedes the server's first data and is skipped).
    # MAWI keeps no TCP payload; sizes come from IP/TCP header lengths.
    big = 10 ** 6
    pos = np.arange(len(t)) - np.repeat(idx, cnt)
    sd = data & s
    fsd = np.full(nf, big)
    np.minimum.at(fsd, fid[sd], pos[sd])
    nxt = data & ~s & (pos > fsd[fid])
    b = np.full(nf, big)
    np.minimum.at(b, fid[nxt], pos[nxt])
    pre = sd & (pos < b[fid])
    df["hs_complete"] = (b < big) & (fsd < big)
    df["fl1"] = bc(np.where(pre, t["l4len"], 0))
    df["fl1_n"] = bc(pre.astype(float)).astype(int)
    df["c_before"] = bc((data & ~s & (pos < fsd[fid])).astype(float)).astype(int)  # ClientHello segments
    d = np.where(data)[0]
    _shape_cols(df, t[d], fid[d], dp[d].astype(int), nf, dp[d] < NPK)
    return df


def build(day):
    out = os.path.join(BASE, "flows")
    os.makedirs(out, exist_ok=True)
    t = time.time()
    r = np.fromfile(os.path.join(BASE, "rec", f"{day}.rec"), dtype=DT)
    du = udp_flows(r)
    du.to_parquet(os.path.join(out, f"{day}_udp.parquet"))
    dt = tcp_flows(r)
    dt.to_parquet(os.path.join(out, f"{day}_tcp.parquet"))
    span = r["ts"].max() - r["ts"].min()
    print(day, f"records={len(r)} span={span:.0f}s udp_flows={len(du)} (reply {(du.n_s2c > 0).mean():.2f}) "
               f"tcp_flows={len(dt)} (synack {dt.synack.mean():.2f}) {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        build(d)
