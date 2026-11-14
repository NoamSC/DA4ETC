"""m1_mawi_flight: does MAWI (Japan, unlabeled) show the 17-Feb-2025 Google server-flight step?

Purpose : per-day distributions, MAWI samplepoint-F 10-21 Feb 2025 (2-GiB prefix = first ~4 min of
          each 14:00 JST trace), of two server-side quantities for new QUIC (UDP/443, v1) flows:
            win10 = server->client UDP payload bytes in the flow's first 10 packets (CESNET-style),
            fl1   = server handshake flight: bytes of all server datagrams led by an Initial/Handshake
                    packet before the server's first 1-RTT datagram (<= 30 packets recorded per flow;
                    flows where no server 1-RTT datagram was seen are dropped). Unlike win10 it does
                    not depend on how many client packets fill the 10-packet window, nor on
                    anti-amplification pauses.
          Handshake class from the QUIC long headers MAWI keeps: full = no client 0-RTT packet and
          no Initial token (first contact, no PSK expected); resumed = client sent 0-RTT.
          Server groups per day (Crypto-PAn keys change per trace): TOP6 = heaviest IPv6 /32,
          TOP4 = heaviest IPv4 /15 by new QUIC flows (largest QUIC operator; 8-byte server CIDs and
          NEW_TOKEN use as Google front ends), TOP = union, REST = all others, REST_CID20 = others
          with 20-byte server CIDs. TCP/443 to the same groups: fl1 = server data bytes from the
          server's first data packet to the client's next data packet; win10 = server bytes in the
          first 10 data packets. The server Initial Length is reported but is padded to the datagram
          size by these servers, so it carries no ServerHello/key-share size information.
          Before = Mon 10, Wed 12, Thu 13, Fri 14 Feb (Tue 11 Feb is a Japanese national holiday,
          kept in the per-day table only); after = Mon-Fri 17-21 Feb.
Inputs  : /home/anatbr/dataset/mawi/samplepoint-F/flows/<day>_{udp,tcp}.parquet (m1_mawi_flows)
Outputs : results/anatomy/mawi/m1_mawi_flight.json, results/anatomy/mawi/m1_mawi_flight.md,
          figs/anatomy/mawi/fig_mawi_flight_daily.png, figs/anatomy/mawi/fig_mawi_flight_hist.png
Run     : python scripts/anatomy/m1_mawi_flight.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BASE = "/home/anatbr/dataset/mawi/samplepoint-F/flows"
OUT_J = "results/anatomy/mawi/m1_mawi_flight.json"
OUT_M = "results/anatomy/mawi/m1_mawi_flight.md"
FIG_D = "figs/anatomy/mawi/fig_mawi_flight_daily.png"
FIG_H = "figs/anatomy/mawi/fig_mawi_flight_hist.png"
BEFORE = ["20250210", "20250212", "20250213", "20250214"]
AFTER = ["20250217", "20250218", "20250219", "20250220", "20250221"]
HOLIDAY = ["20250211"]
RNG = np.random.default_rng(0)
UDP_SLICES = ("ALL", "TOP", "TOP6", "TOP4", "REST", "REST_CID20")


def label_groups(du, dt):
    """Per-day server groups from QUIC flows with a reply; applied to UDP and TCP frames."""
    q = du[(du.n_s2c > 0) & (du.c_ver == 1)]
    g6 = q[q.ipver == 6].grp.value_counts()
    g4 = (q[q.ipver == 4].grp // 2).value_counts()
    top6, top4 = g6.index[0], g4.index[0]
    info = {"top6_share": float(g6.iloc[0] / len(q)), "top4_share": float(g4.iloc[0] / len(q)),
            "top6_rank2_share": float(g6.iloc[1] / len(q)), "top4_rank2_share": float(g4.iloc[1] / len(q))}
    for df in (du, dt):
        is6 = (df.ipver == 6) & (df.grp == top6)
        is4 = (df.ipver == 4) & ((df.grp // 2) == top4)
        df["slice"] = np.where(is6, "TOP6", np.where(is4, "TOP4", "REST"))
    for nm in ("TOP6", "TOP4"):
        x = q.loc[du.loc[q.index, "slice"] == nm]
        info[nm.lower() + "_scid8"] = float((x.s_scil == 8).mean())
        info[nm.lower() + "_token_rate"] = float((x.c_tok > 0).mean())
    return info


def udp_slices(df):
    return {"ALL": np.ones(len(df), bool), "TOP": (df.slice != "REST").values, "TOP6": (df.slice == "TOP6").values,
            "TOP4": (df.slice == "TOP4").values, "REST": (df.slice == "REST").values,
            "REST_CID20": ((df.slice == "REST") & (df.s_scil == 20)).values}


def classes(df):
    return {"full": ((~df.zero_rtt) & (df.c_tok == 0)).values, "resumed": df.zero_rtt.values}


def dist(x, k=3):
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0}
    v, c = np.unique(x, return_counts=True)
    o = np.argsort(-c)[:k]
    return {"n": int(len(x)), "median": float(np.median(x)), "mean": float(x.mean()),
            "p25": float(np.percentile(x, 25)), "p75": float(np.percentile(x, 75)),
            "top_values": [[float(v[i]), float(c[i] / len(x))] for i in o]}


def med_ci(a, b, n=1000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 20 or len(b) < 20:
        return None
    d = [np.median(RNG.choice(b, len(b))) - np.median(RNG.choice(a, len(a))) for _ in range(n)]
    return {"delta_median": float(np.median(b) - np.median(a)), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "median_before": float(np.median(a)), "median_after": float(np.median(b)),
            "mean_before": float(a.mean()), "mean_after": float(b.mean()), "n_before": len(a), "n_after": len(b)}


def load():
    days = sorted(os.path.basename(p)[:8] for p in glob.glob(os.path.join(BASE, "*_udp.parquet")))
    U, T, G, meta = {}, {}, {}, {}
    for d in days:
        du = pd.read_parquet(os.path.join(BASE, f"{d}_udp.parquet"))
        dt = pd.read_parquet(os.path.join(BASE, f"{d}_tcp.parquet"))
        G[d] = label_groups(du, dt)
        meta[d] = {"quic_flows_new": int(len(du)), "quic_reply_frac": float((du.n_s2c > 0).mean()),
                   "trace_seconds": float(du.ts.max() - du.ts.min()), "tcp_flows_new": int(len(dt)),
                   "tcp_synack_frac": float(dt.synack.mean())}
        U[d] = du[(du.n_s2c > 0) & (du.c_ver == 1) & (du.s_typ == 0)].reset_index(drop=True)
        T[d] = dt[dt.synack & (dt.n_s2c > 0)].reset_index(drop=True)
    return days, U, T, G, meta


def main():
    days, U, T, G, meta = load()
    res = {"days": days, "before": BEFORE, "after": AFTER, "holiday_excluded_from_pooled": HOLIDAY,
           "groups": G, "per_day": {}, "pooled": {}}
    for d in days:
        q, t = U[d], T[d]
        e = dict(meta[d], udp={}, tcp={})
        for sn, sm in udp_slices(q).items():
            for cn, cm in classes(q).items():
                x = q[sm & cm]
                c = x[x.hs_complete]
                e["udp"][f"{sn}/{cn}"] = {"win10": dist(x.flight), "fl1": dist(c.fl1),
                                          "hs_complete_frac": float(x.hs_complete.mean()) if len(x) else None,
                                          "srv_initial_len_median": float(x.s_init_max.median()) if len(x) else None,
                                          "srv_initial_ge1000_frac": float((x.s_init_max >= 1000).mean()) if len(x) else None,
                                          "c_before_2plus_frac": float((x.c_before >= 2).mean()) if len(x) else None}
        tsl = {"ALL": np.ones(len(t), bool), "TOP": (t.slice != "REST").values, "REST": (t.slice == "REST").values}
        for sn, sm in tsl.items():
            x = t[sm]
            e["tcp"][sn] = {"win10": dist(x.flight), "fl1": dist(x[x.hs_complete].fl1)}
        res["per_day"][d] = e
    b = [d for d in BEFORE if d in U]
    a = [d for d in AFTER if d in U]
    for sn in UDP_SLICES:
        for cn in ("full", "resumed"):
            pick = lambda ds: pd.concat([U[d][udp_slices(U[d])[sn] & classes(U[d])[cn]] for d in ds])  # noqa: E731
            xb, xa = pick(b), pick(a)
            res["pooled"][f"udp/{sn}/{cn}"] = {
                "win10": med_ci(xb.flight, xa.flight), "fl1": med_ci(xb[xb.hs_complete].fl1, xa[xa.hs_complete].fl1),
                "fl1_top_before": dist(xb[xb.hs_complete].fl1, 4).get("top_values"),
                "fl1_top_after": dist(xa[xa.hs_complete].fl1, 4).get("top_values"),
                "srv_initial_len_median": [float(xb.s_init_max.median()), float(xa.s_init_max.median())]}
    for sn in ("ALL", "TOP", "REST"):
        pick = lambda ds: pd.concat([T[d][(T[d].slice != "REST") if sn == "TOP" else (T[d].slice == "REST") if sn == "REST"  # noqa: E731
                                          else np.ones(len(T[d]), bool)] for d in ds])
        xb, xa = pick(b), pick(a)
        res["pooled"][f"tcp/{sn}"] = {"win10": med_ci(xb.flight, xa.flight),
                                      "fl1": med_ci(xb[xb.hs_complete].fl1, xa[xa.hs_complete].fl1),
                                      "fl1_top_before": dist(xb[xb.hs_complete].fl1, 4).get("top_values"),
                                      "fl1_top_after": dist(xa[xa.hs_complete].fl1, 4).get("top_values")}
    # step size vs day-to-day noise for the key series (per-day medians)
    res["step_vs_noise"] = {}
    for key, getter in {"udp TOP/full fl1": lambda d: res["per_day"][d]["udp"]["TOP/full"]["fl1"]["median"],
                        "udp TOP/full win10": lambda d: res["per_day"][d]["udp"]["TOP/full"]["win10"]["median"],
                        "udp TOP4/full win10": lambda d: res["per_day"][d]["udp"]["TOP4/full"]["win10"]["median"],
                        "udp TOP6/full win10": lambda d: res["per_day"][d]["udp"]["TOP6/full"]["win10"]["median"],
                        "udp TOP4/full fl1": lambda d: res["per_day"][d]["udp"]["TOP4/full"]["fl1"]["median"],
                        "udp TOP6/full fl1": lambda d: res["per_day"][d]["udp"]["TOP6/full"]["fl1"]["median"],
                        "tcp TOP fl1": lambda d: res["per_day"][d]["tcp"]["TOP"]["fl1"]["median"]}.items():
        yb, ya = np.array([getter(d) for d in b]), np.array([getter(d) for d in a])
        res["step_vs_noise"][key] = {"mean_before": float(yb.mean()), "mean_after": float(ya.mean()),
                                     "step": float(ya.mean() - yb.mean()),
                                     "sd_within": float(np.sqrt((yb.var(ddof=1) + ya.var(ddof=1)) / 2))}
    os.makedirs(os.path.dirname(OUT_J), exist_ok=True)
    with open(OUT_J, "w") as f:
        json.dump(res, f, indent=1)
    write_md(res)
    figures(res, U, T, b, a)


def write_md(res):
    fmt = lambda v: "-" if v is None else f"{v:.0f}"  # noqa: E731
    top = lambda dd: "-" if dd.get("n", 0) == 0 else f"{dd['top_values'][0][0]:.0f} ({dd['top_values'][0][1]:.2f})"  # noqa: E731
    L = ["# MAWI samplepoint-F: server flight around 17 Feb 2025 (m1_mawi_flight.py)", "",
         "New QUIC v1 flows on UDP/443 whose first packet is a client Initial and that got a server reply. win10 = server",
         "UDP payload bytes in the first 10 packets (CESNET-style); fl1 = server handshake flight (all server Initial/Handshake-led",
         "datagrams before its first 1-RTT datagram; independent of client packet count). full = no 0-RTT, no Initial token.",
         "TOP = heaviest IPv6 /32 + heaviest IPv4 /15 of the day (Google-like: 8-B server CIDs, NEW_TOKEN). TCP fl1 = server",
         "data bytes from its first data packet to the client's next data packet. Medians in bytes; mode = most common exact value (share).", "",
         "| day | sec | TOP full n | TOP full win10 med | TOP full fl1 med | TOP full fl1 mode | TOP srv Initial Length (padded) | TOP resumed fl1 med | REST full win10 med | REST full fl1 med | TCP TOP fl1 med | TCP TOP fl1 mode | TCP REST fl1 med |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in res["days"]:
        p = res["per_day"][d]
        u = p["udp"]
        tag = " (JP holiday)" if d in HOLIDAY else " (Sat)" if d == "20250215" else " (Sun)" if d == "20250216" else ""
        L.append(f"| {d}{tag} | {p['trace_seconds']:.0f} | {u['TOP/full']['win10']['n']} | {fmt(u['TOP/full']['win10'].get('median'))} | "
                 f"{fmt(u['TOP/full']['fl1'].get('median'))} | {top(u['TOP/full']['fl1'])} | {fmt(u['TOP/full']['srv_initial_len_median'])} | "
                 f"{fmt(u['TOP/resumed']['fl1'].get('median'))} | {fmt(u['REST/full']['win10'].get('median'))} | {fmt(u['REST/full']['fl1'].get('median'))} | "
                 f"{fmt(p['tcp']['TOP']['fl1'].get('median'))} | {top(p['tcp']['TOP']['fl1'])} | {fmt(p['tcp']['REST']['fl1'].get('median'))} |")
    L += ["", "Per group (full handshakes): median win10 / median fl1 / mean fl1, bytes", "",
          "| day | TOP4 win10 | TOP4 fl1 | TOP4 fl1 mean | TOP6 win10 | TOP6 fl1 | TOP6 fl1 mean | REST_CID20 fl1 |", "|---|---|---|---|---|---|---|---|"]
    for d in res["days"]:
        u = res["per_day"][d]["udp"]
        L.append(f"| {d} | {fmt(u['TOP4/full']['win10'].get('median'))} | {fmt(u['TOP4/full']['fl1'].get('median'))} | {fmt(u['TOP4/full']['fl1'].get('mean'))} | "
                 f"{fmt(u['TOP6/full']['win10'].get('median'))} | {fmt(u['TOP6/full']['fl1'].get('median'))} | {fmt(u['TOP6/full']['fl1'].get('mean'))} | "
                 f"{fmt(u['REST_CID20/full']['fl1'].get('median'))} |")
    L += ["", "Pooled before (10,12,13,14 Feb) vs after (17-21 Feb): median (after - before), bootstrap 95% CI; fl1 modes before -> after", "",
          "| slice/class | metric | n before | n after | med before | med after | delta | 95% CI | top fl1 values before | top fl1 values after |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    tv = lambda v: "-" if not v else ", ".join(f"{x:.0f}:{s:.2f}" for x, s in v[:3])  # noqa: E731
    for k, e in res["pooled"].items():
        for m in ("win10", "fl1"):
            f = e[m]
            if f is None:
                continue
            extra = f"| {tv(e['fl1_top_before'])} | {tv(e['fl1_top_after'])} |" if m == "fl1" else "| | |"
            L.append(f"| {k} | {m} | {f['n_before']} | {f['n_after']} | {f['median_before']:.0f} | {f['median_after']:.0f} | "
                     f"{f['delta_median']:+.0f} | [{f['ci95'][0]:+.0f}, {f['ci95'][1]:+.0f}] {extra}")
    L += ["", "Step vs day-to-day noise (per-day medians):", ""]
    for k, e in res["step_vs_noise"].items():
        L.append(f"- {k}: before {e['mean_before']:.0f}, after {e['mean_after']:.0f}, step {e['step']:+.0f}, within-period SD {e['sd_within']:.0f}")
    with open(OUT_M, "w") as fo:
        fo.write("\n".join(L) + "\n")


def figures(res, U, T, b, a):
    os.makedirs(os.path.dirname(FIG_D), exist_ok=True)
    days = res["days"]
    xs = np.arange(len(days))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    series = [("udp", "TOP/full", "fl1", "QUIC top group, full hs", "#1f5fbf", "o-"),
              ("udp", "TOP/resumed", "fl1", "QUIC top group, 0-RTT", "#8fb3e8", "o-"),
              ("udp", "REST/full", "fl1", "QUIC other servers, full hs", "#c0392b", "o-"),
              ("tcp", "TOP", "fl1", "TLS/TCP top group", "#555555", "s--"),
              ("tcp", "REST", "fl1", "TLS/TCP other servers", "#aaaaaa", "s--")]
    for ax, metric, title in ((axs[0], "fl1", "server handshake flight (fl1)"), (axs[1], "win10", "server bytes in first 10 pkts (win10)")):
        for proto, k, _, lab, c, st in series:
            y = [res["per_day"][d][proto][k][metric].get("median", np.nan) for d in days]
            ax.plot(xs, y, st, label=lab, color=c, ms=4)
        if "20250217" in days:
            ax.axvline(days.index("20250217") - 0.5, color="k", lw=0.8, ls=":")
        ax.set_xticks(xs, [d[6:] for d in days])
        ax.set_xlabel("day (Feb 2025, 14:00 JST trace)")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("median bytes")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_D, dpi=150)
    plt.close(fig)
    bins = np.arange(0, 12001, 50)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    panels = [("TOP4", "QUIC top IPv4 /15, full hs, fl1"), ("TOP6", "QUIC top IPv6 /32, full hs, fl1"), ("TCP", "TLS/TCP top group, fl1")]
    for ax, (sn, title) in zip(axs, panels):
        for ds, lab, c in ((b, "10,12-14 Feb", "#1f5fbf"), (a, "17-21 Feb", "#c0392b")):
            if sn == "TCP":
                x = pd.concat([T[d][(T[d].slice != "REST") & T[d].hs_complete] for d in ds]).fl1
            else:
                x = pd.concat([U[d][udp_slices(U[d])[sn] & classes(U[d])["full"] & U[d].hs_complete.values] for d in ds]).fl1
            ax.hist(x, bins, density=True, histtype="step", label=f"{lab} (n={len(x)})", color=c)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("bytes")
        ax.legend(fontsize=7)
    axs[0].set_ylabel("density")
    fig.tight_layout()
    fig.savefig(FIG_H, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
