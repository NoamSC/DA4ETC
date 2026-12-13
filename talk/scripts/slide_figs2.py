"""Figures for slides 12, 18, 19 (crops/annotations of paper figures + docker-registry flows from the agent's a3 json).
Usage: python slide_figs2.py <media_dir> <a3_flow_example.json>
"""
import sys
import json
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

media, a3 = sys.argv[1], sys.argv[2]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
INK, ORACLE = (31, 36, 48), (75, 85, 99)

# ---------- slide 12: maintenance figure, oracles labelled ----------
im = Image.open(f"{media}/fig_maintenance.png").convert("RGB")      # 2100 x 1020
y = lambda v: 96.5 + (1.0 - v) * 792.5                                # from the gridlines (1.0 -> 96.5 px, 0.3 -> 651 px)
d = ImageDraw.Draw(im)
f = ImageFont.truetype(FONTB, 30)
# TLS: the dashed grey line (weekly retraining, all labels) starts at ~x=850
d.text((835, y(0.985)), "oracle: weekly retraining, all labels", font=f, fill=ORACLE, anchor="rm")
d.line([(840, y(0.985)), (852, y(0.94))], fill=ORACLE, width=3)
# QUIC: mean over the last 12 weeks of fine-tuning with every flow labelled = 0.847 (paper Fig. repair), weeks 2025-W10..W22
x0, x1 = 1739, 2021                                                   # 3 Mar and 26 May 2025 (date axis: 1 Jan -> 1535 px, 1 Mar -> 1732 px)
# QUIC weekly oracle: pending (TODO_agent.md, item A)
im.save(f"{media}/fig_maintenance_oracle.png")

# ---------- slide 18: Google apps' weekly F1 (QUIC row of the paper's Fig. hero) ----------
hero = Image.open(f"{media}/fig_hero.png").convert("RGB")             # 2100 x 1080
gy = hero.crop((0, 640, 150, 1000))                                   # y axis of the first QUIC panel
ImageDraw.Draw(gy).rectangle([0, 0, 150, 40], fill="white")          # its title
ImageDraw.Draw(gy).rectangle([0, 320, 150, 360], fill="white")       # its month label
g1 = hero.crop((612, 640, 1090, 1000))                                # google-hangouts
g2 = hero.crop((1092, 640, 1590, 1000))                               # google-calendar
canvas = Image.new("RGB", (gy.width + g2.width, 360), "white")       # google-calendar only
canvas.paste(gy, (0, 0)); canvas.paste(g2, (gy.width, 0))
canvas.save(f"{media}/fig_google_f1.png")

# ---------- slide 19: docker-registry weekly F1 (TLS row), with the y axis of the first panel ----------
yaxis = hero.crop((0, 140, 160, 510))
ImageDraw.Draw(yaxis).rectangle([0, 0, 160, 50], fill="white")      # first panel's title
ImageDraw.Draw(yaxis).rectangle([0, 320, 160, 370], fill="white")   # first panel's "May"
panel = hero.crop((610, 140, 1095, 510))
dock = Image.new("RGB", (160 + panel.width, 370), "white")
dock.paste(yaxis, (0, 0)); dock.paste(panel, (160, 0))
dock.save(f"{media}/fig_docker_f1.png")

# ---------- slide 19: typical docker-registry flow before vs after its step ----------
ex = json.load(open(a3))
BLUE, ORANGE, RED, MUTED = "#2a7bd5", "#ee6a3a", "#c0392b", "#6b7280"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
fig, axes = plt.subplots(2, 1, figsize=(6.0, 4.6), sharex=True)
for ax, key, lab in zip(axes, ["before", "after"], ["before (weeks 24–26)", "after (weeks 27–29)"]):
    p = [v for v in ex[key]["pick"] if v != 0]
    idx = np.arange(1, len(p) + 1)
    for i, v in zip(idx, p):
        first_server = (i == ex[key]["first_server_index"])
        ax.bar(i, v, width=0.6, color=(RED if first_server else (BLUE if v > 0 else ORANGE)),
               edgecolor=(INK and "#1f2430") if first_server else "none", lw=1.6 if first_server else 0)
    fs = ex[key]["first_server_index"]
    val = abs(p[fs - 1])
    ax.annotate(f"first server packet: {val:,} B", xy=(fs + 0.35, -val / 2 if val > 300 else -val - 40),
                xytext=(4.8, -1100), fontsize=15, color=RED, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.5))
    ax.axhline(0, color=MUTED, lw=1.1)
    ax.set_ylim(-1600, 1100)
    ax.set_yticks([-1000, 0, 1000]); ax.set_yticklabels(["1000", "0", "1000"])
    ax.set_ylabel("bytes", color=MUTED)
    ax.text(0.4, 1050, lab, fontsize=15, color=INK and "#1f2430", va="top")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].text(11.6, 1000, "client → server", color=BLUE, ha="right", va="top", fontsize=14)
axes[1].text(11.6, -1550, "server → client", color=ORANGE, ha="right", va="bottom", fontsize=14)
axes[1].set_xticks(range(1, 12)); axes[1].set_xlabel("packet", color=MUTED)
axes[1].set_xlim(0.3, 11.7)
fig.tight_layout()
fig.savefig(f"{media}/fig_docker_flows.png", dpi=300)
print("ok")

# ---------- slide 12 layout: panels large, legend as one column on the right ----------
mo = Image.open(f"{media}/fig_maintenance_oracle.png").convert("RGB")
panels = mo.crop((0, 0, 2100, 790))
cols = [(110, 583, 3), (583, 935, 3), (935, 1365, 2), (1365, 1990, 2)]   # x range, rows per legend column
pieces = [mo.crop((x0, 830, x1, 830 + 55 * n)) for x0, x1, n in cols]
lw = max(p.width for p in pieces); lh = sum(p.height for p in pieces)
out = Image.new("RGB", (panels.width + lw + 20, panels.height), "white")
out.paste(panels, (0, 0))
yy = (panels.height - lh) // 2 - 40
for p in pieces:
    out.paste(p, (panels.width + 20, yy)); yy += p.height
out.save(f"{media}/fig_maintenance_wide.png")
print("wide", out.size)

# ---------- slide "Where the loss comes from": drop the figure legend (the slide's bullets are the legend) ----------
cz = Image.open(f"{media}/fig_causes_slide.png").convert("RGB")       # 1650 x 930, legend in the top ~150 px
cz.crop((0, 170, cz.width, cz.height)).save(f"{media}/fig_causes_nolegend.png")
