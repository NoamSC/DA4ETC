"""Opening video for the ETC-degradation talk (Manim Community).

Render:  manim -r 1920,1080 --fps 30 opener.py S1Wire S2Decay S3Labels S4Title
Stills:  STILL=1 manim -s -r 1920,1080 opener.py S2Decay   (skips the closing fade, saves the busiest frame)

Scenes: what a classifier sees -> a year of decline -> ECH removes the labels -> the two questions + title card.
It deliberately does NOT show the per-app cliffs, so the reveal stays in the talk.
"""
import os
from manim import *

config.background_color = WHITE
config.frame_rate = 30
config.pixel_width = 1920
config.pixel_height = 1080

STILL = os.environ.get("STILL") == "1"

FONT = "TeX Gyre Heros"  # Helvetica clone: matches the Beamer deck's sans font
MONO = "DejaVu Sans Mono"
INK = "#1f2430"
MUTED = "#6b7280"
LIGHT = "#d9dce3"
BLUE = "#2a7bd5"
ORANGE = "#ee6a3a"
GREEN = "#1aa67a"
RED = "#c0392b"
THEME = "#3333B3"  # beamer whale/Boadilla structure blue

# Weekly macro-F1 of the static model on CESNET-TLS-Year22, weeks 17..52 (paper Fig. 8 static line):
# exact values from talk_assets/weekly_macro_f1_tls_static.csv (evaluation rows, all 180 apps, absent = 0;
# mean of weeks 41-52 = 0.6246). The steep drop in weeks 25-26 coincides with the 22 June artifact (paper App. D).
TRAIN_WEEK = 16
WEEKLY_F1 = [0.9207, 0.9015, 0.9087, 0.8916, 0.8726, 0.8711, 0.8601, 0.8695, 0.829, 0.7852, 0.7548, 0.7559,
             0.7388, 0.7302, 0.7378, 0.7367, 0.715, 0.7023, 0.6878, 0.6828, 0.6789, 0.6736, 0.6839, 0.6702,
             0.6739, 0.6558, 0.6612, 0.6554, 0.6329, 0.6296, 0.6345, 0.6308, 0.6166, 0.5842, 0.5876, 0.533]


def T(s, size=36, color=INK, max_width=13.2, **kw):
    t = Text(s, font=FONT, font_size=size, color=color, **kw)
    if t.width > max_width:  # keep every line inside the frame
        t.scale_to_fit_width(max_width)
    return t


def M(s, size=28, color=INK, **kw):
    return Text(s, font=MONO, font_size=size, color=color, **kw)


def padlock(color=INK, scale=1.0):
    body = RoundedRectangle(width=0.36, height=0.28, corner_radius=0.05,
                            fill_color=color, fill_opacity=1, stroke_width=0)
    shackle = Arc(radius=0.12, start_angle=0, angle=PI, stroke_color=color, stroke_width=6)
    shackle.next_to(body, UP, buff=-0.01)
    return VGroup(shackle, body).scale(scale)


def end_scene(scene, run_time=0.6):
    if STILL:
        return
    scene.play(*[FadeOut(m) for m in scene.mobjects], run_time=run_time)


class S1Wire(Scene):
    """What a traffic classifier sees: packets -> sizes / directions / timing -> app label."""

    def construct(self):
        head = T("What a traffic classifier sees", 46, weight=BOLD).to_edge(UP, buff=0.55)

        def endpoint(name, x):
            box = RoundedRectangle(width=2.2, height=1.0, corner_radius=0.15, stroke_color=INK, stroke_width=3)
            return VGroup(box, T(name, 30)).move_to([x, 1.55, 0])

        client, server = endpoint("client", -5.5), endpoint("server", 5.5)
        wire = Line(client.get_right(), server.get_left(), color=MUTED, stroke_width=3)
        self.play(FadeIn(head, shift=0.2 * DOWN), FadeIn(client), FadeIn(server), Create(wire), run_time=1.2)

        # One flow: (direction, bytes, gap before it). +1 = client->server, -1 = server->client. Illustrative.
        flow = [(+1, 250, 0.0), (-1, 1450, 0.45), (-1, 1200, 0.35), (-1, 1430, 0.35), (+1, 120, 0.7),
                (+1, 1210, 0.4), (-1, 50, 0.55), (+1, 1380, 0.5), (-1, 440, 0.4), (+1, 130, 0.75),
                (-1, 470, 0.4), (+1, 1050, 0.6)]
        strip_y, x = -1.55, -5.6
        bars, anims = VGroup(), []
        for d, size, gap in flow:
            x += gap
            h = 1.15 * size / 1500 + 0.04
            col = BLUE if d > 0 else ORANGE
            bar = Rectangle(width=0.32, height=h, fill_color=col, fill_opacity=1, stroke_width=0)
            if d > 0:
                bar.move_to([x, strip_y, 0], aligned_edge=DOWN)
            else:
                bar.move_to([x, strip_y, 0], aligned_edge=UP)
            bars.add(bar)
            start = client.get_right() if d > 0 else server.get_left()
            end = server.get_left() if d > 0 else client.get_right()
            pkt = Rectangle(width=0.2 + 0.55 * size / 1500, height=0.26,
                            fill_color=col, fill_opacity=1, stroke_width=0).move_to(start)
            anims.append(AnimationGroup(
                Succession(FadeIn(pkt, run_time=0.12), pkt.animate(run_time=0.75).move_to(end),
                           FadeOut(pkt, run_time=0.12)),
                Succession(Wait(0.55), GrowFromEdge(bar, DOWN if d > 0 else UP, run_time=0.35)),
            ))
        axis = Line([-5.9, strip_y, 0], [x + 0.4, strip_y, 0], color=MUTED, stroke_width=2)
        legend = VGroup(
            VGroup(Square(0.25, fill_color=BLUE, fill_opacity=1, stroke_width=0), T("client → server", 24, MUTED)).arrange(RIGHT, buff=0.15),
            VGroup(Square(0.25, fill_color=ORANGE, fill_opacity=1, stroke_width=0), T("server → client", 24, MUTED)).arrange(RIGHT, buff=0.15),
        ).arrange(RIGHT, buff=0.6).move_to([-3.0, -3.45, 0])
        self.play(Create(axis), FadeIn(legend), run_time=0.5)
        self.play(LaggedStart(*anims, lag_ratio=0.22), run_time=5.2)

        lock = padlock(INK, 1.1)
        note = T("payload encrypted: only sizes, directions and timing remain", 30)
        cap = VGroup(lock, note).arrange(RIGHT, buff=0.3).move_to([0, 0.45, 0])
        self.play(FadeIn(cap, shift=0.15 * UP), run_time=0.8)

        model = VGroup(RoundedRectangle(width=2.0, height=1.0, corner_radius=0.15, stroke_color=THEME, stroke_width=4,
                                        fill_color=THEME, fill_opacity=0.08),
                       T("classifier", 30, THEME)).move_to([4.6, strip_y, 0])
        arr = Arrow(axis.get_right() + 0.1 * RIGHT, model.get_left(), buff=0.1, color=INK, stroke_width=4)
        tag_txt = M("docker-registry", 26, GREEN)
        tag = VGroup(RoundedRectangle(width=tag_txt.width + 0.5, height=0.75, corner_radius=0.2, stroke_width=0,
                                      fill_color=GREEN, fill_opacity=0.15), tag_txt).move_to([4.6, -3.3, 0])
        arr2 = Arrow(model.get_bottom(), tag.get_top(), buff=0.1, color=INK, stroke_width=4)
        self.play(GrowArrow(arr), FadeIn(model), run_time=0.9)
        self.play(GrowArrow(arr2), FadeIn(tag, shift=0.15 * DOWN), run_time=0.8)
        self.wait(2.0)
        end_scene(self)


class S2Decay(Scene):
    """Train once, freeze, and watch macro-F1 slide over a year of real traffic."""

    def construct(self):
        head = T("Train once. Freeze. Deploy.", 46, weight=BOLD).to_edge(UP, buff=0.55)
        ax = Axes(x_range=[15, 53, 1], y_range=[0.4, 1.0, 0.1], x_length=10.6, y_length=4.4,
                  axis_config={"color": INK, "stroke_width": 2, "include_tip": False, "include_ticks": False})
        ax.move_to([0.45, -0.45, 0])
        grid = VGroup(*[DashedLine(ax.c2p(15, v), ax.c2p(53, v), color=LIGHT, stroke_width=1.5, dash_length=0.08)
                        for v in (0.6, 0.8, 1.0)])
        ylabels = VGroup(*[T(f"{v:.1f}", 24, MUTED).next_to(ax.c2p(15, v), LEFT, buff=0.2) for v in (0.4, 0.6, 0.8, 1.0)])
        ytitle = T("macro-F1", 26, MUTED).next_to(ax.c2p(15, 1.0), UP, buff=0.3).align_to(ylabels, LEFT)
        months = {18: "May", 27: "Jul", 36: "Sep", 44: "Nov", 52: "Dec"}
        xlabels = VGroup(*[T(m, 24, MUTED).next_to(ax.c2p(w, 0.4), DOWN, buff=0.2) for w, m in months.items()])
        cap = T("static model · real backbone TLS traffic, 2022 (CESNET-TLS-Year22)", 24, MUTED).to_edge(DOWN, buff=0.35)

        self.play(FadeIn(head, shift=0.2 * DOWN), Create(ax), FadeIn(grid), FadeIn(ylabels), FadeIn(ytitle),
                  FadeIn(xlabels), run_time=1.2)

        tline = DashedLine(ax.c2p(TRAIN_WEEK, 0.4), ax.c2p(TRAIN_WEEK, 1.0), color=THEME, stroke_width=3, dash_length=0.1)
        tlab = T("trained in week 16, then frozen", 24, THEME).next_to(ax.c2p(TRAIN_WEEK, 1.0), RIGHT, buff=0.15).shift(0.05 * DOWN)
        self.play(Create(tline), FadeIn(tlab), FadeIn(cap), run_time=0.8)

        pts = [ax.c2p(TRAIN_WEEK + 1 + i, v) for i, v in enumerate(WEEKLY_F1)]
        k = ValueTracker(0.0)

        def head_point():
            t = k.get_value()
            i = min(int(t), len(pts) - 2)
            return pts[i] + (t - i) * (pts[i + 1] - pts[i]), i

        def curve():
            p, i = head_point()
            line = VMobject(stroke_color="#555b66", stroke_width=6)
            line.set_points_as_corners(pts[:i + 1] + [p])
            return line

        def readout():
            w = TRAIN_WEEK + 1 + int(round(k.get_value()))
            return T(f"week {w} of 2022", 30, INK).to_corner(UR, buff=0.6).shift(1.0 * DOWN)

        line = always_redraw(curve)
        hdot = always_redraw(lambda: Dot(head_point()[0], radius=0.08, color=INK))
        ro = always_redraw(readout)
        self.add(line, hdot, ro)
        self.play(k.animate.set_value(len(pts) - 1), run_time=7.0, rate_func=linear)

        first, last12 = WEEKLY_F1[0], sum(WEEKLY_F1[-12:]) / 12
        ref = DashedLine(pts[0], ax.c2p(53, first), color=THEME, stroke_width=2, dash_length=0.1)
        mean = Line(ax.c2p(41, last12), ax.c2p(53, last12), color=RED, stroke_width=3)
        mlab = T("last 12 weeks", 22, RED).next_to(mean, DOWN, buff=0.12).align_to(mean, LEFT)
        drop = DoubleArrow(ax.c2p(52.6, first), ax.c2p(52.6, last12), buff=0, color=RED,
                           stroke_width=4, tip_length=0.2)
        txt = T("same model, same apps,\nsteadily worse", 28, RED).next_to(drop, LEFT, buff=0.3).shift(0.7 * UP)
        self.play(Create(ref), Create(mean), FadeIn(mlab), GrowFromCenter(drop), FadeIn(txt), run_time=1.0)
        self.wait(3.0)
        end_scene(self)


class S3Labels(Scene):
    """Labels come free from the SNI; ECH encrypts it."""

    def construct(self):
        head = T("Where do the labels come from?", 46, weight=BOLD).to_edge(UP, buff=0.55)
        ttl = T("TLS ClientHello", 30, weight=BOLD)
        keys = ["version", "cipher_suites", "server_name"]
        vals = ["TLS 1.3", "…", "registry-1.docker.io"]
        rows = VGroup(*[VGroup(M(k_, 24, MUTED), M(v_, 24, INK)) for k_, v_ in zip(keys, vals)])
        for r in rows:
            r[1].next_to(r[0], RIGHT, buff=0.4)
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        for r in rows:  # align the value column
            r[1].align_to(rows[1][1], LEFT)
        content = VGroup(ttl, rows).arrange(DOWN, aligned_edge=LEFT, buff=0.4)
        box = SurroundingRectangle(content, buff=0.4, corner_radius=0.2, color=INK, stroke_width=3)
        hello = VGroup(box, content).move_to([-2.9, 0.2, 0])
        sni_val = rows[2][1]
        hl = SurroundingRectangle(rows[2], buff=0.12, corner_radius=0.08, stroke_width=0,
                                  fill_color=GREEN, fill_opacity=0.15)

        self.play(FadeIn(head, shift=0.2 * DOWN), FadeIn(hello), run_time=1.0)
        self.play(FadeIn(hl), run_time=0.5)

        tag_txt = M("docker-registry", 26, GREEN)
        tag = VGroup(RoundedRectangle(width=tag_txt.width + 0.5, height=0.8, corner_radius=0.2, stroke_width=0,
                                      fill_color=GREEN, fill_opacity=0.15), tag_txt)
        tag.move_to([0, rows[2].get_center()[1], 0]).to_edge(RIGHT, buff=0.45)
        arr = Arrow([box.get_right()[0], rows[2].get_center()[1], 0], tag.get_left(), buff=0.12,
                    color=GREEN, stroke_width=5)
        free = T("free label", 24, GREEN).next_to(arr, UP, buff=0.12)
        note = T("CESNET's large public datasets were labeled this way.", 30).move_to([0, -2.4, 0])
        self.play(GrowArrow(arr), FadeIn(free), FadeIn(tag, shift=0.15 * RIGHT), run_time=0.9)
        self.play(FadeIn(note, shift=0.15 * UP), run_time=0.7)
        self.wait(3.5)

        head2 = T("Encrypted Client Hello (ECH) hides the real server name", 40, weight=BOLD).to_edge(UP, buff=0.55)
        hidden = M("█████████████", 24, INK).move_to(sni_val, aligned_edge=LEFT)
        hl2 = hl.copy().set_fill(LIGHT, opacity=0.6)
        self.play(Transform(head, head2), FadeOut(note), run_time=0.8)
        lock = padlock(INK, 1.2).next_to(hidden, RIGHT, buff=0.3)
        outer = T("the outer handshake shows only the provider's front-end name", 22, MUTED).next_to(box, DOWN, buff=0.2).align_to(box, LEFT)
        self.play(Transform(sni_val, hidden), Transform(hl, hl2), FadeIn(lock, scale=1.4), run_time=0.8)
        self.play(FadeIn(outer), run_time=0.5)

        cross = Cross(tag, stroke_color=RED, stroke_width=6, scale_factor=0.8)
        self.play(arr.animate.set_color(LIGHT), free.animate.set_color(LIGHT), tag.animate.set_opacity(0.35),
                  Create(cross), run_time=0.8)
        note2 = T("No free SNI labels, and no easy way to see which apps are failing.", 30, RED).move_to([0, -2.6, 0])
        ref = T("TLS Encrypted Client Hello, RFC 9849 (2026)", 22, MUTED).to_edge(DOWN, buff=0.4)
        self.play(FadeIn(note2, shift=0.15 * UP), FadeIn(ref), run_time=0.8)
        self.wait(4.5)
        end_scene(self)


class S4Title(Scene):
    """The two questions, then fade to white; the presenter cuts to the deck's title slide."""

    def construct(self):
        q1 = T("Why do these models decay?", 54, weight=BOLD)
        q2 = T("Can we fix them without labels?", 54, weight=BOLD, color=THEME)
        qs = VGroup(q1, q2).arrange(DOWN, buff=0.7)
        self.play(FadeIn(q1, shift=0.2 * UP), run_time=0.8)
        self.wait(0.8)
        self.play(FadeIn(q2, shift=0.2 * UP), run_time=0.8)
        self.wait(3.0)
        self.play(FadeOut(qs), run_time=0.8)
        self.wait(0.3)
