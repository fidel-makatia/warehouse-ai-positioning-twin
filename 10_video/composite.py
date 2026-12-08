"""Add large captions, point labels and result cards to the rendered P5 frames, then encode the MP4.

Inputs: renders/frame_####.png (make_clip.py), screen_points.json, video_data.json, and the result files
05_classical/results.json, 06_ai/results.json, 07_drift/results.json. Every number on screen is read from them.

Run:  python 10_video/composite.py     -> 10_video/out/####.png and 10_video/p5_warehouse_positioning.mp4
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V = json.load(open(HERE / "video_data.json"))
REAL = "--real" in sys.argv
SP = json.load(open(HERE / ("screen_points_real.json" if REAL else "screen_points.json")))
RC = json.load(open(ROOT / "05_classical/results.json"))
RA = json.load(open(ROOT / "06_ai/results.json"))
DRF = ROOT / "07_drift/results.json"
RD = json.load(open(DRF)) if DRF.exists() else None
W, H = 1920, 1080
FONT, FONT_B = "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"
INK, SUB = ((245, 246, 248), (190, 196, 206)) if REAL else ((26, 31, 43), (70, 78, 92))
PANEL = (12, 15, 22) if REAL else (255, 255, 255)
PANEL_A = 200 if REAL else 240
if REAL:
    plt.rcParams.update({"text.color": "#f0f2f5", "axes.labelcolor": "#f0f2f5", "xtick.color": "#d8dce2",
                         "ytick.color": "#d8dce2", "axes.edgecolor": "#8a909a"})
C = {"true": (25, 160, 70), "ai": (240, 110, 10), "aoa": (40, 95, 220), "tdoa": (100, 100, 105),
     "los": (25, 160, 70), "nlos": (210, 40, 40), "ap": (30, 120, 230)}
NAME = {"ai": "AI", "aoa": "Angle (AoA)", "tdoa": "Timing (TDoA)"}
A0, B0, C0, D0, E0, N = 1, 211, 601, 1171, 1561, 1800
EX_LEN = 190
DAY1, DAY2, DAY3 = 1200, 1300, 1400
DRIFT_CARD = 1450


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def fade(f, f0, f1, ramp=12):
    """Opacity 0..1 for an element shown on frames f0..f1 with fades at both ends."""
    if f < f0 or f > f1:
        return 0.0
    return float(min(1, (f - f0) / ramp + 0.001, (f1 - f) / ramp + 0.001))


def panel(img, xy, wh, a, radius=26, fill=None, border=None):
    fill = fill or PANEL
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    x, y = xy
    d.rounded_rectangle((x + 6, y + 8, x + wh[0] + 6, y + wh[1] + 8), radius, fill=(0, 0, 0, int(40 * a)))
    d.rounded_rectangle((x, y, x + wh[0], y + wh[1]), radius, fill=(*fill, int(PANEL_A * a)),
                        outline=(*border, int(255 * a)) if border else None, width=4 if border else 0)
    img.alpha_composite(ov)


def text(img, xy, s, size, a, color=INK, bold=False, anchor="la"):
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(ov).text(xy, s, font=font(size, bold), fill=(*color, int(255 * a)), anchor=anchor)
    img.alpha_composite(ov)


def caption(img, f, f0, f1, title, sub=None):
    a = fade(f, f0, f1)
    if a <= 0:
        return
    ft, fs = font(56, True), font(36)
    w = max(ft.getlength(title), fs.getlength(sub) if sub else 0) + 90
    h = 120 if not sub else 185
    panel(img, (60, 50), (w, h), a)
    text(img, (105, 78), title, 56, a, bold=True)
    if sub:
        text(img, (105, 150), sub, 36, a, SUB)


def label(img, f, key, s, color, a, dx=40, dy=-70):
    p = SP.get(str(f), {}).get(key)
    if p is None or a <= 0:
        return
    x, y = p
    fl = font(34, True)
    w = fl.getlength(s) + 40
    lx, ly = x + dx, y + dy
    lx = min(max(lx, 20), W - w - 20)
    ly = min(max(ly, 20), H - 80)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.line((x, y, lx + (0 if dx > 0 else w), ly + 28), fill=(*color, int(255 * a)), width=4)
    d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(*color, int(255 * a)))
    img.alpha_composite(ov)
    panel(img, (lx, ly), (w, 58), a, radius=18, border=color)
    text(img, (lx + 20, ly + 29), s, 34, a, color, bold=True, anchor="lm")


def legend(img, a, rows):
    if a <= 0:
        return
    h = 30 + 52 * len(rows)
    w = 30 + max(font(32).getlength(r[0]) for r in rows) + 80
    panel(img, (60, H - h - 60), (w, h), a)
    for i, (s, col) in enumerate(rows):
        y = H - h - 60 + 40 + 52 * i
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(ov).ellipse((90, y - 13, 116, y + 13), fill=(*col, int(255 * a)))
        img.alpha_composite(ov)
        text(img, (135, y), s, 32, a, INK, anchor="lm")


def footer(img):
    text(img, (W - 40, H - 36), "Simulation · fictional warehouse · ray-traced with NVIDIA Sionna RT" + (" · rendered in Blender Cycles" if REAL else ""), 24, 0.85,
         SUB, anchor="rm")


# ----------------------------------------------------------------------------- cards (matplotlib)
def card_image(fig):
    p = HERE / "_card.png"
    fig.savefig(p, dpi=100, transparent=True)
    plt.close(fig)
    return Image.open(p).convert("RGBA")


def method_card():
    r = {"Timing (TDoA)": RC["day0"]["tdoa"]["all"], "Signal strength\nfingerprint": RC["day0"]["rssi_knn"]["all"],
         "Angle (AoA)": RC["day0"]["aoa"]["all"], "AI": RA["day0"]["ai_direct"]["all"]}
    names = list(r)
    p50 = [r[k]["h_p50"] for k in names]
    p90 = [r[k]["h_p90"] for k in names]
    cols = ["#646469", "#9aa0a8", "#285fdc", "#f06e0a"]
    fig, ax = plt.subplots(figsize=(15, 6.2))
    y = np.arange(len(names))
    ax.barh(y + 0.2, p90, 0.38, color=cols, alpha=0.45, label="worst 10 % (90th percentile)")
    ax.barh(y - 0.2, p50, 0.38, color=cols, label="typical (median)")
    for i in range(len(names)):
        ax.text(p50[i] + 0.4, y[i] - 0.2, f"{p50[i]:.1f} m", va="center", fontsize=20, fontweight="bold")
        ax.text(p90[i] + 0.4, y[i] + 0.2, f"{p90[i]:.1f} m", va="center", fontsize=18, color=("#c8ccd4" if REAL else "#444"))
    ax.set_yticks(y, names, fontsize=22)
    ax.invert_yaxis()
    ax.set_xlabel("horizontal position error (m), held-out aisles, lower is better", fontsize=18)
    ax.tick_params(axis="x", labelsize=16)
    ax.legend(fontsize=17, loc="lower right", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0, max(p90) * 1.18)
    fig.tight_layout()
    return card_image(fig)


def drift_card():
    days = ["day1", "day2", "day3"]
    lab = ["Day 1\npallets moved", "Day 2\nnew rack pair", "Day 3\nforklifts"]
    series = [("none", "no update", "#b8bcc4"), ("cc_style", "cheap update: 40 tagged spots\n+ walking paths, no survey", "#f06e0a"),
              ("oracle", "full re-survey (all tags)", "#e8eaee" if REAL else "#1a1f2b")]
    fig, ax = plt.subplots(figsize=(15, 6.2))
    x = np.arange(3)
    for j, (k, name, col) in enumerate(series):
        v = [RD[d][k]["h_p90"] for d in days]
        ax.bar(x + (j - 1) * 0.27, v, 0.25, color=col, label=name)
        for i, vv in enumerate(v):
            ax.text(x[i] + (j - 1) * 0.27, vv + 0.15, f"{vv:.1f}", ha="center", fontsize=17, fontweight="bold")
    d0 = RA["day0"]["ai_direct"]["all"]["h_p90"]
    ax.axhline(d0, color="#19a046", ls="--", lw=2.5)
    ax.text(2.55, d0 + 0.95, f"AI on day 0: {d0:.1f} m (dashed line)", color="#19a046", fontsize=17, ha="right")
    ax.set_xticks(x, lab, fontsize=20)
    ax.set_ylabel("AI worst-10 % error (m)", fontsize=19)
    ax.tick_params(axis="y", labelsize=16)
    ax.legend(fontsize=16, frameon=False, loc="upper left", ncol=3)
    ax.set_ylim(0, max(RD[d]["none"]["h_p90"] for d in days) * 1.35)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return card_image(fig)


def method_sub():
    """Subtitle stated from the numbers, not assumed."""
    ai, ao = RA["day0"]["ai_direct"]["all"], RC["day0"]["aoa"]["all"]
    best90 = "AI" if ai["h_p90"] < ao["h_p90"] else "angle-of-arrival"
    best50 = "AI" if ai["h_p50"] < ao["h_p50"] else "angle-of-arrival"
    return f"{best90} has the smallest worst-case error; {best50} wins the typical case"


def show_card(img, card, a, title, sub):
    if a <= 0:
        return
    cw, ch = card.size
    pw, ph = cw + 80, ch + 190
    x0, y0 = (W - pw) // 2, (H - ph) // 2 + 10
    panel(img, (x0, y0), (pw, ph), a)
    text(img, (x0 + 50, y0 + 35), title, 50, a, bold=True)
    text(img, (x0 + 50, y0 + 100), sub, 32, a, SUB)
    c = card.copy()
    c.putalpha(c.getchannel("A").point(lambda v: int(v * a)))
    img.alpha_composite(c, (x0 + 40, y0 + 160))


# ----------------------------------------------------------------------------- per-frame overlay
def overlay(img, f, cards):
    h = V["hero"]
    n_los, n_det = h["n_los"], sum(h["det"])
    # A
    caption(img, f, 20, B0 - 5, "Where is this pallet?",
            "GPS doesn't work indoors. 3,400 pallets on 10 m racks, one tag on a high shelf.")
    label(img, f, "hero", "the tag", C["true"], fade(f, 40, B0 + 120))
    # B
    caption(img, f, B0 + 5, B0 + 175, "8 radios on the ceiling listen to the tag", "like Wi-Fi access points, but for 5G")
    caption(img, f, B0 + 185, C0 - 5, f"Only {n_los} of the 8 see it directly",
            f"green = clear line of sight · red = signal blocked by racks and goods ({n_det - n_los} links)")
    for i in range(8):
        label(img, f, f"ap{i}", "radio", C["ap"], fade(f, B0 + 20 + 14 * i, B0 + 175), dx=-30, dy=-80)
    # C
    for e_i, ex in enumerate(V["examples"]):
        f0 = C0 + e_i * EX_LEN
        where = "on the floor" if ex["kind"] == 0 else f"on rack level {ex['level'] + 1}"
        caption(img, f, f0 + 3, f0 + EX_LEN - 3, f"Random held-out tag {e_i + 1} of 3: {where}",
                "never seen in training · which method lands closest?")
        a = fade(f, f0 + 15, f0 + EX_LEN - 3)
        label(img, f, f"ex{e_i}_true", "true position", C["true"], a, dx=-330, dy=60)
        offs = {"tdoa": (60, -150), "aoa": (60, 80), "ai": (80, -60)}
        for j, m in enumerate(("tdoa", "aoa", "ai")):
            e = ex["est"][m]["err_m"]
            label(img, f, f"ex{e_i}_{m}", f"{NAME[m]}: {e:.1f} m off", C[m],
                  fade(f, f0 + 55 + 30 * j, f0 + EX_LEN - 3), *offs[m])
    legend(img, fade(f, C0 + 10, D0 - 5),
           [("true position", C["true"]), ("AI estimate", C["ai"]), ("angle (AoA) estimate", C["aoa"]),
            ("timing (TDoA) estimate", C["tdoa"])])
    # D
    caption(img, f, D0 + 3, DAY1 - 5, "But warehouses change every day", "an AI trained on day 0 sees a different building")
    caption(img, f, DAY1 - 3, DAY2 - 5, f"Day 1: {V['moved_pct']:.0f} % of pallets moved",
            "red = taken away · yellow = put back somewhere else")
    caption(img, f, DAY2 - 3, DAY3 - 5, "Day 2: a new rack pair goes up", "a whole new aisle of metal and goods")
    caption(img, f, DAY3 - 3, DRIFT_CARD - 5, "Day 3: forklifts parked in the aisles", "more metal between tag and radios")
    if cards.get("drift") is not None:
        worst = max(RD[d]["none"]["h_p90"] for d in ("day1", "day2", "day3")) - RA["day0"]["ai_direct"]["all"]["h_p90"]
        ttl = ("Does the AI keep up? Here, yes: the changes barely matter" if worst < 0.5
               else f"Does the AI keep up? Up to {worst:.1f} m worse without an update")
        show_card(img, cards["drift"], fade(f, DRIFT_CARD, E0 - 3),
                  ttl, "error of the worst 10 % of tags, held-out aisles (lower is better)")
    # E
    show_card(img, cards["methods"], fade(f, E0 + 5, N + 20),
              f"Result: {RA['day0']['ai_direct']['all']['n']:,} held-out tags, day 0", method_sub())
    footer(img)


def main():
    src, out = (HERE / "renders_real", HERE / "out_real") if REAL else (HERE / "renders", HERE / "out")
    out.mkdir(exist_ok=True)
    cards = {"methods": method_card(), "drift": drift_card() if RD else None}
    only = [int(a) for a in sys.argv[1:] if a.isdigit()]
    frames = only or range(1, N + 1)
    for f in frames:
        g = f
        while not (src / f"frame_{g:04d}.png").exists() and g > 1:     # rendered with --fstep: hold the last frame
            g -= 1
        img = Image.open(src / f"frame_{g:04d}.png").convert("RGBA")
        if img.size != (W, H):
            img = img.resize((W, H))
        overlay(img, f, cards)
        img.convert("RGB").save(out / f"{f:04d}.png")
    if not only:
        mp4 = HERE / ("p5_warehouse_positioning_real.mp4" if REAL else "p5_warehouse_positioning.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", str(out / "%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4)], check=True)
        print("wrote", mp4)


if __name__ == "__main__":
    main()
