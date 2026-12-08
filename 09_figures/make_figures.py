"""P5 result figures (PNG + SVG). Every number comes from the result files; nothing is typed in.

  fig1_cdf.png         horizontal error CDF, held-out aisles, day 0: TDoA / AoA / RSSI kNN / AI / AI-assisted TDoA
  fig2_conditions.png  90th-percentile error by condition (floor, rack front, flue, >=3 LOS APs, <3 LOS APs)
  fig3_error_map.png   top view: per-tag error of AoA vs AI on the held-out aisles
  fig4_drift.png       AI error after the layout changes: no update / few-shot / label-light (40 anchors) / re-survey

Run:  python 09_figures/make_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.cfg import load_config, p  # noqa: E402
from common.data import covered, load_day, split  # noqa: E402
from common.plotstyle import ACCENT, DARK, GREY, caption, style  # noqa: E402

SRC = ("Simulation: fictional 120 x 60 m warehouse, 3.7 GHz / 100 MHz, 8 ceiling APs, ray-traced with NVIDIA Sionna RT; "
       "test = held-out aisles never used in training.")
OUT = ROOT / "09_figures"
NAMES = {"tdoa": "Timing (UL-TDoA)", "aoa": "Angle (AoA)", "rssi_knn": "Signal-strength fingerprint (kNN)",
         "ai_direct": "AI (CNN + transformer)", "ai_assisted_tdoa": "AI-assisted TDoA (LOS filter)"}
COL = {"tdoa": GREY, "aoa": "#2563EB", "rssi_knn": "#D1D5DB", "ai_direct": ACCENT, "ai_assisted_tdoa": "#F59E0B"}


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("saved", name)


def herr(pred, d, m):
    return np.linalg.norm(pred[m, :2] - d["xyz"][m, :2], axis=1)


def main():
    style()
    cfg = load_config()
    d = load_day("day0")
    _, te = split(d)
    m = te & covered(d)
    cl = np.load(p("05_classical/predictions_day0.npz"))
    ai = np.load(p("06_ai/predictions_day0.npz"))
    P = {"tdoa": cl["tdoa"], "aoa": cl["aoa"], "rssi_knn": cl["rssi_knn"], "ai_direct": ai["ai_direct"],
         "ai_assisted_tdoa": ai["ai_assisted_tdoa"]}
    E = {k: herr(v, d, m) for k, v in P.items()}

    # fig 1: CDF
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for k in ("rssi_knn", "tdoa", "ai_assisted_tdoa", "aoa", "ai_direct"):
        e = np.sort(E[k])
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), color=COL[k], lw=2.6 if k == "ai_direct" else 1.8,
                label=f"{NAMES[k]}: median {np.median(e):.1f} m, 90th pct {np.percentile(e, 90):.1f} m")
    ax.set_xlim(0, 30); ax.set_ylim(0, 1)
    ax.set_xlabel("horizontal position error (m)"); ax.set_ylabel("fraction of held-out tags")
    ax.set_title(f"Where is the pallet? {m.sum():,} held-out tags, day-0 layout")
    ax.legend(loc="lower right", fontsize=8.5)
    caption(fig, SRC)
    save(fig, "fig1_cdf")

    # fig 2: by condition
    rc = json.load(open(p("05_classical/results.json")))["day0"]
    ra = json.load(open(p("06_ai/results.json")))["day0"]
    conds = [("floor", "floor"), ("rack_front", "rack front"), ("rack_flue", "rack flue"),
             ("los>=3", ">= 3 APs in LOS"), ("los<3", "< 3 APs in LOS")]
    meths = [("tdoa", rc["tdoa"]), ("aoa", rc["aoa"]), ("ai_direct", ra["ai_direct"])]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(conds))
    for j, (k, r) in enumerate(meths):
        v = [r[c]["h_p90"] if c in r else np.nan for c, _ in conds]
        ax.bar(x + (j - 1) * 0.27, v, 0.25, color=COL[k], label=NAMES[k])
        for i, vv in enumerate(v):
            if np.isfinite(vv):
                ax.text(x[i] + (j - 1) * 0.27, vv + 0.4, f"{vv:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x, [f"{lab}\n(n={rc['aoa'][c]['n'] if c in rc['aoa'] else 0})" for c, lab in conds])
    ax.set_ylabel("90th-percentile horizontal error (m)")
    ax.set_title("The tail is decided by line of sight")
    ax.legend(fontsize=9)
    caption(fig, SRC)
    save(fig, "fig2_conditions")

    # fig 3: error map
    b = cfg["building"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
    xy = d["xyz"][m, :2]
    for ax, k in zip(axs, ("aoa", "ai_direct")):
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=np.clip(E[k], 0, 15), cmap="magma_r", s=9, vmin=0, vmax=15)
        ax.scatter(d["ap_pos"][:, 0], d["ap_pos"][:, 1], marker="^", s=70, c=DARK, label="ceiling AP")
        ax.set_xlim(0, b["length_m"]); ax.set_ylim(0, b["width_m"]); ax.set_aspect("equal")
        ax.set_title(f"{NAMES[k]}: median {np.median(E[k]):.1f} m"); ax.set_xlabel("x (m)")
        ax.grid(False)
    axs[0].set_ylabel("y (m)"); axs[0].legend(loc="upper right", fontsize=8)
    cb = fig.colorbar(sc, ax=axs, shrink=0.9); cb.set_label("horizontal error (m), clipped at 15")
    caption(fig, SRC + " Held-out tags only (aisles 2 and 5, one flue, open-floor strip).", y=-0.04)
    save(fig, "fig3_error_map")

    # fig 4: drift
    dr = p("07_drift/results.json")
    if dr.exists():
        R = json.load(open(dr))
        days = [k for k in ("day1", "day2", "day3") if k in R]
        lab = {"day1": "Day 1\npallets moved", "day2": "Day 2\nnew rack pair", "day3": "Day 3\nforklifts"}
        series = [("none", "no update", "#D1D5DB")]
        fs = sorted([k for k in R[days[0]] if k.startswith("fewshot_")], key=lambda s: int(s.split("_")[1][:-3]))
        if fs:
            series.append((fs[0], f"few-shot: {R[days[0]][fs[0]]['new_labels']} new labels", "#93C5FD"))
        series += [("cc_style", f"label-light: {R[days[0]]['cc_style']['new_labels']} anchors + walking paths", ACCENT),
                   ("oracle", "full re-survey", DARK)]
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
        for ax, metric, ttl in ((axs[0], "h_p50", "median"), (axs[1], "h_p90", "90th percentile")):
            x = np.arange(len(days))
            wdt = 0.8 / len(series)
            for j, (k, name, col) in enumerate(series):
                v = [R[dd][k][metric] for dd in days]
                ax.bar(x + (j - (len(series) - 1) / 2) * wdt, v, wdt * 0.95, color=col, label=name)
            base = json.load(open(p("06_ai/results.json")))["day0"]["ai_direct"]["all"][metric]
            ax.axhline(base, color="#16A34A", ls="--", lw=1.5, label="AI on day 0")
            ax.set_xticks(x, [lab[dd] for dd in days]); ax.set_ylabel(f"{ttl} horizontal error (m)")
            ax.set_title(f"AI after the warehouse changes: {ttl}")
        h_, l_ = axs[1].get_legend_handles_labels()
        fig.legend(h_, l_, fontsize=9, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0))
        fig.subplots_adjust(bottom=0.3)
        caption(fig, SRC + " Layout changes are cumulative.", y=-0.04)
        save(fig, "fig4_drift")


if __name__ == "__main__":
    main()
