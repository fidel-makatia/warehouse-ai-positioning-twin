"""Collect everything the P5 Blender clip needs from the real simulation outputs.

- boxes for the warehouse, split by what changes between layout days (pallets moved out / in, new aisle, forklifts)
- AP positions; one hero tag (high shelf, few LOS APs) with its real per-AP LOS / detection flags
- example held-out tags with their true position and the real AI / AoA / TDoA estimates
- headline numbers from 05_classical, 06_ai and 07_drift results

Run:  python 10_video/prep_video_data.py   -> 10_video/video_data.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.cfg import load_config, p  # noqa: E402
from common.data import covered, detected, load_day, split  # noqa: E402
from common.network import ap_positions  # noqa: E402

OUT = ROOT / "10_video"


def load_layout(day):
    return json.load(open(p(f"01_cad/layout_{day}.json")))


def pallet_boxes(cfg, slot, state):
    pb, pl = cfg["pallets"]["base"], cfg["pallets"]["load"]
    yc = (slot["y_front"] + slot["y_back"]) / 2
    z0 = slot["z"] + pb["z"]
    return [[slot["x"], yc, z0 + pl["z"] / 2, pl["x"], pl["y"], pl["z"]], state["load"]]


def rack_boxes(cfg, n_from, n_to):
    """Uprights + level beams for pairs n_from..n_to-1, as [cx, cy, cz, sx, sy, sz]."""
    r = cfg["racks"]
    pitch = 2 * r["row_depth_m"] + r["flue_m"] + r["aisle_m"]
    nb = int((r["x1_m"] - r["x0_m"]) // r["bay_length_m"])
    x0, x1 = r["x0_m"], r["x0_m"] + nb * r["bay_length_m"]
    out = []
    for k in range(n_from, n_to):
        y0 = r["first_pair_y_m"] + k * pitch
        for y in (y0, y0 + r["row_depth_m"], y0 + r["row_depth_m"] + r["flue_m"], y0 + 2 * r["row_depth_m"] + r["flue_m"]):
            for b in range(0, nb + 1):
                x = x0 + b * r["bay_length_m"]
                out.append([x, y, r["upright_height_m"] / 2, 0.12, 0.12, r["upright_height_m"]])
            for z in r["levels_z_m"][1:]:
                out.append([(x0 + x1) / 2, y, z - 0.06, x1 - x0, 0.08, 0.12])
    return out


def main():
    cfg = load_config()
    L = {d: load_layout(d) for d in cfg["layouts"]}
    s0, s1, s2 = L["day0"]["state"], L["day1"]["state"], L["day2"]["state"]
    slots0, slots2 = L["day0"]["slots"], L["day2"]["slots"]
    n0 = len(slots0)
    stat, out_, in_ = [], [], []
    for i in range(n0):
        a, b = s0[i], s1[i]
        if a == b:
            if a["occ"]:
                stat.append(pallet_boxes(cfg, slots0[i], a))
        else:
            if a["occ"]:
                out_.append(pallet_boxes(cfg, slots0[i], a))
            if b["occ"]:
                in_.append(pallet_boxes(cfg, slots0[i], b))
    extra = [pallet_boxes(cfg, slots2[i], s2[i]) for i in range(n0, len(slots2)) if s2[i]["occ"]]
    pairs0 = L["day0"]["pairs"]
    data = {
        "building": cfg["building"],
        "racks_static": rack_boxes(cfg, 0, pairs0),
        "racks_extra": rack_boxes(cfg, pairs0, L["day2"]["pairs"]),
        "pallets_static": stat, "pallets_out": out_, "pallets_in": in_, "pallets_extra": extra,
        "forklifts": L["day3"]["forklifts"],
        "aps": ap_positions(cfg),
        "moved_pct": 100 * cfg["layouts"]["day1"]["move_fraction"],
        "racks_cfg": cfg["racks"], "pallets_cfg": cfg["pallets"],
        "pairs": {"day0": L["day0"]["pairs"], "day2": L["day2"]["pairs"]},
    }
    # hero tag: held-out rack tag on level 3-4 with exactly 2 LOS APs among the detected ones (typical case)
    d = load_day("day0")
    tr, te = split(d)
    det = detected(d)
    nlos = (d["los"] & det).sum(1)
    ai = np.load(p("06_ai/predictions_day0.npz"))["ai_direct"]
    cl = np.load(p("05_classical/predictions_day0.npz"))
    ok = te & covered(d) & np.isfinite(ai[:, 0])
    rng = np.random.default_rng(3)
    hero_c = np.where(ok & (d["kind"] == 1) & (d["level"] >= 3) & (nlos == 2) & (det.sum(1) >= 6))[0]
    h = int(rng.choice(hero_c))
    data["hero"] = {"xyz": d["xyz"][h].tolist(), "los": d["los"][h].tolist(), "det": det[h].tolist(),
                    "n_los": int(nlos[h])}
    # example tags: random held-out tags (one floor, one rack front, one high shelf), real estimates
    ex = []
    for cond in (d["kind"] == 0, (d["kind"] == 1) & (d["level"] <= 1), (d["kind"] == 1) & (d["level"] >= 3)):
        i = int(rng.choice(np.where(ok & cond)[0]))
        t = d["xyz"][i]
        e = {}
        for name, q in (("ai", ai[i]), ("aoa", cl["aoa"][i]), ("tdoa", cl["tdoa"][i])):
            e[name] = {"xyz": q.tolist(), "err_m": float(np.linalg.norm(q[:2] - t[:2]))}
        ex.append({"xyz": t.tolist(), "kind": int(d["kind"][i]), "level": int(d["level"][i]), "est": e})
    data["examples"] = ex
    # numbers
    rc = json.load(open(p("05_classical/results.json")))
    ra = json.load(open(p("06_ai/results.json")))
    st = {"day0": {k: rc["day0"][k]["all"] for k in ("tdoa", "aoa", "rssi_knn")}}
    st["day0"]["ai"] = ra["day0"]["ai_direct"]["all"]
    dr = p("07_drift/results.json")
    if dr.exists():
        st["drift"] = json.load(open(dr))
    data["stats"] = st
    json.dump(data, open(OUT / "video_data.json", "w"))
    print("pallets: static", len(stat), "out", len(out_), "in", len(in_), "extra", len(extra),
          "| hero tag", h, "LOS APs", int(nlos[h]), "| examples err (ai/aoa/tdoa):",
          [(round(x["est"]["ai"]["err_m"], 1), round(x["est"]["aoa"]["err_m"], 1), round(x["est"]["tdoa"]["err_m"], 1)) for x in ex],
          "| drift results:", dr.exists())


if __name__ == "__main__":
    main()
