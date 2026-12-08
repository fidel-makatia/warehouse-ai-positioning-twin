"""Parametric warehouse twin -> per-material meshes and Mitsuba scenes for each layout day, plus the tag set.

Geometry is generated in Python (boxes) so every layout is reproducible from config.yaml. STL files are also
written so the model can be opened in SolidWorks / any CAD viewer.

Frame: x along the 120 m length (east), y along the 60 m width (north), z up; floor top at z = 0.
Rack rows run along x. Pair p = two back-to-back rows: row A (front face toward -y), row B (front face toward +y).

Outputs
  01_cad/layout_<day>.json         slots (occupied, load type), forklifts
  01_cad/stl/<day>_<group>.stl     CAD exchange
  01_cad/tags.npz                  fixed tag set (same positions in every layout)
  02_scene/<day>/scene.xml + meshes/<group>.ply
Run:  python 01_cad/build_warehouse.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cfg import load_config, p, save_json  # noqa: E402

GROUPS = ["concrete", "metal", "wood", "glass", "cardboard", "liquid"]


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    m = trimesh.creation.box(extents=hi - lo)
    m.apply_translation((lo + hi) / 2)
    return m


# ----------------------------------------------------------------------------- geometry
def rack_rows(cfg, n_pairs):
    """List of rows: dict(pair, side 'A'/'B', y_front, y_back, facing)."""
    r = cfg["racks"]
    pitch = 2 * r["row_depth_m"] + r["flue_m"] + r["aisle_m"]
    rows = []
    for k in range(n_pairs):
        y0 = r["first_pair_y_m"] + k * pitch
        rows.append({"pair": k, "side": "A", "y_front": y0, "y_back": y0 + r["row_depth_m"], "facing": -1})
        yb = y0 + r["row_depth_m"] + r["flue_m"]
        rows.append({"pair": k, "side": "B", "y_front": yb + r["row_depth_m"], "y_back": yb, "facing": +1})
    return rows


def n_bays(cfg):
    r = cfg["racks"]
    return int((r["x1_m"] - r["x0_m"]) // r["bay_length_m"])


def slot_table(cfg, n_pairs):
    """All pallet slots (fixed geometry): row, bay, position, level."""
    r = cfg["racks"]
    out = []
    for ri, row in enumerate(rack_rows(cfg, n_pairs)):
        for b in range(n_bays(cfg)):
            for s in range(2):
                x = r["x0_m"] + b * r["bay_length_m"] + (s + 0.5) * r["bay_length_m"] / 2
                for li, z in enumerate(r["levels_z_m"]):
                    out.append({"row": ri, "pair": row["pair"], "side": row["side"], "bay": b, "x": x,
                                "level": li, "z": z, "y_front": row["y_front"], "y_back": row["y_back"],
                                "facing": row["facing"]})
    return out


def shell(cfg):
    b = cfg["building"]
    L, W, H, t = b["length_m"], b["width_m"], b["height_m"], b["wall_thickness_m"]
    g = {k: [] for k in GROUPS}
    g["concrete"].append(box([-t, -t, -0.3], [L + t, W + t, 0.0]))                # floor slab
    g["metal"].append(box([-t, -t, H], [L + t, W + t, H + 0.05]))                  # metal roof deck
    # north, east, west walls
    g["concrete"] += [box([-t, W, 0], [L + t, W + t, H]), box([-t, 0, 0], [0, W, H]), box([L, 0, 0], [L + t, W, H])]
    # south wall with dock doors (metal roll-up doors, closed)
    d = b["dock_doors"]
    xs = [d["x0_m"] + i * d["pitch_m"] for i in range(d["count"])]
    edges = [-t] + sum([[x, x + d["width_m"]] for x in xs], []) + [L + t]
    for x0, x1 in zip(edges[0::2], edges[1::2]):
        g["concrete"].append(box([x0, -t, 0], [x1, 0, H]))
    for x in xs:
        g["concrete"].append(box([x, -t, d["height_m"]], [x + d["width_m"], 0, H]))      # lintel
        g["metal"].append(box([x, -t * 0.6, 0], [x + d["width_m"], -t * 0.4, d["height_m"]]))
    # glass office block (walls + ceiling board as glass-proxy thin slab)
    o = b["office"]
    th = 0.02
    g["glass"] += [box([o["x0"], o["y0"], 0], [o["x1"], o["y0"] + th, o["height_m"]]),
                   box([o["x1"] - th, o["y0"], 0], [o["x1"], o["y1"], o["height_m"]])]
    g["concrete"].append(box([o["x0"], o["y0"], o["height_m"]], [o["x1"], o["y1"], o["height_m"] + 0.15]))
    return g


def racks_geometry(cfg, n_pairs, g):
    r = cfg["racks"]
    u, bh = r["upright_size_m"], r["beam_height_m"]
    x0 = r["x0_m"]
    x1 = x0 + n_bays(cfg) * r["bay_length_m"]
    for row in rack_rows(cfg, n_pairs):
        for y in (row["y_front"], row["y_back"]):
            for b in range(n_bays(cfg) + 1):
                x = x0 + b * r["bay_length_m"]
                g["metal"].append(box([x - u / 2, y - u / 2, 0], [x + u / 2, y + u / 2, r["upright_height_m"]]))
            for z in r["levels_z_m"][1:]:
                g["metal"].append(box([x0, y - 0.03, z - bh], [x1, y + 0.03, z]))


def pallets_geometry(cfg, slots, state, g):
    pb, pl = cfg["pallets"]["base"], cfg["pallets"]["load"]
    for s, st in zip(slots, state):
        if not st["occ"]:
            continue
        yc = (s["y_front"] + s["y_back"]) / 2
        g["wood"].append(box([s["x"] - pb["x"] / 2, yc - pb["y"] / 2, s["z"]],
                             [s["x"] + pb["x"] / 2, yc + pb["y"] / 2, s["z"] + pb["z"]]))
        z0 = s["z"] + pb["z"]
        g[st["load"]].append(box([s["x"] - pl["x"] / 2, yc - pl["y"] / 2, z0],
                                 [s["x"] + pl["x"] / 2, yc + pl["y"] / 2, z0 + pl["z"]]))


def draw_state(cfg, n, rng):
    mix = cfg["pallets"]["load_mix"]
    kinds, probs = list(mix), np.array(list(mix.values()), float)
    occ = rng.random(n) < cfg["pallets"]["occupancy"]
    load = rng.choice(kinds, size=n, p=probs / probs.sum())
    return [{"occ": bool(o), "load": str(l)} for o, l in zip(occ, load)]


def aisle_bands(cfg, n_pairs):
    """y-intervals of the aisles in front of each pair (aisle k is south of pair k), plus the north aisle."""
    r = cfg["racks"]
    rows = rack_rows(cfg, n_pairs)
    fronts = sorted([(rw["y_front"], rw["facing"]) for rw in rows])
    bands = [(r["first_pair_y_m"] - r["aisle_m"], r["first_pair_y_m"])]
    pitch = 2 * r["row_depth_m"] + r["flue_m"] + r["aisle_m"]
    for k in range(n_pairs):
        y0 = r["first_pair_y_m"] + k * pitch + 2 * r["row_depth_m"] + r["flue_m"]
        bands.append((y0, y0 + r["aisle_m"]))
    return bands


def forklifts(cfg, n_pairs, rng):
    r = cfg["racks"]
    sx, sy, sz = cfg["forklifts"]["size_m"]
    bands = aisle_bands(cfg, n_pairs)
    out = []
    for i in range(cfg["forklifts"]["count"]):
        a = bands[rng.integers(1, len(bands))]
        x = rng.uniform(r["x0_m"] + 3, r["x1_m"] - 3)
        y = (a[0] + a[1]) / 2 + rng.uniform(-0.4, 0.4)
        out.append({"x": float(x), "y": float(y), "size": [sx, sy, sz]})
    return out


# ----------------------------------------------------------------------------- tags
def make_tags(cfg, rng):
    """Fixed tag set: one tag per rack slot of the base racks (front or flue side) + floor grid in open areas."""
    r, t, b = cfg["racks"], cfg["tags"], cfg["building"]
    pairs0 = r["pairs"]
    slots = slot_table(cfg, pairs0)
    pl, pb = cfg["pallets"]["load"], cfg["pallets"]["base"]
    xyz, kind, level, aisle, row_id = [], [], [], [], []
    bands = aisle_bands(cfg, pairs0)
    pitch = 2 * r["row_depth_m"] + r["flue_m"] + r["aisle_m"]
    for s in slots:
        back = rng.random() < t["back_face_fraction"]
        yc = (s["y_front"] + s["y_back"]) / 2
        if back:     # flue side: between the two rows of the pair
            y = yc - s["facing"] * (pl["y"] / 2 + t["face_offset_m"])
            ai = -1 - s["pair"]                        # flue of pair k -> group -(k+1)
        else:
            y = yc + s["facing"] * (pl["y"] / 2 + t["face_offset_m"])
            ai = s["pair"] if s["side"] == "A" else s["pair"] + 1
        z = s["z"] + pb["z"] + rng.uniform(0.3, pl["z"] - 0.2)
        x = s["x"] + rng.uniform(-0.45, 0.45)
        xyz.append((x, y, z)); kind.append(2 if back else 1); level.append(s["level"]); aisle.append(ai)
        row_id.append(s["row"])
    # floor grid: open floor, outside every rack footprint (incl. day-2 extra pair), office and walls
    rows_all = rack_rows(cfg, pairs0 + max(cfg["layouts"]["day2"].get("extra_pairs", 0), 0))
    g = t["floor_grid_m"]
    o = b["office"]
    for x in np.arange(1.0, b["length_m"] - 0.9, g):
        for y in np.arange(1.0, b["width_m"] - 0.9, g):
            if o["x0"] - 0.5 <= x <= o["x1"] + 0.5 and o["y0"] - 0.5 <= y <= o["y1"] + 0.5:
                continue
            inside = False
            for rw in rows_all:
                y_lo, y_hi = sorted((rw["y_front"], rw["y_back"]))
                if r["x0_m"] - 0.4 <= x <= r["x1_m"] + 0.4 and y_lo - 0.4 <= y <= y_hi + 0.4 + r["flue_m"]:
                    inside = True
                    break
            if inside:
                continue
            xj, yj = x + rng.uniform(-0.2, 0.2) * g, y + rng.uniform(-0.2, 0.2) * g
            ai = 100   # open floor (staging / docks / office side)
            if r["x0_m"] <= xj <= r["x1_m"]:
                for k, (a0, a1) in enumerate(bands):
                    if a0 <= yj <= a1:
                        ai = k
            xyz.append((xj, yj, t["floor_z_m"])); kind.append(0); level.append(-1); aisle.append(ai); row_id.append(-1)
    return {"xyz": np.array(xyz, np.float32), "kind": np.array(kind, np.int8), "level": np.array(level, np.int8),
            "aisle": np.array(aisle, np.int16), "row": np.array(row_id, np.int16)}


# ----------------------------------------------------------------------------- scene files
def write_scene(cfg, day, g):
    d = p(f"02_scene/{day}")
    (d / "meshes").mkdir(parents=True, exist_ok=True)
    (p("01_cad/stl")).mkdir(parents=True, exist_ok=True)
    mats = cfg["materials"]
    xml = '<scene version="2.1.0">\n'
    for name, m in mats.items():
        mid = f"mat_{name}"
        if "itu" in m:
            xml += (f'    <bsdf type="itu-radio-material" id="{mid}">\n'
                    f'        <string name="type" value="{m["itu"]}"/>\n'
                    f'        <float name="thickness" value="{m["thickness_m"]}"/>\n    </bsdf>\n')
        else:
            xml += (f'    <bsdf type="radio-material" id="{mid}">\n'
                    f'        <float name="relative_permittivity" value="{m["relative_permittivity"]}"/>\n'
                    f'        <float name="conductivity" value="{m["conductivity"]}"/>\n'
                    f'        <float name="thickness" value="{m["thickness_m"]}"/>\n    </bsdf>\n')
    stats = {}
    for name in GROUPS:
        if not g[name]:
            continue
        mesh = trimesh.util.concatenate(g[name])
        mesh.export(d / "meshes" / f"{name}.ply")
        mesh.export(p(f"01_cad/stl/{day}_{name}.stl"))
        stats[name] = int(len(mesh.faces))
        xml += (f'    <shape type="ply" id="mesh-{name}">\n'
                f'        <string name="filename" value="meshes/{name}.ply"/>\n'
                f'        <boolean name="face_normals" value="true"/>\n'
                f'        <ref id="mat_{name}" name="bsdf"/>\n    </shape>\n')
    xml += "</scene>\n"
    (d / "scene.xml").write_text(xml)
    return stats


def main():
    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"])
    pairs = cfg["racks"]["pairs"]
    slots = slot_table(cfg, pairs)
    state = draw_state(cfg, len(slots), rng)
    fl = []
    summary = {}
    for day, spec in cfg["layouts"].items():
        if "move_fraction" in spec:
            idx = rng.choice(len(slots), int(spec["move_fraction"] * len(slots)), replace=False)
            redraw = draw_state(cfg, len(idx), rng)
            for i, st in zip(idx, redraw):
                state[i] = st
        if "extra_pairs" in spec:
            pairs += spec["extra_pairs"]
            new = slot_table(cfg, pairs)[len(slots):]
            slots = slots + new
            state = state + draw_state(cfg, len(new), rng)
        if spec.get("forklifts"):
            fl = forklifts(cfg, pairs, rng)
        g = shell(cfg)
        racks_geometry(cfg, pairs, g)
        pallets_geometry(cfg, slots, state, g)
        for f in fl:
            sx, sy, sz = f["size"]
            g["metal"].append(box([f["x"] - sx / 2, f["y"] - sy / 2, 0.0], [f["x"] + sx / 2, f["y"] + sy / 2, sz]))
        tri = write_scene(cfg, day, g)
        occ = [s for s in state if s["occ"]]
        summary[day] = {"pairs": pairs, "slots": len(slots), "pallets": len(occ),
                        "loads": {k: sum(1 for s in occ if s["load"] == k) for k in cfg["pallets"]["load_mix"]},
                        "forklifts": len(fl), "triangles": tri, "triangles_total": sum(tri.values())}
        save_json({"pairs": pairs, "slots": slots, "state": state, "forklifts": fl}, f"01_cad/layout_{day}.json")
        print(day, summary[day])
    tags = make_tags(cfg, np.random.default_rng(cfg["seed"] + 1))
    np.savez(p("01_cad/tags.npz"), **tags)
    summary["tags"] = {"total": int(len(tags["xyz"])), "floor": int((tags["kind"] == 0).sum()),
                       "rack_front": int((tags["kind"] == 1).sum()), "rack_flue": int((tags["kind"] == 2).sum())}
    print("tags", summary["tags"])
    save_json(summary, "01_cad/summary.json")


if __name__ == "__main__":
    main()
