"""60 s Blender clip for P5: finding pallets indoors with ceiling radios + AI. Bright, cut-away, data-driven.

This script renders only the 3D frames (no text). 10_video/composite.py adds the large captions, labels and
result cards afterwards, using the screen positions this script exports (screen_points.json).

Timeline (30 fps, 1800 frames):
  A    1- 210  wide view of the fictional warehouse, one tag (high shelf) glowing: "where is this pallet?"
  B  211- 600  8 ceiling access points light up; links from the tag (green = line of sight, red = blocked)
  C  601-1170  three held-out tags: true position vs AI / AoA / TDoA estimates (real predictions)
  D 1171-1560  the warehouse changes: pallets reshuffled (day 1), new rack pair (day 2), forklifts (day 3)
  E 1561-1800  wide view, slowly orbiting, behind the results card

Run (Blender 5.x):
  blender -b -P 10_video/make_clip.py -- --preview   # stills -> renders/preview_*.png
  blender -b -P 10_video/make_clip.py                # frames -> renders/frame_####.png (resumable)
"""
import json
import math
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "video_data.json"))
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
PREVIEW = "--preview" in ARGS
FPS, N = 30, 1800
A0, B0, C0, D0, E0 = 1, 211, 601, 1171, 1561
EX_LEN = 190                              # frames per example tag in section C
DAY1, DAY2, DAY3 = 1200, 1300, 1400       # change events in section D

COL = {
    "floor": (0.93, 0.93, 0.92), "wall": (0.82, 0.84, 0.87), "upright": (0.16, 0.33, 0.62),
    "beam": (0.95, 0.47, 0.12), "cardboard": (0.80, 0.64, 0.42), "metal": (0.55, 0.62, 0.70),
    "liquid": (0.25, 0.68, 0.66), "forklift": (0.98, 0.78, 0.10), "office": (0.65, 0.82, 0.95),
    "tag": (0.10, 0.80, 0.30), "los": (0.10, 0.75, 0.25), "nlos": (0.90, 0.15, 0.15),
    "ap": (0.15, 0.55, 1.0), "ai": (1.0, 0.45, 0.05), "aoa": (0.20, 0.45, 0.95), "tdoa": (0.45, 0.45, 0.48),
    "new": (1.0, 0.85, 0.0), "old": (0.95, 0.2, 0.2),
}
AISLES = [6.25 + 5.9 * k for k in range(7)]


# ----------------------------------------------------------------------------- materials / helpers
def set_interp(kind):
    bpy.context.preferences.edit.keyframe_new_interpolation_type = kind


def mat(name, color, rough=0.7, emit=0.0, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    if emit:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emit
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
        try:
            m.surface_render_method = "BLENDED"
        except Exception:
            m.blend_method = "BLEND"
    return m


def bsdf(m):
    return m.node_tree.nodes["Principled BSDF"]


def key_color(m, f, color):
    s = bsdf(m).inputs["Base Color"]
    s.default_value = (*color, 1)
    s.keyframe_insert("default_value", frame=f)
    e = bsdf(m).inputs["Emission Color"]
    e.default_value = (*color, 1)
    e.keyframe_insert("default_value", frame=f)


def key_emit(m, f, v):
    s = bsdf(m).inputs["Emission Strength"]
    s.default_value = v
    s.keyframe_insert("default_value", frame=f)


def boxes(name, bx, m):
    """One mesh from many axis-aligned boxes [cx, cy, cz, sx, sy, sz]; object origin at world 0."""
    verts, faces = [], []
    q = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    for cx, cy, cz, sx, sy, sz in bx:
        o = len(verts)
        for dz in (-0.5, 0.5):
            for dx, dy in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                verts.append((cx + dx * sx, cy + dy * sy, cz + dz * sz))
        faces += [tuple(o + i for i in f) for f in q]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(m)
    return ob


def sphere(name, loc, r, m):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=24, ring_count=12)
    ob = bpy.context.active_object
    ob.name = name
    ob.data.materials.append(m)
    bpy.ops.object.shade_smooth()
    return ob


def rod(name, p0, p1, r, m):
    """Cylinder from p0 to p1 with its origin at p0 (scale z 0 -> 1 grows it from p0)."""
    p0, p1 = Vector(p0), Vector(p1)
    v = p1 - p0
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=1, vertices=12, location=(0, 0, 0.5))
    ob = bpy.context.active_object
    bpy.ops.object.transform_apply(location=True)    # base at origin, top at z = 1
    ob.name = name
    ob.location = p0
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(v.normalized())
    ob.scale = (1, 1, v.length)
    ob.data.materials.append(m)
    return ob


def key_vis(ob, f, show):
    ob.hide_render = not show
    ob.hide_viewport = not show
    ob.keyframe_insert("hide_render", frame=f)
    ob.keyframe_insert("hide_viewport", frame=f)


def key_grow(ob, f0, f1, length):
    set_interp("BEZIER")
    ob.scale = (1, 1, 1e-3)
    ob.keyframe_insert("scale", frame=f0)
    ob.scale = (1, 1, length)
    ob.keyframe_insert("scale", frame=f1)


def key_pop(ob, f, dur=12, s=1.0):
    set_interp("BEZIER")
    ob.scale = (1e-3,) * 3
    ob.keyframe_insert("scale", frame=f)
    ob.scale = (s,) * 3
    ob.keyframe_insert("scale", frame=f + dur)


# ----------------------------------------------------------------------------- scene
def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, N
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            sc.render.engine = eng
            break
        except TypeError:
            continue
    try:
        sc.eevee.taa_render_samples = 24
        sc.eevee.use_shadows = True
    except Exception:
        pass
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    sc.render.resolution_percentage = 50 if PREVIEW else 100
    sc.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.86, 0.90, 0.95, 1)
    bg.inputs["Strength"].default_value = 0.5
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 1.7
    sun.angle = math.radians(8)
    so = bpy.data.objects.new("sun", sun)
    so.rotation_euler = (math.radians(38), math.radians(12), math.radians(-35))
    sc.collection.objects.link(so)

    b = D["building"]
    L, W, t = b["length_m"], b["width_m"], b["wall_thickness_m"]
    boxes("ground", [[L / 2, W / 2, -0.5, L + 60, W + 60, 1.0]], mat("ground", (0.78, 0.80, 0.82), 0.9))
    boxes("floor", [[L / 2, W / 2, 0.01, L, W, 0.02]], mat("floor", COL["floor"], 0.85))
    hw = 1.6     # cut-away: low walls so nothing hides the inside
    boxes("walls", [[L / 2, t / 2, hw / 2, L, t, hw], [L / 2, W - t / 2, hw / 2, L, t, hw],
                    [t / 2, W / 2, hw / 2, t, W, hw], [L - t / 2, W / 2, hw / 2, t, W, hw]], mat("wall", COL["wall"], 0.9))
    o = b["office"]
    boxes("office", [[(o["x0"] + o["x1"]) / 2, (o["y0"] + o["y1"]) / 2, o["height_m"] / 2,
                      o["x1"] - o["x0"], o["y1"] - o["y0"], o["height_m"]]], mat("office", COL["office"], 0.1, alpha=0.45))

    # racks: uprights vs beams by box shape (uprights are tall and thin)
    def split_rack(bx):
        return [x for x in bx if x[5] > 1], [x for x in bx if x[5] <= 1]
    up, bm = split_rack(D["racks_static"])
    boxes("uprights", up, mat("upright", COL["upright"], 0.5))
    boxes("beams", bm, mat("beam", COL["beam"], 0.5))
    up2, bm2 = split_rack(D["racks_extra"])
    rx = [boxes("uprights_new", up2, mat("upright2", COL["upright"], 0.5)), boxes("beams_new", bm2, mat("beam2", COL["beam"], 0.5))]

    loads = ("cardboard", "metal", "liquid")
    M = {k: mat(k, COL[k], 0.75) for k in loads}
    for k in loads:
        boxes(f"pal_{k}", [x[0] for x in D["pallets_static"] if x[1] == k], M[k])
    out_m = {k: mat(f"out_{k}", COL[k], 0.75) for k in loads}
    in_m = {k: mat(f"in_{k}", COL[k], 0.75) for k in loads}
    ex_m = {k: mat(f"ex_{k}", COL[k], 0.75) for k in loads}
    G = {"out": [], "in": [], "extra": []}
    for grp, mm in (("out", out_m), ("in", in_m), ("extra", ex_m)):
        for k in loads:
            sel = [x[0] for x in D[f"pallets_{grp}"] if x[1] == k]
            if sel:
                G[grp].append((boxes(f"{grp}_{k}", sel, mm[k]), mm[k], k))
    fl = boxes("forklifts", [[f["x"], f["y"], f["size"][2] / 2, *f["size"]] for f in D["forklifts"]],
               mat("forklift", COL["forklift"], 0.4, emit=0.2))

    # access points: ceiling disks + glowing rings
    aps = []
    for i, a in enumerate(D["aps"]):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.9, depth=0.3, location=a)
        ob = bpy.context.active_object
        ob.name = f"ap{i}"
        m = mat(f"ap{i}_m", COL["ap"], 0.3, emit=0.0)
        ob.data.materials.append(m)
        aps.append((ob, m))
    return sc, rx, G, fl, aps


# ----------------------------------------------------------------------------- animation
def camera(sc):
    cd = bpy.data.cameras.new("cam")
    cd.lens = 30
    cd.clip_end = 2000
    cam = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    tgt = bpy.data.objects.new("look", None)
    sc.collection.objects.link(tgt)
    c = cam.constraints.new("TRACK_TO")
    c.target = tgt
    c.track_axis, c.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
    return cam, tgt


def key_cam(cam, tgt, f, loc, look, lens=None):
    set_interp("BEZIER")
    cam.location = loc
    cam.keyframe_insert("location", frame=f)
    tgt.location = look
    tgt.keyframe_insert("location", frame=f)
    if lens:
        cam.data.lens = lens
        cam.data.keyframe_insert("lens", frame=f)


def close_view(xyz, back=17.0, up=20.0):
    """Camera above the aisle in front of a tag, looking along the aisle and down at the tag."""
    x, y, z = xyz
    ya = min(AISLES, key=lambda a: abs(a - y))
    return (x - back, ya - 1.5, max(z, 1) + up), (x + 2.0, y, z)


def animate(sc, rx, G, fl, aps):
    cam, tgt = camera(sc)
    WIDE = ((60, -52, 70), (60, 27, 0))
    # A: slow push-in on the wide view
    key_cam(cam, tgt, A0, (35, -70, 85), (60, 30, 0), 28)
    key_cam(cam, tgt, B0 - 30, WIDE[0], WIDE[1], 30)
    # hero tag: glowing sphere + vertical beacon
    h = D["hero"]["xyz"]
    tm = mat("tag_m", COL["tag"], 0.3, emit=1.0)
    hero = sphere("hero", h, 1.0, tm)
    key_pop(hero, 25, 15)
    beacon = rod("beacon", h, (h[0], h[1], h[2] + 7), 0.18, mat("beacon_m", COL["tag"], 0.3, emit=1.2))
    key_grow(beacon, 30, 60, 7)
    key_vis(beacon, B0 + 60, True)
    key_vis(beacon, B0 + 61, False)
    for f in range(60, B0, 30):     # pulse
        key_emit(tm, f, 0.8)
        key_emit(tm, f + 15, 2.5)
    # B: APs light one by one, links grow from the tag
    key_cam(cam, tgt, B0 + 40, (72, -38, 62), (66, 28, 4), 30)
    key_cam(cam, tgt, C0 - 40, (80, -30, 58), (68, 28, 5), 30)
    key_cam(cam, tgt, C0 - 1, (80, -30, 58), (68, 28, 5), 30)     # hold, then cut
    links = []
    for i, (ob, m) in enumerate(aps):
        f = B0 + 20 + 14 * i
        key_emit(m, f - 1, 0.0)
        key_emit(m, f + 6, 2.0)
        p1 = D["aps"][i]
        if not D["hero"]["det"][i]:
            continue
        los = D["hero"]["los"][i]
        r = rod(f"link{i}", h, p1, 0.28 if los else 0.16,
                mat(f"link{i}_m", COL["los"] if los else COL["nlos"], 0.4, emit=1.2 if los else 0.8,
                    alpha=1.0 if los else 0.7))
        length = (Vector(p1) - Vector(h)).length
        key_grow(r, B0 + 150 + 10 * i, B0 + 175 + 10 * i, length)
        links.append(r)
    for r in links:
        key_vis(r, C0 - 1, True)
        key_vis(r, C0, False)
    key_vis(hero, C0 - 1, True)
    key_vis(hero, C0, False)
    for ob, m in aps:
        key_emit(m, C0 + 10, 2.0)
        key_emit(m, C0 + 40, 0.25)

    # C: example tags with real estimates
    pts = {"hero": h}
    for e_i, ex in enumerate(D["examples"]):
        f0 = C0 + e_i * EX_LEN
        t = ex["xyz"]
        loc, look = close_view(t)
        key_cam(cam, tgt, f0, loc, look, 28)
        key_cam(cam, tgt, f0 + EX_LEN - 25, (loc[0] + 3, loc[1], loc[2] - 1), look, 28)
        key_cam(cam, tgt, f0 + EX_LEN - 1, (loc[0] + 3, loc[1], loc[2] - 1), look, 28)
        objs = [sphere(f"true{e_i}", t, 0.55, mat(f"true{e_i}_m", COL["tag"], 0.3, emit=1.0))]
        key_pop(objs[0], f0 + 10)
        pts[f"ex{e_i}_true"] = t
        for j, meth in enumerate(("tdoa", "aoa", "ai")):
            q = ex["est"][meth]["xyz"]
            s = sphere(f"{meth}{e_i}", q, 0.5, mat(f"{meth}{e_i}_m", COL[meth], 0.3, emit=0.8))
            fa = f0 + 40 + 30 * j
            key_pop(s, fa)
            ln = rod(f"{meth}{e_i}_l", t, q, 0.1, mat(f"{meth}{e_i}_lm", COL[meth], 0.4, emit=0.6))
            d = (Vector(q) - Vector(t)).length
            key_grow(ln, fa, fa + 15, max(d, 1e-3))
            objs += [s, ln]
            pts[f"ex{e_i}_{meth}"] = q
        for ob in objs:
            key_vis(ob, f0 - 1, False)
            key_vis(ob, f0, True)
            key_vis(ob, f0 + EX_LEN - 1, True)
            key_vis(ob, f0 + EX_LEN, False)

    # D: the warehouse changes (wide view)
    key_cam(cam, tgt, D0, (30, -45, 62), (62, 28, 0), 30)
    key_cam(cam, tgt, E0 - 10, (90, -45, 62), (60, 28, 0), 30)
    for ob, m, k in G["out"]:          # moved pallets flash red, then disappear
        key_color(m, DAY1 - 20, COL[k])
        key_color(m, DAY1, COL["old"])
        key_emit(m, DAY1 - 20, 0.0)
        key_emit(m, DAY1, 0.8)
        key_vis(ob, DAY1 + 30, True)
        key_vis(ob, DAY1 + 31, False)
    for ob, m, k in G["in"]:           # new pallets appear yellow, then settle to their load colour
        key_vis(ob, DAY1 + 30, False)
        key_vis(ob, DAY1 + 31, True)
        key_color(m, DAY1 + 31, COL["new"])
        key_emit(m, DAY1 + 31, 0.8)
        key_color(m, DAY2 + 60, COL["new"])
        key_emit(m, DAY2 + 60, 0.8)
        key_color(m, E0, COL[k])
        key_emit(m, E0, 0.0)
    for ob in rx:                      # new rack pair rises from the floor
        key_grow(ob, DAY2, DAY2 + 35, 1.0)
    for ob, m, k in G["extra"]:
        key_vis(ob, DAY2 + 34, False)
        key_vis(ob, DAY2 + 35, True)
        key_color(m, DAY2 + 35, COL["new"])
        key_emit(m, DAY2 + 35, 0.8)
        key_color(m, DAY3 + 60, COL["new"])
        key_emit(m, DAY3 + 60, 0.8)
        key_color(m, E0, COL[k])
        key_emit(m, E0, 0.0)
    key_vis(fl, DAY3 - 1, False)       # forklifts drive in from the west
    key_vis(fl, DAY3, True)
    set_interp("BEZIER")
    fl.location = (-60, 0, 0)
    fl.keyframe_insert("location", frame=DAY3)
    fl.location = (0, 0, 0)
    fl.keyframe_insert("location", frame=DAY3 + 50)
    # E: slow orbit behind the results card
    key_cam(cam, tgt, E0 + 20, (100, -30, 70), (60, 30, 0), 30)
    key_cam(cam, tgt, N, (115, -5, 72), (60, 30, 0), 30)
    for i, a in enumerate(D["aps"]):
        pts[f"ap{i}"] = a
    return cam, pts


def export_points(sc, cam, pts):
    """Screen positions (pixels, origin top-left) of labelled points for every frame -> screen_points.json."""
    rx, ry = sc.render.resolution_x, sc.render.resolution_y
    out = {}
    for f in range(1, N + 1):
        sc.frame_set(f)
        row = {}
        for k, p in pts.items():
            v = world_to_camera_view(sc, cam, Vector(p))
            if v.z > 0 and 0 <= v.x <= 1 and 0 <= v.y <= 1:
                row[k] = [round(v.x * rx, 1), round((1 - v.y) * ry, 1)]
        out[f] = row
    json.dump(out, open(HERE / "screen_points.json", "w"))


def main():
    sc, rx, G, fl, aps = build()
    cam, pts = animate(sc, rx, G, fl, aps)
    export_points(sc, cam, pts)
    renders = HERE / "renders"
    renders.mkdir(exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "clip.blend"))
    sc.render.image_settings.file_format = "PNG"
    if PREVIEW:
        for f in (120, 420, 590, 680, 900, 1080, 1180, 1215, 1330, 1440, 1700):
            sc.frame_set(f)
            sc.render.filepath = str(renders / f"preview_{f:04d}.png")
            bpy.ops.render.render(write_still=True)
        return
    sc.render.filepath = str(renders / "frame_")
    sc.render.use_overwrite = False
    sc.render.use_placeholder = True
    bpy.ops.render.render(animation=True)


main()
