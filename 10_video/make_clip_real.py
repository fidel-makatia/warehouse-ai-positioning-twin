"""Photoreal version of the P5 clip (Cycles, GPU). Same data and storyline as make_clip.py, built to look like a real
warehouse: braced pallet racking, wooden pallets with box stacks / drums / steel crates, polished concrete with aisle
lines, ribbed metal walls, roof trusses with skylights, high-bay lights, dock doors and trailers outside.

Text, labels and cards are added afterwards by composite.py --real (it reads screen_points_real.json from this run).

Timeline (30 fps, 1800 frames):
  A1    1- 100  exterior establishing shot (docks, trailers)
  A2  101- 210  inside: dolly down the aisle toward the tag on a high shelf (roof on, high-bay lights)
  B   211- 600  roof off, overhead: 8 ceiling radios light up, links to the tag (green = line of sight, red = blocked)
  C   601-1170  three held-out tags: true position vs AI / AoA / TDoA estimates (real predictions)
  D  1171-1560  the warehouse changes (day 1 moves, day 2 new rack pair, day 3 forklifts)
  E  1561-1800  slow orbit behind the results card

Run (Blender 5.x):
  blender -b -P 10_video/make_clip_real.py -- --preview     # stills at half resolution -> renders_real/preview_*.png
  blender -b -P 10_video/make_clip_real.py -- --still 150   # one full-res frame (timing test)
  blender -b -P 10_video/make_clip_real.py                  # all frames -> renders_real/frame_####.png (resumable)
"""
import json
import math
import random
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "video_data.json"))
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
PREVIEW = "--preview" in ARGS
STILL = int(ARGS[ARGS.index("--still") + 1]) if "--still" in ARGS else None
SAMPLES = int(ARGS[ARGS.index("--samples") + 1]) if "--samples" in ARGS else 48
PCT = int(ARGS[ARGS.index("--pct") + 1]) if "--pct" in ARGS else 100
FSTEP = int(ARGS[ARGS.index("--fstep") + 1]) if "--fstep" in ARGS else 1
OUTDIR = HERE / "renders_real"
FPS, N = 30, 1800
A0, A2, B0, C0, D0, E0 = 1, 101, 211, 601, 1171, 1561
EX_LEN = 190
DAY1, DAY2, DAY3 = 1200, 1300, 1400
AISLES = [6.25 + 5.9 * k for k in range(7)]
rnd = random.Random(7)


# ============================================================================ materials
def node_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree.nodes, m.node_tree.links, m.node_tree.nodes["Principled BSDF"]


def pbr(name, color, rough=0.6, metal=0.0, emit=0.0, emit_color=None, alpha=1.0, coat=0.0):
    m, nodes, links, b = node_mat(name)
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if coat:
        b.inputs["Coat Weight"].default_value = coat
    if emit:
        b.inputs["Emission Color"].default_value = (*(emit_color or color), 1)
        b.inputs["Emission Strength"].default_value = emit
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
    return m


def textured(name, color, rough, metal=0.0, noise_scale=8.0, var=0.15, bump=0.0, bump_scale=30.0,
             waves=None, bricks=None):
    """PBR with procedural colour variation, optional bump noise / ribs (waves) / floor joints (bricks)."""
    m, nodes, links, b = node_mat(name)
    tc = nodes.new("ShaderNodeTexCoord")
    nz = nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = noise_scale
    nz.inputs["Detail"].default_value = 8
    links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    lo = tuple(max(0, c * (1 - var)) for c in color)
    hi = tuple(min(1, c * (1 + var)) for c in color)
    ramp.color_ramp.elements[0].color = (*lo, 1)
    ramp.color_ramp.elements[1].color = (*hi, 1)
    links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    col_out = ramp.outputs["Color"]
    if bricks:     # floor slab joints: darken the mortar lines
        br = nodes.new("ShaderNodeTexBrick")
        br.inputs["Scale"].default_value = bricks
        br.inputs["Mortar Size"].default_value = 0.004
        br.offset = 0.0
        br.inputs["Color1"].default_value = (1, 1, 1, 1)
        br.inputs["Color2"].default_value = (1, 1, 1, 1)
        br.inputs["Mortar"].default_value = (0.35, 0.35, 0.35, 1)
        links.new(tc.outputs["Object"], br.inputs["Vector"])
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        links.new(col_out, mix.inputs[6])
        links.new(br.outputs["Color"], mix.inputs[7])
        col_out = mix.outputs[2]
    links.new(col_out, b.inputs["Base Color"])
    rr = nodes.new("ShaderNodeMapRange")
    rr.inputs["To Min"].default_value = rough * 0.7
    rr.inputs["To Max"].default_value = min(1, rough * 1.3)
    links.new(nz.outputs["Fac"], rr.inputs["Value"])
    links.new(rr.outputs["Result"], b.inputs["Roughness"])
    b.inputs["Metallic"].default_value = metal
    h = None
    if waves:      # ribbed metal panels
        wv = nodes.new("ShaderNodeTexWave")
        wv.wave_type = "BANDS"
        wv.bands_direction = waves[0]
        wv.inputs["Scale"].default_value = waves[1]
        links.new(tc.outputs["Object"], wv.inputs["Vector"])
        h = wv.outputs["Fac"]
    elif bump:
        n2 = nodes.new("ShaderNodeTexNoise")
        n2.inputs["Scale"].default_value = bump_scale
        links.new(tc.outputs["Object"], n2.inputs["Vector"])
        h = n2.outputs["Fac"]
    if h is not None:
        bp = nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump or 0.4
        links.new(h, bp.inputs["Height"])
        links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def key_emit(m, f, v):
    s = m.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"]
    s.default_value = v
    s.keyframe_insert("default_value", frame=f)


def key_color(m, f, color, emit=None):
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Base Color"].keyframe_insert("default_value", frame=f)
    if emit is not None:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Color"].keyframe_insert("default_value", frame=f)
        key_emit(m, f, emit)


# ============================================================================ geometry builders
class MeshBuilder:
    """Accumulates boxes / oriented bars / cylinders with per-face material slots, then makes one object."""

    def __init__(self):
        self.v, self.f, self.mi = [], [], []

    def box(self, cx, cy, cz, sx, sy, sz, mat=0):
        o = len(self.v)
        for dz in (-0.5, 0.5):
            for dx, dy in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                self.v.append((cx + dx * sx, cy + dy * sy, cz + dz * sz))
        for q in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            self.f.append(tuple(o + i for i in q))
            self.mi.append(mat)

    def bar(self, p0, p1, w, h, mat=0):
        """Rectangular bar from p0 to p1 (for diagonal bracing)."""
        p0, p1 = Vector(p0), Vector(p1)
        ax = (p1 - p0).normalized()
        up = Vector((0, 0, 1)) if abs(ax.z) < 0.9 else Vector((1, 0, 0))
        s1 = ax.cross(up).normalized() * (w / 2)
        s2 = ax.cross(s1).normalized() * (h / 2)
        o = len(self.v)
        for p in (p0, p1):
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                self.v.append(tuple(p + a * s1 + b * s2))
        for q in ((0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
            self.f.append(tuple(o + i for i in q))
            self.mi.append(mat)

    def cyl(self, cx, cy, z0, r, h, seg=16, mat=0, axis="z"):
        o = len(self.v)
        for zz in (0, h):
            for k in range(seg):
                a = 2 * math.pi * k / seg
                if axis == "z":
                    self.v.append((cx + r * math.cos(a), cy + r * math.sin(a), z0 + zz))
                else:      # wheel along y: (cx, cy) centre, z0 = centre height, h = width
                    self.v.append((cx + r * math.cos(a), cy - h / 2 + zz, z0 + r * math.sin(a)))
        for k in range(seg):
            k1 = (k + 1) % seg
            self.f.append((o + k, o + k1, o + seg + k1, o + seg + k))
            self.mi.append(mat)
        self.f.append(tuple(o + seg + k for k in range(seg)))
        self.mi.append(mat)
        self.f.append(tuple(o + k for k in reversed(range(seg))))
        self.mi.append(mat)

    def build(self, name, mats, smooth=False):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        me.update()
        for m in mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", self.mi)
        if smooth:
            me.shade_smooth()
        ob = bpy.data.objects.new(name, me)
        bpy.context.collection.objects.link(ob)
        return ob


# ============================================================================ scene content
def M():
    """All materials."""
    return {
        "concrete": textured("concrete", (0.40, 0.40, 0.385), 0.35, noise_scale=3, var=0.18, bump=0.05, bricks=0.08),
        "asphalt": textured("asphalt", (0.035, 0.035, 0.04), 0.85, noise_scale=40, var=0.4, bump=0.3, bump_scale=200),
        "apron": textured("apron", (0.36, 0.35, 0.33), 0.8, noise_scale=2, var=0.2, bump=0.1),
        "paint_y": pbr("paint_yellow", (0.95, 0.72, 0.05), 0.45),
        "paint_w": pbr("paint_white", (0.9, 0.9, 0.88), 0.5),
        "upright": textured("upright_blue", (0.05, 0.18, 0.55), 0.35, metal=0.2, noise_scale=20, var=0.08),
        "beam": textured("beam_orange", (0.95, 0.33, 0.02), 0.35, metal=0.15, noise_scale=20, var=0.08),
        "brace": pbr("brace", (0.05, 0.18, 0.55), 0.4, 0.2),
        "wood": textured("pallet_wood", (0.62, 0.47, 0.29), 0.75, noise_scale=12, var=0.25, bump=0.2, bump_scale=60),
        "card1": textured("cardboard1", (0.62, 0.45, 0.27), 0.8, noise_scale=6, var=0.1, bump=0.05),
        "card2": textured("cardboard2", (0.70, 0.53, 0.33), 0.8, noise_scale=6, var=0.1, bump=0.05),
        "card3": textured("cardboard3", (0.55, 0.40, 0.25), 0.8, noise_scale=6, var=0.1, bump=0.05),
        "tape": pbr("tape", (0.85, 0.80, 0.70), 0.3),
        "drum": pbr("drum_blue", (0.03, 0.18, 0.62), 0.35, coat=0.3),
        "steel": textured("steel_crate", (0.62, 0.64, 0.66), 0.3, metal=0.9, noise_scale=25, var=0.1),
        "wall": textured("wall_panel", (0.40, 0.38, 0.34), 0.6, noise_scale=1.5, var=0.12, waves=("X", 0.9), bump=0.45),
        "wall_y": textured("wall_panel_y", (0.40, 0.38, 0.34), 0.6, noise_scale=1.5, var=0.12, waves=("Y", 0.9), bump=0.45),
        "band": pbr("wall_band", (0.06, 0.12, 0.22), 0.4, 0.3),
        "door": textured("door", (0.86, 0.86, 0.84), 0.4, metal=0.6, waves=("Z", 8.0), bump=0.8),
        "rubber": pbr("rubber", (0.02, 0.02, 0.02), 0.8),
        "roof": pbr("roof_deck", (0.75, 0.76, 0.78), 0.5, 0.6),
        "joist": pbr("joist", (0.35, 0.36, 0.38), 0.5, 0.7),
        "skylight": pbr("skylight", (0.9, 0.95, 1.0), 0.2, emit=6.0, emit_color=(0.92, 0.96, 1.0)),
        "lamp": pbr("highbay", (1, 1, 1), 0.2, emit=40.0, emit_color=(1.0, 0.96, 0.88)),
        "lamp_body": pbr("highbay_body", (0.3, 0.3, 0.32), 0.4, 0.8),
        "glass": pbr("office_glass", (0.7, 0.85, 0.95), 0.05, alpha=0.3),
        "trailer": textured("trailer", (0.92, 0.92, 0.92), 0.35, metal=0.4, waves=("X", 3.0), bump=0.3),
        "fork_body": pbr("forklift_yellow", (0.95, 0.65, 0.02), 0.3, coat=0.5),
        "fork_dark": pbr("forklift_dark", (0.06, 0.06, 0.07), 0.5, 0.5),
        "ap": pbr("ap_white", (0.92, 0.93, 0.95), 0.3),
        "grass": textured("dry_grass", (0.16, 0.15, 0.07), 0.9, noise_scale=0.08, var=0.45, bump=0.4, bump_scale=8),
        "leaf": textured("leaf", (0.035, 0.075, 0.02), 0.65, noise_scale=6, var=0.45, bump=0.8),
        "bark": textured("bark", (0.16, 0.12, 0.08), 0.9, noise_scale=10, var=0.3, bump=0.4),
        "pole": pbr("pole", (0.45, 0.46, 0.48), 0.4, 0.8),
        "car_glass": pbr("car_glass", (0.02, 0.025, 0.03), 0.05, 0.3),
        "cars": [pbr(f"car{i}", c, 0.25, 0.4, coat=1.0) for i, c in enumerate(
            [(0.85, 0.85, 0.85), (0.03, 0.03, 0.035), (0.5, 0.52, 0.55), (0.45, 0.03, 0.03), (0.05, 0.12, 0.35)])],
        "neighbour": textured("neighbour_wall", (0.42, 0.40, 0.36), 0.7, noise_scale=1.5, var=0.12, waves=("X", 0.9), bump=0.15),
    }


def surroundings(mt, L, W):
    """Exterior set dressing: neighbouring (fictional) warehouses, parked cars, light poles, trees, far hills."""
    rnd = random.Random(7)
    g = MeshBuilder()
    for cx, cy, sx, sy, h in ((L / 2 + 20, W + 95, 150, 70, 11), (-125, 25, 90, 120, 9.5), (L + 120, 10, 110, 80, 12)):
        g.box(cx, cy, h / 2, sx, sy, h, 0)
        g.box(cx, cy, h + 0.4, sx + 0.4, sy + 0.4, 0.8, 1)
    g.build("neighbours", [mt["neighbour"], mt["band"]])
    # parked cars in the stalls south of the building
    for k in range(13):
        if rnd.random() < 0.3:
            continue
        g = MeshBuilder()
        x, y = 9 + 8 * k, -30 + rnd.uniform(-0.3, 0.3)
        g.box(x, y, 0.65, 1.85, 4.5, 0.75, 0)
        g.box(x, y + 0.2, 1.3, 1.7, 2.4, 0.6, 1)
        for dx in (-0.8, 0.8):
            for dy in (-1.45, 1.45):
                g.cyl(x + dx, y + dy, 0.0, 0.34, 0.3, seg=12, mat=2)
        g.build(f"car{k}", [rnd.choice(mt["cars"]), mt["car_glass"], mt["rubber"]])
    # light poles
    g = MeshBuilder()
    for x in range(-20, int(L) + 40, 30):
        for y in (-45, W + 18):
            g.cyl(x, y, 0, 0.12, 10, seg=10, mat=0)
            g.box(x, y + 0.8, 10, 0.4, 1.8, 0.2, 0)
    g.build("poles", [mt["pole"]])
    # trees along the lot edges
    protos = []
    for kind in range(2):
        parts = []
        h = 4.0 + 1.5 * kind
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.25, depth=h, location=(0, 0, h / 2))
        o = bpy.context.active_object; o.data.materials.append(mt["bark"]); parts.append(o)
        for j in range(6):
            a = 2 * math.pi * j / 5
            r_ = 1.5 if j < 5 else 0.0
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1.0,
                                                  location=(r_ * math.cos(a), r_ * math.sin(a), h + 1.2 + (1.2 if j == 5 else rnd.uniform(-0.3, 0.6))))
            o = bpy.context.active_object
            o.scale = (2.0 + 0.5 * kind, 2.0 + 0.5 * kind, 1.6 + 0.4 * kind)
            bpy.ops.object.transform_apply(location=False, scale=True)
            dm = o.modifiers.new("d", "DISPLACE")
            tex = bpy.data.textures.new("tt", "VORONOI"); tex.noise_scale = 0.35; dm.texture = tex; dm.strength = 0.9
            bpy.ops.object.modifier_apply(modifier="d")
            o.data.materials.append(mt["leaf"]); parts.append(o)
        bpy.ops.object.select_all(action="DESELECT")
        for o in parts:
            o.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        bpy.ops.object.join()
        p_ = bpy.context.active_object; p_.location = (0, 0, -1000); p_.hide_render = True
        bpy.ops.object.shade_smooth()
        protos.append(p_)
    spots = [(x, -60 + rnd.uniform(-3, 3)) for x in range(-40, int(L) + 60, 11)]
    spots += [(-52 + rnd.uniform(-3, 3), y) for y in range(-50, int(W) + 40, 12)]
    spots += [(L + 52 + rnd.uniform(-3, 3), y) for y in range(-50, int(W) + 40, 12)]
    for i, (x, y) in enumerate(spots):
        o = bpy.data.objects.new(f"tree{i}", rnd.choice(protos).data)
        o.location = (x, y, 0); o.rotation_euler.z = rnd.uniform(0, 6.28)
        s = rnd.uniform(0.8, 1.25); o.scale = (s, s, s)
        bpy.context.collection.objects.link(o)
    # far hills (Otay Mesa-style backdrop)
    for i, (x, y, sx, sz) in enumerate(((-300, 900, 700, 90), (500, 1100, 900, 140), (1100, 600, 600, 70))):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0, location=(x, y, -sz * 0.3))
        o = bpy.context.active_object
        o.scale = (sx, sx * 0.6, sz)
        o.data.materials.append(mt["grass"])
        bpy.ops.object.shade_smooth()


def build_building(mt):
    b = D["building"]
    L, W, H, t = b["length_m"], b["width_m"], b["height_m"], b["wall_thickness_m"]
    g = MeshBuilder()
    g.box(L / 2, W / 2 - 20, -0.07, 3000, 3000, 0.1, 3)          # dry grass / dirt beyond the lot
    g.box(L / 2, W / 2 - 18, -0.05, L + 90, W + 110, 0.1, 0)        # asphalt yard
    g.box(L / 2, -9, -0.005, L + 10, 18, 0.02, 1)                       # concrete dock apron
    for k in range(14):                                                  # parking stripes
        g.box(5 + 8 * k, -30, 0.006, 0.15, 10, 0.01, 2)
    yard = g.build("yard", [mt["asphalt"], mt["apron"], mt["paint_w"], mt["grass"]])
    surroundings(mt, L, W)
    g = MeshBuilder()
    g.box(L / 2, W / 2, -0.05, L, W, 0.1, 0)
    floor = g.build("floor", [mt["concrete"]])
    # walls (ribbed panels), dock doors on the south wall, bumpers
    g = MeshBuilder()
    g.box(L / 2, t / 2, H / 2, L, t, H, 0)
    g.box(L / 2, W - t / 2, H / 2, L, t, H, 0)
    g.box(t / 2, W / 2, H / 2, t, W, H, 1)
    g.box(L - t / 2, W / 2, H / 2, t, W, H, 1)
    dd = b["dock_doors"]
    for k in range(dd["count"]):
        x = dd["x0_m"] + k * dd["pitch_m"]
        for y in (-0.03, t + 0.03):
            g.box(x, y, dd["height_m"] / 2 + 1.2, dd["width_m"], 0.06, dd["height_m"], 2)
        g.box(x - dd["width_m"] / 2 - 0.25, -0.2, 1.0, 0.25, 0.4, 0.5, 3)
        g.box(x + dd["width_m"] / 2 + 0.25, -0.2, 1.0, 0.25, 0.4, 0.5, 3)
        g.box(x, -0.35, H * 0.4 + 0.3, dd["width_m"] + 0.8, 0.5, 0.15, 3)    # door canopy seal
    for (cx, cy, sx, sy) in ((L / 2, -0.04, L, 0.1), (L / 2, W + 0.04, L, 0.1), (-0.04, W / 2, 0.1, W), (L + 0.04, W / 2, 0.1, W)):
        g.box(cx, cy, H - 0.6, sx, sy, 1.2, 4)                           # dark accent band under the parapet
    walls = g.build("walls", [mt["wall"], mt["wall_y"], mt["door"], mt["rubber"], mt["band"]])
    # office glass block
    o = b["office"]
    g = MeshBuilder()
    g.box((o["x0"] + o["x1"]) / 2, (o["y0"] + o["y1"]) / 2, o["height_m"] / 2, o["x1"] - o["x0"] - 0.5,
          o["y1"] - o["y0"] - 0.5, o["height_m"], 0)
    office = g.build("office", [mt["glass"]])
    # roof: deck strips + skylight strips, steel joists, high-bay lights
    g = MeshBuilder()
    x = 0.0
    k = 0
    while x < L:
        wdt = 6.0 if k % 3 else 1.6
        g.box(x + wdt / 2, W / 2, H + 0.1, wdt, W, 0.2, 0 if k % 3 else 1)
        x += wdt
        k += 1
    for xj in range(3, int(L), 6):
        g.box(xj, W / 2, H - 0.35, 0.18, W, 0.5, 2)
    for yp in range(5, int(W), 5):
        g.box(L / 2, yp, H - 0.12, L, 0.1, 0.18, 2)
    roof = g.build("roof", [mt["roof"], mt["skylight"], mt["joist"]])
    g = MeshBuilder()
    for ya in AISLES + [3.0, 50.5, 55.0]:
        for xl in range(20, int(L) - 4, 9):
            g.cyl(xl, ya, H - 1.45, 0.32, 0.25, seg=16, mat=1)
            g.cyl(xl, ya, H - 1.5, 0.28, 0.05, seg=16, mat=0)
            g.box(xl, ya, H - 0.65, 0.03, 0.03, 1.4, 1)
    lamps = g.build("highbays", [mt["lamp"], mt["lamp_body"]])
    # trailers backed up to three dock doors
    g = MeshBuilder()
    for k in (1, 2, 5):
        xx = dd["x0_m"] + k * dd["pitch_m"]
        g.box(xx, -8.0, 2.75, 2.6, 14.5, 2.9, 0)
        for yy in (-12.5, -13.8):
            for sx in (-0.95, 0.95):
                g.cyl(xx + sx, yy, 0.5, 0.5, 0.35, seg=14, mat=1, axis="y")
        g.box(xx, -8.0, 1.15, 2.2, 13.5, 0.25, 1)
    trailers = g.build("trailers", [mt["trailer"], mt["rubber"]])
    return roof, lamps


def rack_geometry(mt, pair_from, pair_to):
    r = D["racks_cfg"]
    pitch = 2 * r["row_depth_m"] + r["flue_m"] + r["aisle_m"]
    nb = int((r["x1_m"] - r["x0_m"]) // r["bay_length_m"])
    x0 = r["x0_m"]
    g = MeshBuilder()
    for k in range(pair_from, pair_to):
        y0 = r["first_pair_y_m"] + k * pitch
        rows = [(y0, y0 + r["row_depth_m"]),
                (y0 + r["row_depth_m"] + r["flue_m"], y0 + 2 * r["row_depth_m"] + r["flue_m"])]
        for ya, yb in rows:
            for bi in range(nb + 1):
                x = x0 + bi * r["bay_length_m"]
                for y in (ya + 0.05, yb - 0.05):
                    g.box(x, y, r["upright_height_m"] / 2, 0.09, 0.075, r["upright_height_m"], 0)
                    g.box(x, y, 0.005, 0.2, 0.16, 0.01, 2)                         # base plate
                zz = 0.3
                up = True
                while zz < r["upright_height_m"] - 0.6:                            # frame bracing (zig-zag)
                    z1 = zz + 1.2
                    g.bar((x, ya + 0.08, zz), (x, yb - 0.08, z1) if up else (x, ya + 0.08, z1), 0.035, 0.03, 2)
                    if not up:
                        g.bar((x, yb - 0.08, zz), (x, ya + 0.08, z1), 0.035, 0.03, 2)
                    g.box(x, (ya + yb) / 2, zz, 0.035, yb - ya - 0.1, 0.03, 2)
                    zz, up = z1, not up
            for bi in range(nb):
                xc = x0 + (bi + 0.5) * r["bay_length_m"]
                for z in r["levels_z_m"][1:]:
                    for y in (ya + 0.05, yb - 0.05):
                        g.box(xc, y, z - 0.07, r["bay_length_m"] - 0.09, 0.05, 0.13, 1)
    return g


def pallet_geometry(items):
    """items: [[cx, cy, cz, sx, sy, sz], load] (load box). Returns MeshBuilder with slots:
    0 wood, 1-3 cardboard tones, 4 tape, 5 drum, 6 steel."""
    g = MeshBuilder()
    for (cx, cy, cz, sx, sy, sz), load in items:
        zb = cz - sz / 2 - 0.15                       # pallet base bottom
        for dy in (-0.42, 0.0, 0.42):                 # stringer blocks
            g.box(cx, cy + dy, zb + 0.06, 1.2, 0.1, 0.1, 0)
        for dx in (-0.5, -0.25, 0.0, 0.25, 0.5):      # top deck boards
            g.box(cx + dx, cy, zb + 0.13, 0.13, 1.0, 0.022, 0)
        if load == "cardboard":
            nz = rnd.choice((2, 3, 3))
            hz = sz / nz
            for iz in range(nz):
                for ix in (-0.25, 0.25):
                    for iy in (-0.22, 0.22):
                        jx, jy = rnd.uniform(-0.015, 0.015), rnd.uniform(-0.015, 0.015)
                        tone = rnd.choice((1, 2, 3))
                        bz = zb + 0.15 + hz * (iz + 0.5)
                        g.box(cx + ix + jx, cy + iy + jy, bz, 0.52, 0.45, hz - 0.012, tone)
                        g.box(cx + ix + jx, cy + iy + jy, bz + (hz - 0.012) / 2, 0.06, 0.452, 0.004, 4)
        elif load == "liquid":
            for ix in (-0.28, 0.28):
                for iy in (-0.24, 0.24):
                    g.cyl(cx + ix, cy + iy, zb + 0.15, 0.24, 0.88, seg=18, mat=5)
                    g.cyl(cx + ix, cy + iy, zb + 0.15 + 0.88, 0.2, 0.012, seg=18, mat=5)
        else:   # steel crate + machine part on top
            g.box(cx, cy, zb + 0.15 + 0.5, 1.05, 0.9, 1.0, 6)
            g.box(cx + 0.1, cy, zb + 0.15 + 1.0 + 0.17, 0.7, 0.6, 0.34, 6)
    return g


def pallet_mats(mt, suffix=""):
    if not suffix:
        return [mt["wood"], mt["card1"], mt["card2"], mt["card3"], mt["tape"], mt["drum"], mt["steel"]]
    return [m.copy() for m in (mt["wood"], mt["card1"], mt["card2"], mt["card3"], mt["tape"], mt["drum"], mt["steel"])]


def forklifts(mt):
    g = MeshBuilder()
    for f in D["forklifts"]:
        x, y = f["x"], f["y"]
        g.box(x - 0.2, y, 0.75, 1.9, 1.1, 0.8, 0)              # body
        g.box(x - 1.05, y, 0.95, 0.4, 1.05, 0.9, 1)            # counterweight
        g.box(x - 0.35, y, 1.25, 0.5, 0.5, 0.25, 1)            # seat
        for sx in (-0.85, 0.35):                               # overhead guard posts
            for sy in (-0.5, 0.5):
                g.box(x + sx, y + sy, 1.6, 0.06, 0.06, 1.3, 1)
        g.box(x - 0.25, y, 2.25, 1.3, 1.1, 0.05, 1)
        for sy in (-0.35, 0.35):                               # mast + forks
            g.box(x + 0.85, y + sy, 1.25, 0.1, 0.12, 2.5, 1)
            g.box(x + 1.45, y + sy, 0.12, 1.1, 0.12, 0.05, 1)
        g.box(x + 0.9, y, 0.45, 0.05, 0.9, 0.6, 1)
        for sx in (-0.75, 0.55):                               # wheels
            for sy in (-0.52, 0.52):
                g.cyl(x + sx, y + sy, 0.3, 0.3, 0.22, seg=16, mat=1, axis="y")
    return g.build("forklifts", [mt["fork_body"], mt["fork_dark"]])


def floor_lines(mt):
    r = D["racks_cfg"]
    pitch = 2 * r["row_depth_m"] + r["flue_m"] + r["aisle_m"]
    g = MeshBuilder()
    for k in range(D["pairs"]["day2"]):
        y0 = r["first_pair_y_m"] + k * pitch
        for y in (y0 - 0.25, y0 + 2 * r["row_depth_m"] + r["flue_m"] + 0.25):
            g.box((r["x0_m"] + r["x1_m"]) / 2, y, 0.004, r["x1_m"] - r["x0_m"], 0.1, 0.008, 0)
    g.box(r["x0_m"] - 2.5, 30, 0.004, 0.12, 52, 0.008, 0)       # cross-aisle walkway
    g.box(r["x0_m"] - 4.5, 30, 0.004, 0.12, 52, 0.008, 0)
    return g.build("floor_lines", [mt["paint_y"]])


# ============================================================================ helpers for animation
def set_interp(kind):
    bpy.context.preferences.edit.keyframe_new_interpolation_type = kind


def key_vis(ob, f, show):
    ob.hide_render = not show
    ob.hide_viewport = not show
    ob.keyframe_insert("hide_render", frame=f)
    ob.keyframe_insert("hide_viewport", frame=f)


def sphere(name, loc, r, m):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=32, ring_count=16)
    ob = bpy.context.active_object
    ob.name = name
    ob.data.materials.append(m)
    bpy.ops.object.shade_smooth()
    return ob


def rod(name, p0, p1, r, m):
    p0, p1 = Vector(p0), Vector(p1)
    v = p1 - p0
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=1, vertices=16, location=(0, 0, 0.5))
    ob = bpy.context.active_object
    bpy.ops.object.transform_apply(location=True)
    ob.name = name
    ob.location = p0
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(v.normalized())
    ob.scale = (1, 1, v.length)
    ob.data.materials.append(m)
    return ob


def key_grow(ob, f0, f1, length):
    set_interp("BEZIER")
    ob.scale = (1, 1, 1e-3)
    ob.keyframe_insert("scale", frame=f0)
    ob.scale = (1, 1, length)
    ob.keyframe_insert("scale", frame=f1)


def key_pop(ob, f, dur=12):
    set_interp("BEZIER")
    ob.scale = (1e-3,) * 3
    ob.keyframe_insert("scale", frame=f)
    ob.scale = (1,) * 3
    ob.keyframe_insert("scale", frame=f + dur)


def glow(name, color, strength):
    return pbr(name, color, 0.3, emit=strength, emit_color=color)


# ============================================================================ build + animate
def setup_render(sc):
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev
            prefs.get_devices()
            ok = False
            for d in prefs.devices:
                d.use = d.type == dev
                ok = ok or d.use
            if ok:
                break
        except Exception:
            continue
    sc.cycles.device = "GPU"
    sc.cycles.samples = 16 if PREVIEW else SAMPLES
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.03
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
        sc.cycles.denoising_use_gpu = True
    except Exception:
        pass
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 2
    sc.cycles.transmission_bounces = 4
    sc.cycles.transparent_max_bounces = 6
    sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False
    try:
        sc.render.use_persistent_data = True
    except Exception:
        pass
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, N
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    sc.render.resolution_percentage = 50 if PREVIEW else PCT
    sc.frame_step = FSTEP
    sc.view_settings.view_transform = "AgX"
    for look in ("AgX - Punchy", "AgX - Medium High Contrast", "AgX - Base Contrast"):
        try:
            sc.view_settings.look = look
            break
        except Exception:
            continue
    # sky + sun
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    sky = nt.nodes.new("ShaderNodeTexSky")
    for st in ("MULTIPLE_SCATTERING", "NISHITA", "SINGLE_SCATTERING", "HOSEK_WILKIE"):
        try:
            sky.sky_type = st
            break
        except Exception:
            continue
    try:
        sky.sun_elevation = math.radians(20)
        sky.sun_rotation = math.radians(215)
    except Exception:
        pass
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.22
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 2.6
    sun.angle = math.radians(1.5)
    sun.color = (1.0, 0.86, 0.70)
    so = bpy.data.objects.new("sun", sun)
    so.rotation_euler = (math.radians(70), 0, math.radians(215 - 180))
    sc.collection.objects.link(so)
    # interior fill (stands in for the inter-reflection of 70+ high-bays, keeps the render noise-free)
    fill = bpy.data.lights.new("fill", "AREA")
    fill.shape = "RECTANGLE"
    fill.size, fill.size_y = 110, 52
    fill.energy = 60000
    fill.color = (1.0, 0.96, 0.9)
    fo = bpy.data.objects.new("fill", fill)
    fo.location = (60, 30, 10.9)
    sc.collection.objects.link(fo)
    return so, fo


def camera(sc):
    cd = bpy.data.cameras.new("cam")
    cd.lens = 30
    cd.clip_start, cd.clip_end = 0.1, 3000
    cd.sensor_width = 36
    cam = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    tgt = bpy.data.objects.new("look", None)
    sc.collection.objects.link(tgt)
    c = cam.constraints.new("TRACK_TO")
    c.target = tgt
    c.track_axis, c.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
    cd.dof.use_dof = False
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


def hold(cam, tgt, f, loc, look, lens):
    key_cam(cam, tgt, f, loc, look, lens)


def close_view(xyz, back=17.0, up=20.0):
    x, y, z = xyz
    ya = min(AISLES, key=lambda a: abs(a - y))
    return (x - back, ya - 1.5, max(z, 1) + up), (x + 2.0, y, z)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    so, fill = setup_render(sc)
    mt = M()
    roof, lamps = build_building(mt)
    floor_lines(mt)
    rack_geometry(mt, 0, D["pairs"]["day0"]).build("racks", [mt["upright"], mt["beam"], mt["brace"]])
    rx = rack_geometry(mt, D["pairs"]["day0"], D["pairs"]["day2"]).build("racks_new", [mt["upright"], mt["beam"], mt["brace"]])
    pallet_geometry(D["pallets_static"]).build("pallets", pallet_mats(mt), smooth=False)
    grp = {}
    for name in ("out", "in", "extra"):
        mats = pallet_mats(mt, name)
        grp[name] = (pallet_geometry(D[f"pallets_{name}"]).build(f"pallets_{name}", mats), mats)
    fl = forklifts(mt)
    # access points: white ceiling units with a blue LED ring, on drop rods
    aps = []
    for i, a in enumerate(D["aps"]):
        g = MeshBuilder()
        g.cyl(a[0], a[1], a[2] - 0.08, 0.45, 0.16, seg=24, mat=0)
        g.cyl(a[0], a[1], a[2] - 0.1, 0.5, 0.03, seg=24, mat=1)
        g.box(a[0], a[1], (a[2] + 12) / 2, 0.04, 0.04, 12 - a[2], 0)
        ring = glow(f"ap_led{i}", (0.1, 0.45, 1.0), 0.0)
        aps.append((g.build(f"ap{i}", [mt["ap"], ring]), ring))

    cam, tgt = camera(sc)
    set_interp("CONSTANT")
    sc.view_settings.exposure = -0.8           # exterior daylight
    sc.view_settings.keyframe_insert("exposure", frame=A2 - 1)
    sc.view_settings.exposure = 0.0            # interior, roof on
    sc.view_settings.keyframe_insert("exposure", frame=A2)
    sc.view_settings.keyframe_insert("exposure", frame=B0 - 1)
    sc.view_settings.exposure = -0.9           # roof off: direct sun on the floor
    sc.view_settings.keyframe_insert("exposure", frame=B0)

    # ---------------- A1 exterior, A2 interior aisle dolly (roof on)
    key_cam(cam, tgt, A0, (-35, -62, 7), (45, 5, 6), 24)
    key_cam(cam, tgt, A2 - 1, (-12, -48, 16), (55, 10, 5), 24)
    h = D["hero"]["xyz"]
    ya = min(AISLES, key=lambda a: abs(a - h[1]))
    key_cam(cam, tgt, A2, (h[0] - 42, ya - 0.6, 3.2), (h[0], h[1], h[2] - 1), 28)
    key_cam(cam, tgt, B0 - 1, (h[0] - 14, ya - 0.6, 6.0), (h[0], h[1], h[2]), 28)
    for ob in (roof, lamps):
        key_vis(ob, B0 - 1, True)
        key_vis(ob, B0, False)
    fill.data.energy = 60000
    fill.data.keyframe_insert("energy", frame=B0 - 1)
    fill.data.energy = 0
    fill.data.keyframe_insert("energy", frame=B0)
    # hero tag
    tm = glow("tag_m", (0.15, 1.0, 0.35), 6.0)
    hero = sphere("hero", h, 0.35, tm)
    key_pop(hero, A2 + 20, 15)
    for f in range(A2 + 40, C0, 30):
        key_emit(tm, f, 4.0)
        key_emit(tm, f + 15, 14.0)
    beacon = rod("beacon", h, (h[0], h[1], h[2] + 8), 0.12, glow("beacon_m", (0.15, 1.0, 0.35), 5.0))
    key_vis(beacon, B0 - 1, False)
    key_vis(beacon, B0, True)
    key_grow(beacon, B0, B0 + 20, 8)
    key_vis(beacon, B0 + 200, True)
    key_vis(beacon, B0 + 201, False)
    set_interp("BEZIER")
    hero.scale = (1, 1, 1)
    hero.keyframe_insert("scale", frame=B0 - 1)
    hero.scale = (2.6, 2.6, 2.6)                 # readable from the overhead view
    hero.keyframe_insert("scale", frame=B0 + 10)
    # ---------------- B overhead
    key_cam(cam, tgt, B0, (40, -40, 72), (64, 28, 2), 30)
    key_cam(cam, tgt, B0 + 160, (60, -38, 66), (66, 27, 3), 30)
    key_cam(cam, tgt, C0 - 1, (78, -30, 58), (70, 27, 4), 30)
    links = []
    for i, (ob, ring) in enumerate(aps):
        f = B0 + 20 + 14 * i
        key_emit(ring, f - 1, 0.0)
        key_emit(ring, f + 6, 25.0)
        if not D["hero"]["det"][i]:
            continue
        los = D["hero"]["los"][i]
        p1 = D["aps"][i]
        col = (0.1, 1.0, 0.3) if los else (1.0, 0.1, 0.08)
        r = rod(f"link{i}", h, p1, 0.22 if los else 0.13, glow(f"link{i}_m", col, 8.0 if los else 4.0))
        length = (Vector(p1) - Vector(h)).length
        key_vis(r, B0 + 149 + 10 * i, False)
        key_vis(r, B0 + 150 + 10 * i, True)
        key_grow(r, B0 + 150 + 10 * i, B0 + 175 + 10 * i, length)
        links.append(r)
    for r in links:
        key_vis(r, C0 - 1, True)
        key_vis(r, C0, False)
    key_vis(hero, C0 - 1, True)
    key_vis(hero, C0, False)
    for ob, ring in aps:
        key_emit(ring, C0 + 10, 25.0)
        key_emit(ring, C0 + 40, 6.0)
    # ---------------- C examples
    pts = {"hero": h}
    COLM = {"ai": (1.0, 0.42, 0.02), "aoa": (0.15, 0.4, 1.0), "tdoa": (0.75, 0.75, 0.78)}
    for e_i, ex in enumerate(D["examples"]):
        f0 = C0 + e_i * EX_LEN
        t = ex["xyz"]
        loc, look = close_view(t)
        key_cam(cam, tgt, f0, loc, look, 28)
        key_cam(cam, tgt, f0 + EX_LEN - 25, (loc[0] + 3, loc[1], loc[2] - 1), look, 28)
        hold(cam, tgt, f0 + EX_LEN - 1, (loc[0] + 3, loc[1], loc[2] - 1), look, 28)
        objs = [sphere(f"true{e_i}", t, 0.5, glow(f"true{e_i}_m", (0.15, 1.0, 0.35), 8.0))]
        key_pop(objs[0], f0 + 10)
        pts[f"ex{e_i}_true"] = t
        for j, meth in enumerate(("tdoa", "aoa", "ai")):
            q = ex["est"][meth]["xyz"]
            s = sphere(f"{meth}{e_i}", q, 0.45, glow(f"{meth}{e_i}_m", COLM[meth], 8.0))
            fa = f0 + 40 + 30 * j
            key_pop(s, fa)
            ln = rod(f"{meth}{e_i}_l", t, q, 0.07, glow(f"{meth}{e_i}_lm", COLM[meth], 4.0))
            key_grow(ln, fa, fa + 15, max((Vector(q) - Vector(t)).length, 1e-3))
            objs += [s, ln]
            pts[f"ex{e_i}_{meth}"] = q
        for ob in objs:
            key_vis(ob, f0 - 1, False)
            key_vis(ob, f0, True)
            key_vis(ob, f0 + EX_LEN - 1, True)
            key_vis(ob, f0 + EX_LEN, False)
    # ---------------- D changes
    key_cam(cam, tgt, D0, (28, -42, 60), (62, 28, 0), 30)
    key_cam(cam, tgt, E0 - 10, (92, -42, 60), (60, 28, 0), 30)
    out_ob, out_m = grp["out"]
    for m in out_m[1:4] + out_m[5:]:
        key_color(m, DAY1 - 20, tuple(m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value)[:3], 0.0)
        key_color(m, DAY1, (1.0, 0.05, 0.03), 3.0)
    key_vis(out_ob, DAY1 + 30, True)
    key_vis(out_ob, DAY1 + 31, False)
    for name, f_in, f_end in (("in", DAY1 + 31, DAY2 + 60), ("extra", DAY2 + 35, DAY3 + 60)):
        ob, mats = grp[name]
        key_vis(ob, f_in - 1, False)
        key_vis(ob, f_in, True)
        for m in mats[1:4] + mats[5:]:
            base = tuple(m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value)[:3]
            key_color(m, f_in, (1.0, 0.8, 0.0), 3.0)
            key_color(m, f_end, (1.0, 0.8, 0.0), 3.0)
            key_color(m, E0, base, 0.0)
    set_interp("BEZIER")
    rx.scale = (1, 1, 1e-3)
    rx.keyframe_insert("scale", frame=DAY2)
    rx.scale = (1, 1, 1)
    rx.keyframe_insert("scale", frame=DAY2 + 35)
    key_vis(fl, DAY3 - 1, False)
    key_vis(fl, DAY3, True)
    fl.location = (-70, 0, 0)
    fl.keyframe_insert("location", frame=DAY3)
    fl.location = (0, 0, 0)
    fl.keyframe_insert("location", frame=DAY3 + 50)
    # ---------------- E orbit
    key_cam(cam, tgt, E0 + 20, (102, -30, 68), (60, 30, 0), 30)
    key_cam(cam, tgt, N, (118, -4, 70), (60, 30, 0), 30)
    for i, a in enumerate(D["aps"]):
        pts[f"ap{i}"] = a

    # screen positions for the compositor
    rxp, ryp = sc.render.resolution_x, sc.render.resolution_y
    sp = {}
    for f in range(1, N + 1):
        sc.frame_set(f)
        row = {}
        for k, p in pts.items():
            v = world_to_camera_view(sc, cam, Vector(p))
            if v.z > 0 and 0 <= v.x <= 1 and 0 <= v.y <= 1:
                row[k] = [round(v.x * 1920, 1), round((1 - v.y) * 1080, 1)]
        sp[f] = row
    json.dump(sp, open(HERE / "screen_points_real.json", "w"))

    OUTDIR.mkdir(exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "clip_real.blend"))
    sc.render.image_settings.file_format = "PNG"
    if PREVIEW or STILL:
        for f in ([STILL] if STILL else (50, 160, 300, 520, 700, 1000, 1215, 1330, 1450, 1700)):
            sc.frame_set(f)
            sc.render.filepath = str(OUTDIR / f"preview_{f:04d}.png")
            bpy.ops.render.render(write_still=True)
        return
    sc.render.filepath = str(OUTDIR / "frame_")
    sc.render.use_overwrite = False
    sc.render.use_placeholder = True
    bpy.ops.render.render(animation=True)


main()
