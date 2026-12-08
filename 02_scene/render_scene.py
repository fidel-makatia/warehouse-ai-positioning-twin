"""Load each layout in Sionna RT, list materials, place the APs and render (bird's-eye + inside an aisle).

Run:  python 02_scene/render_scene.py [--days day0 day1 ...]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sionna.rt as rt  # noqa: E402
from common.cfg import load_config, p  # noqa: E402
from common.network import add_aps  # noqa: E402


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="*", default=list(cfg["layouts"]))
    a = ap.parse_args()
    b = cfg["building"]
    for day in a.days:
        scene = rt.load_scene(str(p(f"02_scene/{day}/scene.xml")))
        scene.frequency = cfg["radio"]["frequency_hz"]
        mats = {o.radio_material.name: type(o.radio_material).__name__ for o in scene.objects.values()}
        print(day, "objects:", len(scene.objects), "materials:", mats)
        for name, o in scene.objects.items():
            m = o.radio_material
            print(f"   {name:10s} eps_r={float(m.relative_permittivity[0]):6.2f}  sigma={float(m.conductivity[0]):7.3f} S/m"
                  f"  thickness={float(m.thickness[0]):.2f} m")
        add_aps(scene, cfg)
        cam1 = rt.Camera(position=[-45.0, -55.0, 75.0], look_at=[60.0, 30.0, 0.0])
        scene.render_to_file(camera=cam1, filename=str(p(f"02_scene/{day}/render_birdseye.png")),
                             resolution=[1600, 900], num_samples=256, clip_at=b["height_m"] - 0.2)
        cam2 = rt.Camera(position=[18.0, 17.0, 3.0], look_at=[70.0, 17.5, 2.5])
        scene.render_to_file(camera=cam2, filename=str(p(f"02_scene/{day}/render_aisle.png")),
                             resolution=[1600, 900], num_samples=256)
        print("   rendered", day)


if __name__ == "__main__":
    main()
