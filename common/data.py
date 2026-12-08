"""Dataset loading, coverage mask, spatial split and metrics shared by the classical and AI steps."""
import numpy as np

from common.cfg import load_config, p

# spatial split: whole aisles are held out (never seen in training)
TEST_AISLES = (2, 5)          # rack-front tags facing these aisles + floor tags in them
TEST_FLUES = (-4,)            # flue (back-to-back gap) of pair 3
TEST_OPEN_X = (60.0, 72.0)    # a block of open floor (docks / staging), x range


def load_day(day):
    d = dict(np.load(p(f"04_dataset/{day}.npz")))
    return d


def detected(d, margin_db=6.0):
    """AP detected for a tag if its RSRP is margin_db above the per-bin noise (approximate detection rule)."""
    cfg = load_config()
    r = cfg["radio"]
    n_bin_dbm = -174 + 10 * np.log10(r["bandwidth_hz"] / r["num_subcarriers"]) + r["noise_figure_db"]
    return d["rsrp"] > n_bin_dbm + margin_db


def covered(d, min_aps=1):
    return detected(d).sum(1) >= min_aps


def split(d):
    a, x = d["aisle"], d["xyz"][:, 0]
    test = np.isin(a, TEST_AISLES) | np.isin(a, TEST_FLUES) | ((a == 100) & (x >= TEST_OPEN_X[0]) & (x < TEST_OPEN_X[1]))
    return ~test, test


def level_of(z, cfg=None):
    cfg = cfg or load_config()
    lv = np.array(cfg["racks"]["levels_z_m"])
    return np.clip(np.searchsorted(lv, z, side="right") - 1, 0, len(lv) - 1)


def metrics(pred, d, mask):
    """p50 / p90 horizontal, vertical, 3D error; shelf-level accuracy for rack tags."""
    t = d["xyz"][mask]
    q = pred[mask] if len(pred) == len(d["xyz"]) else pred
    eh = np.linalg.norm(q[:, :2] - t[:, :2], axis=1)
    ev = np.abs(q[:, 2] - t[:, 2])
    e3 = np.linalg.norm(q - t, axis=1)
    rack = d["kind"][mask] > 0
    lvl = float(np.mean(level_of(q[rack, 2]) == d["level"][mask][rack])) if rack.any() else float("nan")
    f = lambda e, k: float(np.percentile(e, k))
    return {"n": int(mask.sum()), "h_p50": f(eh, 50), "h_p90": f(eh, 90), "v_p50": f(ev, 50), "v_p90": f(ev, 90),
            "e3_p50": f(e3, 50), "e3_p90": f(e3, 90), "level_acc": lvl, "h_lt1m": float(np.mean(eh < 1.0))}


def breakdown(pred, d, mask):
    """Metrics by condition: LOS-rich vs NLOS, floor / rack front / rack flue, load type not tracked per tag."""
    out = {"all": metrics(pred, d, mask)}
    det = detected(d)
    n_los = (d["los"] & det).sum(1)
    for name, m in (("floor", d["kind"] == 0), ("rack_front", d["kind"] == 1), ("rack_flue", d["kind"] == 2),
                    ("los>=3", n_los >= 3), ("los<3", n_los < 3), ("high_shelf", d["level"] >= 3)):
        mm = mask & m
        if mm.sum() > 20:
            out[name] = metrics(pred, d, mm)
    return out
