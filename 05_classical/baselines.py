"""Classical positioning baselines on the held-out aisles (day 0), and on later layout days.

- UL-TDoA multilateration: robust least squares on first-path delay differences (estimated, 8x oversampled)
- AoA triangulation: weighted least-squares intersection of AP bearing lines (4 strongest APs)
- RSSI fingerprinting: kNN on the 8-AP RSRP vector, trained on the day-0 training aisles

Run:  python 05_classical/baselines.py   -> 05_classical/results.json, predictions_<day>.npz
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from sklearn.neighbors import KNeighborsRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cfg import load_config, p, save_json  # noqa: E402
from common.data import breakdown, covered, detected, load_day, split  # noqa: E402

C = 0.299792458    # m / ns
STARTS = [(0, 0), (0, -9), (0, 9), (-12, 0), (12, 0)]
ZGRID = np.array([0.3, 1.0, 2.9, 4.9, 6.9, 8.9])   # floor tags + mid-load heights of the 5 rack levels


def bounds(cfg):
    b = cfg["building"]
    return np.array([0.3, 0.3, 0.0]), np.array([b["length_m"] - 0.3, b["width_m"] - 0.3, 10.0])


def tdoa(d, cfg, idx):
    lo, hi = bounds(cfg)
    det = detected(d)
    out = np.zeros((len(idx), 3))
    for n, i in enumerate(idx):
        a = np.where(det[i])[0]
        if len(a) < 3:   # not enough APs: fall back to the strongest AP's footprint
            j = int(np.argmax(d["rsrp"][i]))
            out[n] = [d["ap_pos"][j, 0], d["ap_pos"][j, 1], 1.0]
            continue
        a = a[np.argsort(-d["rsrp"][i, a])][:6]
        ref = a[0]
        t = d["toa_est_ns"][i, a]
        P = d["ap_pos"][a]
        w = 10 ** ((d["rsrp"][i, a] - d["rsrp"][i, ref]) / 40)       # mild power weighting

        def res(q):
            r = np.linalg.norm(P - q, axis=1) / C
            return w[1:] * ((r[1:] - r[0]) - (t[1:] - t[0]))
        # coplanar ceiling APs leave height poorly observable (and 3 APs give only 2 equations):
        # 2D solve at each candidate tag height, keep the best fit, then a bounded 3D refinement
        x0 = np.average(P[:, :2], 0, weights=w)
        best = None
        # multi-start: the two AP rows make mirror solutions across a row line fit equally well locally
        for z in ZGRID:
            for dx, dy in STARTS:
                s = least_squares(lambda q: res(np.array([q[0], q[1], z])), np.clip(x0 + [dx, dy], lo[:2], hi[:2]),
                                  bounds=(lo[:2], hi[:2]), loss="huber", f_scale=3.0)
                if best is None or s.cost < best[0]:
                    best = (s.cost, np.array([s.x[0], s.x[1], z]))
        if len(a) >= 5:
            s = least_squares(res, best[1], bounds=(lo, hi), loss="huber", f_scale=3.0)
            best = (s.cost, s.x)
        out[n] = best[1]
    return out


def aoa(d, cfg, idx):
    lo, hi = bounds(cfg)
    det = detected(d)
    out = np.zeros((len(idx), 3))
    for n, i in enumerate(idx):
        a = np.where(det[i])[0]
        a = a[np.argsort(-d["rsrp"][i, a])][:4] if len(a) else np.array([int(np.argmax(d["rsrp"][i]))])
        uy, uz = d["aoa_u"][i, a, 0], d["aoa_u"][i, a, 1]
        ux = -np.sqrt(np.clip(1 - uy ** 2 - uz ** 2, 1e-4, 1))
        v = np.stack([uz, uy, ux], -1)                                   # AP frame -> world (facing down)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        w = 10 ** ((d["rsrp"][i, a] - d["rsrp"][i, a].max()) / 20)
        if len(a) == 1:      # one bearing: intersect with a nominal tag height of 1.5 m
            s = (1.5 - d["ap_pos"][a[0], 2]) / v[0, 2]
            out[n] = np.clip(d["ap_pos"][a[0]] + s * v[0], lo, hi)
            continue
        A = np.zeros((3, 3)); bvec = np.zeros(3)
        for k in range(len(a)):
            Pk = np.eye(3) - np.outer(v[k], v[k])
            A += w[k] * Pk
            bvec += w[k] * Pk @ d["ap_pos"][a[k]]
        out[n] = np.clip(np.linalg.lstsq(A, bvec, rcond=None)[0], lo, hi)
    return out


def rssi_knn(train, test_d, cfg, k=5):
    floor = -110.0
    X = np.maximum(train["rsrp"], floor)
    m = KNeighborsRegressor(n_neighbors=k, weights="distance").fit(X, train["xyz"])
    return m.predict(np.maximum(test_d["rsrp"], floor))


def main():
    cfg = load_config()
    d0 = load_day("day0")
    tr, te = split(d0)
    cov0 = covered(d0)
    trm = tr & cov0
    train = {k: d0[k][trm] for k in ("rsrp", "xyz")}
    res = {"split": {"train_tags": int(trm.sum()), "test_tags": int((te & cov0).sum()),
                     "uncovered_pct": float(100 * (~cov0).mean())}}
    for day in cfg["layouts"]:
        d = d0 if day == "day0" else load_day(day)
        cov = covered(d)
        m = te & cov
        idx = np.where(m)[0]
        preds = {}
        for name, fn in (("tdoa", lambda: tdoa(d, cfg, idx)), ("aoa", lambda: aoa(d, cfg, idx)),
                         ("rssi_knn", lambda: rssi_knn(train, {k: d[k][idx] for k in ("rsrp",)}, cfg))):
            full = np.full((len(d["xyz"]), 3), np.nan)
            full[idx] = fn()
            preds[name] = full
            res.setdefault(day, {})[name] = breakdown(full, d, m)
            r = res[day][name]["all"]
            print(f"{day} {name:9s} horizontal p50 {r['h_p50']:5.2f} m  p90 {r['h_p90']:5.2f} m | "
                  f"vertical p90 {r['v_p90']:4.2f} m | shelf level {100 * r['level_acc']:4.1f} %", flush=True)
        np.savez_compressed(p(f"05_classical/predictions_{day}.npz"), **preds)
        res[day]["coverage_pct"] = float(100 * cov.mean())
    save_json(res, "05_classical/results.json")


if __name__ == "__main__":
    main()
