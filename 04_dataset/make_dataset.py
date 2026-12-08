"""Ray-trace every tag to every AP for one layout and store positioning features.

Channel model: APs are the transmitters (reciprocity: identical channel to the tag's uplink sounding).
Per tag and AP we keep
  - bd     : beam-delay magnitude map, 16 DFT beams (4x4 array) x NTAP delay taps, from the NOISY, IMPAIRED CFR
  - rsrp   : received power [dBm] (noisy)
  - toa_ns : true first-path delay (ground truth, for analysis only)
  - los    : true LOS flag
Impairments (values in config.yaml): thermal noise per kept subcarrier bin, a channel-estimation SNR cap,
a per-AP clock offset (fixed per layout), and an unknown per-tag clock offset common to all APs.
The delay window starts 4 taps before the earliest detected first path over all APs of that tag, so only
relative delays (TDoA-like information) are available to the models, as in a real UL-TDoA system.

Run:  python 04_dataset/make_dataset.py --day day0            (full tag set)
      python 04_dataset/make_dataset.py --validate             (1 aisle, 2 APs, 500 tags, timing)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sionna.rt as rt  # noqa: E402
from common.cfg import load_config, p, seed_everything  # noqa: E402
from common.network import add_aps, noise_dbm  # noqa: E402

NTAP = 48          # 48 x 10 ns = 480 ns window (> the building diagonal of ~135 m = 450 ns)


def solver_args(cfg):
    r = cfg["ray_tracing"]
    return dict(max_depth=r["max_depth"], samples_per_src=r["samples_per_src"], synthetic_array=True,
                los=True, specular_reflection=True, diffuse_reflection=False, refraction=r["refraction"],
                diffraction=r["diffraction"])


def trace_batch(scene, solver, cfg, xyz, freqs, seed):
    for rx in list(scene.receivers):
        scene.remove(rx)
    for i, q in enumerate(xyz):
        scene.add(rt.Receiver(name=f"t{i}", position=[float(q[0]), float(q[1]), float(q[2])]))
    paths = solver(scene, seed=seed, **solver_args(cfg))
    H = paths.cfr(frequencies=freqs, normalize_delays=False, out_type="numpy")   # (rx, 1, tx, tx_ant, 1, F)
    H = H[:, 0, :, :, 0, :]                                                        # (rx, tx, ant, F)
    tau = paths.tau.numpy() if hasattr(paths.tau, "numpy") else np.array(paths.tau)
    valid = np.array(paths.valid)
    inter = np.array(paths.interactions)
    # synthetic arrays: tau (rx, tx, paths); valid (rx, tx, paths); interactions (depth, rx, tx, paths)
    tau = np.where(valid, tau, np.inf)
    toa = tau.min(-1) * 1e9
    los = (valid & (inter == 0).all(0)).any(-1)
    return H.astype(np.complex64), toa.astype(np.float32), los


def features(H, cfg, rng, ap_offset_ns, freqs):
    """Impair CFR, then beam-delay maps + RSRP. H: (n, AP, 16, F)."""
    r, im = cfg["radio"], cfg["impairments"]
    n, A, M, F = H.shape
    p_tx = 10 ** ((r["tx_power_dbm"] - 30) / 10)
    bin_hz = r["bandwidth_hz"] / F
    n_bin = 10 ** ((-174 + 10 * np.log10(bin_hz) + r["noise_figure_db"] - 30) / 10)
    sig = H * np.sqrt(p_tx)
    pw = np.mean(np.abs(sig) ** 2, axis=(2, 3), keepdims=True)                       # per tag, AP
    snr_cap = 10 ** (im["chest_error_db"] / 10)
    jitter = 10 ** (rng.normal(0, r["snr_jitter_db"], size=(n, A, 1, 1)) / 10)
    var = n_bin * jitter + pw / snr_cap
    noisy = sig + np.sqrt(var / 2) * (rng.standard_normal(sig.shape) + 1j * rng.standard_normal(sig.shape))
    # clock offsets: per AP (fixed per layout) + per tag (common to all APs, unknown)
    tag_off = rng.uniform(0, 200, size=(n, 1, 1, 1))
    off = (ap_offset_ns[None, :, None, None] + tag_off) * 1e-9
    f0 = freqs - freqs[0]
    noisy = noisy * np.exp(-2j * np.pi * f0[None, None, None, :] * off)
    rsrp = 10 * np.log10(np.mean(np.abs(noisy) ** 2, axis=(2, 3)) + 1e-30) + 30
    # beam domain (4x4 DFT) and delay domain (IFFT with Hann window)
    g = noisy.reshape(n, A, 4, 4, F)
    beams = np.fft.fft2(g, axes=(2, 3)).reshape(n, A, 16, F) / 4.0
    win = np.hanning(F)[None, None, None, :]
    cir = np.fft.ifft(beams * win, axis=-1)                                        # (n, A, 16, F) taps of 10 ns
    pdp = np.sum(np.abs(cir) ** 2, axis=2)                                         # (n, A, F)
    # earliest detected first path over APs: first tap above (peak - 15 dB) on the strongest AP's PDP scale
    thr = pdp.max(-1, keepdims=True) * 10 ** (-15 / 10)
    first = np.argmax(pdp >= thr, axis=-1)                                         # (n, A)
    start = np.clip(first.min(1) - 4, 0, F - NTAP)
    idx = start[:, None] + np.arange(NTAP)[None, :]
    bd = np.take_along_axis(np.abs(cir), idx[:, None, None, :].repeat(A, 1).repeat(16, 2), axis=-1)
    # classical inputs ------------------------------------------------------------
    # first-path delay, 8x oversampled: first crossing of (peak - 12 dB); includes AP + tag clock offsets
    OS = 8
    pad = np.zeros((n, A, M, OS * F), np.complex64)
    pad[..., :F] = noisy * np.hanning(F)
    pdp_os = np.sum(np.abs(np.fft.ifft(pad, axis=-1)) ** 2, axis=2)                 # (n, A, OS*F)
    thr_os = pdp_os.max(-1, keepdims=True) * 10 ** (-12 / 10)
    toa_est = np.argmax(pdp_os >= thr_os, axis=-1) * (1e9 / r["bandwidth_hz"]) / OS   # ns
    # AoA at the first-path tap: grid search over direction cosines (u_y, u_z) in the AP frame
    snap = np.fft.ifft(noisy * win, axis=-1)                                         # per element, 10 ns taps
    tap = np.clip(first, 0, F - 1)
    h = np.take_along_axis(snap, tap[:, :, None, None].repeat(M, 2), axis=-1)[..., 0]   # (n, A, 16)
    aoa = np.zeros((n, A, 2), np.float32)
    S, U = steering_grid()
    pw_dir = np.abs(h @ np.conj(S).T) ** 2                                         # (n, A, G)
    aoa[:] = U[np.argmax(pw_dir, -1)]
    return (bd.astype(np.float16), rsrp.astype(np.float32), first.astype(np.int16), start.astype(np.int16),
            toa_est.astype(np.float32), aoa)


def steering_grid(n=61):
    """Departure steering vectors for the 4x4 array (element m = 4*i + j: y = i - 1.5, z = 1.5 - j, in lambda/2)."""
    i, j = np.divmod(np.arange(16), 4)
    y, z = i - 1.5, 1.5 - j
    u = np.linspace(-1, 1, n)
    uy, uz = np.meshgrid(u, u, indexing="ij")
    ok = uy ** 2 + uz ** 2 <= 1
    U = np.stack([uy[ok], uz[ok]], -1)
    S = np.exp(1j * np.pi * (U[:, :1] * y[None, :] + U[:, 1:] * z[None, :]))
    return S.astype(np.complex64), U.astype(np.float32)

def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="day0")
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    seed = cfg["seed"]
    seed_everything(seed)
    rng = np.random.default_rng(seed + hash(a.day) % 1000)
    tags = dict(np.load(p("01_cad/tags.npz")))
    xyz = tags["xyz"]
    sel = np.arange(len(xyz))
    aps = None
    if a.validate:
        v = cfg["validate"]
        cand = np.where(np.abs(tags["aisle"]) == v["aisle_index"])[0]
        sel = np.random.default_rng(seed).choice(cand, min(v["num_tags"], len(cand)), replace=False)
        aps = v["aps"]
    scene = rt.load_scene(str(p(f"02_scene/{a.day}/scene.xml")))
    scene.frequency = cfg["radio"]["frequency_hz"]
    add_aps(scene, cfg, indices=aps)
    A = len(scene.transmitters)
    r = cfg["radio"]
    F = r["num_subcarriers"]
    freqs = (np.arange(F) - F / 2) * (r["bandwidth_hz"] / F)          # baseband offsets for Sionna cfr
    solver = rt.PathSolver()
    # per-AP clock offset: same realisation for every layout (same hardware), drawn from the seed only
    ap_off = np.random.default_rng(seed + 99).normal(0, cfg["impairments"]["ap_clock_offset_ns_std"], 8)[:A]
    B = cfg["ray_tracing"]["batch_rx"]
    out = {k: [] for k in ("bd", "rsrp", "toa_ns", "los", "first", "start", "toa_est_ns", "aoa_u")}
    t0 = time.time()
    for k in range(0, len(sel), B):
        idx = sel[k:k + B]
        tb = time.time()
        H, toa, los = trace_batch(scene, solver, cfg, xyz[idx], freqs, seed + k)
        bd, rsrp, first, start, toa_est, aoa = features(H, cfg, rng, ap_off, freqs + r["frequency_hz"])
        for name, v in (("bd", bd), ("rsrp", rsrp), ("toa_ns", toa), ("los", los), ("first", first),
                        ("start", start), ("toa_est_ns", toa_est), ("aoa_u", aoa)):
            out[name].append(v)
        print(f"  {a.day}: tags {k + len(idx)}/{len(sel)}  batch {time.time() - tb:.1f} s", flush=True)
    res = {k: np.concatenate(v) for k, v in out.items()}
    res.update(ap_pos=np.array([tx.position.numpy().ravel() if hasattr(tx.position, 'numpy') else np.array(tx.position).ravel() for tx in scene.transmitters.values()]), idx=sel, xyz=xyz[sel], kind=tags["kind"][sel], level=tags["level"][sel],
               aisle=tags["aisle"][sel], ap_offset_ns=ap_off, noise_dbm=noise_dbm(cfg))
    name = "validate" if a.validate else a.day
    np.savez_compressed(p(f"04_dataset/{name}.npz"), **res)
    dt = time.time() - t0
    los = res["los"]
    print(f"{name}: {len(sel)} tags x {A} APs in {dt:.0f} s ({1000 * dt / len(sel):.0f} ms/tag); "
          f"LOS links {100 * los.mean():.1f} %, tags with >=1 LOS AP {100 * los.any(1).mean():.1f} %, "
          f"tags with no path {100 * (~np.isfinite(res['toa_ns'])).all(1).mean():.1f} %")
    print("  median RSRP per AP [dBm]:", np.round(np.median(res["rsrp"], 0), 1), " noise", round(noise_dbm(cfg), 1))


if __name__ == "__main__":
    main()
