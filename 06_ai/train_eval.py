"""Train the direct AI positioning model on day-0 training aisles; evaluate on held-out aisles (all days).
Also: AI-assisted TDoA (TDoA using only the APs the model calls LOS), and inference cost.

Run:  python 06_ai/train_eval.py   -> 06_ai/results.json, model_day0.pt, predictions_<day>.npz
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05_classical"))
from ai_models import DEV, Net, build_inputs, fit, n_params, predict  # noqa: E402
from baselines import tdoa  # noqa: E402
from common.cfg import load_config, p, save_json, seed_everything  # noqa: E402
from common.data import breakdown, covered, detected, load_day, split  # noqa: E402


def assisted_tdoa(d, cfg, idx, p_los):
    """TDoA restricted to APs the model trusts (P(LOS) > 0.5); falls back to all detected APs if < 3."""
    det = detected(d)
    keep = det & (p_los > 0.5)
    use = np.where(keep.sum(1, keepdims=True) >= 3, keep, det)
    dd = dict(d)
    dd["rsrp"] = np.where(use, d["rsrp"], -200.0)        # hide untrusted APs from the solver
    return tdoa(dd, cfg, idx)


def main():
    cfg = load_config()
    seed = cfg["seed"]
    seed_everything(seed)
    d0 = load_day("day0")
    tr, te = split(d0)
    cov = covered(d0)
    trm = tr & cov
    img, scal = build_inputs(d0)
    model = Net()
    print(f"model parameters: {n_params(model) / 1e6:.2f} M; training on {trm.sum()} tags ({DEV})", flush=True)
    t0 = time.time()
    ck = p("06_ai/model_day0.pt")
    if ck.exists() and "--retrain" not in sys.argv:
        model.load_state_dict(torch.load(ck, map_location="cpu")); model.to(DEV)
        print("loaded", ck.name)
    else:
        fit(model, img[trm], scal[trm], d0["xyz"][trm], d0["los"][trm] & detected(d0)[trm], seed=seed, verbose=True)
        torch.save(model.state_dict(), ck)
    train_s = time.time() - t0
    res = {"params_M": n_params(model) / 1e6, "train_s": train_s, "train_tags": int(trm.sum())}
    for day in cfg["layouts"]:
        d = d0 if day == "day0" else load_day(day)
        m = te & covered(d)
        idx = np.where(m)[0]
        im, sc = (img, scal) if day == "day0" else build_inputs(d)
        pred, plos, _ = predict(model, im, sc)
        full_ai = np.full((len(d["xyz"]), 3), np.nan); full_ai[idx] = pred[idx]
        full_as = np.full((len(d["xyz"]), 3), np.nan); full_as[idx] = assisted_tdoa(d, cfg, idx, plos)
        res[day] = {"ai_direct": breakdown(full_ai, d, m), "ai_assisted_tdoa": breakdown(full_as, d, m)}
        det = detected(d)[idx]
        acc = ((plos[idx] > 0.5) == d["los"][idx])[det].mean()
        res[day]["los_classifier_acc"] = float(acc)
        np.savez_compressed(p(f"06_ai/predictions_{day}.npz"), ai_direct=full_ai, ai_assisted_tdoa=full_as, p_los=plos)
        for k in ("ai_direct", "ai_assisted_tdoa"):
            r = res[day][k]["all"]
            print(f"{day} {k:16s} horizontal p50 {r['h_p50']:5.2f} m  p90 {r['h_p90']:5.2f} m | "
                  f"vertical p90 {r['v_p90']:4.2f} m | shelf level {100 * r['level_acc']:4.1f} %", flush=True)
        print(f"{day} LOS classifier accuracy (detected links) {100 * acc:.1f} %")
    # inference cost
    x = (torch.tensor(img[:1]).to(DEV), torch.tensor(scal[:1]).to(DEV))
    model.eval()
    with torch.no_grad():
        for _ in range(10):
            model(*x)
        if DEV == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        for _ in range(200):
            model(*x)
        if DEV == "cuda":
            torch.cuda.synchronize()
        res["latency_ms_gpu_batch1"] = (time.time() - t) / 200 * 1000
        mc = model.to("cpu"); xc = (x[0].cpu(), x[1].cpu())
        t = time.time()
        for _ in range(50):
            mc(*xc)
        res["latency_ms_cpu_batch1"] = (time.time() - t) / 50 * 1000
    print(f"latency: GPU {res['latency_ms_gpu_batch1']:.2f} ms, CPU {res['latency_ms_cpu_batch1']:.2f} ms per tag")
    save_json(res, "06_ai/results.json")


if __name__ == "__main__":
    main()
