"""Layout drift: the warehouse changes (day 1: 30% pallets moved; day 2: + new aisle; day 3: + forklifts).

For each new day, evaluated on the held-out aisles:
  none        day-0 model, no update
  few-shot    fine-tune with 1 / 5 / 10 % of the new day's training tags labelled (+ day-0 replay)
  cc-style    label-free update in the spirit of channel charting: unlabelled tag TRAJECTORIES on the new day
              (tags carried along aisles: consecutive readings must be <= 1.5 m apart) + 40 labelled anchors
              (+ day-0 replay). No other new labels.
  oracle      model trained from scratch on all of the new day's training labels (upper bound)

Run:  python 07_drift/drift.py   -> 07_drift/results.json
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "06_ai"))
from ai_models import DEV, SCALE, Net, build_inputs, clone, fit, predict  # noqa: E402
from common.cfg import load_config, p, save_json, seed_everything  # noqa: E402
from common.data import covered, detected, load_day, metrics, split  # noqa: E402

FRACS = (0.01, 0.05, 0.10)
N_ANCHORS = 40
MAX_STEP_M = 1.5


def trajectories(d, mask):
    """Floor tags in each aisle band ordered along x = one forklift pass; returns adjacent index pairs."""
    pairs = []
    fl = mask & (d["kind"] == 0)
    for a in np.unique(d["aisle"][fl]):
        idx = np.where(fl & (d["aisle"] == a))[0]
        if a == 100:      # open floor: serpentine along y-rows
            ys = np.round(d["xyz"][idx, 1])
            for y in np.unique(ys):
                row = idx[ys == y]
                row = row[np.argsort(d["xyz"][row, 0])]
                pairs += list(zip(row[:-1], row[1:]))
            continue
        ys = np.round(d["xyz"][idx, 1])
        for y in np.unique(ys):
            row = idx[ys == y]
            row = row[np.argsort(d["xyz"][row, 0])]
            pairs += list(zip(row[:-1], row[1:]))
    pairs = np.array(pairs)
    step = np.linalg.norm(d["xyz"][pairs[:, 0]] - d["xyz"][pairs[:, 1]], axis=1)
    return pairs[step < 2 * MAX_STEP_M]     # drop jumps between separate passes


def cc_update(model, d, img, scal, anchors, pairs, replay, epochs=40, lr=3e-4, seed=0):
    """Fine-tune with: anchor position loss + trajectory adjacency hinge (unlabelled) + day-0 replay."""
    torch.manual_seed(seed)
    m = model.to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    I, S = torch.tensor(img), torch.tensor(scal)
    A = torch.tensor(anchors)
    YA = torch.tensor(d["xyz"][anchors] / SCALE, dtype=torch.float32, device=DEV)
    P = torch.tensor(pairs)
    RI, RS, RY = (torch.tensor(replay[0]), torch.tensor(replay[1]),
                  torch.tensor(replay[2] / SCALE, dtype=torch.float32))
    sc = torch.tensor(SCALE, device=DEV)
    w = sc / sc.max()
    g = torch.Generator().manual_seed(seed)
    steps = int(np.ceil(len(P) / 128))
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(P), generator=g)
        for k in range(steps):
            b = P[perm[k * 128:(k + 1) * 128]]
            u = torch.unique(b.flatten())
            pos_u, _, _ = m(I[u].to(DEV), S[u].to(DEV))
            lut = {int(v): i for i, v in enumerate(u)}
            i0 = torch.tensor([lut[int(v)] for v in b[:, 0]], device=DEV)
            i1 = torch.tensor([lut[int(v)] for v in b[:, 1]], device=DEV)
            dist = torch.linalg.norm((pos_u[i0] - pos_u[i1]) * sc, dim=1)
            l_traj = torch.relu(dist - MAX_STEP_M).mean()
            pa, _, _ = m(I[A].to(DEV), S[A].to(DEV))
            l_anchor = nn.functional.smooth_l1_loss(pa * w, YA * w, beta=0.01)
            r = torch.randint(0, len(RI), (128,), generator=g)
            pr, _, _ = m(RI[r].to(DEV), RS[r].to(DEV))
            l_rep = nn.functional.smooth_l1_loss(pr * w, RY[r].to(DEV) * w, beta=0.01)
            loss = 0.02 * l_traj + l_anchor + 0.5 * l_rep
            opt.zero_grad(); loss.backward(); opt.step()
    return m


def main():
    cfg = load_config()
    seed = cfg["seed"]
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    d0 = load_day("day0")
    tr, te = split(d0)
    trm0 = tr & covered(d0)
    img0, scal0 = build_inputs(d0)
    base = Net()
    base.load_state_dict(torch.load(p("06_ai/model_day0.pt"), map_location="cpu"))
    base.to(DEV)
    replay = (img0[trm0], scal0[trm0], d0["xyz"][trm0])
    res = {}
    for day in [k for k in cfg["layouts"] if k != "day0"]:
        d = load_day(day)
        cov = covered(d)
        trm, tem = tr & cov, te & cov
        img, scal = build_inputs(d)
        out = {}
        pred, _, _ = predict(base, img, scal)
        out["none"] = metrics(pred, d, tem)
        tri = np.where(trm)[0]
        for f in FRACS:
            sub = rng.choice(tri, max(int(f * len(tri)), 10), replace=False)
            mix_i = np.concatenate([img[sub], replay[0]]); mix_s = np.concatenate([scal[sub], replay[1]])
            mix_y = np.concatenate([d["xyz"][sub], replay[2]])
            mix_l = np.concatenate([(d["los"] & detected(d))[sub], (d0["los"] & detected(d0))[trm0]])
            # upweight the new labels by repeating them
            rep = max(1, int(0.3 * len(replay[0]) / len(sub)))
            mix_i = np.concatenate([mix_i] + [img[sub]] * (rep - 1)); mix_s = np.concatenate([mix_s] + [scal[sub]] * (rep - 1))
            mix_y = np.concatenate([mix_y] + [d["xyz"][sub]] * (rep - 1))
            mix_l = np.concatenate([mix_l] + [(d["los"] & detected(d))[sub]] * (rep - 1))
            m = fit(clone(base), mix_i, mix_s, mix_y, mix_l, epochs=25, lr=3e-4, seed=seed)
            pred, _, _ = predict(m, img, scal)
            out[f"fewshot_{int(f * 100)}pct"] = {**metrics(pred, d, tem), "new_labels": int(len(sub))}
        anchors = rng.choice(tri, N_ANCHORS, replace=False)
        pairs = trajectories(d, trm)
        m = cc_update(clone(base), d, img, scal, anchors, pairs, replay, seed=seed)
        pred, _, _ = predict(m, img, scal)
        out["cc_style"] = {**metrics(pred, d, tem), "new_labels": N_ANCHORS, "trajectory_pairs": int(len(pairs))}
        m = fit(Net(), img[trm], scal[trm], d["xyz"][trm], (d["los"] & detected(d))[trm], seed=seed)
        pred, _, _ = predict(m, img, scal)
        out["oracle"] = {**metrics(pred, d, tem), "new_labels": int(trm.sum())}
        res[day] = out
        for k, v in out.items():
            print(f"{day} {k:14s} horizontal p50 {v['h_p50']:5.2f} m  p90 {v['h_p90']:5.2f} m | "
                  f"shelf level {100 * v['level_acc']:4.1f} %", flush=True)
    save_json(res, "07_drift/results.json")


if __name__ == "__main__":
    main()
