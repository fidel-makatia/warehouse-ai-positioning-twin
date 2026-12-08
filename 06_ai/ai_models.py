"""AI positioning: direct (channel -> x, y, z) with an auxiliary per-AP LOS head.

Input per tag and AP: beam-delay map (16 beams x 48 taps, dB, normalised per tag), RSRP, detection flag,
estimated AoA (direction cosines), first-path delay relative to the earliest AP (tag clock offset removed).
Model: shared per-AP CNN -> token (+ learned AP embedding) -> 2-layer transformer across the 8 APs ->
position head (x, y, z) and per-AP LOS head. About 0.6 M parameters.
"""
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data import detected  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SCALE = np.array([120.0, 60.0, 10.0], np.float32)


def build_inputs(d):
    bd = d["bd"].astype(np.float32)
    x = 20 * np.log10(bd + 1e-12)
    x = x - x.reshape(len(x), -1).max(1)[:, None, None, None]
    x = np.clip(x, -50, 0) / 50 + 1.0                                   # (n, A, 16, 48) in [0, 1]
    det = detected(d).astype(np.float32)
    rsrp = (np.maximum(d["rsrp"], -115) + 100) / 30
    aoa = d["aoa_u"] * det[..., None]
    t = np.where(det > 0, d["toa_est_ns"], np.inf)
    t0 = np.min(t, 1, keepdims=True)
    t0 = np.where(np.isfinite(t0), t0, 0)
    rel = np.where(det > 0, (d["toa_est_ns"] - t0) / 100.0, 0.0)
    scal = np.concatenate([rsrp[..., None], det[..., None], aoa, rel[..., None]], -1).astype(np.float32)
    return x.astype(np.float32), scal                                    # (n, A, 16, 48), (n, A, 5)


class Net(nn.Module):
    def __init__(self, n_ap=8, d=128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1), nn.GELU(), nn.MaxPool2d((2, 2)),
            nn.Flatten(), nn.Linear(48 * 2 * 6, d), nn.GELU())
        self.ap = nn.Embedding(n_ap, 16)
        self.tok = nn.Sequential(nn.Linear(d + 5 + 16, d), nn.GELU())
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.pos = nn.Sequential(nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, 3))
        self.los = nn.Linear(d, 1)
        self.n_ap = n_ap

    def embed(self, img, scal):
        n, A = img.shape[:2]
        f = self.cnn(img.reshape(n * A, 1, *img.shape[2:])).reshape(n, A, -1)
        ids = torch.arange(A, device=img.device).expand(n, A)
        h = self.enc(self.tok(torch.cat([f, scal, self.ap(ids)], -1)))
        return h

    def forward(self, img, scal):
        h = self.embed(img, scal)
        z = torch.cat([h.mean(1), h.max(1).values], -1)
        return self.pos(z), self.los(h).squeeze(-1), z


def fit(model, img, scal, xyz, los, epochs=80, lr=1e-3, batch=128, seed=0, verbose=False):
    torch.manual_seed(seed)
    model = model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(img) / batch))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    I, S = torch.tensor(img), torch.tensor(scal)
    Y = torch.tensor(xyz / SCALE, dtype=torch.float32)
    L = torch.tensor(los.astype(np.float32))
    w = torch.tensor(SCALE / SCALE.max(), device=DEV)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(I), generator=g)
        tot = 0.0
        for k in range(0, len(I), batch):
            b = perm[k:k + batch]
            im, sc, y, l = I[b].to(DEV), S[b].to(DEV), Y[b].to(DEV), L[b].to(DEV)
            im = im + 0.02 * torch.randn_like(im)                          # light augmentation
            pred, lg, _ = model(im, sc)
            loss = nn.functional.smooth_l1_loss(pred * w, y * w, beta=0.01) + \
                0.2 * nn.functional.binary_cross_entropy_with_logits(lg, l)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            tot += loss.item() * len(b)
        if verbose and (ep % 20 == 0 or ep == epochs - 1):
            print(f"    epoch {ep:3d} loss {tot / len(I):.4f}", flush=True)
    return model


@torch.no_grad()
def predict(model, img, scal, batch=512):
    model.eval()
    P, Lg, Z = [], [], []
    for k in range(0, len(img), batch):
        pr, lg, z = model(torch.tensor(img[k:k + batch]).to(DEV), torch.tensor(scal[k:k + batch]).to(DEV))
        P.append(pr.cpu().numpy() * SCALE); Lg.append(torch.sigmoid(lg).cpu().numpy()); Z.append(z.cpu().numpy())
    return np.concatenate(P), np.concatenate(Lg), np.concatenate(Z)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def clone(model):
    return copy.deepcopy(model)
