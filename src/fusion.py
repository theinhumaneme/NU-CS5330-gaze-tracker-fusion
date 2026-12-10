"""Fusion models and leave-one-participant-out (LOPO) evaluation.

Models: B0 (DNN as-is), B1 (affine/ridge calibration of DNN angles),
M1_ridge / M1 (DNN + ridge / MLP residual from cues), M2 (DNN + gate * residual).

Leakage rules: for test person t, the inner-validation person is the next
participant cyclically; the remaining 13 train. Standardisation statistics are
fit on the 13 training persons only. Early stopping / ridge alpha use only the
inner-validation person. The test person is touched only for final prediction.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.utils import KEY_COLS, angular_error_deg

DNN = ["l2cs_pitch", "l2cs_yaw"]
TARGET = ["gaze_pitch", "gaze_yaw"]
CUE_GROUPS = {
    "head": ["head_pitch_mat", "head_yaw_mat"],
    "iris": ["iris_h_r", "iris_v_r", "iris_h_l", "iris_v_l"],
    "eye": ["ear_r", "ear_l"],
}
GATE_SIGNALS = ["head_rot_mat", "ear_min", "l2cs_ent_a", "l2cs_ent_b"]

CFG = dict(hidden=32, lr=1e-3, wd=1e-4, batch=512, max_epochs=100, patience=10, seed=0)


class Standardiser:
    def __init__(self, x):
        self.mu = x.mean(0)
        self.sd = x.std(0) + 1e-8

    def __call__(self, x):
        return ((x - self.mu) / self.sd).astype(np.float32)


class ResidualNet(nn.Module):
    """final = dnn + w * delta(x); w == 1 if no gate (M1)."""

    def __init__(self, n_in, n_gate=0, hidden=32):
        super().__init__()
        self.delta = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        self.gate = nn.Sequential(nn.Linear(n_gate, 1), nn.Sigmoid()) if n_gate else None

    def forward(self, x, dnn, g=None):
        d = self.delta(x)
        if self.gate is None:
            return dnn + d, None
        w = self.gate(g)
        return dnn + w * d, w


def _ang_t(pred, gt):
    """Differentiable-free 3D angular error (deg) for torch tensors; for val only."""
    return angular_error_deg(pred.detach().numpy(), gt.numpy())


def _fit_torch(Xtr, Dtr, Gtr, Ytr, Xva, Dva, Gva, Yva, use_gate, cfg, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = ResidualNet(Xtr.shape[1], Gtr.shape[1] if use_gate else 0, cfg["hidden"])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    Xtr, Dtr, Gtr, Ytr, Xva, Dva, Gva, Yva = map(t, (Xtr, Dtr, Gtr, Ytr, Xva, Dva, Gva, Yva))
    n = len(Xtr)
    best, best_state, bad = np.inf, None, 0
    gen = torch.Generator().manual_seed(seed)
    for ep in range(cfg["max_epochs"]):
        net.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            pred, _ = net(Xtr[idx], Dtr[idx], Gtr[idx] if use_gate else None)
            loss = (pred - Ytr[idx]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv, _ = net(Xva, Dva, Gva if use_gate else None)
        e = float(_ang_t(pv, Yva).mean())  # inner-val person only
        if e < best - 1e-5:
            best, best_state, bad = e, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net


def _ridge_fit(Xtr, Ytr, Xva, Dva, Yva, dnn_va_is_target, alphas=(0.01, 0.1, 1, 10, 100, 1000, 1e4)):
    """Closed-form ridge; alpha picked on the inner-val person. Returns (W, b)."""
    from sklearn.linear_model import Ridge

    best, bm = np.inf, None
    for al in alphas:
        m = Ridge(alpha=al).fit(Xtr, Ytr)
        p = m.predict(Xva)
        if not dnn_va_is_target:
            p = Dva + p
        e = angular_error_deg(p, Yva).mean()
        if e < best:
            best, bm = e, m
    return bm


def _cols(drop_groups=(), drop_gates=(), available=()):
    cues = [c for g, cs in CUE_GROUPS.items() if g not in drop_groups for c in cs]
    gates = [g for g in GATE_SIGNALS if g not in drop_gates and g in available]
    return cues, gates


def run_lopo(df, kind, drop_groups=(), drop_gates=(), cfg=None, verbose=False):
    """Run LOPO for one model. kind in B0,B1,M1_ridge,M1,M2. Returns long predictions df."""
    cfg = {**CFG, **(cfg or {})}
    parts = sorted(df["participant"].unique())
    cues, gates = _cols(drop_groups, drop_gates, df.columns)
    out = []
    for i, t in enumerate(parts):
        v = parts[(i + 1) % len(parts)]
        te = (df["participant"] == t).to_numpy()
        va = (df["participant"] == v).to_numpy()
        tr = ~(te | va)
        D = df[DNN].to_numpy(np.float64)
        Y = df[TARGET].to_numpy(np.float64)
        w = None
        if kind == "B0":
            P = D[te]
        elif kind == "B1":
            sc = Standardiser(D[tr])
            m = _ridge_fit(sc(D[tr]), Y[tr], sc(D[va]), D[va], Y[va], True)
            P = m.predict(sc(D[te]))
        else:
            Xall = df[DNN + cues].to_numpy(np.float64)
            sc = Standardiser(Xall[tr])  # train-fold stats only
            Xtr, Xva, Xte = sc(Xall[tr]), sc(Xall[va]), sc(Xall[te])
            if kind == "M1_ridge":
                m = _ridge_fit(Xtr, (Y - D)[tr], Xva, D[va], Y[va], False)
                P = D[te] + m.predict(Xte)
            else:
                use_gate = kind == "M2"
                if use_gate:
                    Gall = df[gates].to_numpy(np.float64)
                    gs = Standardiser(Gall[tr])
                    Gtr, Gva, Gte = gs(Gall[tr]), gs(Gall[va]), gs(Gall[te])
                else:
                    Gtr = np.zeros((len(Xtr), 0), np.float32)
                    Gva = np.zeros((len(Xva), 0), np.float32)
                    Gte = np.zeros((len(Xte), 0), np.float32)
                net = _fit_torch(Xtr, D[tr], Gtr, Y[tr], Xva, D[va], Gva, Y[va],
                                 use_gate, cfg, cfg["seed"] + i)
                with torch.no_grad():
                    pt, wt = net(torch.from_numpy(Xte), torch.from_numpy(D[te].astype(np.float32)),
                                 torch.from_numpy(Gte) if use_gate else None)
                P = pt.numpy().astype(np.float64)
                w = wt.numpy()[:, 0] if wt is not None else None
        r = df.loc[te, KEY_COLS].copy()
        r["pred_pitch"], r["pred_yaw"] = P[:, 0], P[:, 1]
        r["err"] = angular_error_deg(P, Y[te])
        r["gate_w"] = w if w is not None else np.nan
        out.append(r)
        if verbose:
            print(f"  [{kind}] test {t} (val {v}): {r['err'].mean():.2f} deg", flush=True)
    return pd.concat(out, ignore_index=True)
