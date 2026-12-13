# Train the demo fusion models once and save them to models/demo/.
#
# Run from the repo root:
#   python -m src.demo_train [--features outputs/features.parquet] [--val p07]
#                            [--landmarks data/derived/landmarks.npz] [--out models/demo]
#
# Same branches as src.fusion.run_lopo, but with one fixed validation person (used for early
# stopping / ridge alpha and reported as the val error) and the other 14 as the training people.
# Writes meta.json, m1.pt and m2.pt, which src.demo_models.DemoModels.load reads back.

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.demo_models import NAMES, DemoModels
from src.fusion import CFG, DNN, TARGET, Standardiser, _cols, _fit_torch, _ridge_fit
from src.utils import angular_error_deg

FALLBACK_CROP = {"eye_mid": [0.502, 0.337], "iod": 0.634, "size": 448, "source": "fallback"}


# median eye midpoint and eye distance of the training crops, from the saved landmarks
def crop_params(path):
    path = Path(path)
    if not path.exists():
        print(f"landmarks file {path} not found, using the fallback crop constants")
        return dict(FALLBACK_CROP)
    landmarks = np.load(path)["landmarks"].astype(np.float64)
    right_eye, left_eye = landmarks[:, 33, :2], landmarks[:, 263, :2]
    found = np.isfinite(right_eye).all(1) & np.isfinite(left_eye).all(1)
    mid = ((right_eye + left_eye) / 2)[found]
    iod = np.linalg.norm(right_eye[found] - left_eye[found], axis=1)
    return {"eye_mid": [float(np.median(mid[:, 0])), float(np.median(mid[:, 1]))],
            "iod": float(np.median(iod)), "size": 448, "source": str(path)}


def mean_error(preds, Y, rows):
    return float(angular_error_deg(preds[rows], Y[rows]).mean())


def main():
    parser = argparse.ArgumentParser(description="train the demo fusion models and save them")
    parser.add_argument("--features", default="outputs/features.parquet")
    parser.add_argument("--val", default="p07")
    parser.add_argument("--landmarks", default="data/derived/landmarks.npz")
    parser.add_argument("--out", default="models/demo")
    args = parser.parse_args()
    start = time.time()

    if not Path(args.features).exists():
        sys.exit(f"{args.features} is missing. Run: python -m src.features --gt data/mpiifacegaze_jpg/gt.csv")
    df = pd.read_parquet(args.features)
    participants = sorted(df["participant"].unique())
    if args.val not in participants:
        sys.exit(f"--val {args.val} is not in {participants}")
    val = (df["participant"] == args.val).to_numpy()
    train = ~val
    cue_cols, gate_cols = _cols((), (), df.columns)
    D = df[DNN].to_numpy(np.float64)
    Y = df[TARGET].to_numpy(np.float64)
    train_err = {"B0": mean_error(D, Y, train)}
    val_err = {"B0": mean_error(D, Y, val)}

    # B1
    d_scaler = Standardiser(D[train])
    b1 = _ridge_fit(d_scaler(D[train]), Y[train], d_scaler(D[val]), D[val], Y[val], True)
    P = b1.predict(d_scaler(D))
    train_err["B1"], val_err["B1"] = mean_error(P, Y, train), mean_error(P, Y, val)

    # M1_ridge
    X_all = df[DNN + cue_cols].to_numpy(np.float64)
    x_scaler = Standardiser(X_all[train])
    X_train, X_val, X_all_s = x_scaler(X_all[train]), x_scaler(X_all[val]), x_scaler(X_all)
    ridge = _ridge_fit(X_train, (Y - D)[train], X_val, D[val], Y[val], False)
    P = D + ridge.predict(X_all_s)
    train_err["M1_ridge"], val_err["M1_ridge"] = mean_error(P, Y, train), mean_error(P, Y, val)

    # M1 and M2
    D_t = torch.from_numpy(D.astype(np.float32))
    X_t = torch.from_numpy(X_all_s)
    G_all = df[gate_cols].to_numpy(np.float64)
    g_scaler = Standardiser(G_all[train])
    G_s = g_scaler(G_all)
    nets = {}
    for kind in ("M1", "M2"):
        use_gate = kind == "M2"
        if use_gate:
            G_train, G_val = G_s[train], G_s[val]
        else:
            G_train = np.zeros((int(train.sum()), 0), np.float32)
            G_val = np.zeros((int(val.sum()), 0), np.float32)
        net = _fit_torch(X_train, D[train], G_train, Y[train], X_val, D[val], G_val, Y[val], use_gate, CFG,
                         CFG["seed"])
        with torch.no_grad():
            P = net(X_t, D_t, torch.from_numpy(G_s) if use_gate else None)[0].numpy().astype(np.float64)
        train_err[kind], val_err[kind] = mean_error(P, Y, train), mean_error(P, Y, val)
        nets[kind] = net

    meta = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "val_person": args.val,
        "train_participants": [p for p in participants if p != args.val],
        "dnn_cols": DNN, "cue_cols": cue_cols, "gate_cols": gate_cols, "hidden": CFG["hidden"], "cfg": CFG,
        "d_mu": d_scaler.mu.tolist(), "d_sd": d_scaler.sd.tolist(),
        "x_mu": x_scaler.mu.tolist(), "x_sd": x_scaler.sd.tolist(),
        "g_mu": g_scaler.mu.tolist(), "g_sd": g_scaler.sd.tolist(),
        "b1": {"coef": b1.coef_.tolist(), "intercept": np.atleast_1d(b1.intercept_).tolist(),
               "alpha": float(b1.alpha)},
        "m1_ridge": {"coef": ridge.coef_.tolist(), "intercept": np.atleast_1d(ridge.intercept_).tolist(),
                     "alpha": float(ridge.alpha)},
        "crop": crop_params(args.landmarks),
        "val_errors": val_err, "train_errors": train_err,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    torch.save(nets["M1"].state_dict(), out_dir / "m1.pt")
    torch.save(nets["M2"].state_dict(), out_dir / "m2.pt")

    # reload the saved models and check they give the same val errors
    demo_models = DemoModels.load(out_dir)
    val_df = df[val]
    out = demo_models.predict_batch(val_df[DNN].to_numpy(np.float64),
                                    val_df[["l2cs_ent_a", "l2cs_ent_b"]].to_numpy(np.float64), val_df)
    Y_val = Y[val]
    for name in NAMES:
        error = float(angular_error_deg(out[name], Y_val).mean())
        assert abs(error - val_err[name]) < 1e-4, (name, error, val_err[name])

    print(f"\n{'model':10s} {'train':>8s} {'val(' + args.val + ')':>9s}")
    for name in NAMES:
        print(f"{name:10s} {train_err[name]:8.3f} {val_err[name]:9.3f}")
    print(f"crop: {meta['crop']}\nalphas: B1 {meta['b1']['alpha']}, M1_ridge {meta['m1_ridge']['alpha']}")
    print(f"saved to {out_dir} - {time.time() - start:.1f}s, reload check passed")


if __name__ == "__main__":
    main()
