"""DNN baseline: L2CS-Net (ResNet-50, Gaze360 weights) run directly on the face crops.

Verified against upstream https://github.com/Ahmednull/L2CS-Net (main) on 2026-12-12
(edavalosanaya fork has identical l2cs/utils.py transform):
  * l2cs/model.py: class L2CS(block, layers, num_bins); ResNet-50 is
    L2CS(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], 90)  (l2cs/utils.py getArch).
    Heads: fc_yaw_gaze, fc_pitch_gaze = Linear(2048, 90), plus a vestigial
    fc_finetune = Linear(2048 + 3, 3) that is NOT used in forward but IS in the .pkl
    state_dict, so a strict load needs it (vendored below).
  * forward() returns (pre_yaw_gaze, pre_pitch_gaze), i.e. fc_yaw_gaze first.
    BUT l2cs/pipeline.py predict_gaze and test.py unpack it as
    `gaze_pitch, gaze_yaw = self.model(img)`, so upstream's "pitch" is the FIRST
    output (fc_yaw_gaze head). We therefore call the outputs raw a (first output)
    and raw b (second output) and decide the mapping empirically (8 candidates).
  * Transform (l2cs/utils.py `transformations`, test.py): RGB image, Resize(448),
    ToTensor, Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]).
    Our crops are already 448x448 so Resize is a no-op. pipeline.py does
    cv2.cvtColor(BGR2RGB) before it; datasets.py uses PIL Image.open (RGB).
  * Decoding (pipeline.py predict_gaze, test.py Gaze360 branch): softmax(dim=1) over
    90 bins, sum(p * idx[0..89]) * 4 - 180 degrees (MPIIGaze fold models use 28 bins,
    *3 - 42, not relevant here).
  * Weights: model.load_state_dict(torch.load(path, map_location=device)); no
    "module." stripping upstream (we strip it defensively if present).
  * Pip fork `from l2cs import L2CS` exists; we vendor the model to avoid the
    dependency (l2cs/__init__ also pulls in RetinaFace etc.).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

from src.utils import KEY_COLS, angular_error_deg, draw_gaze_arrow, read_keyed_csv

NUM_BINS = 90
BIN_WIDTH = 4
BIN_OFFSET = -180
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ------------------------------------------------------------------ model

def build_model():
    """Minimal copy of upstream l2cs/model.py L2CS with the ResNet-50 config."""
    import torch.nn as nn
    import torchvision

    class L2CS(nn.Module):
        def __init__(self, block, layers, num_bins):
            self.inplanes = 64
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            self.layer1 = self._make_layer(block, 64, layers[0])
            self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
            self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
            self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc_yaw_gaze = nn.Linear(512 * block.expansion, num_bins)
            self.fc_pitch_gaze = nn.Linear(512 * block.expansion, num_bins)
            self.fc_finetune = nn.Linear(512 * block.expansion + 3, 3)  # vestigial, unused

        def _make_layer(self, block, planes, blocks, stride=1):
            downsample = None
            if stride != 1 or self.inplanes != planes * block.expansion:
                downsample = nn.Sequential(
                    nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1,
                              stride=stride, bias=False),
                    nn.BatchNorm2d(planes * block.expansion),
                )
            layers = [block(self.inplanes, planes, stride, downsample)]
            self.inplanes = planes * block.expansion
            for _ in range(1, blocks):
                layers.append(block(self.inplanes, planes))
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
            x = self.avgpool(x).view(x.size(0), -1)
            return self.fc_yaw_gaze(x), self.fc_pitch_gaze(x)   # (yaw head, pitch head)

    return L2CS(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], NUM_BINS)


def load_weights(model, path, device):
    import torch

    try:
        sd = torch.load(str(path), map_location=device, weights_only=True)
    except Exception as e:  # older pickles may hold non-tensor objects
        print(f"[load_weights] weights_only load failed ({e}); retrying with weights_only=False")
        sd = torch.load(str(path), map_location=device, weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Only the vestigial, unused fc_finetune layer may differ; anything else is a real mismatch.
    bad = [k for k in list(missing) + list(unexpected) if not k.startswith("fc_finetune")]
    if bad:
        raise RuntimeError(f"state_dict mismatch: missing={missing} unexpected={unexpected}")
    if missing or unexpected:
        print(f"[load_weights] ignoring fc_finetune keys: missing={missing} unexpected={unexpected}")
    return model


# ------------------------------------------------------------------- data

class FaceDS:
    """Map-style dataset (module-level so it pickles under macOS/Windows spawn workers)."""

    def __init__(self, root: Path, df):
        from torchvision import transforms

        self.tf = transforms.Compose([
            transforms.Resize(448),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ])
        self.paths = [Path(root) / p / f"{i}.jpg" for p, i in zip(df["participant"], df["image_id"])]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, k):
        from PIL import Image

        with Image.open(self.paths[k]) as im:
            return self.tf(im.convert("RGB"))


def make_dataset(root: Path, df):
    return FaceDS(root, df)


def decode(logits):
    """float32 softmax -> expected angle (deg) and entropy (nats)."""
    import torch

    p = torch.softmax(logits.float(), dim=1)
    idx = torch.arange(NUM_BINS, dtype=torch.float32, device=p.device)
    deg = (p * idx).sum(1) * BIN_WIDTH + BIN_OFFSET
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum(1)
    return deg, ent


def run_inference(root, df, weights, batch, workers):
    import torch
    from tqdm import tqdm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_weights(build_model(), weights, device).to(device).eval()
    dl = torch.utils.data.DataLoader(make_dataset(root, df), batch_size=batch, shuffle=False,
                                     num_workers=workers, pin_memory=device.type == "cuda")
    outs = []
    with torch.no_grad():
        for x in tqdm(dl, desc="L2CS"):
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                la, lb = model(x)
            da, ea = decode(la)
            db, eb = decode(lb)
            outs.append(torch.stack([da, db, ea, eb], 1).cpu().numpy())
    return np.concatenate(outs).astype(np.float64)   # (N, 4): a, b, ent_a, ent_b


# ---------------------------------------------------------------- mapping

def candidates():
    for swap, sp, sy in itertools.product([False, True], [1, -1], [1, -1]):
        yield swap, sp, sy


def cand_name(swap, sp, sy):
    first, second = ("b", "a") if swap else ("a", "b")
    return f"pitch={'+' if sp > 0 else '-'}{first}, yaw={'+' if sy > 0 else '-'}{second}"


def apply_mapping(ab, swap, sp, sy):
    pitch_src, yaw_src = (ab[:, 1], ab[:, 0]) if swap else (ab[:, 0], ab[:, 1])
    return np.stack([sp * pitch_src, sy * yaw_src], axis=1)


def choose_mapping(ab, gt, sample_idx):
    rows = []
    for swap, sp, sy in candidates():
        pred = apply_mapping(ab[sample_idx], swap, sp, sy)
        err = float(angular_error_deg(pred, gt[sample_idx]).mean())
        rows.append({"swap": swap, "sign_pitch": sp, "sign_yaw": sy,
                     "name": cand_name(swap, sp, sy), "mean_err_deg": err})
    rows.sort(key=lambda r: r["mean_err_deg"])
    print(f"\nConvention candidates on {len(sample_idx)} sampled images (sorted):")
    for r in rows:
        print(f"  {r['mean_err_deg']:8.3f} deg  {r['name']}")
    best, second = rows[0], rows[1]
    margin = second["mean_err_deg"] - best["mean_err_deg"]
    if best["mean_err_deg"] > 20:
        print(f"\n!!! WARNING: best mapping error {best['mean_err_deg']:.2f} deg > 20 deg. "
              "Weights/transform/convention probably wrong. !!!")
    if margin < 2:
        print(f"\n!!! WARNING: margin to 2nd best is only {margin:.2f} deg (< 2). "
              "Mapping choice is ambiguous. !!!")
    return best, rows, margin


def stratified_sample(df, n, seed=0):
    rng = np.random.default_rng(seed)
    parts = sorted(df["participant"].unique())
    per = max(1, int(math.ceil(n / len(parts))))
    idx = []
    for p in parts:
        where = np.flatnonzero(df["participant"].to_numpy() == p)
        idx.extend(rng.choice(where, size=min(per, len(where)), replace=False).tolist())
    return np.array(sorted(idx))


# ------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/baseline_l2cs.csv"))
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--map-sample", type=int, default=1000)
    ap.add_argument("--viz", type=int, default=0, help="write N arrow images to <dir of --out>/checks/l2cs_arrows/")
    ap.add_argument("--allow-partial", action="store_true",
                    help="TEST ONLY: skip the 45000-row / 15-participant assertions (smoke tests)")
    args = ap.parse_args()

    import pandas as pd

    gt_df = read_keyed_csv(args.root / "gt.csv")
    if not args.allow_partial:
        assert len(gt_df) == 45000, f"expected 45000 rows, got {len(gt_df)}"
        assert gt_df["participant"].nunique() == 15, "expected 15 participants"
    gt = gt_df[["gaze_pitch", "gaze_yaw"]].to_numpy(dtype=np.float64)

    res = run_inference(args.root, gt_df, args.weights, args.batch, args.workers)
    ab = res[:, :2]

    sample = stratified_sample(gt_df, args.map_sample)
    best, rows, margin = choose_mapping(ab, gt, sample)
    swap, sp, sy = best["swap"], best["sign_pitch"], best["sign_yaw"]
    pred = apply_mapping(ab, swap, sp, sy)
    err = angular_error_deg(pred, gt)
    print(f"\nChosen: {best['name']}  (margin to 2nd best {margin:.2f} deg)")
    print(f"Mean angular error with chosen mapping on ALL {len(err)} images: {err.mean():.3f} deg")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mapping_path = args.out.parent / "baseline_l2cs_mapping.json"
    mapping_path.write_text(json.dumps({
        "chosen": best, "margin_to_second_deg": margin, "map_sample": int(len(sample)),
        "all_candidates": rows, "mean_err_all_images_deg": float(err.mean()),
        "note": "raw a = first model output (upstream calls it pitch, but it is the fc_yaw_gaze head); "
                "raw b = second output. Discrete convention fix, not a fit.",
    }, indent=2))

    out = gt_df[KEY_COLS].copy()
    out["l2cs_pitch"], out["l2cs_yaw"] = pred[:, 0], pred[:, 1]
    out["l2cs_raw_a"], out["l2cs_raw_b"] = res[:, 0], res[:, 1]
    out["l2cs_ent_a"], out["l2cs_ent_b"] = res[:, 2], res[:, 3]
    out.to_csv(args.out, index=False, float_format="%.5f")
    print(f"Wrote {args.out} ({len(out)} rows), {mapping_path}")

    tmp = gt_df[["participant"]].copy()
    tmp["err"] = err
    g = tmp.groupby("participant")["err"]
    per = pd.DataFrame({"participant": g.size().index, "n": g.size().values,
                        "mean_err": g.mean().values, "median_err": g.median().values})
    per.to_csv(args.out.parent / "baseline_l2cs_per_participant.csv", index=False, float_format="%.5f")
    print("\nPer-participant angular error (deg):")
    print(per.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nOVERALL mean {err.mean():.3f} deg, median {np.median(err):.3f} deg")

    if args.viz > 0:
        import cv2

        vdir = args.out.parent / "checks" / "l2cs_arrows"
        vdir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(1)
        for k in rng.choice(len(gt_df), size=min(args.viz, len(gt_df)), replace=False):
            p, i = gt_df["participant"].iloc[k], gt_df["image_id"].iloc[k]
            img = cv2.imread(str(args.root / p / f"{i}.jpg"))
            img = draw_gaze_arrow(img, gt[k, 0], gt[k, 1], color=(0, 255, 0))
            img = draw_gaze_arrow(img, pred[k, 0], pred[k, 1], color=(0, 0, 255))
            cv2.imwrite(str(vdir / f"{p}_{i}.jpg"), img)
        print(f"Wrote {args.viz} arrow images to {vdir}")


if __name__ == "__main__":
    main()
