"""Sanity checks for the extracted cues. Run this before using them at scale.

    python -m src.check_cues --images DIR --cues outputs/cues.csv --gt outputs/gt.csv --out-dir outputs/checks

1. Draws a grid of random images with eye landmarks, iris centres and arrows:
   red = GT gaze, yellow = GT head pose, green = MediaPipe head pose (matrix),
   blue = MediaPipe head pose (solvePnP). If the GT gaze arrow does not
   follow where the eyes look, the image orientation or the label sign is off.
2. If --gt has head_pitch/head_yaw, compares both MediaPipe head-pose
   estimates with it (correlation, mean abs difference, best sign). That
   tells us which estimate to use and whether a sign flip is needed.
3. Prints the MediaPipe failure rate per participant and EAR statistics.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.utils import KEY_COLS, draw_gaze_arrow, read_keyed_csv

EYE_IDX = [33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380]
IRIS_IDX = [468, 473]


def head_pose_agreement(df):
    print("\nMediaPipe head pose vs GT head pose (degrees):")
    for est in ["mat", "pnp"]:
        for ang in ["pitch", "yaw"]:
            a, b = df[f"head_{ang}_{est}"], df[f"head_{ang}"]
            m = a.notna() & b.notna()
            if m.sum() < 3:
                continue
            r = float(np.corrcoef(a[m], b[m])[0, 1])
            mae = float((a[m] - b[m]).abs().mean())
            mae_flip = float((-a[m] - b[m]).abs().mean())
            # a linear fit shows scale and offset differences
            slope, icpt = np.polyfit(a[m], b[m], 1)
            print(f"  {est:>3} {ang:<5}  r = {r:+.3f}   MAE = {mae:6.2f}   MAE if sign flipped = {mae_flip:6.2f}"
                  f"   fit gt = {slope:.2f}*mp {icpt:+.2f}")


def draw_grid(df, images: Path, landmarks, out_path: Path, n: int, seed: int):
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(df), size=min(n, len(df)), replace=False)
    tiles = []
    for i in pick:
        r = df.iloc[i]
        img = cv2.imread(str(images / r["path"])) if "path" in df.columns else None
        if img is None:
            continue
        h, w = img.shape[:2]
        lm = landmarks[int(r["_lm_row"])] if landmarks is not None and r["_lm_row"] >= 0 else None
        if lm is not None and np.isfinite(lm).all():
            for j in EYE_IDX:
                cv2.circle(img, (int(lm[j, 0] * w), int(lm[j, 1] * h)), 2, (255, 255, 0), -1)
            for j in IRIS_IDX:
                cv2.circle(img, (int(lm[j, 0] * w), int(lm[j, 1] * h)), 3, (255, 0, 255), -1)
        if "gaze_pitch" in r and np.isfinite(r.get("gaze_pitch", np.nan)):
            img = draw_gaze_arrow(img, r["gaze_pitch"], r["gaze_yaw"], color=(0, 0, 255), thickness=3)
        if "head_pitch" in r and np.isfinite(r.get("head_pitch", np.nan)):
            img = draw_gaze_arrow(img, r["head_pitch"], r["head_yaw"], color=(0, 255, 255))
        if np.isfinite(r.get("head_pitch_mat", np.nan)):
            img = draw_gaze_arrow(img, r["head_pitch_mat"], r["head_yaw_mat"], color=(0, 200, 0))
        if np.isfinite(r.get("head_pitch_pnp", np.nan)):
            img = draw_gaze_arrow(img, r["head_pitch_pnp"], r["head_yaw_pnp"], color=(255, 0, 0))
        label = f"{r['participant']}/{r['day']}/{r['image_id']} ear={r.get('ear', np.nan):.2f}"
        cv2.putText(img, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(img, (300, 300)))
    if not tiles:
        print("no images drawn (need a 'path' column, from --gt or the image folder)")
        return
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]
    cv2.imwrite(str(out_path), np.vstack(rows))
    print(f"wrote {out_path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--cues", required=True)
    ap.add_argument("--gt", help="GT CSV (keys, gaze_pitch, gaze_yaw, head_pitch, head_yaw, optional path)")
    ap.add_argument("--landmarks", help="the .npz written by extract_cues --landmarks")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/checks"))
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = read_keyed_csv(args.cues)
    if args.gt:
        df = df.merge(read_keyed_csv(args.gt), on=KEY_COLS, how="left")
    if "path" not in df.columns:
        # default layout written by the conversion: <participant>/<day>/<image_id>.jpg
        df["path"] = df["participant"] + "/" + df["day"] + "/" + df["image_id"] + ".jpg"

    lms = None
    df["_lm_row"] = -1
    if args.landmarks:
        z = np.load(args.landmarks, allow_pickle=False)
        lms = z["landmarks"].astype(np.float32)
        key = {tuple(k): i for i, k in enumerate(zip(*(z[c] for c in KEY_COLS)))}
        df["_lm_row"] = [key.get(tuple(k), -1) for k in df[KEY_COLS].itertuples(index=False)]

    fail = 1 - df.groupby("participant")["mp_ok"].mean()
    print("MediaPipe failure rate per participant:")
    print(fail.map(lambda v: f"{100 * v:.2f}%").to_string())
    print(f"overall: {100 * (1 - df['mp_ok'].mean()):.2f}% of {len(df)} images;"
          f" {int(df['mp_padded'].sum())} found only after padding")
    print(f"\nEAR: mean {df['ear'].mean():.3f}, 5/10/50% quantiles "
          f"{df['ear'].quantile(0.05):.3f} / {df['ear'].quantile(0.10):.3f} / {df['ear'].median():.3f}")
    print(f"head roll: mean |roll| {df['head_roll'].abs().mean():.2f} deg (should be near 0 after normalisation)")

    if {"head_pitch", "head_yaw"} <= set(df.columns):
        head_pose_agreement(df)

    draw_grid(df, args.images, lms, args.out_dir / "cue_check_grid.jpg", args.n, args.seed)


if __name__ == "__main__":
    main()
