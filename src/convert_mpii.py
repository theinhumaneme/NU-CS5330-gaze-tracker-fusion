"""Convert normalized MPIIFaceGaze (.mat, MATLAB 7.3 / HDF5) to JPEGs + gt.csv.

    python -m src.convert_mpii --zip data/raw/MPIIFaceGaze_normalized.zip --out data/mpiifacegaze_jpg

Input layout (from the dataset readme): one pXX.mat per participant with
  Data.data   [448, 448, 3, 3000]  normalized face images (H, W, C, N in MATLAB)
  Data.label  [16, 3000]           gaze (2), head pose (2), 6 landmarks (x, y)

Output:
  <out>/pXX/NNNN.jpg     orientation-fixed face crops, NNNN = index in the .mat
  <out>/gt.csv           one row per image: participant, day, image_id, path,
                         gaze_pitch, gaze_yaw, head_pitch, head_yaw (degrees,
                         convention in src/utils.py), lm{1..6}_x/_y (pixels in
                         the saved JPEG)

The .mat files do not record which day an image comes from, so ``day`` is
always "na"; it is kept only so the shared key columns stay the same.

Orientation and colour (checked on p11, see ``to_bgr_image``): h5py returns
each sample as (3, 448, 448). Read in MATLAB's (H, W, C) order the face lies
on its side; the upright, unmirrored face is ``arr.transpose(1, 2, 0)``
(= MATLAB view rotated 90 degrees clockwise, then mirrored). Evidence:
  * MediaPipe eye/mouth corners land ~6 px from the dataset's own landmarks
    (vs ~140 px for the sideways image), which fixes the rotation;
  * the horizontal iris position correlates with gaze_yaw at r = -0.87, the
    sign the convention in src/utils.py predicts (yaw > 0 = toward image
    left); the mirrored image gives +0.87. Iris height vs gaze_pitch is
    -0.69 (pitch > 0 = up). This fixes the mirror.
Pixels are 0..255 and the channels are stored as B, G, R.

Head-pose label (columns 3-4): written to gt.csv as head_pitch/head_yaw, but
on p11 it barely agrees with the head pose visible in the images (r <= 0.2
with two MediaPipe estimates; head_yaw spans +-23 deg and trends with image
order). Treat it with suspicion until it is understood.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd

LABEL_COLS = ["gaze_pitch", "gaze_yaw", "head_pitch", "head_yaw"]
LM_COLS = [f"lm{k}_{a}" for k in range(1, 7) for a in ("x", "y")]


def to_bgr_image(arr_cwh: np.ndarray) -> np.ndarray:
    """One sample as h5py returns it, shape (3, 448, 448) -> upright uint8 BGR (H, W, 3)."""
    img = np.transpose(arr_cwh, (1, 2, 0))
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


def labels_to_columns(label: np.ndarray) -> dict:
    """One label row (16,) -> dict of degrees / pixels.

    label[0:2] gaze and label[2:4] head pose are (pitch, yaw) in radians.
    """
    g = np.degrees(label[0:2])
    h = np.degrees(label[2:4])
    out = {"gaze_pitch": g[0], "gaze_yaw": g[1], "head_pitch": h[0], "head_yaw": h[1]}
    out.update(dict(zip(LM_COLS, label[4:16].tolist())))
    return out


def convert_mat(mat_path: Path, participant: str, out_dir: Path, quality: int, limit: int | None) -> list[dict]:
    rows = []
    (out_dir / participant).mkdir(parents=True, exist_ok=True)
    with h5py.File(mat_path, "r") as f:
        data, label = f["Data/data"], f["Data/label"]
        n = data.shape[0] if limit is None else min(limit, data.shape[0])
        step = 100
        for s in range(0, n, step):
            block = data[s:min(s + step, n)]
            lab = label[s:min(s + step, n)]
            for k in range(block.shape[0]):
                i = s + k
                img_id = f"{i:04d}"
                rel = f"{participant}/{img_id}.jpg"
                cv2.imwrite(str(out_dir / rel), to_bgr_image(block[k]), [cv2.IMWRITE_JPEG_QUALITY, quality])
                rows.append({"participant": participant, "day": "na", "image_id": img_id, "path": rel,
                             **labels_to_columns(np.asarray(lab[k], dtype=np.float64))})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip", type=Path, help="MPIIFaceGaze_normalized.zip (members are extracted one at a time)")
    src.add_argument("--mat-dir", type=Path, help="folder that already holds the pXX.mat files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--participants", nargs="*", help="e.g. p00 p01 (default: all)")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality")
    ap.add_argument("--limit", type=int, default=None, help="only the first N images per participant (testing)")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.zip:
        z = zipfile.ZipFile(args.zip)
        members = {Path(n).stem: n for n in z.namelist() if n.endswith(".mat")}
    else:
        members = {p.stem: p for p in sorted(args.mat_dir.glob("p*.mat"))}
    wanted = sorted(args.participants or members)
    missing = [p for p in wanted if p not in members]
    if missing:
        raise SystemExit(f"not found: {missing}")

    all_rows = []
    tmp = args.out / "_tmp"
    for p in wanted:
        if args.zip:
            tmp.mkdir(exist_ok=True)
            mat_path = tmp / f"{p}.mat"
            print(f"{p}: extracting", file=sys.stderr)
            with z.open(members[p]) as src_f, open(mat_path, "wb") as dst:
                shutil.copyfileobj(src_f, dst, length=1 << 24)
        else:
            mat_path = members[p]
        print(f"{p}: converting", file=sys.stderr)
        rows = convert_mat(mat_path, p, args.out, args.quality, args.limit)
        all_rows.extend(rows)
        if args.zip:
            mat_path.unlink()
        print(f"{p}: {len(rows)} images", file=sys.stderr)
    if tmp.exists():
        shutil.rmtree(tmp)

    gt = pd.DataFrame(all_rows, columns=["participant", "day", "image_id", "path"] + LABEL_COLS + LM_COLS)
    gt_path = args.out / "gt.csv"
    if gt_path.exists() and args.participants:
        # converting a subset: keep the other participants' rows
        old = pd.read_csv(gt_path, dtype={"participant": str, "day": str, "image_id": str})
        gt = pd.concat([old[~old["participant"].isin(wanted)], gt]).sort_values(["participant", "image_id"])
    gt.to_csv(gt_path, index=False, float_format="%.5f")
    print(f"wrote {len(gt)} rows to {gt_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
