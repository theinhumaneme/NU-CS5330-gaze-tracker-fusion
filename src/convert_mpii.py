# Convert normalized MPIIFaceGaze (.mat, MATLAB 7.3 / HDF5) to JPEGs + gt.csv.
#
# python -m src.convert_mpii --zip data/raw/MPIIFaceGaze_normalized.zip --out data/mpiifacegaze_jpg
#
# Input: one pXX.mat per participant with Data.data [448, 448, 3, 3000] (normalized face
# images, H, W, C, N in MATLAB) and Data.label [16, 3000] (gaze (2), head pose (2),
# 6 landmarks (x, y)).
#
# Output: <out>/pXX/NNNN.jpg (orientation-fixed face crops, NNNN = index in the .mat) and
# <out>/gt.csv with one row per image: participant, day, image_id, path, gaze_pitch,
# gaze_yaw, head_pitch, head_yaw (degrees, convention in src/utils.py) and lm{1..6}_x/_y
# (pixels in the saved JPEG). The .mat files do not say which day an image comes from, so
# day is always "na" (kept so the key columns stay the same).
#
# Orientation and colour (checked on p11, see to_bgr_image): h5py returns each sample as
# (3, 448, 448). Read in MATLAB's (H, W, C) order the face lies on its side. The upright,
# unmirrored face is arr.transpose(1, 2, 0) (= the MATLAB view rotated 90 degrees
# clockwise, then mirrored). Evidence:
# - MediaPipe eye/mouth corners land ~6 px from the dataset's own landmarks (vs ~140 px
#   for the sideways image), which fixes the rotation.
# - the horizontal iris position correlates with gaze_yaw at r = -0.87, the sign the
#   convention in src/utils.py predicts (yaw > 0 = toward image left). The mirrored image
#   gives +0.87. Iris height vs gaze_pitch is -0.69 (pitch > 0 = up). This fixes the mirror.
# Pixels are 0..255 and the channels are stored as B, G, R.
#
# Head pose label (columns 3-4): still written to gt.csv as head_pitch/head_yaw, but it
# does not match the images (r = 0.3-0.4 against MediaPipe's head pose, and on p11 it says
# +-24 deg of yaw on clearly frontal faces). It is not used for the hard subsets, those use
# MediaPipe's head pose.

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd

LABEL_COLS = ["gaze_pitch", "gaze_yaw", "head_pitch", "head_yaw"]
LM_COLS = [f"lm{k}_{a}" for k in range(1, 7) for a in ("x", "y")]


# one sample as h5py returns it, shape (3, 448, 448) -> upright uint8 BGR image (H, W, 3)
def to_bgr_image(sample):
    img = np.transpose(sample, (1, 2, 0))
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


# one label row (16,) -> dict of degrees / pixels
# label[0:2] is the gaze and label[2:4] the head pose, both (pitch, yaw) in radians
def labels_to_columns(label):
    gaze = np.degrees(label[0:2])
    head = np.degrees(label[2:4])
    columns = {"gaze_pitch": gaze[0], "gaze_yaw": gaze[1], "head_pitch": head[0], "head_yaw": head[1]}
    columns.update(dict(zip(LM_COLS, label[4:16].tolist())))
    return columns


def convert_mat(mat_path, participant, out_dir, quality, limit):
    rows = []
    (out_dir / participant).mkdir(parents=True, exist_ok=True)
    with h5py.File(mat_path, "r") as f:
        data, label = f["Data/data"], f["Data/label"]
        n_images = data.shape[0] if limit is None else min(limit, data.shape[0])
        block_size = 100
        for start in range(0, n_images, block_size):
            images = data[start:min(start + block_size, n_images)]
            labels = label[start:min(start + block_size, n_images)]
            for j in range(images.shape[0]):
                i = start + j
                image_id = f"{i:04d}"
                rel_path = f"{participant}/{image_id}.jpg"
                cv2.imwrite(str(out_dir / rel_path), to_bgr_image(images[j]), [cv2.IMWRITE_JPEG_QUALITY, quality])
                rows.append({"participant": participant, "day": "na", "image_id": image_id, "path": rel_path,
                             **labels_to_columns(np.asarray(labels[j], dtype=np.float64))})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert the normalized MPIIFaceGaze .mat files to JPEGs and gt.csv.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--zip", type=Path, help="MPIIFaceGaze_normalized.zip (members are extracted one at a time)")
    source.add_argument("--mat-dir", type=Path, help="folder that already holds the pXX.mat files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--participants", nargs="*", help="e.g. p00 p01 (default: all)")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality")
    parser.add_argument("--limit", type=int, default=None, help="only the first N images per participant (testing)")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.zip:
        zip_file = zipfile.ZipFile(args.zip)
        members = {Path(name).stem: name for name in zip_file.namelist() if name.endswith(".mat")}
    else:
        members = {p.stem: p for p in sorted(args.mat_dir.glob("p*.mat"))}
    wanted = sorted(args.participants or members)
    missing = [p for p in wanted if p not in members]
    if missing:
        raise SystemExit(f"not found: {missing}")

    all_rows = []
    # scratch folder for the extracted .mat files, removed at the end
    tmp_dir = Path(tempfile.mkdtemp(prefix="_tmp_", dir=args.out)) if args.zip else None
    try:
        for participant in wanted:
            if args.zip:
                mat_path = tmp_dir / f"{participant}.mat"
                print(f"{participant}: extracting", file=sys.stderr)
                with zip_file.open(members[participant]) as member_file, open(mat_path, "wb") as mat_file:
                    shutil.copyfileobj(member_file, mat_file, length=1 << 24)
            else:
                mat_path = members[participant]
            print(f"{participant}: converting", file=sys.stderr)
            rows = convert_mat(mat_path, participant, args.out, args.quality, args.limit)
            all_rows.extend(rows)
            if args.zip:
                mat_path.unlink()
            print(f"{participant}: {len(rows)} images", file=sys.stderr)
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    gt = pd.DataFrame(all_rows, columns=["participant", "day", "image_id", "path"] + LABEL_COLS + LM_COLS)
    gt_path = args.out / "gt.csv"
    if gt_path.exists() and args.participants:
        # converting a subset, keep the other participants' rows
        old = pd.read_csv(gt_path, dtype={"participant": str, "day": str, "image_id": str})
        gt = pd.concat([old[~old["participant"].isin(wanted)], gt]).sort_values(["participant", "image_id"])
    gt.to_csv(gt_path, index=False, float_format="%.5f")
    print(f"wrote {len(gt)} rows to {gt_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
