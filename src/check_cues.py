# Sanity checks for the extracted cues, run this before using them at scale.
#
# python -m src.check_cues --images DIR --cues outputs/cues.csv --gt data/mpiifacegaze_jpg/gt.csv --out-dir outputs/checks
#
# 1. Draws a grid of random images with eye landmarks, iris centres and arrows:
#    red = GT gaze, yellow = GT head pose, green = MediaPipe head pose (matrix),
#    blue = MediaPipe head pose (solvePnP). If the GT gaze arrow does not follow where
#    the eyes look, the image orientation or the label sign is off.
# 2. If --gt has head_pitch/head_yaw, compares both MediaPipe head pose estimates with it
#    (correlation, mean abs difference, best sign). That tells us which estimate to use
#    and whether a sign flip is needed.
# 3. Orientation check per participant (needs gaze_pitch/gaze_yaw in --gt): the iris
#    position in the eye must correlate negatively with the gaze angles (r1 = iris_h vs
#    yaw < -0.5, r2 = iris_v vs pitch < -0.3). A positive r1 means the image is mirrored
#    or the yaw sign is flipped.
# 4. Prints the MediaPipe failure rate per participant and the EAR statistics.

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.utils import KEY_COLS, draw_gaze_arrow, read_keyed_csv

EYE_IDX = [33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380]
IRIS_IDX = [468, 473]


def head_pose_agreement(df):
    print("\nMediaPipe head pose vs GT head pose (degrees):")
    for method in ["mat", "pnp"]:
        for angle in ["pitch", "yaw"]:
            mp_angle, gt_angle = df[f"head_{angle}_{method}"], df[f"head_{angle}"]
            valid = mp_angle.notna() & gt_angle.notna()
            if valid.sum() < 3:
                continue
            r = float(np.corrcoef(mp_angle[valid], gt_angle[valid])[0, 1])
            mae = float((mp_angle[valid] - gt_angle[valid]).abs().mean())
            mae_flip = float((-mp_angle[valid] - gt_angle[valid]).abs().mean())
            # a linear fit shows scale and offset differences
            slope, intercept = np.polyfit(mp_angle[valid], gt_angle[valid], 1)
            print(f"  {method:>3} {angle:<5}  r = {r:+.3f}   MAE = {mae:6.2f}   MAE if sign flipped = {mae_flip:6.2f}"
                  f"   fit gt = {slope:.2f}*mp {intercept:+.2f}")


def orientation_check(df):
    print("\nOrientation check (iris position vs GT gaze, mp_ok images only):")
    print(f"  {'participant':<12}{'n':>6}{'r1 (h~yaw)':>12}{'r2 (v~pitch)':>14}  result")
    found = df[df["mp_ok"].fillna(0).astype(int) == 1].copy()
    found["iris_h"] = (found["iris_h_r"] + found["iris_h_l"]) / 2
    found["iris_v"] = (found["iris_v_r"] + found["iris_v_l"]) / 2
    n_pass = n_all = 0
    for participant, rows in found.groupby("participant"):
        rows = rows.dropna(subset=["iris_h", "iris_v", "gaze_yaw", "gaze_pitch"])
        if len(rows) < 3:
            continue
        r1 = float(np.corrcoef(rows["iris_h"], rows["gaze_yaw"])[0, 1])
        r2 = float(np.corrcoef(rows["iris_v"], rows["gaze_pitch"])[0, 1])
        passed = r1 < -0.5 and r2 < -0.3
        hint = ""
        if not passed:
            if r1 > 0:
                hint = "  (r1 > 0: image mirrored or yaw sign flipped)"
            else:
                hint = "  (weak correlation: check orientation/labels)"
        print(f"  {participant:<12}{len(rows):>6}{r1:>+12.3f}{r2:>+14.3f}  {'PASS' if passed else 'FAIL'}{hint}")
        n_pass += passed
        n_all += 1
    print(f"orientation check: {n_pass}/{n_all} participants pass")


def draw_grid(df, images, landmarks, out_path, n_tiles, seed):
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(df), size=min(n_tiles, len(df)), replace=False)
    tiles = []
    for i in picks:
        row = df.iloc[i]
        img = cv2.imread(str(images / row["path"])) if "path" in df.columns else None
        if img is None:
            continue
        h, w = img.shape[:2]
        lm = landmarks[int(row["_lm_row"])] if landmarks is not None and row["_lm_row"] >= 0 else None
        if lm is not None and np.isfinite(lm).all():
            for j in EYE_IDX:
                cv2.circle(img, (int(lm[j, 0] * w), int(lm[j, 1] * h)), 2, (255, 255, 0), -1)
            for j in IRIS_IDX:
                cv2.circle(img, (int(lm[j, 0] * w), int(lm[j, 1] * h)), 3, (255, 0, 255), -1)
        if "gaze_pitch" in row and np.isfinite(row.get("gaze_pitch", np.nan)):
            img = draw_gaze_arrow(img, row["gaze_pitch"], row["gaze_yaw"], color=(0, 0, 255), thickness=3)
        if "head_pitch" in row and np.isfinite(row.get("head_pitch", np.nan)):
            img = draw_gaze_arrow(img, row["head_pitch"], row["head_yaw"], color=(0, 255, 255))
        if np.isfinite(row.get("head_pitch_mat", np.nan)):
            img = draw_gaze_arrow(img, row["head_pitch_mat"], row["head_yaw_mat"], color=(0, 200, 0))
        if np.isfinite(row.get("head_pitch_pnp", np.nan)):
            img = draw_gaze_arrow(img, row["head_pitch_pnp"], row["head_yaw_pnp"], color=(255, 0, 0))
        label = f"{row['participant']}/{row['day']}/{row['image_id']} ear={row.get('ear', np.nan):.2f}"
        cv2.putText(img, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(img, (300, 300)))
    if not tiles:
        print("no images drawn (need a 'path' column, from --gt or the image folder)")
        return
    n_cols = 4
    while len(tiles) % n_cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid_rows = [np.hstack(tiles[k:k + n_cols]) for k in range(0, len(tiles), n_cols)]
    cv2.imwrite(str(out_path), np.vstack(grid_rows))
    print(f"wrote {out_path}")


def format_percent(value):
    return f"{100 * value:.2f}%"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sanity checks for the extracted cues (failure rates, head pose, orientation, image grid).")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--cues", required=True)
    parser.add_argument("--gt", help="GT CSV (keys, gaze_pitch, gaze_yaw, head_pitch, head_yaw, optional path)")
    parser.add_argument("--landmarks", help="the .npz written by extract_cues --landmarks")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/checks"))
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = read_keyed_csv(args.cues)
    if args.gt:
        df = df.merge(read_keyed_csv(args.gt), on=KEY_COLS, how="left")
    if "path" not in df.columns:
        # default layout from the conversion: <participant>/<day>/<image_id>.jpg
        df["path"] = df["participant"] + "/" + df["day"] + "/" + df["image_id"] + ".jpg"

    landmarks = None
    df["_lm_row"] = -1
    if args.landmarks:
        saved = np.load(args.landmarks, allow_pickle=False)
        landmarks = saved["landmarks"].astype(np.float32)
        row_of_key = {tuple(k): i for i, k in enumerate(zip(*(saved[c] for c in KEY_COLS)))}
        df["_lm_row"] = [row_of_key.get(tuple(k), -1) for k in df[KEY_COLS].itertuples(index=False)]

    failure_rate = 1 - df.groupby("participant")["mp_ok"].mean()
    print("MediaPipe failure rate per participant:")
    print(failure_rate.map(format_percent).to_string())
    print(f"overall: {100 * (1 - df['mp_ok'].mean()):.2f}% of {len(df)} images;"
          f" {int(df['mp_padded'].sum())} found only after padding")
    print(f"\nEAR: mean {df['ear'].mean():.3f}, 5/10/50% quantiles "
          f"{df['ear'].quantile(0.05):.3f} / {df['ear'].quantile(0.10):.3f} / {df['ear'].median():.3f}")
    print(f"head roll: mean |roll| {df['head_roll'].abs().mean():.2f} deg (should be near 0 after normalisation)")

    if {"head_pitch", "head_yaw"} <= set(df.columns):
        head_pose_agreement(df)

    if {"gaze_pitch", "gaze_yaw"} <= set(df.columns):
        orientation_check(df)

    draw_grid(df, args.images, landmarks, args.out_dir / "cue_check_grid.jpg", args.n, args.seed)


if __name__ == "__main__":
    main()
