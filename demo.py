# Demo: gaze predictions from all five models on a handful of images.
#
#   python demo.py                          # bundled MPIIFaceGaze crops of p07 (not trained on)
#   python demo.py --images path/to/photos  # your own photos of a face (any size)
#
# Each image goes through the face crop, L2CS-Net, the MediaPipe cues and then the fusion models
# (B0, B1, M1_ridge, M1, M2). The bundled images are already 448x448 MPIIFaceGaze crops, any other
# image is warped to that geometry from the eye landmarks (see --mode). The output is one annotated
# image per input plus summary.jpg in --out. If the image folder has a gt.csv (filename, gaze_pitch,
# gaze_yaw[, condition]) the error of each model is printed too.
#
# Angles are degrees, pitch > 0 = up, yaw > 0 = toward image left.
# Arrows: B0 red, B1 orange, M1_ridge yellow, M1 green, M2 magenta, ground truth white.
# The fusion models were trained on p00-p14 except p07, which was used only for model selection.
# Weights come from weights/L2CSNet_gaze360.pkl, or are downloaded from Hugging Face (py-feat/l2cs).

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.demo_webcam import COLORS, NAMES, GazePipeline, fetch_weights
from src.extract_cues import DEFAULT_MODEL, compute_cues, detect, ensure_model
from src.utils import angular_error_deg, pitchyaw_to_vector

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
ARROW_LEN = 170
GT_COLOR = (255, 255, 255)


# run the pipeline on one BGR image, None if there is no face
def predict(pipeline, img, photo):
    if photo:
        normalised = pipeline.normalise(img)
        if normalised is None:
            return None
        img = normalised[0]
    det = detect(pipeline.lm, img, 0)
    if det is None:
        return None
    height, width = img.shape[:2]
    cues = compute_cues(det[0], det[1], width, height, None)
    dnn, ent = pipeline.dnn(img)
    return {"crop": img, "cues": cues, "preds": pipeline.dm.predict(dnn, ent, cues)}


def draw(crop, preds, gt, title):
    img = crop.copy()
    size = img.shape[0]
    # eye midpoint of the training crops
    mid = np.array([0.502, 0.337]) * size
    rows = [(name, preds[name]) for name in NAMES if preds[name] is not None]
    if gt is not None:
        rows.append(("GT", gt))
    for name, (pitch, yaw) in rows:
        gaze = pitchyaw_to_vector(np.radians([[pitch, yaw]]))[0]
        start = tuple(int(v) for v in mid)
        end = tuple(int(v) for v in mid + ARROW_LEN * gaze[:2])
        color = GT_COLOR if name == "GT" else COLORS[name]
        cv2.arrowedLine(img, start, end, (30, 30, 30), 6, cv2.LINE_AA, tipLength=0.2)
        cv2.arrowedLine(img, start, end, color, 3, cv2.LINE_AA, tipLength=0.2)

    # legend box with the angles
    box_h = 18 * len(rows) + 8
    overlay = img.copy()
    cv2.rectangle(overlay, (0, size - box_h), (250, size), (0, 0, 0), -1)
    img = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)
    for i, (name, (pitch, yaw)) in enumerate(rows):
        y = size - box_h + 18 * (i + 1)
        cv2.rectangle(img, (8, y - 10), (22, y + 2), GT_COLOR if name == "GT" else COLORS[name], -1)
        cv2.putText(img, f"{name:9s}{pitch:6.1f} {yaw:6.1f}", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (size, 24), (0, 0, 0), -1)
    cv2.putText(img, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def format_cell(pred):
    if pred is None:
        return "n/a".rjust(13)
    return f"{pred[0]:6.1f},{pred[1]:6.1f}"


def main(argv=None):
    parser = argparse.ArgumentParser(description="gaze predictions from the five models on a folder of images")
    parser.add_argument("--images", type=Path, default=Path("demo/images"), help="folder of images")
    parser.add_argument("--out", type=Path, default=Path("demo/output"))
    parser.add_argument("--mode", choices=["auto", "crop", "photo"], default="auto",
                        help="crop: images are 448x448 MPIIFaceGaze crops; photo: any photo, normalise first; "
                             "auto: crop if 448x448 else photo")
    parser.add_argument("--weights", default="weights/L2CSNet_gaze360.pkl")
    parser.add_argument("--models", default="models/demo")
    parser.add_argument("--landmarker", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    args = parser.parse_args(argv)

    files = sorted(f for f in args.images.iterdir() if f.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit(f"no images in {args.images}")
    gt_csv = args.images / "gt.csv"
    gt_table = pd.read_csv(gt_csv).set_index("filename") if gt_csv.exists() else None

    ensure_model(args.landmarker)
    pipeline = GazePipeline(fetch_weights(args.weights), args.models, args.landmarker, args.device)
    print(f"device: {pipeline.device}, {len(files)} images from {args.images}\n")
    args.out.mkdir(parents=True, exist_ok=True)

    header = f"{'image':14s}" + "".join(f"{n:>14s}" for n in NAMES) + f"{'gate':>6s}{'headRot':>8s}{'minEAR':>7s}"
    print("Predictions (pitch, yaw) in degrees")
    print(header)
    errors = {name: [] for name in NAMES}
    sheets = []
    error_rows = []
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"{f.name:14s} unreadable")
            continue
        photo = args.mode == "photo" or (args.mode == "auto" and img.shape[:2] != (448, 448))
        result = predict(pipeline, img, photo)
        if result is None:
            print(f"{f.name:14s} no face detected")
            continue
        preds, cues = result["preds"], result["cues"]
        gate = f"{preds['M2_gate']:6.2f}" if preds["M2_gate"] is not None else "   n/a"
        print(f"{f.name:14s}" + "".join(f"{format_cell(preds[n]):>14s}" for n in NAMES)
              + f"{gate}{cues['head_rot_mat']:8.1f}{cues['ear_min']:7.2f}")

        gt, condition = None, ""
        if gt_table is not None and f.name in gt_table.index:
            gt = (float(gt_table.loc[f.name, "gaze_pitch"]), float(gt_table.loc[f.name, "gaze_yaw"]))
            condition = str(gt_table.loc[f.name].get("condition", ""))
            file_errors = {}
            for name in NAMES:
                if preds[name] is None:
                    file_errors[name] = None
                else:
                    file_errors[name] = float(angular_error_deg(np.array([preds[name]]), np.array([gt]))[0])
                    errors[name].append(file_errors[name])
            error_rows.append((f.name, gt, condition, file_errors))
        title = f.name + (f"  ({condition})" if condition else "")
        annotated = draw(result["crop"], preds, gt, title)
        cv2.imwrite(str(args.out / f"{f.stem}_gaze.jpg"), annotated)
        sheets.append(annotated)

    if error_rows:
        print("\nAngular error vs ground truth (degrees)")
        print(f"{'image':14s}{'GT (p,y)':>14s}" + "".join(f"{n:>10s}" for n in NAMES) + "  condition")
        for name, gt, condition, file_errors in error_rows:
            print(f"{name:14s}{gt[0]:6.1f},{gt[1]:6.1f}" + "".join(
                f"{file_errors[n]:10.2f}" if file_errors[n] is not None else f"{'n/a':>10s}" for n in NAMES)
                + f"  {condition}")
        print(f"{'MEAN':14s}{'':>14s}" + "".join(
            f"{np.mean(errors[n]):10.2f}" if errors[n] else f"{'n/a':>10s}" for n in NAMES))

    # summary grid, 3 images per row, padded with black
    if sheets:
        n_cols = min(3, len(sheets))
        while len(sheets) % n_cols:
            sheets.append(np.zeros_like(sheets[0]))
        grid = np.vstack([np.hstack(sheets[i:i + n_cols]) for i in range(0, len(sheets), n_cols)])
        cv2.imwrite(str(args.out / "summary.jpg"), grid)
    print(f"\nannotated images and summary.jpg written to {args.out}/")


if __name__ == "__main__":
    main()
