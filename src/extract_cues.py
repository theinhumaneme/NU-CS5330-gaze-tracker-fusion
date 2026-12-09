# Geometric facial cues from MediaPipe FaceLandmarker (478 landmarks incl. iris).
#
# python -m src.extract_cues --images /path/to/jpegs --out outputs/cues.csv
# python -m src.extract_cues --images DIR --index gt.csv --out cues.csv --workers 4
#
# --index is optional: a csv with participant, day, image_id and a path column
# (relative to --images). Without it every jpg/png under --images is used and the keys
# are parsed from paths like p00/day01/0005.jpg. One row per image; images with no face
# keep their row with mp_ok = 0 and NaN cues and are also written to <out>_failures.csv.
#
# Angles are in degrees with the convention from src/utils.py. _r / _l are the SUBJECT's
# right / left eye (image left / right in an unmirrored image).
# mp_ok: face found. mp_padded: face only found after padding the image.
# head_*_pnp: head pose from cv2.solvePnP on 6 landmarks. head_*_mat: head pose from
#   MediaPipe's facial transformation matrix.
# head_rot_pnp / head_rot_mat: angle between the way the face points and straight at the
#   camera (0 = frontal), a condition signal for the gate.
# head_roll: in-plane tilt of the line between the outer eye corners.
# iris_h_r/l: iris centre along the eye corner line, 0 at the image-left corner and 1 at
#   the image-right corner (same direction for both eyes).
# iris_v_r/l: signed distance of the iris centre from the corner line divided by the eye
#   width, > 0 means below the line.
# ear_r/l, ear: eye aspect ratio per eye and their mean (lower = more closed).
# ear_min: EAR of the more closed eye, a condition signal for the gate.

import argparse
import sys
import time
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.utils import KEY_COLS, keys_from_path, read_keyed_csv, vector_to_pitchyaw

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")
DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"

# landmark indices (478-point face mesh), subject's right eye = image left
R_OUT, R_IN = 33, 133
R_EAR = [33, 160, 158, 133, 153, 144]
R_IRIS = 468
L_IN, L_OUT = 362, 263
L_EAR = [362, 385, 387, 263, 373, 380]
L_IRIS = 473

# generic 6 point face model for solvePnP, in camera axes (x image-right, y image-down,
# z away from the camera), arbitrary units. a face looking at the camera points along -z
# points: nose tip, chin, eye outer corners, mouth corners
PNP_IDX = [1, 152, 33, 263, 61, 291]
PNP_MODEL = np.array([
    [0.0, 0.0, 0.0],
    [0.0, 330.0, 65.0],
    [-225.0, -170.0, 135.0],
    [225.0, -170.0, 135.0],
    [-150.0, 150.0, 125.0],
    [150.0, 150.0, 125.0],
], dtype=np.float64)

CUE_COLS = ["mp_ok", "mp_padded", "head_pitch_pnp", "head_yaw_pnp", "head_pitch_mat",
            "head_yaw_mat", "head_rot_pnp", "head_rot_mat", "head_roll", "iris_h_r", "iris_v_r",
            "iris_h_l", "iris_v_l", "ear_r", "ear_l", "ear", "ear_min"]


def ensure_model(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading FaceLandmarker model to {path}", file=sys.stderr)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def make_landmarker(model_path):
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


# run the landmarker, and if it misses retry on a padded copy of the image
# returns (landmarks (478, 3) normalised to the original image, 4x4 matrix, padded flag) or None
def detect(landmarker, img_bgr, pad_frac):
    import mediapipe as mp

    h, w = img_bgr.shape[:2]
    pads = [0]
    if pad_frac > 0:
        pads.append(int(round(pad_frac * max(h, w))))
    for pad in pads:
        if pad == 0:
            img = img_bgr
        else:
            img = cv2.copyMakeBorder(img_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(127, 127, 127))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not result.face_landmarks:
            continue
        landmarks = np.array([[pt.x, pt.y, pt.z] for pt in result.face_landmarks[0]], dtype=np.float64)
        if pad:
            padded_h, padded_w = img.shape[:2]
            landmarks[:, 0] = (landmarks[:, 0] * padded_w - pad) / w
            landmarks[:, 1] = (landmarks[:, 1] * padded_h - pad) / h
            landmarks[:, 2] = landmarks[:, 2] * padded_w / w
        matrix = None
        if result.facial_transformation_matrixes:
            matrix = np.array(result.facial_transformation_matrixes[0])
        return landmarks, matrix, int(pad > 0)
    return None


def eye_aspect_ratio(pts):
    p1, p2, p3, p4, p5, p6 = pts
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * np.linalg.norm(p1 - p4)))


# corner_a = image-left eye corner, corner_b = image-right eye corner, all in pixels
def iris_ratios(iris, corner_a, corner_b):
    d = corner_b - corner_a
    width_sq = float(d @ d)
    v = iris - corner_a
    horizontal = float(v @ d) / width_sq
    # cross product, y points down
    vertical = float(d[0] * v[1] - d[1] * v[0]) / width_sq
    return horizontal, vertical


def compute_cues(lm, mat, w, h, focal):
    px = lm[:, :2] * np.array([w, h], dtype=np.float64)
    out = {}

    # head pose with solvePnP
    f = float(focal) if focal else float(w)
    K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(PNP_MODEL, px[PNP_IDX], K, np.zeros(4), flags=cv2.SOLVEPNP_ITERATIVE)
    if ok:
        R, _ = cv2.Rodrigues(rvec)
        pitch, yaw = np.degrees(vector_to_pitchyaw(R @ np.array([0.0, 0.0, -1.0])))[0]
        out["head_pitch_pnp"], out["head_yaw_pnp"] = float(pitch), float(yaw)
    else:
        out["head_pitch_pnp"] = out["head_yaw_pnp"] = np.nan

    # head pose from MediaPipe's own fit, its axes are OpenGL style (y up, z toward the viewer)
    if mat is not None:
        forward_gl = mat[:3, :3] @ np.array([0.0, 0.0, 1.0])
        forward_cv = forward_gl * np.array([1.0, -1.0, -1.0])
        pitch, yaw = np.degrees(vector_to_pitchyaw(forward_cv))[0]
        out["head_pitch_mat"], out["head_yaw_mat"] = float(pitch), float(yaw)
    else:
        out["head_pitch_mat"] = out["head_yaw_mat"] = np.nan

    # rotation magnitude: the angle to the frontal direction (0, 0, -1) is arccos(cos(pitch) * cos(yaw))
    for method in ("pnp", "mat"):
        pitch = np.radians(out[f"head_pitch_{method}"])
        yaw = np.radians(out[f"head_yaw_{method}"])
        out[f"head_rot_{method}"] = float(np.degrees(np.arccos(np.clip(np.cos(pitch) * np.cos(yaw), -1.0, 1.0))))

    d = px[L_OUT] - px[R_OUT]
    out["head_roll"] = float(np.degrees(np.arctan2(d[1], d[0])))

    out["iris_h_r"], out["iris_v_r"] = iris_ratios(px[R_IRIS], px[R_OUT], px[R_IN])
    out["iris_h_l"], out["iris_v_l"] = iris_ratios(px[L_IRIS], px[L_IN], px[L_OUT])

    out["ear_r"] = eye_aspect_ratio(px[R_EAR])
    out["ear_l"] = eye_aspect_ratio(px[L_EAR])
    out["ear"] = 0.5 * (out["ear_r"] + out["ear_l"])
    out["ear_min"] = min(out["ear_r"], out["ear_l"])
    return out


# each worker process builds its own landmarker once
landmarker = None
config = {}


def init_worker(model_path, pad_frac, focal, keep_landmarks):
    global landmarker, config
    landmarker = make_landmarker(Path(model_path))
    config = {"pad": pad_frac, "focal": focal, "keep": keep_landmarks}


def process_image(job):
    idx, path = job
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return idx, None, "read_error", None
    h, w = img.shape[:2]
    detection = detect(landmarker, img, config["pad"])
    if detection is None:
        return idx, None, "no_face", None
    lm, mat, padded = detection
    cues = compute_cues(lm, mat, w, h, config["focal"])
    cues["mp_ok"], cues["mp_padded"] = 1, padded
    return idx, cues, None, (lm.astype(np.float32) if config["keep"] else None)


def build_job_table(images, index):
    if index is not None:
        df = read_keyed_csv(index)
        missing = [c for c in KEY_COLS + ["path"] if c not in df.columns]
        if missing:
            raise SystemExit(f"--index is missing columns {missing}")
        df = df[KEY_COLS + ["path"]].copy()
        df["abs_path"] = [str(images / p) for p in df["path"]]
        return df
    files = sorted(p for p in images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise SystemExit(f"no images under {images}")
    rows = []
    for p in files:
        rel = p.relative_to(images)
        rows.append({**keys_from_path(rel), "path": rel.as_posix(), "abs_path": str(p)})
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Extract MediaPipe geometric cues (head pose, iris, EAR) for every image.")
    parser.add_argument("--images", type=Path, required=True, help="root folder of the JPEGs")
    parser.add_argument("--index", type=Path, help="optional CSV with participant, day, image_id, path")
    parser.add_argument("--out", type=Path, required=True, help="output cues CSV")
    parser.add_argument("--failures", type=Path, help="failures CSV (default: <out>_failures.csv)")
    parser.add_argument("--landmarks", type=Path, help="optional .npz to save all 478x3 landmarks")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--pad", type=float, default=0.25,
                        help="if no face is found, retry with this fraction of padding per side (0 = off)")
    parser.add_argument("--focal", type=float, default=None, help="focal length in px for solvePnP (default: image width)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="only process the first N images (for testing)")
    args = parser.parse_args(argv)

    jobs = build_job_table(args.images, args.index)
    if args.limit:
        jobs = jobs.iloc[: args.limit].reset_index(drop=True)
    model = ensure_model(args.model)
    n_images = len(jobs)
    print(f"{n_images} images, {args.workers} worker(s)", file=sys.stderr)

    cues = [None] * n_images
    reasons = [None] * n_images
    all_landmarks = np.full((n_images, 478, 3), np.nan, dtype=np.float32) if args.landmarks else None
    init_args = (str(model), args.pad, args.focal, args.landmarks is not None)
    work = list(enumerate(jobs["abs_path"]))
    start = time.time()

    def collect(results):
        for count, (i, image_cues, reason, landmarks) in enumerate(results, 1):
            cues[i], reasons[i] = image_cues, reason
            if landmarks is not None and all_landmarks is not None:
                all_landmarks[i] = landmarks
            if count % 1000 == 0 or count == n_images:
                rate = count / (time.time() - start)
                print(f"  {count}/{n_images}  ({rate:.1f} img/s)", file=sys.stderr)

    if args.workers > 1:
        with Pool(args.workers, initializer=init_worker, initargs=init_args) as pool:
            collect(pool.imap_unordered(process_image, work, chunksize=32))
    else:
        init_worker(*init_args)
        collect(map(process_image, work))

    rows = []
    for i, image_cues in enumerate(cues):
        row = {k: jobs.at[i, k] for k in KEY_COLS}
        row.update({col: np.nan for col in CUE_COLS})
        row["mp_ok"], row["mp_padded"] = 0, 0
        if image_cues is not None:
            row.update(image_cues)
        rows.append(row)
    out = pd.DataFrame(rows, columns=KEY_COLS + CUE_COLS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, float_format="%.5f")

    failures_path = args.failures or args.out.with_name(args.out.stem + "_failures.csv")
    failures = jobs.loc[[r is not None for r in reasons], KEY_COLS + ["path"]].copy()
    failures["reason"] = [r for r in reasons if r is not None]
    failures.to_csv(failures_path, index=False)

    if all_landmarks is not None:
        np.savez_compressed(args.landmarks, landmarks=all_landmarks.astype(np.float16),
                            **{k: jobs[k].astype(str).to_numpy(dtype=str) for k in KEY_COLS})

    n_ok = int(out["mp_ok"].sum())
    print(f"done: {n_ok}/{n_images} faces found ({n_images - n_ok} failures -> {failures_path}), "
          f"{int(out['mp_padded'].sum())} needed padding; wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
