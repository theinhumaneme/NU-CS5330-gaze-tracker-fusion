"""Geometric facial cues from MediaPipe FaceLandmarker (478 landmarks incl. iris).

Usage (from the repo root):

    python -m src.extract_cues --images /path/to/jpegs --out outputs/cues.csv
    python -m src.extract_cues --images DIR --index gt.csv --out cues.csv --workers 4

--index is optional: a CSV with participant, day, image_id and a ``path``
column relative to --images. Without it, every *.jpg / *.png under --images
is used and the keys are parsed from paths like p00/day01/0005.jpg.

One output row per image, keyed by participant, day, image_id. Angles are in
degrees using the convention in src/utils.py. Images where no face is found
keep their row with mp_ok = 0 and NaN cues, and are also listed in a
separate failures CSV.

Columns
  mp_ok            1 if a face was found
  mp_padded        1 if the face was only found after padding the image
  head_pitch_pnp   head pose from cv2.solvePnP on 6 landmarks, degrees
  head_yaw_pnp
  head_pitch_mat   head pose from MediaPipe's facial transformation matrix
  head_yaw_mat
  head_roll        in-plane tilt of the line between the outer eye corners
  iris_h_r/l       iris centre along the eye-corner line: 0 at the image-left
                   corner, 1 at the image-right corner (same direction for
                   both eyes, so both grow when the iris moves image-right)
  iris_v_r/l       signed distance of the iris centre from the corner line,
                   divided by eye width; > 0 means below the line
  ear_r/l, ear     eye aspect ratio per eye and their mean (lower = more closed)

_r / _l are the SUBJECT's right / left eye (image left / right in an
unmirrored image).
"""

from __future__ import annotations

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

# ---- landmark indices (MediaPipe face mesh, 478-point topology) -------------
# Subject's right eye = image left.
R_OUT, R_IN = 33, 133
R_EAR = [33, 160, 158, 133, 153, 144]          # p1..p6
R_IRIS = 468
# Subject's left eye = image right.
L_IN, L_OUT = 362, 263
L_EAR = [362, 385, 387, 263, 373, 380]
L_IRIS = 473

# 6-point generic face model for solvePnP, in camera-style axes
# (x image-right, y image-down, z away from the camera), arbitrary units.
# A face looking at the camera points along -z.
PNP_IDX = [1, 152, 33, 263, 61, 291]   # nose tip, chin, eye outer corners, mouth corners
PNP_MODEL = np.array([
    [0.0, 0.0, 0.0],
    [0.0, 330.0, 65.0],
    [-225.0, -170.0, 135.0],
    [225.0, -170.0, 135.0],
    [-150.0, 150.0, 125.0],
    [150.0, 150.0, 125.0],
], dtype=np.float64)

CUE_COLS = ["mp_ok", "mp_padded", "head_pitch_pnp", "head_yaw_pnp", "head_pitch_mat",
            "head_yaw_mat", "head_roll", "iris_h_r", "iris_v_r", "iris_h_l", "iris_v_l",
            "ear_r", "ear_l", "ear"]


def ensure_model(path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading FaceLandmarker model to {path}", file=sys.stderr)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def make_landmarker(model_path: Path):
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(opts)


def detect(landmarker, img_bgr: np.ndarray, pad_frac: float):
    """Run the landmarker; if it misses, retry on a padded copy.

    Returns (landmarks (478, 3) normalised to the ORIGINAL image, 4x4 matrix,
    padded flag) or None.
    """
    import mediapipe as mp

    h, w = img_bgr.shape[:2]
    attempts = [0]
    if pad_frac > 0:
        attempts.append(int(round(pad_frac * max(h, w))))
    for pad in attempts:
        img = img_bgr if pad == 0 else cv2.copyMakeBorder(
            img_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(127, 127, 127))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not res.face_landmarks:
            continue
        lm = np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]], dtype=np.float64)
        if pad:
            H, W = img.shape[:2]
            lm[:, 0] = (lm[:, 0] * W - pad) / w
            lm[:, 1] = (lm[:, 1] * H - pad) / h
            lm[:, 2] = lm[:, 2] * W / w
        mat = np.array(res.facial_transformation_matrixes[0]) if res.facial_transformation_matrixes else None
        return lm, mat, int(pad > 0)
    return None


def _ear(pts: np.ndarray) -> float:
    p1, p2, p3, p4, p5, p6 = pts
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * np.linalg.norm(p1 - p4)))


def _iris_ratios(iris: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """a = image-left eye corner, b = image-right eye corner, all in pixels."""
    d = b - a
    w2 = float(d @ d)
    v = iris - a
    h = float(v @ d) / w2
    vert = float(d[0] * v[1] - d[1] * v[0]) / w2   # cross product; y points down
    return h, vert


def compute_cues(lm: np.ndarray, mat: np.ndarray | None, w: int, h: int, focal: float | None) -> dict:
    px = lm[:, :2] * np.array([w, h], dtype=np.float64)
    out: dict = {}

    # Head pose via solvePnP.
    f = float(focal) if focal else float(w)
    K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(PNP_MODEL, px[PNP_IDX], K, np.zeros(4), flags=cv2.SOLVEPNP_ITERATIVE)
    if ok:
        R, _ = cv2.Rodrigues(rvec)
        pitch, yaw = np.degrees(vector_to_pitchyaw(R @ np.array([0.0, 0.0, -1.0])))[0]
        out["head_pitch_pnp"], out["head_yaw_pnp"] = float(pitch), float(yaw)
    else:
        out["head_pitch_pnp"] = out["head_yaw_pnp"] = np.nan

    # Head pose from MediaPipe's own fit (OpenGL axes: y up, z toward viewer).
    if mat is not None:
        fwd_gl = mat[:3, :3] @ np.array([0.0, 0.0, 1.0])
        fwd_cv = fwd_gl * np.array([1.0, -1.0, -1.0])
        pitch, yaw = np.degrees(vector_to_pitchyaw(fwd_cv))[0]
        out["head_pitch_mat"], out["head_yaw_mat"] = float(pitch), float(yaw)
    else:
        out["head_pitch_mat"] = out["head_yaw_mat"] = np.nan

    d = px[L_OUT] - px[R_OUT]
    out["head_roll"] = float(np.degrees(np.arctan2(d[1], d[0])))

    out["iris_h_r"], out["iris_v_r"] = _iris_ratios(px[R_IRIS], px[R_OUT], px[R_IN])
    out["iris_h_l"], out["iris_v_l"] = _iris_ratios(px[L_IRIS], px[L_IN], px[L_OUT])

    out["ear_r"] = _ear(px[R_EAR])
    out["ear_l"] = _ear(px[L_EAR])
    out["ear"] = 0.5 * (out["ear_r"] + out["ear_l"])
    return out


# ---------------------------------------------------------------- driver

_LM = None
_CFG: dict = {}


def _init_worker(model_path: str, pad_frac: float, focal: float | None, keep_landmarks: bool):
    global _LM, _CFG
    _LM = make_landmarker(Path(model_path))
    _CFG = {"pad": pad_frac, "focal": focal, "keep": keep_landmarks}


def _process(job: tuple[int, str]):
    idx, path = job
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return idx, None, "read_error", None
    h, w = img.shape[:2]
    det = detect(_LM, img, _CFG["pad"])
    if det is None:
        return idx, None, "no_face", None
    lm, mat, padded = det
    cues = compute_cues(lm, mat, w, h, _CFG["focal"])
    cues["mp_ok"], cues["mp_padded"] = 1, padded
    return idx, cues, None, (lm.astype(np.float32) if _CFG["keep"] else None)


def build_job_table(images: Path, index: Path | None) -> pd.DataFrame:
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True, help="root folder of the JPEGs")
    ap.add_argument("--index", type=Path, help="optional CSV with participant, day, image_id, path")
    ap.add_argument("--out", type=Path, required=True, help="output cues CSV")
    ap.add_argument("--failures", type=Path, help="failures CSV (default: <out>_failures.csv)")
    ap.add_argument("--landmarks", type=Path, help="optional .npz to save all 478x3 landmarks")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--pad", type=float, default=0.25,
                    help="if no face is found, retry with this fraction of padding per side (0 = off)")
    ap.add_argument("--focal", type=float, default=None, help="focal length in px for solvePnP (default: image width)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="only process the first N images (for testing)")
    args = ap.parse_args(argv)

    jobs = build_job_table(args.images, args.index)
    if args.limit:
        jobs = jobs.iloc[: args.limit].reset_index(drop=True)
    model = ensure_model(args.model)
    n = len(jobs)
    print(f"{n} images, {args.workers} worker(s)", file=sys.stderr)

    cues = [None] * n
    reasons = [None] * n
    lms = np.full((n, 478, 3), np.nan, dtype=np.float32) if args.landmarks else None
    init = (str(model), args.pad, args.focal, args.landmarks is not None)
    work = list(enumerate(jobs["abs_path"]))
    t0 = time.time()

    def consume(it):
        for k, (i, c, reason, lm) in enumerate(it, 1):
            cues[i], reasons[i] = c, reason
            if lm is not None and lms is not None:
                lms[i] = lm
            if k % 1000 == 0 or k == n:
                rate = k / (time.time() - t0)
                print(f"  {k}/{n}  ({rate:.1f} img/s)", file=sys.stderr)

    if args.workers > 1:
        with Pool(args.workers, initializer=_init_worker, initargs=init) as pool:
            consume(pool.imap_unordered(_process, work, chunksize=32))
    else:
        _init_worker(*init)
        consume(map(_process, work))

    rows = []
    for i, c in enumerate(cues):
        row = {k: jobs.at[i, k] for k in KEY_COLS}
        row.update({col: np.nan for col in CUE_COLS})
        row["mp_ok"], row["mp_padded"] = 0, 0
        if c is not None:
            row.update(c)
        rows.append(row)
    out = pd.DataFrame(rows, columns=KEY_COLS + CUE_COLS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, float_format="%.5f")

    fail_path = args.failures or args.out.with_name(args.out.stem + "_failures.csv")
    fails = jobs.loc[[r is not None for r in reasons], KEY_COLS + ["path"]].copy()
    fails["reason"] = [r for r in reasons if r is not None]
    fails.to_csv(fail_path, index=False)

    if lms is not None:
        np.savez_compressed(args.landmarks, landmarks=lms.astype(np.float16),
                            **{k: jobs[k].astype(str).to_numpy(dtype=str) for k in KEY_COLS})

    ok = int(out["mp_ok"].sum())
    print(f"done: {ok}/{n} faces found ({n - ok} failures -> {fail_path}), "
          f"{int(out['mp_padded'].sum())} needed padding; wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
