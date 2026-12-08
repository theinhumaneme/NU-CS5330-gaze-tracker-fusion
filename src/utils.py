"""Shared conventions for the gaze project. Both pipelines import from here.

Angle convention (MPIIGaze / MPIIFaceGaze, Zhang et al.)
--------------------------------------------------------
Camera coordinates follow OpenCV: x points to image right, y to image down,
z away from the camera into the scene. A direction (gaze, or the way the face
points) is a unit vector g, and

    pitch = arcsin(-g_y)            > 0 : looking up
    yaw   = arctan2(-g_x, -g_z)     > 0 : looking toward image left
                                          (the subject's own right)

so someone looking straight into the camera has g = (0, 0, -1) and
pitch = yaw = 0. Head pose uses the same convention, with g as the direction
the face points.

Units: CSV files store angles in DEGREES. Functions here take and return
radians unless their name ends in ``_deg``.

Before trusting any number, draw a few arrows with ``draw_gaze_arrow`` on the
converted images: a horizontal flip of the image flips the sign of yaw, and
L2CS-Net (Gaze360) may name or sign its outputs differently.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

# Every per-image CSV carries these columns so outputs can be merged.
KEY_COLS = ["participant", "day", "image_id"]

# Proposed ground-truth CSV columns (degrees).
GT_COLS = ["gaze_pitch", "gaze_yaw", "head_pitch", "head_yaw"]


# ----------------------------------------------------------------- angles

def pitchyaw_to_vector(pitchyaw: np.ndarray) -> np.ndarray:
    """(N, 2) pitch, yaw in radians -> (N, 3) unit vectors."""
    py = np.atleast_2d(np.asarray(pitchyaw, dtype=np.float64))
    p, y = py[:, 0], py[:, 1]
    return np.stack([-np.cos(p) * np.sin(y), -np.sin(p), -np.cos(p) * np.cos(y)], axis=1)


def vector_to_pitchyaw(vec: np.ndarray) -> np.ndarray:
    """(N, 3) vectors (any length) -> (N, 2) pitch, yaw in radians."""
    v = np.atleast_2d(np.asarray(vec, dtype=np.float64))
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    pitch = np.arcsin(np.clip(-v[:, 1], -1.0, 1.0))
    yaw = np.arctan2(-v[:, 0], -v[:, 2])
    return np.stack([pitch, yaw], axis=1)


def angular_error_deg(pred_pitchyaw_deg: np.ndarray, gt_pitchyaw_deg: np.ndarray) -> np.ndarray:
    """3D angle in degrees between two (N, 2) arrays of pitch, yaw in degrees."""
    a = pitchyaw_to_vector(np.radians(pred_pitchyaw_deg))
    b = pitchyaw_to_vector(np.radians(gt_pitchyaw_deg))
    cos = np.clip(np.sum(a * b, axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def flip_yaw(pitchyaw: np.ndarray) -> np.ndarray:
    """Angles as seen in a horizontally mirrored image: yaw changes sign."""
    out = np.array(pitchyaw, dtype=np.float64, copy=True)
    out[..., 1] = -out[..., 1]
    return out


# ------------------------------------------------------------- drawing

def draw_gaze_arrow(img_bgr, pitch_deg: float, yaw_deg: float, origin=None,
                    length: float | None = None, color=(0, 0, 255), thickness: int = 2):
    """Draw the image-plane projection of a (pitch, yaw) direction. Returns a copy."""
    import cv2

    out = img_bgr.copy()
    h, w = out.shape[:2]
    if origin is None:
        origin = (w / 2.0, h / 2.0)
    if length is None:
        length = 0.4 * min(h, w)
    g = pitchyaw_to_vector(np.radians([[pitch_deg, yaw_deg]]))[0]
    end = (origin[0] + length * g[0], origin[1] + length * g[1])
    cv2.arrowedLine(out, tuple(int(round(c)) for c in origin), tuple(int(round(c)) for c in end),
                    color, thickness, tipLength=0.2)
    return out


# ---------------------------------------------------------------- keys

_KEY_RE = re.compile(r"p(\d+).*?day(\d+).*?(\d+)\.\w+$", re.IGNORECASE)


def keys_from_path(path: str | Path) -> dict:
    """Parse participant/day/image_id from a path like p00/day01/0005.jpg.

    Returns participant as 'p00', day as 'day01', image_id as the file stem.
    Raises ValueError when the path does not follow that layout.
    """
    p = Path(path)
    parts = [s for s in p.parts]
    part = next((s for s in parts if re.fullmatch(r"p\d+", s, re.IGNORECASE)), None)
    day = next((s for s in parts if re.fullmatch(r"day\d+", s, re.IGNORECASE)), None)
    if part is None or day is None:
        m = _KEY_RE.search(p.as_posix())
        if not m:
            raise ValueError(f"cannot parse participant/day/image_id from {path}")
        return {"participant": f"p{int(m.group(1)):02d}", "day": f"day{int(m.group(2)):02d}",
                "image_id": p.stem}
    return {"participant": part.lower(), "day": day.lower(), "image_id": p.stem}


def read_keyed_csv(path, **kwargs):
    """pandas.read_csv that keeps participant/day/image_id as strings.

    Without this, image_id '0005' is read back as the integer 5 and merges
    between our CSVs silently drop rows.
    """
    import pandas as pd

    dtype = {k: str for k in KEY_COLS}
    dtype.update(kwargs.pop("dtype", {}) or {})
    return pd.read_csv(path, dtype=dtype, **kwargs)
