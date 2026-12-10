"""SYNTHETIC DATA GENERATOR (development only, NOT real data).

Creates FAKE gt.csv and baseline_l2cs.csv keyed like outputs/cues.csv so the
fusion harness can be tested before the real files exist. Never writes into
outputs/. Every number in the produced files is fabricated.

    python -m src.make_synthetic --out <scratch_dir>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.utils import KEY_COLS, read_keyed_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cues", default="outputs/cues.csv")
    ap.add_argument("--out", required=True, help="scratch dir (must not be outputs/)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if out.name == "outputs":
        raise SystemExit("refusing to write synthetic data into outputs/")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    c = read_keyed_csv(a.cues)
    n = len(c)
    def z(col):
        return np.nan_to_num(((c[col] - c[col].mean()) / c[col].std()).to_numpy())

    ih = (z("iris_h_r") + z("iris_h_l")) / 2
    iv = (z("iris_v_r") + z("iris_v_l")) / 2
    hp = np.nan_to_num(c["head_pitch_mat"].to_numpy())
    hy = np.nan_to_num(c["head_yaw_mat"].to_numpy())
    hr = np.nan_to_num(c["head_rot_mat"].to_numpy())
    ear_min = np.nan_to_num(c["ear_min"].to_numpy(), nan=0.25)

    gt_p = -10.4 + 6.6 * (0.5 * iv + 0.3 * z("head_pitch_mat") + 0.8 * rng.standard_normal(n))
    gt_y = 0.0 + 10.8 * (0.6 * ih + 0.3 * z("head_yaw_mat") + 0.7 * rng.standard_normal(n))

    parts = sorted(c["participant"].unique())
    off = {p: rng.normal(0, 2.0, 2) for p in parts}
    po = np.stack([off[p] for p in c["participant"]])
    scale = 1.0 + hr / 10.0  # noise grows with head rotation
    noise = rng.standard_normal((n, 2)) * 6.0 * scale[:, None]
    # systematic, learnable error that grows with head rotation
    extra = np.stack([-0.35 * hp, 0.5 * hy], axis=1) * (1 + hr[:, None] / 15.0)
    low_ear = (ear_min < 0.2)[:, None] * rng.normal(0, 4, (n, 2))
    base_p = 0.9 * gt_p - 2.0 + po[:, 0] + noise[:, 0] + extra[:, 0] + low_ear[:, 0]
    base_y = 0.9 * gt_y + 3.0 + po[:, 1] + noise[:, 1] + extra[:, 1] + low_ear[:, 1]

    gt = c[KEY_COLS].copy()
    gt["gaze_pitch"], gt["gaze_yaw"] = gt_p, gt_y
    gt.to_csv(out / "gt.csv", index=False)

    b = c[KEY_COLS].copy()
    b["l2cs_pitch"], b["l2cs_yaw"] = base_p, base_y
    b["l2cs_raw_a"] = rng.normal(0, 1, n)
    b["l2cs_raw_b"] = rng.normal(0, 1, n)
    b["l2cs_ent_a"] = 2.0 + 0.08 * hr + 0.3 * rng.standard_normal(n)
    b["l2cs_ent_b"] = 2.2 + 0.05 * hr + 0.3 * rng.standard_normal(n)
    b.to_csv(out / "baseline_l2cs.csv", index=False)
    print(f"SYNTHETIC gt.csv and baseline_l2cs.csv written to {out} ({n} rows each)")


if __name__ == "__main__":
    main()
