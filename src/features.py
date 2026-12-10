"""Build the cached feature table: gt + L2CS baseline + cues + subset flags.

    python -m src.features --gt <gt.csv> [--baseline outputs/baseline_l2cs.csv]
                           [--out outputs/features.parquet]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.utils import KEY_COLS, read_keyed_csv

N_EXPECTED = 45000

# (file, {source flag column: output column})
SUBSET_FILES = [
    ("subsets.csv", {"subset_large_head": "large_head", "subset_low_ear": "low_ear"}),
    ("subsets_rot.csv", {"subset_large_head": "large_head_rot"}),
    ("subsets_ear_pp.csv", {"subset_low_ear": "low_ear_pp"}),
]


def _check(df, what, n):
    assert len(df) == n, f"{what}: expected {n} rows, got {len(df)}"
    assert not df.duplicated(KEY_COLS).any(), f"{what}: duplicate keys"


def build(gt_path, baseline_path=None, cues_path="outputs/cues.csv",
          subsets_dir="outputs", n_expected=N_EXPECTED):
    cues = read_keyed_csv(cues_path)
    _check(cues, "cues", n_expected)
    gt = read_keyed_csv(gt_path)[KEY_COLS + ["gaze_pitch", "gaze_yaw"]]
    df = gt.merge(cues, on=KEY_COLS, how="inner", validate="1:1")
    _check(df, "gt+cues", n_expected)
    if baseline_path is not None and Path(baseline_path).exists():
        base = read_keyed_csv(baseline_path)
        df = df.merge(base, on=KEY_COLS, how="inner", validate="1:1")
        _check(df, "+baseline", n_expected)
    else:
        print("note: baseline file not found; features have no l2cs_* columns")
    for fname, mapping in SUBSET_FILES:
        s = read_keyed_csv(Path(subsets_dir) / fname)
        s = s[KEY_COLS + list(mapping)].rename(columns=mapping)
        df = df.merge(s, on=KEY_COLS, how="inner", validate="1:1")
        _check(df, f"+{fname}", n_expected)
    bad = int((df["mp_ok"] == 0).sum())
    print(f"dropping {bad} rows with mp_ok==0 (expected 15)")
    df = df[df["mp_ok"] == 1].reset_index(drop=True)
    return df


def save(df, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(out, index=False)
        return out
    except Exception as e:  # pyarrow missing etc.
        alt = out.with_suffix(".csv")
        df.to_csv(alt, index=False)
        print(f"parquet unavailable ({e}); wrote CSV {alt}")
        return alt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--baseline", default="outputs/baseline_l2cs.csv")
    ap.add_argument("--cues", default="outputs/cues.csv")
    ap.add_argument("--subsets-dir", default="outputs")
    ap.add_argument("--out", default="outputs/features.parquet")
    a = ap.parse_args()
    df = build(a.gt, a.baseline, a.cues, a.subsets_dir)
    p = save(df, a.out)
    print(f"saved {len(df)} rows x {df.shape[1]} cols -> {p}")


if __name__ == "__main__":
    main()
