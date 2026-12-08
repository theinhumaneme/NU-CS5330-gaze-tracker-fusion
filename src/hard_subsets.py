"""Define the difficult-condition subsets.

    python -m src.hard_subsets --cues outputs/cues.csv --gt outputs/gt.csv --out outputs/subsets.csv

Subsets (one boolean column each, one row per image):
  subset_large_head  |head yaw| above a threshold. Head yaw comes from the
                     dataset's head-pose label when --gt has head_yaw
                     (default, independent of MediaPipe), else from MediaPipe.
  subset_low_ear     mean EAR in the lowest quantile (eyes partly closed).
                     Only images where MediaPipe found a face can qualify.
  subset_mp_fail     MediaPipe found no face: a subset where the fusion
                     model gets no cues at all.

Thresholds are set either in degrees (--yaw-thresh) or as a quantile, and
the values used are written to <out>.json together with per-participant
counts, so the report can quote them.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.utils import KEY_COLS, read_keyed_csv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cues", required=True)
    ap.add_argument("--gt", help="ground-truth CSV with head_yaw (degrees)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--head-source", choices=["gt", "mat", "pnp"], default=None,
                    help="where head yaw comes from (default: gt if available, else mat)")
    ap.add_argument("--yaw-thresh", type=float, default=None, help="|head yaw| threshold in degrees")
    ap.add_argument("--yaw-quantile", type=float, default=0.9,
                    help="used when --yaw-thresh is not given: top (1-q) of |head yaw|")
    ap.add_argument("--ear-quantile", type=float, default=0.1, help="lowest q of mean EAR")
    ap.add_argument("--ear-per-person", action="store_true",
                    help="take the EAR quantile within each participant (controls for eye shape)")
    args = ap.parse_args(argv)

    cues = read_keyed_csv(args.cues)
    df = cues
    if args.gt:
        gt = read_keyed_csv(args.gt)
        df = cues.merge(gt, on=KEY_COLS, how="outer", indicator=True)
        unmatched = (df["_merge"] != "both").sum()
        if unmatched:
            print(f"WARNING: {unmatched} rows did not match between cues and gt on {KEY_COLS}")
        df = df.drop(columns="_merge")

    src = args.head_source or ("gt" if "head_yaw" in df.columns else "mat")
    col = {"gt": "head_yaw", "mat": "head_yaw_mat", "pnp": "head_yaw_pnp"}[src]
    if col not in df.columns:
        raise SystemExit(f"--head-source {src} needs column {col}")
    abs_yaw = df[col].abs()
    yaw_thr = args.yaw_thresh if args.yaw_thresh is not None else float(abs_yaw.quantile(args.yaw_quantile))

    ok = df["mp_ok"].fillna(0).astype(int) == 1
    ear = df["ear"].where(ok)
    if args.ear_per_person:
        ear_thr_by_p = ear.groupby(df["participant"]).quantile(args.ear_quantile)
        ear_thr = df["participant"].map(ear_thr_by_p)
        low_ear = ear <= ear_thr
        ear_thr_report = {p: round(float(v), 4) for p, v in ear_thr_by_p.items()}
    else:
        thr = float(ear.quantile(args.ear_quantile))
        low_ear = ear <= thr
        ear_thr_report = round(thr, 4)

    out = df[KEY_COLS].copy()
    out["head_yaw_used"] = df[col]
    out["ear"] = ear
    out["subset_large_head"] = (abs_yaw > yaw_thr).astype(int)
    out["subset_low_ear"] = low_ear.fillna(False).astype(int)
    out["subset_mp_fail"] = (~ok).astype(int)
    out.to_csv(args.out, index=False, float_format="%.5f")

    subset_cols = ["subset_large_head", "subset_low_ear", "subset_mp_fail"]
    per_p = out.groupby("participant")[subset_cols].sum()
    per_p["n"] = out.groupby("participant").size()
    summary = {
        "n_images": int(len(out)),
        "head_source": src,
        "yaw_threshold_deg": round(yaw_thr, 3),
        "yaw_threshold_from": "fixed" if args.yaw_thresh is not None else f"quantile {args.yaw_quantile}",
        "ear_quantile": args.ear_quantile,
        "ear_per_person": args.ear_per_person,
        "ear_threshold": ear_thr_report,
        "counts": {c: int(out[c].sum()) for c in subset_cols},
        "overlap_large_head_and_low_ear": int((out["subset_large_head"] & out["subset_low_ear"]).sum()),
        "per_participant": per_p.astype(int).to_dict(orient="index"),
    }
    json_path = str(args.out).rsplit(".", 1)[0] + ".json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"head yaw from {src}: |yaw| > {yaw_thr:.2f} deg -> {summary['counts']['subset_large_head']} images")
    print(f"low EAR (q={args.ear_quantile}{', per person' if args.ear_per_person else ''}): "
          f"{summary['counts']['subset_low_ear']} images")
    print(f"MediaPipe failures: {summary['counts']['subset_mp_fail']}")
    print(f"overlap large-head & low-EAR: {summary['overlap_large_head_and_low_ear']}")
    print(per_p.to_string())
    print(f"wrote {args.out} and {json_path}")


if __name__ == "__main__":
    main()
