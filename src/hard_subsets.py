# Define the difficult-condition subsets.
#
# python -m src.hard_subsets --cues outputs/cues.csv --gt data/mpiifacegaze_jpg/gt.csv --out outputs/subsets.csv
#
# One boolean column per subset, one row per image:
# subset_large_head: |head yaw| (or the rotation magnitude with --head-measure rot) above a
#   threshold. Head pose comes from MediaPipe's facial transformation matrix by default.
#   The dataset's head pose label (--head-source gt) does not match the head pose visible
#   in the images (r <= 0.2 against both MediaPipe estimates on p11), so it is opt-in only.
# subset_low_ear: mean EAR in the lowest quantile (eyes partly closed). Only images where
#   MediaPipe found a face can qualify.
# subset_mp_fail: MediaPipe found no face, so the fusion model gets no cues at all.
#
# The threshold is either in degrees (--yaw-thresh) or a quantile. The values used are
# written to <out>.json together with the per-participant counts, so the report can quote them.

import argparse
import json

import numpy as np
import pandas as pd

from src.utils import KEY_COLS, read_keyed_csv


def main(argv=None):
    parser = argparse.ArgumentParser(description="Define the large-head-pose, low-EAR and MediaPipe-failure subsets.")
    parser.add_argument("--cues", required=True)
    parser.add_argument("--gt", help="ground-truth CSV with head_yaw (degrees)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--head-source", choices=["gt", "mat", "pnp"], default="mat",
                        help="where head pose comes from (default: mat = MediaPipe transformation matrix; "
                             "gt, the dataset label, does not match the visible head pose: r <= 0.2 vs MediaPipe)")
    parser.add_argument("--head-measure", choices=["yaw", "rot"], default="yaw",
                        help="yaw: |head yaw|; rot: rotation magnitude in degrees from frontal "
                             "(head_rot_mat / head_rot_pnp; not available for gt)")
    parser.add_argument("--yaw-thresh", type=float, default=None, help="|head yaw| threshold in degrees")
    parser.add_argument("--yaw-quantile", type=float, default=0.9,
                        help="used when --yaw-thresh is not given: top (1-q) of |head yaw|")
    parser.add_argument("--ear-quantile", type=float, default=0.1, help="lowest q of mean EAR")
    parser.add_argument("--ear-per-person", action="store_true",
                        help="take the EAR quantile within each participant (controls for eye shape)")
    args = parser.parse_args(argv)

    cues = read_keyed_csv(args.cues)
    df = cues
    if args.gt:
        gt = read_keyed_csv(args.gt)
        df = cues.merge(gt, on=KEY_COLS, how="outer", indicator=True)
        unmatched = (df["_merge"] != "both").sum()
        if unmatched:
            print(f"warning: {unmatched} rows did not match between cues and gt on {KEY_COLS}")
        df = df.drop(columns="_merge")

    head_source = args.head_source
    if args.head_measure == "rot":
        if head_source == "gt":
            raise SystemExit("--head-measure rot is not available for --head-source gt")
        head_col = {"mat": "head_rot_mat", "pnp": "head_rot_pnp"}[head_source]
    else:
        head_col = {"gt": "head_yaw", "mat": "head_yaw_mat", "pnp": "head_yaw_pnp"}[head_source]
    if head_col not in df.columns:
        raise SystemExit(f"--head-source {head_source} needs column {head_col}")
    abs_head = df[head_col].abs()
    if args.yaw_thresh is not None:
        yaw_thresh = args.yaw_thresh
    else:
        yaw_thresh = float(abs_head.quantile(args.yaw_quantile))

    mp_ok = df["mp_ok"].fillna(0).astype(int) == 1
    ear = df["ear"].where(mp_ok)
    if args.ear_per_person:
        ear_thresh_by_person = ear.groupby(df["participant"]).quantile(args.ear_quantile)
        low_ear = ear <= df["participant"].map(ear_thresh_by_person)
        ear_thresh_report = {p: round(float(v), 4) for p, v in ear_thresh_by_person.items()}
    else:
        ear_thresh = float(ear.quantile(args.ear_quantile))
        low_ear = ear <= ear_thresh
        ear_thresh_report = round(ear_thresh, 4)

    out = df[KEY_COLS].copy()
    out["head_yaw_used"] = df[head_col]
    out["ear"] = ear
    out["subset_large_head"] = (abs_head > yaw_thresh).astype(int)
    out["subset_low_ear"] = low_ear.fillna(False).astype(int)
    out["subset_mp_fail"] = (~mp_ok).astype(int)
    out.to_csv(args.out, index=False, float_format="%.5f")

    subset_cols = ["subset_large_head", "subset_low_ear", "subset_mp_fail"]
    per_participant = out.groupby("participant")[subset_cols].sum()
    per_participant["n"] = out.groupby("participant").size()
    summary = {
        "n_images": int(len(out)),
        "head_source": head_source,
        "head_measure": args.head_measure,
        "yaw_threshold_deg": round(yaw_thresh, 3),
        "yaw_threshold_from": "fixed" if args.yaw_thresh is not None else f"quantile {args.yaw_quantile}",
        "ear_quantile": args.ear_quantile,
        "ear_per_person": args.ear_per_person,
        "ear_threshold": ear_thresh_report,
        "counts": {c: int(out[c].sum()) for c in subset_cols},
        "overlap_large_head_and_low_ear": int((out["subset_large_head"] & out["subset_low_ear"]).sum()),
        "per_participant": per_participant.astype(int).to_dict(orient="index"),
    }
    json_path = str(args.out).rsplit(".", 1)[0] + ".json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    counts = summary["counts"]
    print(f"head {args.head_measure} from {head_source}: |{args.head_measure}| > {yaw_thresh:.2f} deg -> {counts['subset_large_head']} images")
    print(f"low EAR (q={args.ear_quantile}{', per person' if args.ear_per_person else ''}): "
          f"{counts['subset_low_ear']} images")
    print(f"MediaPipe failures: {counts['subset_mp_fail']}")
    print(f"overlap large-head & low-EAR: {summary['overlap_large_head_and_low_ear']}")
    print(per_participant.to_string())
    print(f"wrote {args.out} and {json_path}")


if __name__ == "__main__":
    main()
