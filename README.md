# Improving Deep Gaze Estimation with Geometric Facial Cues

CS5330 Pattern Recognition and Computer Vision, Northeastern University.
Kalyana Ramanuja Swami Mudumby and Kothuri Venkata Srujan.

In this project, we tested whether head pose, iris position, and eye openness
from MediaPipe could improve gaze estimates from a pretrained L2CS-Net model.

## Run the demo

From the repo root, with Python 3.12 installed:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

The demo runs on six bundled MPIIFaceGaze images of participant p07. The fusion models
were not trained on p07, but p07 was used to pick their stopping point and ridge strength
(see [demo/README.md](demo/README.md)), so treat the demo as a qualitative check. It
compares the original model, a calibrated baseline, and three fusion models. The first run
downloads any missing model weights. The annotated images and summary sheet go to
`demo/output/`.

To try it on your own photos, point the demo at a folder of images with visible faces.

```sh
python demo.py --images path/to/photos --mode photo --out demo/output/my-photos
```

### Live webcam demo

```sh
python -m src.demo_webcam              # default camera; add --camera 1 to pick another
python -m src.demo_webcam --video clip.mp4 --headless --save-every 10 --log run.csv
```

Keys: `1`-`5` toggle a model, `a` all on, `s` smoothing, `m` mirror, `c` crop inset,
`p` screenshot, `r` record, `q` or Esc quit. Screenshots and clips go to `outputs/demo/`.
On macOS, allow camera access for your terminal in System Settings > Privacy & Security.

Both demos use `weights/L2CSNet_gaze360.pkl` if it exists. Otherwise they download the
Gaze360 weights from Hugging Face (`py-feat/l2cs`, 96 MB,
<https://huggingface.co/py-feat/l2cs/resolve/main/l2cs_gaze360_resnet50.safetensors>) and cache them as
`weights/l2cs_gaze360_resnet50.pth`. Use `--weights` to point to your own copy. The MediaPipe
FaceLandmarker model downloads to `models/` on first use.

## Results

Across 15 held-out participants, the mean angular error was **7.94°** for L2CS-Net,
**7.32°** for the calibrated baseline, and **5.85°** for condition-aware fusion.
Each participant was held out in turn.

The [full comparison](results/main_table.md) includes all five models. The
[subset results](results/subset_table.csv) cover cases such as large head rotations
and low eye openness. The [ablation results](results/ablation_cues.csv) show what
happened when each cue group was removed.

## Reproduce the results

The tables in `results/` can be regenerated from the files already in `outputs/` once you
have `gt.csv` from step 1. The full pipeline needs the MPIIFaceGaze normalized dataset
(`MPIIFaceGaze_normalized.zip`, about 22 GB), which we cannot redistribute. Run every step
from the repo root.

**1. Convert the dataset** to JPEG face crops and `gt.csv` (gaze in degrees):

```sh
python -m src.convert_mpii --zip data/raw/MPIIFaceGaze_normalized.zip --out data/mpiifacegaze_jpg
```

**2. Extract the geometric cues** with MediaPipe. `--index` is required, because the
converted folders have no `dayNN` level for the keys to be parsed from.

```sh
python -m src.extract_cues --images data/mpiifacegaze_jpg --index data/mpiifacegaze_jpg/gt.csv \
    --out outputs/cues.csv --landmarks data/derived/landmarks.npz --workers 8
python -m src.check_cues --images data/mpiifacegaze_jpg --cues outputs/cues.csv \
    --gt data/mpiifacegaze_jpg/gt.csv --landmarks data/derived/landmarks.npz   # optional sanity checks
```

**3. Define the difficult-condition subsets.** The three runs give the default subsets,
a head-rotation variant, and a per-participant eye-openness variant.

```sh
python -m src.hard_subsets --cues outputs/cues.csv --gt data/mpiifacegaze_jpg/gt.csv --out outputs/subsets.csv
python -m src.hard_subsets --cues outputs/cues.csv --gt data/mpiifacegaze_jpg/gt.csv --out outputs/subsets_rot.csv --head-measure rot
python -m src.hard_subsets --cues outputs/cues.csv --gt data/mpiifacegaze_jpg/gt.csv --out outputs/subsets_ear_pp.csv --ear-per-person
```

The subsets use MediaPipe's head pose, not the dataset's head-pose label, because the
label does not match the images (see the comments in `src/convert_mpii.py`).

**4. Run the L2CS-Net baseline** (a GPU helps). `notebooks/colab_b0.ipynb` runs the same
command on Colab.

```sh
python -m src.baseline_l2cs --root data/mpiifacegaze_jpg --weights weights/L2CSNet_gaze360.pkl \
    --out outputs/baseline_l2cs.csv --viz 12
```

The script tries the 8 sign and swap conventions for the two network outputs and keeps
the best one (pitch = second output, yaw = first output). The choice is recorded in
`outputs/baseline_l2cs_mapping.json`.

**5. Build the feature table and evaluate** with leave-one-participant-out:

```sh
python -m src.features --gt data/mpiifacegaze_jpg/gt.csv --out outputs/features.parquet
python -m src.evaluate
```

`src.evaluate` writes everything in `results/`. It reuses the per-image predictions cached
in `results/predictions.parquet` and the seed check in `results/seed_robustness.csv`. Pass
`--refresh` to retrain every model, or `--quick` for a short run without ablations.

**6. Retrain the demo models** (optional; the trained ones are in `models/demo/`):

```sh
python -m src.demo_train --features outputs/features.parquet --val p07
```

### Code layout

| File | What it does |
|---|---|
| `src/utils.py` | angle convention, angular error, CSV keys |
| `src/convert_mpii.py` | dataset `.mat` files to JPEGs and `gt.csv` |
| `src/extract_cues.py`, `src/check_cues.py` | MediaPipe cues and their sanity checks |
| `src/hard_subsets.py` | large-head-rotation and low-eye-openness subsets |
| `src/baseline_l2cs.py` | L2CS-Net inference (model vendored from the upstream repo) |
| `src/features.py` | joins ground truth, baseline, cues and subsets |
| `src/fusion.py` | B0, B1, simple fusion (ridge and MLP), condition-aware fusion, LOPO loop |
| `src/evaluate.py` | tables, ablations, seed check and figures in `results/` |
| `src/demo_train.py`, `src/demo_models.py` | train, save and load the demo models |
| `demo.py`, `src/demo_webcam.py` | image and webcam demos |
| `src/make_synthetic.py` | fake inputs for testing the harness only, never used for results |

## License

The original project code is licensed under [Apache 2.0](LICENSE).
Third-party code, datasets, demo images, and pretrained weights retain their own terms:
the L2CS-Net code is MIT, the Gaze360-trained weights are for non-commercial research use,
and MPIIFaceGaze (including the demo images) is CC BY-NC-SA 4.0.
