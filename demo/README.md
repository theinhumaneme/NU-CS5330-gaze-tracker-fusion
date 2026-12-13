# Demo images

Six face crops of participant p07 from MPIIFaceGaze (Zhang et al., "It's Written All Over
Your Face: Full-Face Appearance-Based Gaze Estimation", CVPRW 2017), normalised 448x448
crops as produced by `src/convert_mpii.py`. Licensed CC BY-NC-SA 4.0.

The fusion models in `models/demo/` were trained on the other 14 participants, so they never
fit p07's images. p07 was still used to choose when to stop training and the ridge strength,
so the demo errors are slightly optimistic. Treat them as a qualitative check, not as test
results (those are in `results/`). `images/gt.csv` holds the ground-truth gaze (degrees,
pitch > 0 up, yaw > 0 toward image left) and the subset each image comes from (typical,
large head rotation, low eye openness).

Run `python demo.py` from the repo root; annotated results go to `demo/output/`.
