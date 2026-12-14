# Live webcam comparison of the 5 gaze models (B0, B1, M1_ridge, M1, M2) in an OpenCV window.
#
#   python -m src.demo_webcam                       # default camera, mirrored view
#   python -m src.demo_webcam --camera 1
#   python -m src.demo_webcam --video clip.mp4 --headless --log run.csv --save-every 10
#
# The trained fusion models are in models/demo/ (retrain with python -m src.demo_train). The L2CS-Net
# weights come from weights/L2CSNet_gaze360.pkl, or are downloaded from Hugging Face on first use.
# Keys: 1-5 toggle a model, a all on, s smoothing, m mirror, c crop inset,
#       p screenshot, r start/stop recording, q or Esc quit.
# Screenshots and clips go to --out-dir (default outputs/demo/).
#
# Each frame: face landmarks on the full frame, warp to the same 448x448 crop as the training
# images (along the eye line), L2CS-Net on the crop, cues from a second landmark pass on the
# crop, then DemoModels. There is no live ground truth, so this is only a visual comparison.

import argparse
import csv
import json
import struct
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.baseline_l2cs import MEAN, STD, build_model, decode, load_weights
from src.demo_models import NAMES, DemoModels
from src.extract_cues import compute_cues, detect, ensure_model, make_landmarker
from src.utils import pitchyaw_to_vector

# outer eye corners of the subject's right and left eye (image left / right)
R_EYE, L_EYE = 33, 263
LABELS = ["1 DNN baseline", "2 Calibrated baseline", "3 Simple fusion (ridge)",
          "4 Simple fusion (MLP)", "5 Condition-aware"]
COLORS = {"B0": (0, 0, 255), "B1": (0, 165, 255), "M1_ridge": (0, 255, 255),
          "M1": (0, 200, 0), "M2": (255, 0, 255)}
CUE_COLS = ["head_pitch_mat", "head_yaw_mat", "head_rot_mat", "iris_h_r", "iris_v_r", "iris_h_l",
            "iris_v_l", "ear_r", "ear_l", "ear_min"]
HF_URL = "https://huggingface.co/py-feat/l2cs/resolve/main/l2cs_gaze360_resnet50.safetensors"
HF_CACHE = "weights/l2cs_gaze360_resnet50.pth"
PANEL_W = 340
EMA_ALPHA = 0.4
# arrow length in inter-ocular distances
ARROW_SCALE = 4.0
# half width of the gaze map in the side panel, in degrees
GAZE_MAP_RANGE = 30


# use the local weights if they exist, otherwise download them from Hugging Face
def fetch_weights(path):
    path = Path(path)
    if path.exists():
        return path
    cache = Path(HF_CACHE)
    if not cache.exists():
        print(f"{path} not found, downloading the Gaze360 weights (96 MB) from {HF_URL}", file=sys.stderr)
        try:
            raw = urllib.request.urlopen(HF_URL, timeout=60).read()
        except Exception as error:
            sys.exit(f"download failed ({error}). Download L2CSNet_gaze360.pkl by hand and pass it with --weights.")
        import torch
        # safetensors file: 8 byte header length, then a json header (dtype, shape, offsets), then the tensor bytes
        header_len = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8:8 + header_len])
        dtypes = {"F32": torch.float32, "I64": torch.int64}
        state_dict = {}
        for key, value in header.items():
            if key == "__metadata__":
                continue
            start, end = value["data_offsets"]
            buf = bytearray(raw[8 + header_len + start:8 + header_len + end])
            state_dict[key] = torch.frombuffer(buf, dtype=dtypes[value["dtype"]]).reshape(value["shape"]).clone()
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state_dict, cache)
    return cache


def pick_device(name):
    import torch
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GazePipeline:
    def __init__(self, weights, models_dir, landmarker_path, device):
        import torch
        self.torch = torch
        self.device = pick_device(device)
        self.net = load_weights(build_model(), weights, self.device).to(self.device).eval()
        self.dm = DemoModels.load(models_dir)
        self.lm = make_landmarker(ensure_model(Path(landmarker_path)))
        self.mean = torch.tensor(MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

    # warp the frame to the training crop, returns (crop, roll in radians, eye midpoint, eye distance) or None
    def normalise(self, frame):
        crop_params = self.dm.crop
        size = crop_params["size"]
        height, width = frame.shape[:2]
        det = detect(self.lm, frame, 0)
        if det is None:
            return None
        landmarks = det[0]
        right_eye = landmarks[R_EYE, :2] * [width, height]
        left_eye = landmarks[L_EYE, :2] * [width, height]
        eye_vec = left_eye - right_eye
        iod = float(np.hypot(*eye_vec))
        if iod < 1e-3:
            return None
        theta = float(np.arctan2(eye_vec[1], eye_vec[0]))
        scale = crop_params["iod"] * size / iod
        mid = (right_eye + left_eye) / 2
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        # rotate by -theta (image y points down) and scale
        A = scale * np.array([[cos_t, sin_t], [-sin_t, cos_t]])
        target = np.array(crop_params["eye_mid"]) * size
        M = np.hstack([A, (target - A @ mid)[:, None]])
        img = cv2.warpAffine(frame, M, (size, size), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(127, 127, 127))
        return img, theta, mid, iod

    def dnn(self, crop_bgr):
        torch = self.torch
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        x = (x - self.mean) / self.std
        with torch.no_grad():
            logits_a, logits_b = self.net(x)
            angle_a, ent_a = decode(logits_a)
            angle_b, ent_b = decode(logits_b)
        angle_a, angle_b, ent_a, ent_b = (float(v.cpu()) for v in (angle_a[0], angle_b[0], ent_a[0], ent_b[0]))
        # pitch is b and yaw is a
        return (angle_b, angle_a), (ent_a, ent_b)

    def process(self, frame):
        result = {"face_ok": False}
        normalised = self.normalise(frame)
        if normalised is None:
            return result
        crop, theta, mid, iod = normalised
        size = crop.shape[0]
        det = detect(self.lm, crop, 0)
        if det is None:
            return result
        crop_landmarks, crop_matrix, _ = det
        cues = compute_cues(crop_landmarks, crop_matrix, size, size, None)
        dnn, ent = self.dnn(crop)
        preds = self.dm.predict(dnn, ent, cues)
        result.update(face_ok=True, crop=crop, theta=theta, mid=mid, iod=iod, cues=cues,
                      dnn=dnn, ent=ent, preds=preds)
        return result


def draw_arrow(img, start, end, color):
    start = (int(round(start[0])), int(round(start[1])))
    end = (int(round(end[0])), int(round(end[1])))
    cv2.arrowedLine(img, start, end, (30, 30, 30), 6, cv2.LINE_AA, tipLength=0.2)
    cv2.arrowedLine(img, start, end, color, 3, cv2.LINE_AA, tipLength=0.2)


# draw the arrows on the frame. preds maps model name -> (pitch, yaw) or None
def draw_frame(frame, result, preds, enabled, mirror):
    height, width = frame.shape[:2]
    img = cv2.flip(frame, 1) if mirror else frame.copy()
    if not result["face_ok"]:
        cv2.rectangle(img, (0, 0), (width, 44), (0, 0, 160), -1)
        cv2.putText(img, "No face detected", (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
                    cv2.LINE_AA)
        return img
    theta, mid, length = result["theta"], result["mid"], ARROW_SCALE * result["iod"]
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    for name in NAMES:
        pred = preds.get(name)
        if pred is None or not enabled[name]:
            continue
        gaze = pitchyaw_to_vector(np.radians([[pred[0], pred[1]]]))[0]
        gx, gy = gaze[0], gaze[1]
        # rotate by +theta to go back to the frame axes
        direction = np.array([cos_t * gx - sin_t * gy, sin_t * gx + cos_t * gy])
        start, end = mid.copy(), mid + length * direction
        if mirror:
            start[0], end[0] = width - 1 - start[0], width - 1 - end[0]
        draw_arrow(img, start, end, COLORS[name])
    return img


def draw_panel(height, result, preds, gate, enabled, fps, recording, smoothing, mirror):
    panel = np.full((height, PANEL_W, 3), 32, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def put_text(text, x, y, scale=0.5, color=(230, 230, 230), thickness=1):
        cv2.putText(panel, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)

    put_text("Gaze model comparison", 12, 28, 0.62, (255, 255, 255), 2)
    y = 66
    for name, label in zip(NAMES, LABELS):
        on = enabled[name]
        color = COLORS[name] if on else (90, 90, 90)
        text_color = (235, 235, 235) if on else (110, 110, 110)
        cv2.rectangle(panel, (12, y - 14), (32, y + 4), color, -1)
        put_text(label + ("" if on else "  (off)"), 42, y - 1, 0.5, text_color)
        pred = preds.get(name) if result["face_ok"] else None
        if pred is not None:
            angles = f"pitch {pred[0]:6.1f}   yaw {pred[1]:6.1f}"
        else:
            angles = "pitch   --     yaw   --"
        put_text(angles, 42, y + 19, 0.46, text_color)
        y += 50
    y += 6

    # gate bar
    put_text("M2 gate (weight on MLP residual)", 12, y, 0.46)
    cv2.rectangle(panel, (12, y + 10), (12 + 300, y + 26), (80, 80, 80), 1)
    if result["face_ok"] and gate is not None:
        cv2.rectangle(panel, (13, y + 11), (13 + int(298 * np.clip(gate, 0, 1)), y + 25), COLORS["M2"], -1)
        put_text(f"{gate:.2f}", 322 - 40, y + 44, 0.46)
    else:
        put_text("--", 12, y + 44, 0.46)
    y += 70

    put_text("Cues", 12, y, 0.5, (255, 255, 255))
    cues = result.get("cues") if result["face_ok"] else None
    cue_rows = [("head yaw", "head_yaw_mat"), ("head pitch", "head_pitch_mat"),
                ("head rotation", "head_rot_mat"), ("min EAR", "ear_min")]
    for i, (label, key) in enumerate(cue_rows):
        value = f"{cues[key]:.2f}" if cues is not None and np.isfinite(cues[key]) else "--"
        put_text(f"{label}: {value}", 12, y + 22 + 20 * i, 0.46)
    y += 22 + 20 * len(cue_rows) + 14
    put_text(f"FPS {fps:4.1f}   smoothing {'on' if smoothing else 'off'}   mirror {'on' if mirror else 'off'}",
             12, y, 0.46)

    # gaze map: x is yaw, y is pitch. yaw > 0 points to image left, so it plots to the right when mirrored
    top = y + 30
    size = int(min(150, height - 56 - top))
    if size >= 60:
        x0 = (PANEL_W - size) // 2
        put_text(f"gaze map (+/-{GAZE_MAP_RANGE} deg)", x0, top - 6, 0.4, (170, 170, 170))
        cv2.rectangle(panel, (x0, top), (x0 + size, top + size), (200, 200, 200), 1)
        cx, cy = x0 + size // 2, top + size // 2
        cv2.line(panel, (cx, top), (cx, top + size), (90, 90, 90), 1)
        cv2.line(panel, (x0, cy), (x0 + size, cy), (90, 90, 90), 1)
        if result["face_ok"]:
            pixels_per_degree = size / 2 / GAZE_MAP_RANGE
            for name in NAMES:
                pred = preds.get(name)
                if pred is None or not enabled[name]:
                    continue
                dx = np.clip(pred[1], -GAZE_MAP_RANGE, GAZE_MAP_RANGE) * (1 if mirror else -1)
                dy = -np.clip(pred[0], -GAZE_MAP_RANGE, GAZE_MAP_RANGE)
                point = (int(round(cx + pixels_per_degree * dx)), int(round(cy + pixels_per_degree * dy)))
                cv2.circle(panel, point, 5, COLORS[name], -1, cv2.LINE_AA)
                cv2.circle(panel, point, 5, (20, 20, 20), 1, cv2.LINE_AA)
    if recording:
        cv2.circle(panel, (PANEL_W - 24, 24), 8, (0, 0, 255), -1)
        put_text("REC", PANEL_W - 70, 29, 0.5, (0, 0, 255), 2)
    put_text("1-5 toggle  a all  s smooth  m mirror", 12, height - 44, 0.42, (170, 170, 170))
    put_text("c crop  p shot  r record  q quit", 12, height - 24, 0.42, (170, 170, 170))
    return panel


def compose(frame, result, preds, gate, enabled, fps, recording, smoothing, mirror, show_crop):
    # shrink big frames to 720 px high, the eye midpoint and distance shrink with them
    if frame.shape[0] > 720:
        factor = 720 / frame.shape[0]
        frame = cv2.resize(frame, (int(round(frame.shape[1] * factor)), 720), interpolation=cv2.INTER_AREA)
        if result["face_ok"]:
            result = dict(result, mid=result["mid"] * factor, iod=result["iod"] * factor)
    view = draw_frame(frame, result, preds, enabled, mirror)
    if show_crop and result["face_ok"] and view.shape[0] >= 180 and view.shape[1] >= 180:
        inset = cv2.resize(result["crop"], (160, 160), interpolation=cv2.INTER_AREA)
        view[view.shape[0] - 170:view.shape[0] - 10, 10:170] = inset
        cv2.rectangle(view, (10, view.shape[0] - 170), (170, view.shape[0] - 10), (255, 255, 255), 1)
    panel = draw_panel(view.shape[0], result, preds, gate, enabled, fps, recording, smoothing, mirror)
    return np.hstack([view, panel])


# exponential moving average of the predictions of each model
class Smoother:
    def __init__(self):
        self.state = {}

    def reset(self):
        self.state = {}

    def __call__(self, preds):
        smoothed = {}
        for name in NAMES:
            pred = preds.get(name)
            if pred is None:
                self.state.pop(name, None)
                smoothed[name] = None
                continue
            pred = np.asarray(pred, dtype=np.float64)
            prev = self.state.get(name)
            pred = pred if prev is None else EMA_ALPHA * pred + (1 - EMA_ALPHA) * prev
            self.state[name] = pred
            smoothed[name] = pred
        return smoothed


def log_columns():
    cols = ["frame", "face_ok", "roll_deg", "dnn_pitch", "dnn_yaw", "ent_a", "ent_b"]
    for name in NAMES:
        cols += [f"{name}_pitch", f"{name}_yaw"]
    return cols + ["M2_gate"] + CUE_COLS


def log_row(frame_idx, result):
    row = {"frame": frame_idx, "face_ok": int(result["face_ok"])}
    if result["face_ok"]:
        preds = result["preds"]
        row.update(roll_deg=np.degrees(result["theta"]), dnn_pitch=result["dnn"][0], dnn_yaw=result["dnn"][1],
                   ent_a=result["ent"][0], ent_b=result["ent"][1], M2_gate=preds["M2_gate"])
        for name in NAMES:
            if preds[name] is not None:
                row[f"{name}_pitch"], row[f"{name}_yaw"] = preds[name]
        for col in CUE_COLS:
            row[col] = result["cues"][col]
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description="live webcam comparison of the five gaze models")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--weights", default="weights/L2CSNet_gaze360.pkl")
    parser.add_argument("--models", default="models/demo")
    parser.add_argument("--landmarker", default="models/face_landmarker.task")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--headless", action="store_true", help="no window; requires --video")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--save-every", type=int, default=0, help="headless: save a composite every K frames")
    parser.add_argument("--log", type=Path, help="CSV with per-frame values")
    args = parser.parse_args(argv)

    if args.headless and not args.video:
        sys.exit("--headless requires --video")
    first_frame = None
    if args.video:
        cap = cv2.VideoCapture(str(args.video))
        if not cap.isOpened():
            sys.exit(f"could not open video {args.video}")
    else:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            sys.exit(f"could not open camera {args.camera} (on macOS, allow camera access for your terminal "
                     "in System Settings > Privacy & Security > Camera)")
        # some cameras need a moment before the first frame
        wait_until = time.time() + 5.0
        while time.time() < wait_until:
            ok, frame = cap.read()
            if ok and frame is not None:
                first_frame = frame
                break
            time.sleep(0.1)
        if first_frame is None:
            cap.release()
            sys.exit(f"camera {args.camera} opened but sent no frames in 5 s "
                     "(check the camera permission, whether another app uses it, or try --camera 1)")
        print(f"camera {args.camera}: {first_frame.shape[1]}x{first_frame.shape[0]}", file=sys.stderr)

    pipeline = GazePipeline(fetch_weights(args.weights), args.models, args.landmarker, args.device)
    print(f"device: {pipeline.device}", file=sys.stderr)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    enabled = {name: True for name in NAMES}
    smoothing, mirror, show_crop = True, True, False
    smoother = Smoother()
    writer, recording = None, False
    fps, prev_time, times = 0.0, time.time(), []
    log_file = log_writer = None
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(args.log, "w", newline="")
        log_writer = csv.DictWriter(log_file, fieldnames=log_columns())
        log_writer.writeheader()

    window = "gaze comparison"
    i = 0
    failed_reads = 0
    try:
        while True:
            if args.max_frames and i >= args.max_frames:
                break
            if first_frame is not None:
                ok, frame, first_frame = True, first_frame, None
            else:
                ok, frame = cap.read()
            if not ok:
                if args.video is not None:
                    break
                failed_reads += 1
                if failed_reads >= 50:
                    print("camera stopped returning frames", file=sys.stderr)
                    break
                time.sleep(0.01)
                continue
            failed_reads = 0
            frame_start = time.time()
            result = pipeline.process(frame)
            times.append(time.time() - frame_start)
            if result["face_ok"]:
                preds = smoother(result["preds"]) if smoothing else result["preds"]
                gate = result["preds"]["M2_gate"]
            else:
                smoother.reset()
                preds, gate = {}, None
            if log_writer:
                log_writer.writerow(log_row(i, result))
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - prev_time, 1e-6) if fps else 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            composite = compose(frame, result, preds, gate, enabled, fps, recording, smoothing, mirror, show_crop)

            if args.headless:
                if args.save_every and i % args.save_every == 0:
                    cv2.imwrite(str(args.out_dir / f"composite_{i:04d}.png"), composite)
            else:
                cv2.imshow(window, composite)
                if recording:
                    if writer is None:
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        clip_path = args.out_dir / f"clip_{stamp}.mp4"
                        writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 float(np.clip(fps, 10, 30)), (composite.shape[1], composite.shape[0]))
                        print(f"recording to {clip_path}", file=sys.stderr)
                    writer.write(composite)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if ord("1") <= key <= ord("5"):
                    name = NAMES[key - ord("1")]
                    enabled[name] = not enabled[name]
                elif key == ord("a"):
                    enabled = {name: True for name in NAMES}
                elif key == ord("s"):
                    smoothing = not smoothing
                    smoother.reset()
                elif key == ord("m"):
                    mirror = not mirror
                elif key == ord("c"):
                    show_crop = not show_crop
                elif key == ord("p"):
                    shot_path = args.out_dir / f"shot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                    cv2.imwrite(str(shot_path), composite)
                    print(f"saved {shot_path}", file=sys.stderr)
                elif key == ord("r"):
                    recording = not recording
                    if not recording and writer is not None:
                        writer.release()
                        writer = None
            i += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if log_file:
            log_file.close()
        if not args.headless:
            cv2.destroyAllWindows()
    if times:
        latency_ms = np.array(times[1:] or times) * 1000
        print(f"{i} frames, per frame latency (detect + warp + detect + DNN + fusion) - "
              f"mean {latency_ms.mean():.1f} ms, median {np.median(latency_ms):.1f} ms on {pipeline.device}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
