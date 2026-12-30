"""Real-time Standing vs. Walking detection with Person Movement Tracking + MobileNetV2.

Supports three modes (switch live anytime with the 'm' key):
  - motion (default): Tracks person movement across frames using Dense Optical Flow
                      (Farneback), MOG2 background subtraction + person bounding box
                      & centroid trail, and frame-difference energy. Works immediately
                      on any live webcam regardless of room background or camera angle.
  - hybrid          : Combines temporal movement tracking (75%) with MobileNetV2 (25%).
  - cnn             : Pure single-frame MobileNetV2 TFLite/Keras baseline.

Usage examples:
  python predict_video.py                             # live webcam, movement tracking
  python predict_video.py --mode hybrid               # webcam, movement + MobileNetV2
  python predict_video.py --mode cnn                  # webcam, pure MobileNetV2
  python predict_video.py --source video.mp4          # video file
  python predict_video.py --source video.mp4 --save-output outputs/demo.mp4
  python predict_video.py --source image.jpg          # single image (automatically uses CNN)

Live controls:
  q / ESC : Quit
  m       : Cycle mode (MOTION -> HYBRID -> CNN)
  + / -   : Increase / decrease decision threshold live
  c       : Reset background model (re-calibrate empty room / static scene)
  r       : Reset smoothing buffer & motion trail
  s       : Save snapshot to outputs/
"""

import argparse
from collections import deque
from pathlib import Path
import time

import cv2
import numpy as np
import tensorflow as tf

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMG_SIZE = (224, 224)
MODES = ("motion", "hybrid", "cnn")


class ActivityPredictor:
    """Fast MobileNetV2 predictor (prefers TFLite XNNPACK, falls back to @tf.function Keras)."""

    def __init__(self, model_path: Path, backend: str = "auto", num_threads: int = 4) -> None:
        self.backend = self._resolve_backend(model_path, backend)
        if self.backend == "tflite":
            tflite_path = model_path if model_path.suffix == ".tflite" else model_path.with_suffix(".tflite")
            print(f"Loading TFLite model (XNNPACK, threads={num_threads}): {tflite_path.resolve()} ...")
            self.interpreter = tf.lite.Interpreter(model_path=str(tflite_path), num_threads=num_threads)
            self.interpreter.allocate_tensors()
            self.in_idx = self.interpreter.get_input_details()[0]["index"]
            self.out_idx = self.interpreter.get_output_details()[0]["index"]
        else:
            keras_path = model_path if model_path.suffix == ".keras" else model_path.with_suffix(".keras")
            print(f"Loading Keras model (@tf.function compiled): {keras_path.resolve()} ...")
            self.model = tf.keras.models.load_model(keras_path)

            @tf.function(input_signature=[tf.TensorSpec(shape=[1, IMG_SIZE[0], IMG_SIZE[1], 3], dtype=tf.float32)])
            def _infer(inp):
                return self.model(inp, training=False)

            self._keras_fn = _infer

        # Warm-up pass
        _ = self.predict(np.zeros((1, IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32))

    @staticmethod
    def _resolve_backend(model_path: Path, backend: str) -> str:
        if backend == "tflite":
            target = model_path if model_path.suffix == ".tflite" else model_path.with_suffix(".tflite")
            if not target.exists():
                raise SystemExit(f"ERROR: TFLite model not found: {target.resolve()}. Run train.py first.")
            return "tflite"
        if backend == "keras":
            target = model_path if model_path.suffix == ".keras" else model_path.with_suffix(".keras")
            if not target.exists():
                raise SystemExit(f"ERROR: Keras model not found: {target.resolve()}. Run train.py first.")
            return "keras"
        if model_path.suffix == ".tflite" and model_path.exists():
            return "tflite"
        if model_path.with_suffix(".tflite").exists():
            return "tflite"
        if model_path.exists():
            return "keras"
        raise SystemExit(f"ERROR: Model file not found: {model_path.resolve()}. Run train.py first.")

    def predict(self, input_batch: np.ndarray) -> float:
        """Return P(walking) in [0, 1]."""
        if self.backend == "tflite":
            self.interpreter.set_tensor(self.in_idx, input_batch)
            self.interpreter.invoke()
            return float(self.interpreter.get_tensor(self.out_idx)[0][0])
        return float(self._keras_fn(tf.constant(input_batch)).numpy()[0][0])


class MovementTracker:
    """Tracks person location, trail, and temporal movement energy across consecutive frames."""

    def __init__(self, work_size: tuple[int, int] = (160, 120), trail_len: int = 24) -> None:
        self.work_w, self.work_h = work_size
        self.trail: deque[tuple[int, int]] = deque(maxlen=trail_len)
        self.centroids_norm: deque[tuple[float, float, float]] = deque(maxlen=15)  # (nx, ny, time)
        self.prev_gray: np.ndarray | None = None
        self.smooth_centroid: tuple[float, float] | None = None
        self.missed_frames = 0
        self.frame_idx = 0
        self.reset_background()
        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    def reset_background(self) -> None:
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=True
        )
        self.reset_trail()
        self.frame_idx = 0

    def reset_trail(self) -> None:
        self.trail.clear()
        self.centroids_norm.clear()
        self.smooth_centroid = None
        self.missed_frames = 0

    def update(self, frame_bgr: np.ndarray, now: float) -> dict:
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (self.work_w, self.work_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # 1. Foreground mask via MOG2 (drops shadows with == 255)
        fg_raw = self.bg_sub.apply(small, learningRate=0.004 if self.frame_idx > 15 else 0.05)
        _, fg = cv2.threshold(fg_raw, 240, 255, cv2.THRESH_BINARY)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kernel_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._kernel_close)

        # Also combine raw frame-difference mask to catch sudden motion inside a static box
        flow_speed = 0.0
        diff_ratio = 0.0
        diff_mask = np.zeros_like(gray)
        if self.prev_gray is not None:
            diff = cv2.absdiff(gray_blur, self.prev_gray)
            _, diff_mask = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
            diff_ratio = float((diff_mask > 0).mean())

            # 2. Dense optical flow (Farneback) on 160x120 grayscale
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_gray,
                gray_blur,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=13,
                iterations=2,
                poly_n=5,
                poly_sigma=1.1,
                flags=0,
            )
            # Subtract global median flow to reduce small camera shake
            fx = flow[..., 0] - float(np.median(flow[..., 0]))
            fy = flow[..., 1] - float(np.median(flow[..., 1]))
            mag = np.sqrt(fx * fx + fy * fy)
            # Top 15% moving pixels capture the walking person cleanly even if far away
            p85 = float(np.percentile(mag, 85))
            active = mag[mag >= p85]
            flow_speed = float(active.mean()) if active.size else 0.0

        self.prev_gray = gray_blur
        self.frame_idx += 1

        # 3. Find largest moving person contour (prefer MOG2, fallback to dilated frame diff)
        combined_mask = cv2.bitwise_or(fg, cv2.dilate(diff_mask, self._kernel_close, iterations=1))
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bbox = None
        shift_speed = 0.0
        work_area = float(self.work_w * self.work_h)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            area_frac = cv2.contourArea(largest) / work_area
            # Require >= 5% frame area so tiny face/hand twitches don't trigger tracking
            if area_frac >= 0.05:
                self.missed_frames = 0
                sx, sy, sw, sh = cv2.boundingRect(largest)
                x1 = int(sx * w / self.work_w)
                y1 = int(sy * h / self.work_h)
                x2 = int((sx + sw) * w / self.work_w)
                y2 = int((sy + sh) * h / self.work_h)
                bbox = (x1, y1, x2, y2)

                raw_nx, raw_ny = (sx + sw / 2.0) / self.work_w, (sy + sh / 2.0) / self.work_h
                # EMA-smooth centroid to stop jagged zigzag jumps
                if self.smooth_centroid is None:
                    self.smooth_centroid = (raw_nx, raw_ny)
                else:
                    self.smooth_centroid = (
                        0.65 * self.smooth_centroid[0] + 0.35 * raw_nx,
                        0.65 * self.smooth_centroid[1] + 0.35 * raw_ny,
                    )
                nx, ny = self.smooth_centroid
                self.trail.append((int(nx * w), int(ny * h)))

                self.centroids_norm.append((nx, ny, now))
                # Require >= 4 samples spanning >= 0.20s so re-appearance never causes a teleport spike
                if len(self.centroids_norm) >= 4:
                    ox, oy, ot = self.centroids_norm[0]
                    dt = now - ot
                    if dt >= 0.20:
                        dist = float(np.hypot(nx - ox, ny - oy))
                        shift_speed = min(dist / dt, 1.5)
            else:
                self.missed_frames += 1
        else:
            self.missed_frames += 1

        # Reset tracking history after brief gap so next appearance starts cleanly (no teleport line!)
        if self.missed_frames >= 3:
            self.centroids_norm.clear()
            self.trail.clear()
            self.smooth_centroid = None

        # Warm-up protection on very first frames so MOG2 doesn't spike false WALKING
        if self.frame_idx <= 4:
            flow_speed = 0.0
            diff_ratio = 0.0
            shift_speed = 0.0

        # Normalize each signal to [0, 1] (tuned so hand/head fidgeting stays below WALKING)
        s_flow = float(np.clip((flow_speed - 0.85) / 2.00, 0.0, 1.0))
        s_diff = float(np.clip((diff_ratio - 0.020) / 0.060, 0.0, 1.0))
        s_shift = float(np.clip((shift_speed - 0.12) / 0.30, 0.0, 1.0))

        # Weighted temporal movement score in [0, 1]
        # Strong flow + diff catches walking in place; shift adds clear directional walking boost
        motion_score = float(np.clip(0.45 * s_flow + 0.30 * s_diff + 0.25 * s_shift, 0.0, 1.0))

        return {
            "motion_score": motion_score,
            "flow_speed": flow_speed,
            "diff_ratio": diff_ratio,
            "shift_speed": shift_speed,
            "bbox": bbox,
            "trail": list(self.trail),
            "calibrating": self.frame_idx <= 4,
        }


def preprocess_frame(frame_bgr: np.ndarray, size: tuple[int, int] = IMG_SIZE) -> np.ndarray:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    target_ratio = size[0] / size[1]
    img_ratio = w / h

    if img_ratio > target_ratio:
        new_w = int(round(h * target_ratio))
        left = (w - new_w) // 2
        rgb = rgb[:, left : left + new_w]
    elif img_ratio < target_ratio:
        new_h = int(round(w / target_ratio))
        top = (h - new_h) // 2
        rgb = rgb[top : top + new_h, :]

    interp = cv2.INTER_AREA if (rgb.shape[0] > size[1] or rgb.shape[1] > size[0]) else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, size, interpolation=interp)
    return np.expand_dims(resized.astype(np.float32), axis=0)


def draw_overlay(
    frame: np.ndarray,
    score: float,
    threshold: float,
    is_walking: bool,
    mode: str,
    tracking: dict | None = None,
    cnn_prob: float | None = None,
    fps: float | None = None,
    backend: str | None = None,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    accent = (60, 210, 85) if is_walking else (240, 165, 40)

    # Draw person bounding box & motion trail (when tracking is active)
    if tracking is not None and mode in ("motion", "hybrid"):
        trail = tracking["trail"]
        for i in range(1, len(trail)):
            alpha = i / len(trail)
            thick = max(1, int(round(1 + 3 * alpha)))
            color = tuple(int(c * (0.4 + 0.6 * alpha)) for c in accent)
            cv2.line(out, trail[i - 1], trail[i], color, thick, cv2.LINE_AA)
        if trail:
            cv2.circle(out, trail[-1], 5, accent, -1, cv2.LINE_AA)

        if tracking["bbox"] is not None:
            x1, y1, x2, y2 = tracking["bbox"]
            cv2.rectangle(out, (x1, y1), (x2, y2), accent, 2, cv2.LINE_AA)
            tag = "MOVING" if is_walking else "STATIC"
            label_y = y1 - 8 if y1 > 142 else min(h - 10, y1 + 20)
            cv2.putText(
                out,
                tag,
                (x1 + 4, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                accent,
                2,
                cv2.LINE_AA,
            )

    # Top semi-transparent HUD banner
    banner_h = min(max(92, int(h * 0.18)), 118)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.74, out, 0.26, 0, out)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.75, min(1.25, w / 640.0))
    thick = max(2, int(round(scale * 2)))

    if tracking is not None and tracking["calibrating"] and mode != "cnn":
        main_text = "CALIBRATING..."
        accent = (0, 215, 255)
    else:
        label = "WALKING" if is_walking else "STANDING"
        conf = score if is_walking else (1.0 - score)
        main_text = f"{label}  {conf * 100:.0f}%"

    cv2.putText(out, main_text, (16, int(banner_h * 0.36)), font, scale, accent, thick, cv2.LINE_AA)

    # Right-side mode & FPS
    right_parts = [f"MODE: {mode.upper()}"]
    if fps is not None:
        right_parts.append(f"FPS: {fps:.1f}")
    right_text = " | ".join(right_parts)
    r_scale = max(0.42, scale * 0.48)
    (tw, _), _ = cv2.getTextSize(right_text, font, r_scale, 1)
    cv2.putText(
        out,
        right_text,
        (max(16, w - tw - 16), int(banner_h * 0.34)),
        font,
        r_scale,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    # Score bar with white threshold line
    bar_x1, bar_x2 = 16, w - 16
    bar_y1, bar_y2 = int(banner_h * 0.50), int(banner_h * 0.65)
    cv2.rectangle(out, (bar_x1, bar_y1), (bar_x2, bar_y2), (70, 70, 70), -1)
    fill_x = bar_x1 + int((bar_x2 - bar_x1) * np.clip(score, 0.0, 1.0))
    cv2.rectangle(out, (bar_x1, bar_y1), (fill_x, bar_y2), accent, -1)
    thresh_x = bar_x1 + int((bar_x2 - bar_x1) * np.clip(threshold, 0.0, 1.0))
    cv2.line(out, (thresh_x, bar_y1 - 3), (thresh_x, bar_y2 + 3), (255, 255, 255), 2)

    # Bottom telemetry line (lets you tune live!)
    stats_parts = []
    if tracking is not None and mode in ("motion", "hybrid"):
        stats_parts.append(f"Flow:{tracking['flow_speed']:.2f}")
        stats_parts.append(f"Diff:{tracking['diff_ratio']*100:.1f}%")
        stats_parts.append(f"Shift:{tracking['shift_speed']:.2f}")
    if cnn_prob is not None:
        tag = f"CNN({backend.upper()}):{cnn_prob*100:.0f}%" if backend else f"CNN:{cnn_prob*100:.0f}%"
        stats_parts.append(tag)
    stats_parts.append(f"Thr:{threshold:.2f}")
    cv2.putText(
        out,
        " | ".join(stats_parts),
        (16, int(banner_h * 0.87)),
        font,
        max(0.40, scale * 0.42),
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )

    return out


def run_image(
    predictor: ActivityPredictor,
    img_path: Path,
    threshold: float,
    save_output: str | None,
    no_display: bool,
) -> None:
    frame = cv2.imread(str(img_path))
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    t0 = time.perf_counter()
    prob = predictor.predict(preprocess_frame(frame))
    ms = (time.perf_counter() - t0) * 1000.0
    is_walking = prob >= threshold
    label = "WALKING" if is_walking else "STANDING"
    conf = prob if is_walking else (1.0 - prob)
    print(f"Image: {img_path} -> {label} ({conf * 100:.1f}% | p(walking)={prob:.4f} | {ms:.1f} ms)")

    annotated = draw_overlay(
        frame, prob, threshold, is_walking=is_walking, mode="cnn", cnn_prob=prob, backend=predictor.backend
    )
    if save_output:
        out_path = Path(save_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), annotated)
        print(f"Saved annotated image -> {out_path}")

    if not no_display:
        cv2.imshow("Standing vs Walking - Image", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_video(
    predictor: ActivityPredictor | None,
    source: int | str,
    mode: str,
    threshold: float,
    hysteresis: float,
    smooth: int,
    flip_webcam: bool,
    save_output: str | None,
    no_display: bool,
    max_frames: int | None,
) -> None:
    is_webcam = isinstance(source, int)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video source: {source!r}.\n"
            "If using a webcam, check camera permissions or try '--source 1'."
        )

    if is_webcam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    writer = None
    if save_output:
        out_path = Path(save_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        out_fps = src_fps if src_fps and src_fps > 1 else 25.0
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (width, height))
        print(f"Recording annotated output -> {out_path} ({width}x{height} @ {out_fps:.1f} FPS)")

    tracker = MovementTracker()
    score_buffer: deque[float] = deque(maxlen=max(1, smooth))
    current_walking = False
    snapshot_dir = Path("outputs")
    frame_count = 0
    walking_frames = 0
    prev_time = time.perf_counter()
    fps_ema = 0.0
    score_sum = 0.0

    print(
        f"Running mode='{mode}' on {source!r} "
        f"(smooth={max(1, smooth)}f, threshold={threshold:.2f}, hysteresis={hysteresis:.2f})..."
    )
    if not no_display:
        print("Controls: 'q'/ESC quit | 'm' mode | '+/-' threshold | 'c' recalibrate bg | 'r' reset | 's' snapshot")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if is_webcam and flip_webcam:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            frame_count += 1

            tracking = tracker.update(frame, now) if mode in ("motion", "hybrid") else None
            cnn_prob = None
            if predictor is not None and mode in ("hybrid", "cnn"):
                cnn_prob = predictor.predict(preprocess_frame(frame))

            if mode == "motion":
                raw_score = tracking["motion_score"]
            elif mode == "hybrid":
                if cnn_prob is not None:
                    raw_score = 0.75 * tracking["motion_score"] + 0.25 * cnn_prob
                else:
                    raw_score = tracking["motion_score"]
            else:
                raw_score = cnn_prob if cnn_prob is not None else 0.0

            score_buffer.append(raw_score)
            smooth_score = float(np.mean(score_buffer))
            score_sum += smooth_score

            # Hysteresis prevents flickering near threshold
            if current_walking and smooth_score < (threshold - hysteresis):
                current_walking = False
            elif (not current_walking) and smooth_score > (threshold + hysteresis):
                current_walking = True

            if current_walking:
                walking_frames += 1

            dt = now - prev_time
            prev_time = now
            inst_fps = 1.0 / dt if dt > 0 else 0.0
            fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

            annotated = draw_overlay(
                frame,
                smooth_score,
                threshold,
                is_walking=current_walking,
                mode=mode,
                tracking=tracking,
                cnn_prob=cnn_prob,
                fps=fps_ema,
                backend=predictor.backend if predictor is not None else None,
            )

            if writer is not None:
                writer.write(annotated)

            if not no_display:
                cv2.imshow("Standing vs Walking - Live Tracking", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("m"):
                    mode = MODES[(MODES.index(mode) + 1) % len(MODES)]
                    if mode in ("hybrid", "cnn") and predictor is None:
                        mode = "motion"
                    score_buffer.clear()
                    print(f"Switched mode -> {mode.upper()}")
                elif key in (ord("+"), ord("="), ord("]")):
                    threshold = min(0.95, round(threshold + 0.05, 2))
                    print(f"Threshold -> {threshold:.2f}")
                elif key in (ord("-"), ord("_"), ord("[")):
                    threshold = max(0.05, round(threshold - 0.05, 2))
                    print(f"Threshold -> {threshold:.2f}")
                elif key == ord("c"):
                    tracker.reset_background()
                    score_buffer.clear()
                    current_walking = False
                    print("Background model recalibrated.")
                elif key == ord("r"):
                    tracker.reset_trail()
                    score_buffer.clear()
                    current_walking = False
                    print("Motion trail & smoothing reset.")
                elif key == ord("s"):
                    snapshot_dir.mkdir(parents=True, exist_ok=True)
                    snap_path = snapshot_dir / f"snapshot_{int(time.time())}.jpg"
                    cv2.imwrite(str(snap_path), annotated)
                    print(f"Saved snapshot -> {snap_path}")

            if max_frames is not None and frame_count >= max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not no_display:
            cv2.destroyAllWindows()

    avg_score = score_sum / max(1, frame_count)
    print(
        f"Finished {frame_count} frame(s) | mode={mode} | avg_score={avg_score:.3f} | "
        f"WALKING={walking_frames}/{frame_count} ({walking_frames/max(1,frame_count)*100:.0f}%) | "
        f"avg ~{fps_ema:.1f} FPS"
    )


def parse_source(raw: str) -> int | str:
    return int(raw) if raw.isdigit() else raw


def main() -> None:
    parser = argparse.ArgumentParser(description="Standing vs. Walking live tracking & classification.")
    parser.add_argument(
        "--mode",
        choices=list(MODES),
        default="motion",
        help="Detection mode: motion (default, tracks movement), hybrid (motion + CNN), or cnn.",
    )
    parser.add_argument(
        "--model",
        default="activity_model.keras",
        help="Path to trained model (.keras or .tflite; auto-uses .tflite if present).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "tflite", "keras"],
        default="auto",
        help="CNN backend (default: auto -> prefers TFLite).",
    )
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for TFLite (default: 4).")
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (e.g. 0), video file path, or image file path (default: 0).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Decision threshold for WALKING (defaults: 0.35 motion, 0.45 hybrid, 0.50 cnn).",
    )
    parser.add_argument(
        "--hysteresis",
        type=float,
        default=0.06,
        help="Anti-flicker margin around threshold (default: 0.06).",
    )
    parser.add_argument("--no-flip", action="store_true", help="Disable mirror flip on webcam.")
    parser.add_argument(
        "--smooth",
        type=int,
        default=8,
        help="Moving-average smoothing window in frames (default: 8).",
    )
    parser.add_argument("--save-output", default=None, help="Optional annotated image/video output path.")
    parser.add_argument("--no-display", action="store_true", help="Run without opening a GUI window.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for testing.")
    args = parser.parse_args()

    source = parse_source(args.source)
    is_image = isinstance(source, str) and Path(source).suffix.lower() in IMAGE_EXTS

    if is_image:
        src_path = Path(source)
        if not src_path.exists():
            raise SystemExit(f"ERROR: Source file not found: {src_path.resolve()}")
        predictor = ActivityPredictor(Path(args.model), backend=args.backend, num_threads=args.threads)
        thr = 0.50 if args.threshold is None else args.threshold
        run_image(predictor, src_path, thr, args.save_output, args.no_display)
        return

    if isinstance(source, str) and not Path(source).exists():
        raise SystemExit(f"ERROR: Source file not found: {Path(source).resolve()}")

    # Load CNN model if available (needed for hybrid/cnn or live 'm' switching)
    predictor = None
    model_path = Path(args.model)
    if args.mode in ("hybrid", "cnn") or model_path.exists() or model_path.with_suffix(".tflite").exists():
        try:
            predictor = ActivityPredictor(model_path, backend=args.backend, num_threads=args.threads)
        except SystemExit:
            if args.mode in ("hybrid", "cnn"):
                raise

    if args.threshold is None:
        default_thr = {"motion": 0.40, "hybrid": 0.45, "cnn": 0.50}[args.mode]
    else:
        default_thr = args.threshold

    run_video(
        predictor=predictor,
        source=source,
        mode=args.mode,
        threshold=default_thr,
        hysteresis=args.hysteresis,
        smooth=args.smooth,
        flip_webcam=(not args.no_flip),
        save_output=args.save_output,
        no_display=args.no_display,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
