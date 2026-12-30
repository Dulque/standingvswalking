"""Real-time Standing vs. Walking detection using MediaPipe Pose (33-point skeleton).

Tracks actual human body landmarks (shoulders, hips, knees, ankles) so it:
  - Ignores white walls, room clutter, lighting changes, and background shadows.
  - Detects BOTH walking across the frame (hip/torso translation) AND walking in
    place (relative ankle/knee stride motion).
  - Ignores hand waving, head turns, and face twitches.
  - Shows 'NO PERSON' cleanly when nobody is in view.

Usage examples:
  python predict_pose.py                             # live webcam (camera 0)
  python predict_pose.py --source 1                  # external webcam
  python predict_pose.py --source path/to/video.mp4  # video file
  python predict_pose.py --source video.mp4 --save-output outputs/pose_demo.mp4
  python predict_pose.py --mode hybrid               # Pose (80%) + MobileNetV2 TFLite (20%)

Live controls:
  q / ESC : Quit
  m       : Toggle mode (POSE <-> HYBRID, if activity_model.tflite/.keras exists)
  + / -   : Raise / lower walking threshold live
  r       : Reset motion history & hip trail
  s       : Save snapshot to outputs/
"""

import argparse
from collections import deque
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# MediaPipe landmark indices
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

MIN_VIS = 0.45


def load_cnn_predictor(model_path: Path):
    """Optionally load MobileNetV2 TFLite predictor for hybrid mode."""
    try:
        from predict_video import ActivityPredictor
        if model_path.exists() or model_path.with_suffix(".tflite").exists():
            return ActivityPredictor(model_path, backend="auto", num_threads=4)
    except Exception as exc:
        print(f"Note: CNN model not loaded ({exc}). Running pure POSE mode.")
    return None


def lm_xy(landmarks, idx: int) -> np.ndarray:
    lm = landmarks[idx]
    return np.array([lm.x, lm.y], dtype=np.float32)


def lm_vis(landmarks, idx: int) -> float:
    return float(landmarks[idx].visibility)


class PoseActivityAnalyzer:
    """Computes scale-invariant Standing vs. Walking score from MediaPipe Pose landmarks."""

    def __init__(self, history_sec: float = 0.65, trail_len: int = 28) -> None:
        self.history_sec = history_sec
        self.samples: deque[dict] = deque(maxlen=60)
        self.trail: deque[tuple[int, int]] = deque(maxlen=trail_len)
        self.smooth_anchor: np.ndarray | None = None
        self.missed = 0

    def reset(self) -> None:
        self.samples.clear()
        self.trail.clear()
        self.smooth_anchor = None
        self.missed = 0

    def update(self, landmarks, frame_shape: tuple[int, int], now: float) -> dict:
        h, w = frame_shape[:2]
        if landmarks is None:
            self.missed += 1
            if self.missed >= 8:
                self.reset()
            return {
                "person": False,
                "score": 0.0,
                "hip_speed": 0.0,
                "leg_speed": 0.0,
                "stride_swing": 0.0,
                "body_view": "NONE",
                "bbox": None,
                "trail": list(self.trail),
            }

        self.missed = 0

        # Check visibility of shoulders, hips, knees, ankles
        sh_ok = lm_vis(landmarks, L_SHOULDER) >= MIN_VIS and lm_vis(landmarks, R_SHOULDER) >= MIN_VIS
        hip_ok = lm_vis(landmarks, L_HIP) >= MIN_VIS and lm_vis(landmarks, R_HIP) >= MIN_VIS
        knee_ok = lm_vis(landmarks, L_KNEE) >= MIN_VIS and lm_vis(landmarks, R_KNEE) >= MIN_VIS
        ank_ok = lm_vis(landmarks, L_ANKLE) >= MIN_VIS and lm_vis(landmarks, R_ANKLE) >= MIN_VIS

        # Compute person bounding box from visible landmarks (with margin for optional CNN crop)
        vis_pts = [
            (landmarks[i].x * w, landmarks[i].y * h)
            for i in range(len(landmarks))
            if landmarks[i].visibility >= 0.35
        ]
        bbox = None
        if vis_pts:
            xs = [p[0] for p in vis_pts]
            ys = [p[1] for p in vis_pts]
            pad_x = max(12.0, (max(xs) - min(xs)) * 0.12)
            pad_y = max(12.0, (max(ys) - min(ys)) * 0.08)
            bbox = (
                int(max(0, min(xs) - pad_x)),
                int(max(0, min(ys) - pad_y)),
                int(min(w - 1, max(xs) + pad_x)),
                int(min(h - 1, max(ys) + pad_y)),
            )

        # Anchor point (prefer hip midpoint; fallback to shoulder midpoint)
        sh_mid = 0.5 * (lm_xy(landmarks, L_SHOULDER) + lm_xy(landmarks, R_SHOULDER)) if sh_ok else None
        hip_mid = 0.5 * (lm_xy(landmarks, L_HIP) + lm_xy(landmarks, R_HIP)) if hip_ok else None
        anchor = hip_mid if hip_mid is not None else sh_mid

        if anchor is None:
            return {
                "person": True,
                "score": 0.0,
                "hip_speed": 0.0,
                "leg_speed": 0.0,
                "stride_swing": 0.0,
                "body_view": "PARTIAL",
                "bbox": bbox,
                "trail": list(self.trail),
            }

        # Scale normalization so close and distant people produce consistent walking scores
        if sh_mid is not None and hip_mid is not None:
            torso_len = float(np.linalg.norm(sh_mid - hip_mid))
        else:
            torso_len = 0.25
        if sh_ok:
            sh_w = float(np.linalg.norm(lm_xy(landmarks, L_SHOULDER) - lm_xy(landmarks, R_SHOULDER)))
        else:
            sh_w = torso_len * 0.8
        body_scale = max(0.08, torso_len, sh_w * 1.15)

        # Smooth anchor trail for clean drawing
        if self.smooth_anchor is None:
            self.smooth_anchor = anchor.copy()
        else:
            self.smooth_anchor = 0.65 * self.smooth_anchor + 0.35 * anchor
        self.trail.append((int(self.smooth_anchor[0] * w), int(self.smooth_anchor[1] * h)))

        # Leg relative coordinates (invariant to walking across frame — captures walking in place!)
        l_leg_rel = r_leg_rel = None
        stride_gap = None
        if ank_ok and hip_mid is not None:
            l_leg_rel = (lm_xy(landmarks, L_ANKLE) - hip_mid) / body_scale
            r_leg_rel = (lm_xy(landmarks, R_ANKLE) - hip_mid) / body_scale
            stride_gap = float(np.linalg.norm(lm_xy(landmarks, L_ANKLE) - lm_xy(landmarks, R_ANKLE))) / body_scale
            body_view = "FULL"
        elif knee_ok and hip_mid is not None:
            l_leg_rel = (lm_xy(landmarks, L_KNEE) - hip_mid) / body_scale
            r_leg_rel = (lm_xy(landmarks, R_KNEE) - hip_mid) / body_scale
            stride_gap = float(np.linalg.norm(lm_xy(landmarks, L_KNEE) - lm_xy(landmarks, R_KNEE))) / body_scale
            body_view = "KNEES"
        else:
            body_view = "UPPER"

        self.samples.append(
            {
                "t": now,
                "anchor": anchor,
                "scale": body_scale,
                "l_leg": l_leg_rel,
                "r_leg": r_leg_rel,
                "gap": stride_gap,
            }
        )
        # Keep only samples inside rolling window
        while len(self.samples) > 2 and (now - self.samples[0]["t"]) > self.history_sec:
            self.samples.popleft()

        # Compute velocities across window
        hip_speed = 0.0
        leg_speed = 0.0
        stride_swing = 0.0

        if len(self.samples) >= 3:
            dt_total = self.samples[-1]["t"] - self.samples[0]["t"]
            if dt_total >= 0.12:
                # 1. Path speed (body-heights / second): catches walking left/right OR toward/away
                # Use net displacement + slight path blend so standing jitter cancels out!
                avg_scale = float(np.mean([s["scale"] for s in self.samples]))
                net_disp = float(np.linalg.norm(self.samples[-1]["anchor"] - self.samples[0]["anchor"]))
                hip_speed = (net_disp / avg_scale) / dt_total

                # 2. Scale change speed (walking directly toward/away from camera!)
                scales = [s["scale"] for s in self.samples]
                scale_vel = abs(scales[-1] - scales[0]) / max(0.08, np.mean(scales)) / dt_total
                hip_speed = max(hip_speed, scale_vel * 0.85)

                # 3. Relative leg speed & stride gap oscillation (catches walking in place!)
                leg_deltas = []
                gaps = []
                prev_s = None
                for s in self.samples:
                    if s["gap"] is not None:
                        gaps.append(s["gap"])
                    if prev_s is not None and s["l_leg"] is not None and prev_s["l_leg"] is not None:
                        dt = s["t"] - prev_s["t"]
                        if dt > 0.005:
                            vl = float(np.linalg.norm(s["l_leg"] - prev_s["l_leg"])) / dt
                            vr = float(np.linalg.norm(s["r_leg"] - prev_s["r_leg"])) / dt
                            leg_deltas.append(0.5 * (vl + vr))
                    prev_s = s

                if leg_deltas:
                    # Median filters out single-frame MediaPipe landmark glitches
                    leg_speed = float(np.median(leg_deltas))
                if len(gaps) >= 3:
                    stride_swing = float(np.max(gaps) - np.min(gaps))

        # Map physical body velocities to [0, 1] walking score
        s_hip = float(np.clip((hip_speed - 0.16) / 0.55, 0.0, 1.0))
        s_leg = float(np.clip((leg_speed - 0.45) / 1.40, 0.0, 1.0))
        s_stride = float(np.clip((stride_swing - 0.18) / 0.45, 0.0, 1.0))

        if body_view in ("FULL", "KNEES"):
            # Either real hip translation OR clear alternating leg stride signals walking
            leg_score = 0.65 * s_leg + 0.35 * s_stride
            raw_score = float(np.clip(max(s_hip, leg_score, 0.55 * s_hip + 0.60 * leg_score), 0.0, 1.0))
        else:
            # Upper body only: rely purely on torso translation (hand waves don't move torso!)
            raw_score = s_hip

        return {
            "person": True,
            "score": raw_score,
            "hip_speed": hip_speed,
            "leg_speed": leg_speed,
            "stride_swing": stride_swing,
            "body_view": body_view,
            "bbox": bbox,
            "trail": list(self.trail),
        }


def draw_hud(
    frame: np.ndarray,
    pose_landmarks,
    info: dict,
    score: float,
    threshold: float,
    is_walking: bool,
    mode: str,
    cnn_prob: float | None,
    fps: float,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    if not info["person"]:
        accent = (160, 160, 160)
        main_label = "NO PERSON"
    elif is_walking:
        accent = (60, 215, 85)
        main_label = f"WALKING  {score * 100:.0f}%"
    else:
        accent = (240, 165, 40)
        main_label = f"STANDING  {(1.0 - score) * 100:.0f}%"

    # Draw skeleton & hip trail
    if pose_landmarks is not None:
        joint_spec = mp_drawing.DrawingSpec(color=accent, thickness=2, circle_radius=3)
        bone_spec = mp_drawing.DrawingSpec(color=(245, 245, 245), thickness=2, circle_radius=2)
        mp_drawing.draw_landmarks(out, pose_landmarks, mp_pose.POSE_CONNECTIONS, joint_spec, bone_spec)

    trail = info["trail"]
    for i in range(1, len(trail)):
        alpha = i / len(trail)
        c = tuple(int(ch * (0.4 + 0.6 * alpha)) for ch in accent)
        cv2.line(out, trail[i - 1], trail[i], c, max(1, int(round(1 + 3 * alpha))), cv2.LINE_AA)
    if trail:
        cv2.circle(out, trail[-1], 5, accent, -1, cv2.LINE_AA)

    # Top banner
    banner_h = min(max(92, int(h * 0.18)), 118)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.74, out, 0.26, 0, out)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.75, min(1.25, w / 640.0))
    thick = max(2, int(round(scale * 2)))
    cv2.putText(out, main_label, (16, int(banner_h * 0.36)), font, scale, accent, thick, cv2.LINE_AA)

    right_text = f"MODE: {mode.upper()} | FPS: {fps:.1f}"
    r_scale = max(0.42, scale * 0.48)
    (tw, _), _ = cv2.getTextSize(right_text, font, r_scale, 1)
    cv2.putText(out, right_text, (max(16, w - tw - 16), int(banner_h * 0.34)), font, r_scale, (230, 230, 230), 1, cv2.LINE_AA)

    # Score bar + threshold line
    bx1, bx2 = 16, w - 16
    by1, by2 = int(banner_h * 0.50), int(banner_h * 0.65)
    cv2.rectangle(out, (bx1, by1), (bx2, by2), (70, 70, 70), -1)
    fill_x = bx1 + int((bx2 - bx1) * np.clip(score, 0.0, 1.0))
    cv2.rectangle(out, (bx1, by1), (fill_x, by2), accent, -1)
    tx = bx1 + int((bx2 - bx1) * np.clip(threshold, 0.0, 1.0))
    cv2.line(out, (tx, by1 - 3), (tx, by2 + 3), (255, 255, 255), 2)

    # Telemetry
    parts = [
        f"Hip:{info['hip_speed']:.2f}",
        f"Leg:{info['leg_speed']:.2f}",
        f"Stride:{info['stride_swing']:.2f}",
        f"View:{info['body_view']}",
    ]
    if cnn_prob is not None:
        parts.append(f"CNN:{cnn_prob*100:.0f}%")
    parts.append(f"Thr:{threshold:.2f}")
    cv2.putText(out, " | ".join(parts), (16, int(banner_h * 0.87)), font, max(0.39, scale * 0.40), (210, 210, 210), 1, cv2.LINE_AA)

    return out


def parse_source(raw: str) -> int | str:
    return int(raw) if raw.isdigit() else raw


def main() -> None:
    parser = argparse.ArgumentParser(description="MediaPipe Pose Standing vs. Walking tracker.")
    parser.add_argument("--source", default="0", help="Webcam index (default: 0) or video file path.")
    parser.add_argument(
        "--mode",
        choices=["pose", "hybrid"],
        default="pose",
        help="pose (default, pure skeleton kinematics) or hybrid (80%% pose + 20%% MobileNetV2).",
    )
    parser.add_argument("--model", default="activity_model.keras", help="Optional CNN model for hybrid mode.")
    parser.add_argument("--threshold", type=float, default=0.38, help="Walking score threshold (default: 0.38).")
    parser.add_argument("--hysteresis", type=float, default=0.06, help="Anti-flicker margin (default: 0.06).")
    parser.add_argument("--smooth", type=int, default=6, help="Smoothing window in frames (default: 6).")
    parser.add_argument("--complexity", type=int, choices=[0, 1, 2], default=0, help="MediaPipe model complexity (0=fastest).")
    parser.add_argument("--no-flip", action="store_true", help="Disable mirror flip on live webcam.")
    parser.add_argument("--save-output", default=None, help="Optional output .mp4 path.")
    parser.add_argument("--no-display", action="store_true", help="Run headless without GUI window.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for testing.")
    args = parser.parse_args()

    source = parse_source(args.source)
    is_webcam = isinstance(source, int)
    if not is_webcam and not Path(source).exists():
        raise SystemExit(f"ERROR: Video file not found: {Path(source).resolve()}")

    cnn = load_cnn_predictor(Path(args.model)) if args.mode == "hybrid" else None
    mode = args.mode
    if mode == "hybrid" and cnn is None:
        mode = "pose"

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"ERROR: Could not open video source: {source!r}")
    if is_webcam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    writer = None
    if args.save_output:
        out_path = Path(args.save_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        fps_out = src_fps if src_fps and src_fps > 1 else 25.0
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))

    analyzer = PoseActivityAnalyzer()
    score_buf: deque[float] = deque(maxlen=max(1, args.smooth))
    current_walking = False
    threshold = args.threshold
    frame_count = 0
    person_frames = 0
    walking_frames = 0
    score_sum = 0.0
    prev_t = time.perf_counter()
    fps_ema = 0.0
    snapshot_dir = Path("outputs")

    print(f"Starting MediaPipe Pose ({mode.upper()}, complexity={args.complexity}) on {source!r}...")
    if not args.no_display:
        print("Controls: 'q'/ESC quit | 'm' mode | '+/-' threshold | 'r' reset | 's' snapshot")

    with mp_pose.Pose(
        model_complexity=args.complexity,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if is_webcam and not args.no_flip:
                    frame = cv2.flip(frame, 1)

                now = time.perf_counter()
                frame_count += 1

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                res = pose.process(rgb)
                rgb.flags.writeable = True

                pose_lms = res.pose_landmarks.landmark if res.pose_landmarks else None
                info = analyzer.update(pose_lms, frame.shape, now)
                if info["person"]:
                    person_frames += 1

                cnn_prob = None
                if mode == "hybrid" and cnn is not None and info["bbox"] is not None:
                    from predict_video import preprocess_frame
                    x1, y1, x2, y2 = info["bbox"]
                    crop = frame[y1:y2, x1:x2]
                    if crop.size > 0:
                        cnn_prob = cnn.predict(preprocess_frame(crop))

                if not info["person"]:
                    score_buf.clear()
                    smooth_score = 0.0
                    current_walking = False
                else:
                    raw = info["score"] if (mode == "pose" or cnn_prob is None) else (0.80 * info["score"] + 0.20 * cnn_prob)
                    score_buf.append(raw)
                    smooth_score = float(np.mean(score_buf))
                    if current_walking and smooth_score < (threshold - args.hysteresis):
                        current_walking = False
                    elif (not current_walking) and smooth_score > (threshold + args.hysteresis):
                        current_walking = True

                score_sum += smooth_score
                if current_walking:
                    walking_frames += 1

                dt = now - prev_t
                prev_t = now
                inst_fps = 1.0 / dt if dt > 0 else 0.0
                fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

                annotated = draw_hud(
                    frame,
                    res.pose_landmarks,
                    info,
                    smooth_score,
                    threshold,
                    current_walking,
                    mode,
                    cnn_prob,
                    fps_ema,
                )

                if writer is not None:
                    writer.write(annotated)

                if not args.no_display:
                    cv2.imshow("Standing vs Walking - MediaPipe Pose", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("m"):
                        if cnn is None:
                            cnn = load_cnn_predictor(Path(args.model))
                        mode = "hybrid" if (mode == "pose" and cnn is not None) else "pose"
                        score_buf.clear()
                        print(f"Switched mode -> {mode.upper()}")
                    elif key in (ord("+"), ord("="), ord("]")):
                        threshold = min(0.95, round(threshold + 0.05, 2))
                        print(f"Threshold -> {threshold:.2f}")
                    elif key in (ord("-"), ord("_"), ord("[")):
                        threshold = max(0.05, round(threshold - 0.05, 2))
                        print(f"Threshold -> {threshold:.2f}")
                    elif key == ord("r"):
                        analyzer.reset()
                        score_buf.clear()
                        current_walking = False
                        print("Pose history & trail reset.")
                    elif key == ord("s"):
                        snapshot_dir.mkdir(parents=True, exist_ok=True)
                        sp = snapshot_dir / f"pose_snapshot_{int(time.time())}.jpg"
                        cv2.imwrite(str(sp), annotated)
                        print(f"Saved snapshot -> {sp}")

                if args.max_frames is not None and frame_count >= args.max_frames:
                    break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if not args.no_display:
                cv2.destroyAllWindows()

    print(
        f"Finished {frame_count} frame(s) | person={person_frames}/{frame_count} | "
        f"avg_score={score_sum/max(1,frame_count):.3f} | "
        f"WALKING={walking_frames}/{frame_count} | avg ~{fps_ema:.1f} FPS"
    )


if __name__ == "__main__":
    main()
